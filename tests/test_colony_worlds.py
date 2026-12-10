"""Mundos desde archivos de configuración (`worlds/`).

La huella (`tests/fixtures/ares_fingerprints.json`) guarda un hash de cada nivel de Colonia Ares en varias semillas
(reglas, objetivo y una partida al azar completa): avisa si un cambio altera los mundos o las partidas sin querer. Si
el cambio es a propósito, se regenera con `python -c "from tests.test_colony_worlds import regenerate; regenerate()"`.
"""
import hashlib
import json
import random
from pathlib import Path

from colony.env import ColonyEnv

FIXTURE = Path(__file__).parent / "fixtures" / "ares_fingerprints.json"
ARES_LEVELS = ["1K", "1I", "2K", "2I", "3", "4"]
SEEDS = range(30)

# Las claves que se comparan (agregar otras claves al log no rompe la huella).
RULE_KEYS = ("level", "robots", "modules", "daynight", "airlocks", "costs", "mission", "storms")
FRAME_KEYS = ("tick", "sol", "hour", "daylight", "player", "robots", "modules", "storms", "item", "decision", "action")


def fingerprint(env: ColonyEnv, seed: int, steps: int = 60) -> str:
    """Hash de las reglas, el objetivo y una partida al azar completa (observaciones, comandos y verdad)."""
    obs, infos = env.reset(seed=seed)
    rules = env.spec.rules_dict()
    record = {
        "rules": {k: rules[k] for k in RULE_KEYS},
        "objective": env.objective,
        "horizon": env.horizon,
        "focus": env.oracle_rules()["focus"],
        "turns": [],
    }
    rng = random.Random(f"fingerprint:{seed}")
    for _ in range(steps):
        record["turns"].append([obs, infos["admissible_commands"], infos.get("command_notes", {})])
        if env.done:
            break
        command = rng.choice(infos["admissible_commands"]).replace("<hours>", str(rng.randint(1, 12)))
        obs, _, _, infos = env.step(command)
    record["truth"] = [{k: frame.get(k) for k in FRAME_KEYS} for frame in env.truth]
    text = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def all_fingerprints() -> dict[str, str]:
    return {f"Level_{level}_s{seed}": fingerprint(ColonyEnv(level), seed) for level in ARES_LEVELS for seed in SEEDS}


def regenerate() -> None:
    FIXTURE.write_text(json.dumps(all_fingerprints(), indent=1, sort_keys=True) + "\n", encoding="utf-8")


def test_ares_worlds_do_not_change_by_accident():
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    actual = all_fingerprints()
    assert set(expected) == set(actual)
    different = sorted(k for k in expected if actual.get(k) != expected[k])
    assert not different, f"{len(different)} mundos cambiaron, por ejemplo: {different[:5]}"


# ---------------------------------------------------------------------- el cargador

import pytest  # noqa: E402

from colony.config import (ARES_WORLD, WorldConfigError, build_world, load_world, merge,  # noqa: E402
                           world_levels)
from colony.probes import answered_sector  # noqa: E402
from colony.viz_map import Layout, knowledge_from, render_map  # noqa: E402

LUNAR = Path(__file__).resolve().parents[1] / "worlds" / "ejemplos" / "base_lunar.yaml"

MINIMAL = """
sectors:
  base: {pressurized: true, pos: [0, 0], description: "the base"}
  pit: {pressurized: false, pos: [1, 0], description: "the pit"}
  hill: {pressurized: false, pos: [0, 1], description: "the hill"}
corridors: [[base, pit], [base, hill]]
robots:
  B1:
    label: Bot B1
    kind: mining rover
    routine: [{sector: pit, hours: 2, activity: digging}, {sector: hill, hours: 1, activity: resting}]
reserves:
  base: {label: Base air, sector: base}
reserve_rules: {start: 50, drain: 2.0, charge_hours: 2}
player: {start: base}
mission: {type: keep_alive, horizon: 20}
"""


def write(tmp_path, text: str, name: str = "world.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_merge_combines_maps_replaces_lists_and_null_deletes():
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2], "c": 3}
    assert merge(base, {"a": {"y": 5}, "b": [9], "c": None}) == {"a": {"x": 1, "y": 5}, "b": [9]}
    assert base == {"a": {"x": 1, "y": 2}, "b": [1, 2], "c": 3}  # no se modifica


def test_a_minimal_world_plays_and_extends_works(tmp_path):
    path = write(tmp_path, MINIMAL)
    env = ColonyEnv(world=path, seed=1)
    obs, infos = env.reset()
    assert env.mission_id == "keep_alive" and env.horizon == 20
    assert "LOCATION: base, the base." in obs
    assert sorted(infos["admissible_commands"]) == ["go to road to hill", "go to road to pit", "recharge base",
                                                    "wait <hours>"]
    while not env.done:
        env.step("wait 12")
    assert env.status == "time_up" and env.outcome()["reserve_hours_at_zero"] == 0  # 50 % a 2 %/h dura 25 h > 20 h
    child = write(tmp_path, "extends: world.yaml\nreserve_rules: {start: 30}\n", "child.yaml")
    env = ColonyEnv(world=child, seed=1)
    env.reset()
    while not env.done:
        env.step("wait 12")
    # Con 30 % se vacía a las 15 h y queda en 0 hasta el plazo (horas 15 a 20); lo demás viene del padre
    outcome = env.outcome()
    assert env.model.tick == 20 and outcome["reserve_hours_at_zero"] == 6 and outcome["most_forgotten"] == "base"
    assert outcome["reserves"]["base"] == {"min_level": 0.0, "hours_at_zero": 6, "times_emptied": 1}


def test_errors_name_what_is_wrong(tmp_path):
    cases = {
        "corridors: [[base, moon]]": "'moon' no está en 'sectors'",
        "corridors: [[base, pit]]": "no está conectado",
        "robots: {B1: {routine: [{sector: moon, hours: 1}]}}": "robots.B1.routine[0]",
        "reserve_rules: {start: 50, drain: {shuffle: [1, 2]}, charge_hours: 2}": "un valor por reserva usada",
        "reserve_rules: {start: {random: [9, 1]}, drain: 1, charge_hours: 2}": "dos enteros",
        "mission: {type: deliver, from: B1, to: Z9, horizon: 5}": "mission.to",
        "mission: {type: deliver, from: B1, to: B1, horizon: 5}": "robots distintos",
        "mission: {type: chase, horizon: 5}": "mission.type",
        "player: {start: moon}": "player.start",
    }
    for change, message in cases.items():
        path = write(tmp_path, f"extends: world.yaml\n{change}\n", "bad.yaml")
        write(tmp_path, MINIMAL)
        with pytest.raises(WorldConfigError, match=message.replace("[", r"\[").replace("]", r"\]")):
            load_world(path)


def test_random_values_follow_the_seed():
    config = load_world(LUNAR)
    first, again, other = (build_world(config, seed) for seed in (3, 3, 4))
    starts = [[m.level for m in spec.modules] for spec in (first, again, other)]
    assert starts[0] == starts[1] and starts[0] != starts[2]
    rates = {m.mid: m.supply.consume.rate for m in first.modules}
    assert rates == {"dome": 1.5, "relay tower": 3.0, "lab": 1.5}
    assert first.graph.edges["power field", "regolith mine"]["cost"] == 4
    assert first.graph.edges["dome", "power field"]["cost"] == 3  # esclusa


def test_ares_levels_live_in_one_file_and_turn_parts_of_the_world_on():
    assert world_levels() == ["1K", "1I", "2K", "2I", "3", "4"]
    specs = {level: build_world(load_world(ARES_WORLD, level), seed=0) for level in world_levels()}
    assert not specs["1K"].robots and len(specs["1K"].modules) == 5 and specs["1K"].mission["type"] == "keep_alive"
    assert len(specs["1I"].robots) == 4 and not specs["1I"].modules and specs["1I"].mission["type"] == "deliver"
    assert specs["1K"].daynight is None and specs["2K"].daynight is not None and specs["2I"].daynight is not None
    assert not specs["3"].storms and specs["4"].storms
    assert all(any(e["airlock"] and e["cost"] == 3 for _, _, e in spec.graph.edges(data=True))
               for spec in specs.values())  # Las esclusas son parte del mapa en todos los niveles
    assert load_world(ARES_WORLD, "2K")["level_title"] and ColonyEnv("2K").level_name == "Level 2K"
    with pytest.raises(WorldConfigError, match="no hay nivel '9'"):
        ColonyEnv("9")
    with pytest.raises(WorldConfigError, match="elige un nivel"):
        load_world(ARES_WORLD)


def test_levels_can_extend_each_other_and_cycles_are_caught(tmp_path):
    world = MINIMAL + "levels:\n  A: {mission: {horizon: 30}}\n  B: {extends: A, reserve_rules: {start: 70}}\n"
    path = write(tmp_path, world)
    config = load_world(path, "B")
    assert config["mission"]["horizon"] == 30 and config["reserve_rules"]["start"] == 70 and config["level"] == "B"
    cycle = write(tmp_path, MINIMAL + "levels:\n  A: {extends: B}\n  B: {extends: A}\n", "cycle.yaml")
    with pytest.raises(WorldConfigError, match="ciclo"):
        load_world(cycle, "A")


def test_any_world_is_drawn_and_replayed_with_its_own_layout():
    env = ColonyEnv(world=LUNAR, seed=2)
    env.reset()
    env.step("go to road to lab")
    layout = Layout.from_spec(env.spec)
    svg = render_map(env.model.snapshot(), knowledge_from(env.truth, layout=layout), layout=layout)
    assert "regolith mine" in svg and "habitat" not in svg
    replayed = Layout.from_rules(env.spec.rules_dict())
    assert replayed.corridors == layout.corridors and replayed.xy("lab") == layout.xy("lab")
    assert answered_sector("the regolith mine", env.model.graph.nodes) == "regolith mine"
