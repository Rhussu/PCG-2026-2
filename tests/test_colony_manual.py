"""El manual de la colonia: las reglas en texto, generadas desde el mundo, que se entregan al llegar y van en los
infos de cada turno, para que el agente pueda releerlas.
"""
from pathlib import Path

from ares_fijo import ARES_FIJO, fixed_env
from colony.config import build_world, load_world
from colony.manual import build_manual
from sim.belief import SimBelief

ARES_MANUAL = Path(__file__).parent / "fixtures" / "ares_manual.yaml"  # Ares con el manual completo


def test_the_manual_has_the_rules_but_never_the_state():
    spec = build_world(load_world(ARES_FIJO, "4"), seed=8)
    text = build_manual(spec)
    for needle in ("MAP", "RESERVES", "STORMS", "drains 4% per hour", "Dust storm S1",
                   "ice mine 3 h (airlock)", "daylight from 06:00 to 18:00"):
        assert needle in text, needle
    assert "Rover M2" in build_manual(build_world(load_world(ARES_FIJO, "1I"), seed=8))
    # Nada del estado: ni niveles iniciales ni dónde está cada robot o tormenta ahora
    for module in spec.modules:
        assert f"{module.level:g}%" not in text
    body = text.split("\n", 1)[1]  # Sin el encabezado, que advierte justamente que no trae el estado
    assert " now" not in body and "phase" not in body
    assert "MAP" not in build_manual(spec, ["robots"]) and "RESERVES" not in build_manual(spec, ["robots"])


def test_ares_has_no_manual_by_default_and_the_agent_discovers_everything():
    for level in ("1K", "1I", "2K", "2I", "3", "4"):
        env = fixed_env(level, 1)
        obs, infos = env.reset()
        assert "COLONY MANUAL" not in obs and infos["manual"] is None and not env.map_known, level
        assert "unexplored" in " ".join(infos["command_notes"].values()), level


def test_with_the_manual_every_level_hands_over_the_map():
    for level in ("1K", "1I", "2K", "2I", "3", "4"):
        env = fixed_env(level, 1, world=ARES_MANUAL)
        obs, infos = env.reset()
        assert obs.startswith("COLONY MANUAL") and env.map_known and env.oracle_rules()["known_map"], level
        # Sabe lo que existe (todos los pasillos), pero no el estado: nada "unexplored" en la lista
        assert len(env.known_edges) == env.model.graph.number_of_edges(), level
        assert "unexplored" not in " ".join(infos["command_notes"].values()), level


def test_worlds_without_manual_discover_the_map(tmp_path):
    world = tmp_path / "sin_manual.yaml"
    world.write_text(f"extends: {ARES_FIJO}\nmanual: null\n", encoding="utf-8")
    env = fixed_env("1K", 1, world=world)
    obs, infos = env.reset()
    assert "COLONY MANUAL" not in obs and infos["manual"] is None and not env.oracle_rules()["known_map"]
    assert "unexplored" in " ".join(infos["command_notes"].values())


def test_first_turn_puts_it_in_the_first_observation_only():
    env = fixed_env("1K", seed=1, world=ARES_MANUAL)
    obs, infos = env.reset()
    assert obs.startswith("COLONY MANUAL (Colonia Ares)") and "reread it at any time with read_manual" in obs
    assert infos["manual"]["show"] == "first_turn" and infos["manual"]["consult"]
    obs, _, _, _ = env.step("wait 1")
    assert "COLONY MANUAL" not in obs


def test_with_the_map_the_simulation_knows_every_road():
    env = fixed_env("4", seed=8, world=ARES_MANUAL)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    assert len(belief.edges) == env.model.graph.number_of_edges()
    assert "no known route yet" not in belief.summary()


def test_every_turn_leaves_it_to_the_agent_in_each_infos(tmp_path):
    world = tmp_path / "every.yaml"
    world.write_text(f"extends: {ARES_FIJO}\nmanual: {{show: every_turn, consult: false}}\n", encoding="utf-8")
    env = fixed_env("1K", world=world, seed=1)
    obs, infos = env.reset()
    for _ in range(2):
        assert "COLONY MANUAL" not in obs and infos["manual"]["text"].startswith("COLONY MANUAL")
        assert (infos["manual"]["show"], infos["manual"]["consult"]) == ("every_turn", False)
        obs, _, _, infos = env.step("wait 1")
