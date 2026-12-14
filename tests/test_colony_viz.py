"""La demo de la colonia: el mapa en SVG, lo que sabe el robot y el modelo de la visualización (sin servidor)."""
import json

from ares_fijo import ARES_FIJO, fixed_env
from colony.env import ColonyEnv
from colony.viz_map import (
    Knowledge, Layout, _gauge, _overlap, charge_progress, knowledge_from, player_point, render_levels, render_map,
    render_timeline)

_env = fixed_env("1K", 0)
_env.reset()
ARES = Layout.from_spec(_env.spec)


def test_the_robot_knows_where_it_has_been_even_if_it_left_at_once():
    env = fixed_env("1K", 0)
    env.reset()
    known = knowledge_from(env.truth, ARES)
    assert known.visited == {"habitat"} and set(known.modules) == {"habitat"}
    assert known.sectors == {"habitat", "greenhouse", "workshop", "charging station"}
    # Llega al invernadero y sale enseguida: el log nunca lo registra quieto ahí
    for command in ["go to road to greenhouse", "go to greenhouse", "go to road to solar plant"]:
        env.step(command)
    known = knowledge_from(env.truth, ARES)
    assert {"habitat", "greenhouse"} == known.visited and "greenhouse" in known.modules
    assert "solar plant" in known.sectors and "antenna" not in known.sectors
    # Hasta un frame anterior, solo lo de entonces
    assert knowledge_from(env.truth, ARES, upto=0).visited == {"habitat"}


def test_the_true_map_marks_you_and_what_the_robot_does_not_know():
    env = fixed_env("3", 0)
    env.reset()
    layout = Layout.from_spec(env.spec)
    svg = render_map(env.model.snapshot(), knowledge_from(env.truth, layout), layout, truth=True, subtitle="demo")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert ">TÚ<" in svg and all(f">{rid}<" in svg for rid in env.model.robots)
    assert "el robot no lo ha descubierto" in svg and "el robot no la ha visto" in svg and "el robot no lo ha visto" in svg
    assert ">?<" in svg and "demo" in svg


def test_the_layout_is_the_same_from_the_world_and_from_the_log():
    env = fixed_env("4", 0)
    env.reset()
    a, b = Layout.from_spec(env.spec), Layout.from_rules(json.loads(json.dumps(env.spec.rules_dict())))
    assert {k: v for k, v in vars(a).items() if k != "sectors"} == {k: v for k, v in vars(b).items() if k != "sectors"}


def test_road_labels_do_not_cover_names_or_gauges():
    covered = 0
    for size in (9, 20):
        for seed in range(12):
            env = ColonyEnv("3", seed, generate={"sectors": size})
            env.reset()
            layout = Layout.from_spec(env.spec)
            for edge, (x, y) in layout.labels.items():
                half = 25 if edge in layout.airlocks else 17
                covered += any(_overlap((x - half, y - 10, x + half, y + 10), box) > 0 for box in layout.boxes())
    assert covered == 0


def test_the_clock_says_day_or_night_only_if_the_level_has_them():
    for level, expected in (("1K", False), ("2K", True)):
        env = fixed_env(level, 0)
        env.reset()
        for _ in range(20):
            env.step("wait 1")
        layout = Layout.from_spec(env.spec)
        svg = render_map(env.model.snapshot(), knowledge_from(env.truth, layout), layout)
        assert "02:00" in svg and ("Noche" in svg) == expected and "Día" not in svg


def test_a_storm_is_drawn_as_it_was_seen_and_forgotten_when_the_sector_is_clear():
    know = Knowledge()
    base = {"sector": "habitat", "exits": [{"sector": "workshop"}, {"sector": "greenhouse"}]}
    know.ingest({**base, "tick": 0, "storms": [{"sid": "S1", "sector": "workshop"}]})
    frame = {"sol": 1, "hour": 6, "daylight": True, "player": {"sector": "habitat"}, "robots": {}, "modules": {}}
    svg = render_map(frame, know, ARES)
    assert "cierra todos sus caminos" in svg and "cerrado por la tormenta" in svg and "le quedan" not in svg
    know.ingest({"tick": 3, "sector": "greenhouse", "exits": [{"sector": "solar plant"}], "storms": []})
    svg = render_map(frame, know, ARES)
    assert "vista hace 3 h" in svg and "cerrado por la tormenta" not in svg  # Ya no la ve: puede que no esté
    know.ingest({**base, "tick": 5, "storms": []})
    assert not know.storms


def test_the_player_is_drawn_at_its_sector_on_its_road_or_between_places():
    sector = player_point({"sector": "habitat"}, ARES)
    assert sector[1] < ARES.xy("habitat")[1]  # Sobre el sector
    (xa, ya), (xb, yb) = ARES.xy("habitat"), ARES.xy("greenhouse")
    assert player_point({"sector": None, "road": ["habitat", "greenhouse"]}, ARES) == ((xa + xb) / 2, (ya + yb) / 2)
    # Formato viejo del log: tránsito entre dos sectores
    old = player_point({"sector": None, "transit_from": "habitat", "transit_to": "greenhouse"}, ARES)
    assert old == ((xa + xb) / 2, (ya + yb) / 2)


def test_the_timeline_has_one_bar_per_action():
    svg = render_timeline([(0, 1, "move"), (1, 3, "recharge"), (3, 3, "invalid")], now=3, horizon=72)
    assert svg.count('fill="#5d8aa8"') == 1 and svg.count('fill="#27ae60"') == 1 and ">72 h<" in svg


def test_the_chart_joins_what_the_robot_saw_of_a_reserve():
    mid = next(iter(ARES.reserves))
    assert "<polyline" not in render_levels(ARES, 5, 72, {}, {mid: [(0, 80)]}, flat=True)  # Un solo punto: nada que unir
    svg = render_levels(ARES, 12, 72, {}, {mid: [(0, 80), (10, 40)]}, flat=True)
    assert svg.count("<polyline") == 1 and svg.count("<circle") == 2
    assert "<polyline" not in render_levels(ARES, 12, 72, {}, {mid: [(0, 80), (10, 40)]})  # Lo que creía la memoria


def test_live_demo_shows_the_current_state_and_logs_each_action():
    from colony.viz import ColonyViz, status_chips

    model = ColonyViz(world=str(ARES_FIJO))  # Sin nivel: el primero (1K); la juega una persona
    assert model.env.mission_id == "keep_alive" and model.env.level == "1K" and model.agent_name == "tú (manual)"
    model.act("go to road to greenhouse")
    # El último tick del log es de durante el movimiento; lo que se muestra es dónde quedó el robot
    assert model.frame["player"]["road"] == ["habitat", "greenhouse"]
    assert "camino habitat–greenhouse" in status_chips(model)
    model.act("go to greenhouse")
    model.act("wait 5")
    model.act("fly away")
    assert model.env.model.tick == 7
    assert model.segments() == [(0, 1, "move"), (1, 2, "move"), (2, 7, "wait"), (7, 7, "invalid")]
    assert "VALID COMMANDS:" in model.turn_message and "wait <hours>" in model.turn_message


def test_replay_reads_a_saved_game(tmp_path):
    from colony.viz import ColonyViz

    env = fixed_env("1K", 1, truth_log=tmp_path / "truth.jsonl")
    obs, _ = env.reset()
    transcript = [{"role": "agent", "text": obs, "tick": 0}]
    for command in ["go to road to workshop", "go to workshop", "wait 3"]:
        tick = env.model.tick
        obs, _, _, infos = env.step(command)
        transcript += [{"role": "user", "text": command, "tick": tick},
                       {"role": "agent", "text": obs, "tick": env.model.tick, "valid": infos["valid"],
                        "ticks": infos["ticks"]}]
    env.close()
    (tmp_path / "session.json").write_text(json.dumps({"transcript": transcript, "agent": {"agent_type": "random"}}),
                                           encoding="utf-8")
    model = ColonyViz(source="replay", run_dir=str(tmp_path))
    assert model.error is None and len(model.decisions) == 3
    model.jump(1)
    assert model.tick == 1 and len(model.past_decisions()) == 1
    assert model.frame["player"]["road"] == ["habitat", "workshop"]  # El log de esa hora todavía lo pone en movimiento
    model.seek(999)
    assert model.index == model.last
    assert model.segments() == [(0, 1, "move"), (1, 2, "move"), (2, 5, "wait")]
    assert model.knowledge().visited == {"habitat", "workshop"}
    assert "LOCATION: workshop" in model.observation_now()


def test_a_replay_without_a_game_or_with_a_broken_one_explains_itself(tmp_path):
    from colony.viz import ColonyViz, saved_games

    assert not ColonyViz(source="replay").ready and ColonyViz(source="replay").error is None
    assert "No se pudo leer" in ColonyViz(source="replay", run_dir=str(tmp_path)).error
    for name in ("colony_1", "colony_batch_1/s0"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "truth.jsonl").write_text("{}", encoding="utf-8")
    assert len(saved_games(tmp_path)) == 2


def test_a_charging_reserve_shows_its_bar_filling():
    from colony.missions import CHARGE_DELAY

    assert charge_progress({"level": 50, "charge_left": None}) is None
    assert charge_progress({"level": 50, "charge_left": CHARGE_DELAY}) == 0.0
    assert charge_progress({"level": 50, "charge_left": 1}) == 1 - 1 / CHARGE_DELAY
    idle = _gauge("greenhouse", {"level": 40, "charge_left": None}, ARES)
    charging = _gauge("greenhouse", {"level": 40, "charge_left": 1}, ARES)
    assert "url(#charging)" not in idle and "url(#charging)" in charging
    assert ">cargando" not in charging  # Sin texto bajo la barra; el detalle queda en el tooltip
    assert "llena en 1 h" in charging.split("</title>")[0]
    # La barra en carga es más larga que el nivel: avanza hacia el 100 % con el tiempo de carga
    assert f'width="{64 * 0.4:.1f}"' in idle and f'width="{64 * 0.4 + 64 * 0.6 * (2 / 3):.1f}"' in charging


# ---------------------------------------------------------------------- vista en vivo: lo que sabe el robot

def test_live_view_knows_only_what_the_agent_perceived():
    from colony.viz import ColonyViz, status_chips

    model = ColonyViz(level="1K", seed=0, world=str(ARES_FIJO))
    know = model.live_know
    assert know.visited == {"habitat"} and know.sectors == {"habitat", "greenhouse", "workshop", "charging station"}
    svg = render_map(model.frame, know, model.layout, subtitle="Level 1K · semilla 0", hours_left=72)
    assert "antenna" not in svg and "ice mine" not in svg  # Niebla: lo no descubierto no se dibuja
    assert "greenhouse: visto como salida, sin explorar" in svg
    assert "Greenhouse water reserve" not in svg  # Una reserva nunca vista no muestra nada
    for command in ("go to road to greenhouse", "go to greenhouse", "wait 6", "go to road to habitat", "go to habitat",
                    "wait 10"):
        model.act(command)
    seen_at, _, seen = know.modules["greenhouse"]
    truth = model.env.model.modules["greenhouse"].level
    assert seen_at == 8 and know.now == 20 and round(truth) < seen["level"]  # Ya bajó desde que la vio
    svg = render_map(model.frame, know, model.layout)
    assert f"Greenhouse water reserve: {seen['level']}% cuando la vio, hace 12 h" in svg and "visto hace 12 h" in svg
    assert frozenset(("habitat", "greenhouse")) <= know.visited | {"habitat"} and know.explored(
        frozenset(("habitat", "greenhouse")))
    assert "Sectores: 2 explorados" in status_chips(model)


def test_live_buttons_speak_spanish_and_keep_the_exact_command_for_the_tooltip():
    from colony.viz import command_label

    note = "1 h onto the road, then 2 h to arrive, airlock, unexplored"
    assert command_label("go to road to charging station", note) == "Camino a charging station ? (1 + 2 h)"
    assert command_label("go to greenhouse", "1 h") == "Bajar en greenhouse (1 h)"
    assert command_label("recharge habitat") == "Recargar habitat"
    assert command_label("take spare part from D1") == "Recoger repuesto de D1"
    assert command_label("give spare part to M2") == "Entregar repuesto a M2"
