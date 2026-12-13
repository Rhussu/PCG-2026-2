"""La demo de la colonia: el mapa en SVG, lo que sabe el robot y el modelo de la visualización (sin servidor)."""
import json

from ares_fijo import ARES_FIJO, fixed_env
from colony.viz_map import Layout, knowledge_from, player_point, render_map, render_timeline

_env = fixed_env("1K", 0)
_env.reset()
ARES = Layout.from_spec(_env.spec)


def test_the_robot_knows_where_it_has_been_even_if_it_left_at_once():
    env = fixed_env("1K", 0)
    env.reset()
    known = knowledge_from(env.truth, ARES)
    assert known.visited == {"habitat"} and known.modules == {"habitat"}
    assert known.sectors == {"habitat", "greenhouse", "workshop", "charging station"}
    # Llega al invernadero y sale enseguida: el log nunca lo registra quieto ahí
    for command in ["go to road to greenhouse", "go to greenhouse", "go to road to solar plant"]:
        env.step(command)
    known = knowledge_from(env.truth, ARES)
    assert {"habitat", "greenhouse"} == known.visited and "greenhouse" in known.modules
    assert "solar plant" in known.sectors and "antenna" not in known.sectors
    # Hasta un frame anterior, solo lo de entonces
    assert knowledge_from(env.truth, ARES, upto=0).visited == {"habitat"}


def test_the_map_marks_you_the_robots_and_what_the_robot_does_not_know():
    env = fixed_env("1K", 0)
    env.reset()
    labels = {"robots": {r.rid: (r.label, r.kind) for r in env.model.robots.values()},
              "modules": {m.mid: m.label for m in env.model.modules.values()}}
    svg = render_map(env.model.snapshot(), knowledge_from(env.truth, ARES), ARES, labels=labels, title="demo")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert ">TÚ<" in svg and all(f">{rid}<" in svg for rid in env.model.robots)
    assert "el robot no lo ha descubierto" in svg and "el robot no la ha visto" in svg
    assert ">?<" in svg and "demo" in svg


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


def test_live_demo_shows_the_current_state_and_logs_each_action():
    from colony.viz import ColonyViz, robot_status

    model = ColonyViz(world=str(ARES_FIJO))  # Sin nivel: el primero (1K); la juega una persona
    assert model.env.mission_id == "keep_alive" and model.env.level == "1K" and model.agent_name == "tú (manual)"
    model.act("go to road to greenhouse")
    # El último tick del log es de durante el movimiento; lo que se muestra es dónde quedó el robot
    assert model.frame["player"]["road"] == ["habitat", "greenhouse"]
    assert "en el camino entre el **habitat** y el **greenhouse**" in robot_status(model)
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
    model.index = len(model.frames) - 1
    assert model.segments() == [(0, 1, "move"), (1, 2, "move"), (2, 5, "wait")]
    assert model.knowledge().visited == {"habitat", "workshop"}
    assert "LOCATION: workshop" in model.observation_now()


def test_a_charging_reserve_shows_its_bar_filling():
    from colony.missions import CHARGE_DELAY
    from colony.viz_map import _gauge, charge_progress

    assert charge_progress({"level": 50, "charge_left": None}) is None
    assert charge_progress({"level": 50, "charge_left": CHARGE_DELAY}) == 0.0
    assert charge_progress({"level": 50, "charge_left": 1}) == 1 - 1 / CHARGE_DELAY
    idle = _gauge("greenhouse", {"level": 40, "charge_left": None}, "Greenhouse", seen=True, layout=ARES)
    charging = _gauge("greenhouse", {"level": 40, "charge_left": 1}, "Greenhouse", seen=True, layout=ARES)
    assert "url(#charging)" not in idle and "url(#charging)" in charging
    assert ">cargando" not in charging  # Sin texto bajo la barra; el detalle queda en el tooltip
    assert "llena en 1 h" in charging.split("</title>")[0]
    # La barra en carga es más larga que el nivel: avanza hacia el 100 % con el tiempo de carga
    assert f'width="{64 * 0.4:.1f}"' in idle and f'width="{64 * 0.4 + 64 * 0.6 * (2 / 3):.1f}"' in charging


# ---------------------------------------------------------------------- vista en vivo: lo que sabe el robot

def test_live_view_knows_only_what_the_agent_perceived():
    from colony.viz import ColonyViz, live_chips
    from colony.viz_map import render_live_map

    model = ColonyViz(level="1K", seed=0, world=str(ARES_FIJO))
    know = model.live_know
    assert know.visited == {"habitat"} and know.sectors == {"habitat", "greenhouse", "workshop", "charging station"}
    svg = render_live_map(model.frame, know, model.layout, "Level 1K · semilla 0", 72)
    assert "antenna" not in svg and "ice mine" not in svg  # Niebla: lo no descubierto no se dibuja
    assert "greenhouse: visto como salida, sin explorar" in svg
    assert "Greenhouse water reserve" not in svg  # Una reserva nunca vista no muestra nada
    for command in ("go to road to greenhouse", "go to greenhouse", "wait 6", "go to road to habitat", "go to habitat",
                    "wait 10"):
        model.act(command)
    seen_at, _, seen = know.modules["greenhouse"]
    truth = model.env.model.modules["greenhouse"].level
    assert seen_at == 8 and know.now == 20 and round(truth) < seen["level"]  # Ya bajó desde que la vio
    svg = render_live_map(model.frame, know, model.layout)
    assert f"Greenhouse water reserve: {seen['level']}% cuando la vio, hace 12 h" in svg and "visto hace 12 h" in svg
    assert frozenset(("habitat", "greenhouse")) <= know.visited | {"habitat"} and know.explored(
        frozenset(("habitat", "greenhouse")))
    assert "Sectores: 2 explorados" in live_chips(model)


def test_live_buttons_speak_spanish_and_keep_the_exact_command_for_the_tooltip():
    from colony.viz import command_label

    note = "1 h onto the road, then 2 h to arrive, airlock, unexplored"
    assert command_label("go to road to charging station", note) == "Camino a charging station ? (1 + 2 h)"
    assert command_label("go to greenhouse", "1 h") == "Bajar en greenhouse (1 h)"
    assert command_label("recharge habitat") == "Recargar habitat"
    assert command_label("take spare part from D1") == "Recoger repuesto de D1"
    assert command_label("give spare part to M2") == "Entregar repuesto a M2"
