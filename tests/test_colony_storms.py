"""Tormentas: una pieza de dinámica más (rutina con la pieza ciclo) que cierra los caminos del sector donde está."""
from pathlib import Path

import pytest

from ares_fijo import ARES_FIJO, fixed_env
from colony.calibration import Forecast, calibrate
from colony.config import WorldConfigError, load_world

from sim.belief import SimBelief, SnapshotBelief

# Un camino recto: a — b — c — d. La tormenta pasa 3 h sobre c, 2 h sobre d y descansa 5 h (periodo 10).
LINE = """
sectors:
  a: {pos: [0, 0], description: "sector a"}
  b: {pos: [1, 0], description: "sector b"}
  c: {pos: [2, 0], description: "sector c"}
  d: {pos: [3, 0], description: "sector d"}
corridors: [[a, b], [b, c], [c, d]]
reserves:
  a: {label: A reserve, sector: a}
reserve_rules: {start: 100, drain: 0.5, charge_hours: 2}
player: {start: b}
mission: {type: keep_alive, horizon: 40}
storms:
  S1:
    label: Dust storm S1
    route: [{sector: c, hours: 3}, {sector: d, hours: 2}]
    calm: 5
    start: 0
"""


@pytest.fixture
def line(tmp_path) -> Path:
    path = tmp_path / "line.yaml"
    path.write_text(LINE, encoding="utf-8")
    return path


def test_a_storm_closes_the_roads_of_its_sector_and_is_seen_from_next_door(line):
    env = fixed_env(world=line, seed=0)
    obs, infos = env.reset()
    assert env.model.storm_sectors() == {"c"}
    assert "go to road to c" not in infos["admissible_commands"] and "go to road to a" in infos["admissible_commands"]
    assert infos["perception"]["closed_roads"] == ["c"]
    assert "STORMS IN SIGHT: Dust storm S1 over the c, it moves on in 3 h." in obs
    assert "CLOSED ROADS: the road to the c" in obs
    _, _, _, infos = env.step("go to road to c")
    assert not infos["valid"] and env.model.tick == 0  # cerrado: no pasa el tiempo
    env.step("go to road to a")
    env.step("go to a")
    assert env.model.tick == 2 and env.perceive()["storms"] == []  # desde a, c queda a dos sectores: no se ve


def test_on_the_road_the_robot_can_still_get_off(line):
    env = fixed_env(world=line, seed=0)
    env.reset()
    env.step("wait 5")  # la tormenta pasa a d (tick 3) y descansa desde el tick 5: todo abierto
    assert env.model.storm_sectors() == set()
    env.step("go to road to c")
    env.step("wait 4")  # tick 10: vuelve sobre c, con el robot en el camino b–c
    assert env.model.storm_sectors() == {"c"}
    _, _, _, infos = env.step("go to c")
    assert infos["valid"] and env.model.player.sector == "c"


def test_the_simulation_projects_a_storm_it_saw_and_the_snapshot_does_not(line):
    env = fixed_env(world=line, seed=0)
    _, infos = env.reset()
    sim, snap = SimBelief(env.oracle_rules()), SnapshotBelief()
    sim.ingest(infos["perception"])
    snap.ingest(infos["perception"])
    for hours in range(0, 25):
        truth = env.spec.storms[0].cycle.locate({"phase": hours}).sector
        assert sim.simulate(hours).storms["S1"].sector == truth
    assert "Now: over the c, so every road into or out of it is closed for 3 more h; then over the d." in sim.summary()
    _, _, _, infos = env.step("wait 4")
    sim.ingest(infos["perception"])
    snap.ingest(infos["perception"])
    assert sim.estimate()["storms"] == {"S1": "d"} and snap.estimate()["storms"] == {"S1": "c"}
    assert "Dust storm S1 at the c" not in snap.summary() and "over the c" in snap.summary()
    assert sim.predict("S1", 1).endswith("Dust storm S1 calm, over no sector.")


def test_the_forecast_waits_for_a_closed_road(line):
    env = fixed_env(world=line, seed=0)
    env.reset()
    storm = env.model.storms["S1"]
    forecast = Forecast([(storm.cycle, dict(storm.state))])
    arrive, hop, depart = forecast.earliest(env.model.graph, "b", 0)["d"]
    # b–c abre en el tick 3 (la tormenta pasa a d); en c espera a que d se despeje (tick 5): llega a las 7
    assert (hop, depart) == ("c", 3) and arrive == 7


def test_storm_routes_are_validated(tmp_path):
    bad = LINE.replace("route: [{sector: c, hours: 3}, {sector: d, hours: 2}]",
                       "route: [{sector: c, hours: 3}, {sector: z, hours: 2}, {sector: c, hours: 1}]")
    path = tmp_path / "bad.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(WorldConfigError, match="storms.S1.route"):
        load_world(path)


def test_level_4_with_storms_still_needs_projection():
    results = calibrate("4", range(25), ("idle", "memoryless", "tour", "snapshot_learn", "projection",
                                                     "full"), world=ARES_FIJO)
    clean = {name: r["clean_rate"] for name, r in results.items()}  # Partidas sin ninguna hora en 0
    zero = {name: r["zero_hours"] for name, r in results.items()}  # Horas-reserva en 0 (menos es mejor)
    # Level 4 junta reservas, entrega, noche y tormentas: aun sabiéndolo todo, los desvíos para entregar (que no usan
    # el pronóstico de tormentas) dejan alguna reserva en 0 en ~1 de cada 5 partidas (guarda propuesta, 10-dic)
    assert clean["full"] >= 0.75 and zero["full"] <= 1.5, (clean, zero)
    assert clean["projection"] >= 0.65 and zero["projection"] <= 3, (clean, zero)
    assert clean["snapshot_learn"] <= clean["projection"] - 0.3, clean
    assert zero["snapshot_learn"] >= zero["projection"] + 5 and zero["tour"] >= zero["projection"] + 5, zero
    assert clean["tour"] <= 0.3 and clean["memoryless"] <= 0.2 and clean["idle"] == 0.0, clean
