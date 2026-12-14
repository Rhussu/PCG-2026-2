"""Tormentas: aparecen al azar, cierran los caminos del sector donde están y no se pueden predecir."""
import json
from pathlib import Path

import pytest

from ares_fijo import ARES_FIJO, fixed_env
from colony.config import WorldConfigError, build_world, load_world
from colony.env import ColonyEnv
from colony.planner import Forecast, Situation, play_ceiling, play_plan, solve
from colony.processes import Wander, WanderRules
from sim.belief import SimBelief, SimError, SnapshotBelief

# Un camino recto: a — b — c — d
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
  S1: {label: Dust storm S1, sectors: [1, 2], hours: [2, 4], calm: [5, 9]}
"""


@pytest.fixture
def line(tmp_path) -> Path:
    path = tmp_path / "line.yaml"
    path.write_text(LINE, encoding="utf-8")
    return path


def scripted(world, legs, level=None, seed=0) -> ColonyEnv:
    """Un entorno con el recorrido de la tormenta dado, para saber qué esperar."""
    env = fixed_env(level, seed, world=world)
    env.reset()
    for storm, spec in zip(env.model.storms.values(), env.spec.storms):
        storm.wander = spec.wander = Wander.scripted(spec.wander.rules, legs)
    env._observe("")
    return env


def infos(env):
    return env._infos("", valid=True, ticks=0)


# ------------------------------------------------------------------ el recorrido

def path_of(env: ColonyEnv, hours: int = 300) -> list:
    return [env.spec.storms[0].wander.locate({"t": t})[0] for t in range(hours)]


def legs_of(path: list) -> list[tuple]:
    legs: list[list] = []
    for sector in path:
        if legs and legs[-1][0] == sector:
            legs[-1][1] += 1
        else:
            legs.append([sector, 1])
    return [tuple(leg) for leg in legs]


def test_the_same_seed_repeats_the_storm_whatever_the_agent_does():
    first, second = ColonyEnv("4", 3), ColonyEnv("4", 3)
    first.reset()
    second.reset()
    first.step("wait 10")
    for command in second.admissible_commands()[:1] * 3:
        second.step(command)
    first.run_out()
    second.run_out()
    assert [f["storms"] for f in first.truth] == [f["storms"] for f in second.truth]
    other = ColonyEnv("4", 4)
    other.reset()
    assert path_of(first) != path_of(other)


def test_storms_have_no_fixed_sector_or_period_and_respect_the_ranges():
    for seed in range(10):
        env = ColonyEnv("4", seed)
        env.reset()
        rules = env.spec.storms[0].wander.rules
        assert (rules.sectors, rules.hours, rules.calm) == ((1, 3), (2, 5), (4, 24))
        legs = legs_of(path_of(env, 2000))[1:-1]  # La primera calma y el último tramo pueden estar cortados
        calms = [hours for sector, hours in legs if sector is None]
        stays = [(sector, hours) for sector, hours in legs if sector is not None]
        assert all(4 <= h <= 24 for h in calms) and len(set(calms)) > 10
        assert all(2 <= h <= 5 for _, h in stays) and {s for s, _ in stays} == set(env.spec.graph.nodes)
        apparition: list[str] = []
        for sector, _ in legs:
            if sector is None:
                apparition = []
                continue
            assert sector not in apparition and len(apparition) < 3
            assert not apparition or env.spec.graph.has_edge(apparition[-1], sector)
            apparition.append(sector)


def test_the_path_is_never_part_of_the_rules():
    env = ColonyEnv("4", 0)
    env.reset()
    assert set(env.oracle_rules()["storms"]["S1"]) == {"label", "rules"}
    assert isinstance(env.oracle_rules()["storms"]["S1"]["rules"], WanderRules)
    assert env.spec.rules_dict()["storms"]["S1"] == {
        "label": "Dust storm S1", "primitive": "random", "sectors": [1, 3], "hours": [2, 5], "calm": [4, 24]}


def test_storm_ranges_are_validated(tmp_path):
    path = tmp_path / "bad.yaml"
    for bad, where in (("hours: [2, 4]", "storms.S1.hours"), ("calm: [5, 9]", "storms.S1.route")):
        path.write_text(LINE.replace(bad, "hours: [4, 2]" if "hours" in bad else "route: [a, b]"), encoding="utf-8")
        with pytest.raises(WorldConfigError, match=where):
            load_world(path)


# ------------------------------------------------------------------ lo que ve el robot

def test_a_storm_closes_the_roads_of_its_sector_and_is_seen_from_next_door(line):
    env = scripted(line, [("c", 3)])
    assert env.model.storm_sectors() == {"c"}
    commands = env.admissible_commands()
    assert "go to road to c" not in commands and "go to road to a" in commands
    assert env.perceive()["closed_roads"] == ["c"]
    obs = env._observe("x")
    assert "STORMS IN SIGHT: Dust storm S1 over the c." in obs and "CLOSED ROADS: the road to the c" in obs
    _, _, _, after = env.step("go to road to c")
    assert not after["valid"] and env.model.tick == 0  # cerrado: no pasa el tiempo
    env.step("go to road to a")
    env.step("go to a")
    assert env.model.tick == 2 and env.perceive()["storms"] == []  # desde a, c queda a dos sectores: no se ve


def test_the_robot_sees_the_storm_but_not_how_long_it_will_last(line):
    seen = []
    for hours in (1, 4):
        env = scripted(line, [("c", hours)])
        seen.append([env._observe("x"), env.perceive(), env.admissible_commands(), env.command_notes()])
        assert env.truth[0]["storms"].keys() == {"S1"}
    assert seen[0] == seen[1]
    assert seen[0][1]["storms"] == [{"sid": "S1", "label": "Dust storm S1", "sector": "c"}]


def test_waiting_stops_when_a_storm_in_sight_comes_moves_or_leaves(line):
    env = scripted(line, [(None, 2), ("c", 3), ("b", 2), ("a", 2)])
    told = []
    for _ in range(4):
        _, _, _, after = env.step("wait 20")
        told.append((env.model.tick, after["feedback"]))
    assert [tick for tick, _ in told] == [2, 5, 7, 9]
    assert "because Dust storm S1 arrived over the c." in told[0][1]
    assert "because Dust storm S1 moved from the c to the b." in told[1][1]
    assert "because Dust storm S1 left the a." in told[3][1]
    env = scripted(line, [(None, 2), ("d", 3), ("c", 2)])  # Sobre d no se ve desde b: no se corta ni se dice nada
    env.step("wait 20")
    assert env.model.tick == 5


def test_on_the_road_the_robot_can_still_get_off(line):
    env = scripted(line, [(None, 2), ("c", 4)])
    env.step("go to road to c")
    env.step("wait 4")
    assert env.model.storm_sectors() == {"c"} and env.model.tick == 2
    _, _, _, after = env.step("go to c")
    assert after["valid"] and env.model.player.sector == "c"


# ------------------------------------------------------------------ lo que se puede saber

def test_the_simulation_bounds_a_storm_but_never_projects_it(line):
    env = scripted(line, [("c", 3), ("d", 4)])
    sim, snap = SimBelief(env.oracle_rules()), SnapshotBelief()
    assert "Dust storm S1: never seen. Storms come and go at random" in sim.summary()
    for memory in (sim, snap):
        memory.ingest(infos(env)["perception"])
    assert "seen now over the c" in sim.summary() and "it stays at most 4 more h" in sim.summary()
    assert sim.estimate()["storms"] == {"S1": "c"}
    assert "may still be over the c" in sim.predict("S1", 3) and "cannot be predicted" in sim.predict("S1", 4)
    with pytest.raises(SimError, match="cannot be predicted"):
        sim.next_visit("S1", "d")
    # Se aleja sin ver qué pasó: la cota avanza y después ya no sabe
    env.step("go to road to a")
    sim.ingest(infos(env)["perception"])
    assert "last seen 1 h ago over the c; it may still be there, for at most 3 more h" in sim.summary()
    env.step("go to a")
    env.step("wait 2")
    sim.ingest(infos(env)["perception"])
    assert "it has moved on since" in sim.summary() and sim.estimate()["storms"] == {"S1": None}
    assert snap.estimate()["storms"] == {"S1": "c"} and "over the c" in snap.summary()


def test_seeing_the_sector_empty_settles_it(line):
    env = scripted(line, [("c", 1)])
    sim = SimBelief(env.oracle_rules())
    sim.ingest(infos(env)["perception"])
    env.step("wait 3")
    sim.ingest(infos(env)["perception"])
    assert env.model.tick == 1 and sim.estimate()["storms"] == {"S1": None} and not sim.storm_watch.closed_until()


def test_the_forecast_waits_for_a_closed_road(line):
    env = scripted(line, [("c", 3), ("d", 2)])
    graph = env.model.graph
    arrive, hop, depart = Forecast.true(env.spec).earliest(graph, "b", 0)["d"]
    # b–c abre en el tick 3 (la tormenta pasa a d); en c espera a que d se despeje (tick 5): llega a las 7
    assert (hop, depart) == ("c", 3) and arrive == 7
    # Sin conocer el futuro: lo supone cerrado unas horas y de d no sabe nada
    assert Forecast.assumed({"c": 4}).earliest(graph, "b", 0)["d"] == (8, "c", 4)
    assert not Forecast.assumed({"c": 4}, now=4).active and not Forecast().active


# ------------------------------------------------------------------ el techo

def test_the_ceiling_does_not_know_the_storms_until_it_sees_them():
    """Dos futuros iguales hasta que la tormenta aparece encima del robot: hasta ahí, el techo hace lo mismo."""
    calm = scripted(ARES_FIJO, [], "4", 2)
    expected = play_ceiling(calm, beam=5)
    at = next(t for t in range(12, 40) if calm.truth[t]["player"]["sector"])
    stormy = scripted(ARES_FIJO, [(None, at), (calm.truth[at]["player"]["sector"], 5)], "4", 2)
    played = play_ceiling(stormy, beam=5)
    assert [c for c in played.commands if c[0] < at] == [c for c in expected.commands if c[0] < at]
    assert played.commands != expected.commands and expected.replans == 1 < played.replans


def test_without_storms_the_ceiling_plays_the_plan_as_it_is():
    for level in ("1K", "2I", "3"):
        env, same = fixed_env(level, 1), fixed_env(level, 1)
        env.reset()
        same.reset()
        plan = solve(env.spec, env.horizon)
        top = play_ceiling(env)
        assert top.commands == plan.commands and top.outcome == play_plan(same, plan) and top.replans == 0
        assert (top.zero_bound, top.delivery_bound) == (plan.zero_bound, plan.delivery_bound)


def test_planning_from_the_middle_of_a_game_fulfills_what_it_promises():
    for seed in range(6):
        env = fixed_env("3", seed)
        env.reset()
        for command in ("go to road to workshop", "go to workshop", "wait 5", "go to road to habitat"):
            env.step(command)
        mark = len(env.truth)
        plan = solve(env.spec, env.horizon, at=Situation.now(env))  # Desde un camino
        play_plan(env, plan)
        dead = sum(m["level"] <= 0 for f in env.truth[mark:] for m in f["modules"].values())
        assert (dead, env.flags.get("delivered_at")) == (plan.zero_hours, plan.delivery_hours), seed


def test_an_accepted_world_can_be_played_well_in_spite_of_its_storms():
    for seed in range(5):
        spec = build_world(load_world("worlds/ares.yaml", "4"), seed)
        assert solve(spec).solved and json.dumps(spec.rules_dict())
