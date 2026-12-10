import random

import pytest

from colony.config import ARES_WORLD, build_world, load_world
from colony.processes import Consume, Cycle, DayNight, Stop, Supply, Timer


def routes():
    """Las rutinas de los robots de Colonia Ares (Level 1I: con esclusas y robots en movimiento)."""
    spec = build_world(load_world(ARES_WORLD, "1I"), seed=0)
    return {robot.rid: robot.cycle for robot in spec.robots}


def test_cycle_advance_composes():
    rng = random.Random(0)
    for cycle in routes().values():
        for _ in range(50):
            state = {"phase": rng.randrange(cycle.period)}
            a, b = rng.randrange(40), rng.randrange(40)
            assert cycle.advance(state, a + b) == cycle.advance(cycle.advance(state, a), b)


def test_cycle_phase_is_recoverable_from_what_is_seen():
    for cycle in routes().values():
        for phase in range(cycle.period):
            view = cycle.locate({"phase": phase})
            assert cycle.phase_of(view.sector, view.activity, view.ticks_left) == phase


def test_route_inserts_travel_with_corridor_costs():
    m1 = routes()["M1"]
    # mina <-> taller es una esclusa: 3 h de viaje en cada sentido
    assert [(s.sector, s.ticks, s.activity) for s in m1.stops] == [
        ("ice mine", 4, "loading ice"),
        ("ice mine", 3, "leaving for workshop"),
        ("workshop", 3, "unloading ice"),
        ("workshop", 3, "leaving for ice mine"),
    ]
    assert m1.period == 13


def test_cycle_rejects_ambiguous_stops():
    with pytest.raises(ValueError):
        Cycle([Stop("crater", 1, "parked"), Stop("crater", 2, "parked")])


def test_next_visit_matches_brute_force():
    for cycle in routes().values():
        sectors = {s.sector for s in cycle.stops}
        for phase in range(cycle.period):
            for sector in sectors:
                wait, stay = cycle.next_visit({"phase": phase}, sector)
                seq = [cycle.locate({"phase": phase + k}).sector for k in range(2 * cycle.period)]
                if seq[0] == sector:
                    assert wait == 0
                else:
                    assert seq[wait] == sector and seq[wait - 1] != sector and sector not in seq[:wait]
                assert all(s == sector for s in seq[wait:wait + stay]) and seq[wait + stay] != sector
            assert cycle.next_visit({"phase": phase}, "greenhouse") is None or "greenhouse" in sectors


def test_parked_cycle_never_moves():
    parked = Cycle.parked("crater")
    assert parked.locate(parked.advance({"phase": 0}, 37)).sector == "crater"
    assert parked.next_visit({"phase": 0}, "crater") == (0, 1)


def test_consume_and_supply_compose_with_charging():
    supply = Supply(Consume(3.0), Timer(3))
    rng = random.Random(1)
    for _ in range(200):
        state = {"level": float(rng.randint(0, 100)), "charge_left": rng.choice([None, 1, 2, 3])}
        a, b = rng.randrange(20), rng.randrange(20)
        assert supply.advance(state, a + b) == supply.advance(supply.advance(state, a), b)


def test_supply_charges_after_the_timer_and_does_not_drain_meanwhile():
    supply = Supply(Consume(2.0), Timer(3))
    state = supply.start_charge({"level": 40.0, "charge_left": None})
    assert supply.advance(state, 2) == {"level": 40.0, "charge_left": 1}
    assert supply.advance(state, 3) == {"level": 100.0, "charge_left": None}
    assert supply.advance(state, 5) == {"level": 96.0, "charge_left": None}
    assert supply.time_to_empty(state) == 3 + 50


def test_supply_without_timer_charges_instantly_and_level_never_goes_negative():
    supply = Supply(Consume(10.0))
    assert supply.start_charge({"level": 5.0, "charge_left": None}) == {"level": 100.0, "charge_left": None}
    assert supply.advance({"level": 5.0, "charge_left": None}, 3)["level"] == 0.0


def test_daynight():
    daynight = DayNight()
    assert daynight.is_day({"hour": 6}) and not daynight.is_day({"hour": 18})
    assert daynight.advance({"hour": 20}, 10) == {"hour": 6}


# ---------------------------------------------------------------------- la noche (Level 2K y 2I)

from colony.processes import NightClock, RestingCycle  # noqa: E402

CLOCK = NightClock(start_hour=6, sunrise=6, sunset=18)


def test_night_drain_and_resting_robots_stay_pure():
    rng = random.Random(1)
    supply = Supply(Consume(2.0, night_rate=4.0, clock=CLOCK), Timer(3))
    cycle = RestingCycle(next(iter(routes().values())), CLOCK)
    for _ in range(300):
        a, b = rng.randrange(30), rng.randrange(30)
        state = {"level": rng.uniform(0, 100), "charge_left": rng.choice([None, 1, 3]), "t": rng.randrange(48)}
        once, twice = supply.advance(state, a + b), supply.advance(supply.advance(state, a), b)
        assert abs(once["level"] - twice["level"]) < 1e-9 and once["t"] == twice["t"] == state["t"] + a + b
        robot = {"phase": rng.randrange(cycle.period), "t": rng.randrange(48)}
        assert cycle.advance(robot, a + b) == cycle.advance(cycle.advance(robot, a), b)


def test_night_drains_at_its_own_rate_and_robots_rest_until_sunrise():
    consume = Consume(2.0, night_rate=4.0, clock=CLOCK)
    assert consume.advance({"level": 100.0, "t": 0}, 12)["level"] == 76.0  # 06:00 a 18:00, de día
    assert consume.advance({"level": 100.0, "t": 12}, 12)["level"] == 52.0  # 18:00 a 06:00, de noche
    assert consume.time_to_empty({"level": 10.0, "t": 12}) == 2.5
    cycle = RestingCycle(next(iter(routes().values())), CLOCK)
    night = cycle.locate({"phase": 3, "t": 13})  # 19:00
    assert night.resting == 11 and night.activity == cycle.cycle.locate({"phase": 3}).activity
    assert cycle.advance({"phase": 3, "t": 13}, 11) == {"phase": 3, "t": 24}  # No avanzó de noche
    assert cycle.advance({"phase": 3, "t": 24}, 2)["phase"] == 5  # De día, sí


def test_level_2_turns_the_night_on_and_the_agent_sees_a_robot_resting():
    from colony.env import ColonyEnv
    from sim.belief import SimBelief

    from tests.test_colony_manual import ARES_MANUAL

    env = ColonyEnv("2K", 0, world=ARES_MANUAL)
    env.reset()
    assert any(m.supply.consume.varies for m in env.model.modules.values())
    assert "% per hour at night" in env.manual["text"]
    env = ColonyEnv("2I", 0)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    seen = None
    for _ in range(30):
        obs, _, _, infos = env.step("wait 1")
        belief.ingest(infos["perception"])
        if any(r["resting"] for r in infos["perception"]["robots"]):
            seen = obs
            break
        if env.model.tick > 20:
            break
    # Si un robot que descansa pasó por el hábitat, se ve; y la simulación proyecta igual que la verdad
    if seen is not None:
        assert "resting for the night" in seen
    for hours in range(0, 30, 3):
        model = belief.simulate(hours)
        for rid in belief.robot_seen:
            truth = env.model.robots[rid]
            assert model.robots[rid].view == truth.cycle.locate(truth.cycle.advance(truth.state, hours))


def test_night_rules_need_a_day_and_night(tmp_path):
    from colony.config import ARES_WORLD, WorldConfigError

    path = tmp_path / "sin_noche.yaml"
    path.write_text(f"extends: {ARES_WORLD}\nlevels:\n  1I: {{robots: {{D1: {{night: rest}}}}}}\n", encoding="utf-8")
    with pytest.raises(WorldConfigError, match="no tiene 'daynight'"):
        load_world(path, "1I")
