import random

import pytest

from colony.config import ares_world, build_world, load_world
from colony.processes import Consume, Cycle, DayNight, Stop, Supply, Timer


def routes():
    """Las rutinas de los robots de Colonia Ares (nivel 2: con esclusas y robots en movimiento)."""
    spec = build_world(load_world(ares_world("keep_alive", 2)), seed=0)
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
