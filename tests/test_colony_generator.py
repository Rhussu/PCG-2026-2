"""El generador: de unas cantidades y una semilla a un mundo viable, siempre el mismo para la misma semilla."""
import networkx as nx
import pytest

from colony.config import ARES_WORLD, WorldConfigError, build_world, load_world, merge, validate
from colony.env import ColonyEnv
from colony.generator import MAX_SECTORS, _spread, pace
from colony.planner import solve


def config(level: str, **generate):
    return merge(load_world(ARES_WORLD, level), {"generate": generate})


@pytest.mark.parametrize("size", [6, 9, 15, 20])
def test_worlds_have_the_size_asked_and_can_be_solved(size):
    for seed in range(4):
        spec = build_world(config("3", sectors=size), seed)
        assert len(spec.graph) == len(set(spec.sectors)) == size and nx.is_connected(spec.graph)
        assert "habitat" in spec.graph and spec.player_start == "habitat"
        assert len(spec.robots) == 4 and len(spec.modules) == 5
        assert solve(spec).solved


def test_the_two_robots_of_the_delivery_never_cross():
    for level in ("1I", "4"):
        for seed in range(25):
            spec = build_world(load_world(ARES_WORLD, level), seed)
            paths = {r.rid: {s.sector for s in r.cycle.stops} for r in spec.robots}
            assert not paths[spec.mission["from"]] & paths[spec.mission["to"]], (level, seed)


def test_the_same_seed_gives_the_same_world_and_others_differ():
    def facts(seed):
        spec = build_world(load_world(ARES_WORLD, "4"), seed)
        return spec.rules_dict(), [r.phase for r in spec.robots], [m.level for m in spec.modules]
    assert facts(3) == facts(3)
    assert len({str(facts(s)) for s in range(20)}) == 20


def test_big_maps_drain_slower_and_last_longer():
    paces = [pace(config("1K", sectors=n)) for n in (6, 9, 15, 20)]
    assert paces == sorted(paces) and paces[-1] > 1.4
    small, big = (build_world(config("1K", sectors=n), 0) for n in (6, 20))
    assert big.horizon > small.horizon
    assert max(m.supply.consume.rate for m in big.modules) < max(m.supply.consume.rate for m in small.modules)
    assert {build_world(config("1K", sectors=20), s).horizon for s in range(5)} == {big.horizon}  # Igual en todas
    fixed = build_world(config("1K", sectors=20, pace=1), 0)
    assert fixed.horizon == 72 and max(m.supply.consume.rate for m in fixed.modules) == 3.5


def test_impossible_amounts_are_explained():
    cases = [("1K", {"sectors": MAX_SECTORS + 1}, "a lo más 20"), ("1K", {"sectors": 4, "reserves": 5}, "no caben"),
             ("1I", {"robots": 1}, "al menos dos"), ("1I", {"sectors": 3, "reserves": 0}, "al menos 4"),
             ("1K", {"reserves": 0}, "necesita al menos una"), ("1K", {"sectores": 9}, "no existe"),
             ("1I", {"robots": 30}, "el catálogo tiene")]
    for level, generate, message in cases:
        with pytest.raises(WorldConfigError, match=message):
            validate(config(level, **generate))


def test_a_seed_that_never_works_says_why():
    hopeless = merge(config("1K", attempts=3), {"reserve_rules": {"drain": 60, "start": 80}})
    with pytest.raises(WorldConfigError, match=r"semilla 0 en 3 intentos: .*llegue a 0 \(3 veces\)"):
        build_world(hopeless, 0)


def test_rejected_variants_are_recorded():
    hard = merge(config("1K", attempts=40), {"reserve_rules": {"drain": {"shuffle": [4.5, 4, 3.5, 3, 3]}}})
    used = [build_world(hard, seed).generation for seed in range(6)]
    assert any(g["variant"] > 0 for g in used)
    assert all(len(g["rejected"]) == g["variant"] for g in used)


def test_catalog_names_can_be_told_apart():
    names = list(load_world(ARES_WORLD, "1K")["sectors"])
    assert len(names) >= 30 and len(set(names)) == len(names)
    assert not [(a, b) for a in names for b in names if a != b and f" {a} " in f" {b} "]


def test_drains_spread_over_any_number_of_reserves():
    assert _spread([4.0, 0.5, 1.0], 3) == [0.5, 1.0, 4.0]
    assert _spread([1, 2, 3], 5) == [1.0, 1.5, 2.0, 2.5, 3.0] and _spread([1, 2, 3], 1) == [2.0]
    spec = build_world(config("1K", reserves=8), 0)
    assert len(spec.modules) == 8


def test_the_environment_takes_other_amounts():
    env = ColonyEnv("1K", 2, generate={"sectors": 12})
    env.reset()
    assert len(env.spec.graph) == 12 and env.spec.rules_dict()["generation"]["sectors"] == 12
    assert "generation" not in env.oracle_rules()  # Cómo se generó queda en el log, no en lo que recibe la simulación
