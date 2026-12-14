"""El planificador (el techo): se compara con una búsqueda exhaustiva en mundos chicos y se juega en el entorno."""
import copy
import json

import pytest

from ares_fijo import fixed_env
from colony.env import ColonyEnv
from colony.planner import play_plan, solve

SMALL = """
sectors:
  base: {pressurized: true, pos: [0, 0], description: "the base"}
  pit: {pressurized: false, pos: [1, 0], description: "the pit"}
  hill: {pressurized: false, pos: [0, 1], description: "the hill"}
corridors: [[base, pit], [base, hill]]
robots:
  B1: {label: Bot B1, kind: rover, start: 1, mode: parked, parked_at: pit, routine: [{sector: pit, hours: 2, activity: digging}]}
  C1: {label: Bot C1, kind: rover, start: 0, routine: [{sector: hill, hours: 1, activity: resting}, {sector: base, hours: 2, activity: loading}]}
reserves:
  base: {label: Base air, sector: base, start: 40, drain: 9}
  hill: {label: Hill battery, sector: hill, start: 45, drain: 6}
reserve_rules: {charge_hours: 3}
player: {start: base}
mission: MISSION
"""


def brute_force(env: ColonyEnv) -> tuple[int, int]:
    """(horas-reserva en 0, hora de la entrega) del mejor juego posible, probando todos los comandos hora a hora."""
    memo: dict[str, tuple[int, int]] = {}
    keeps = "recharge" in env.mission.actions  # En una misión solo de entrega, las reservas no cuentan

    def best(state: ColonyEnv) -> tuple[int, int]:
        if state.done:
            return 0, state.flags.get("delivered_at") or state.horizon + 1
        frame = state.model.snapshot()
        key = json.dumps([frame, state.holder, state.flags], sort_keys=True)
        if key not in memo:
            results = []
            for command in state.admissible_commands():
                after = copy.deepcopy(state)
                mark = len(after.truth)
                after.step(command.replace("<hours>", "1"))
                dead = sum(m["level"] <= 0 for f in after.truth[mark:] for m in f["modules"].values()) if keeps else 0
                rest, delivered = best(after)
                results.append((dead + rest, delivered))
            memo[key] = min(results)
        return memo[key]
    return best(env)


@pytest.mark.parametrize("mission, horizon", [
    ("{type: keep_alive, horizon: H}", 14), ("{type: deliver, from: C1, to: B1, horizon: H}", 14),
    ("{type: [keep_alive, deliver], from: C1, to: B1, horizon: H}", 13)])
def test_the_plan_is_as_good_as_trying_everything(tmp_path, mission, horizon):
    path = tmp_path / "small.yaml"
    path.write_text(SMALL.replace("MISSION", mission.replace("H}", f"{horizon}}}")), encoding="utf-8")
    env = ColonyEnv(world=path)
    env.reset()
    plan = solve(env.spec, env.horizon)
    zero, delivered = brute_force(copy.deepcopy(env))
    assert (plan.zero_hours or 0) == zero
    if plan.delivers:
        assert (plan.delivery_hours or horizon + 1) == delivered
    outcome = play_plan(env, plan)  # Y el entorno da lo que el plan prometía
    assert outcome.get("reserve_hours_at_zero") == plan.zero_hours


def test_the_ceiling_is_played_in_every_level():
    for level in ("1K", "1I", "2K", "2I", "3", "4"):
        for seed in range(5):
            env = fixed_env(level, seed)
            env.reset()
            plan = solve(env.spec, env.horizon)
            outcome = play_plan(env, plan)
            assert plan.solved, (level, seed)
            assert outcome.get("reserve_hours_at_zero") == plan.zero_hours
            if plan.delivers:
                assert outcome["delivery_hours"] == plan.delivery_hours >= plan.delivery_bound


def test_an_impossible_world_is_not_solved():
    env = fixed_env("1K", 0)
    env.reset()
    for module in env.spec.modules:
        module.supply.consume.rate = 30.0  # Se vacían en 3 h
    plan = solve(env.spec, env.horizon)
    assert not plan.solved and plan.zero_hours >= plan.zero_bound > 0
