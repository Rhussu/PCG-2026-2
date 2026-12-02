import json

import networkx as nx
import pytest

import colony.missions as missions
from colony.env import ColonyEnv


def play(env: ColonyEnv, policy, limit: int = 200) -> None:
    env.reset()
    for _ in range(limit):
        if env.done:
            return
        env.step(policy(env))


def greedy_keep_alive(env: ColonyEnv) -> str:
    """Política con información completa (para calibrar: que la misión se pueda ganar)."""
    model = env.model
    here = model.player.sector

    def slack(module):
        dist = nx.shortest_path_length(model.graph, here, module.sector, weight="cost")
        return (module.supply.time_to_empty(module.state) or 1e9) - dist

    for module in model.modules_in(here):
        if module.state["charge_left"] is None and module.level < 75:
            return f"recharge {module.mid}"
    urgent = min(model.modules.values(), key=slack)
    if urgent.sector != here and slack(urgent) < 8:
        return f"go to {nx.shortest_path(model.graph, here, urgent.sector, weight='cost')[1]}"
    return "wait 1"


def test_same_seed_same_world_and_different_seed_different_world():
    def truth(seed):
        env = ColonyEnv("intercept", 2, seed)
        play(env, lambda e: "wait 4")
        return env.truth

    assert truth(3) == truth(3)
    assert truth(3) != truth(4)


def test_moving_costs_the_corridor_ticks_and_airlocks_only_from_level_1():
    for level, cost in ((0, 2), (1, 3), (2, 3)):
        env = ColonyEnv("intercept", level, 0)
        env.reset()
        _, _, _, infos = env.step("go to charging station")  # habitat -> estación: esclusa
        assert infos["ticks"] == cost
        assert env.model.player.sector == "charging station"


def test_invalid_command_takes_no_time():
    env = ColonyEnv("intercept", 2, 0)
    env.reset()
    obs, _, _, infos = env.step("fly to the moon")
    assert not infos["valid"] and infos["ticks"] == 0 and env.model.tick == 0
    assert "not a valid command" in obs
    # Una acción de otra misión tampoco existe aquí
    assert not env.step("recharge habitat")[3]["valid"]


def test_perception_is_partial():
    env = ColonyEnv("intercept", 2, 5)
    env.reset()
    for command in ["wait 3", "go to workshop", "wait 6", "go to ice mine", "wait 12"]:
        obs, _, _, infos = env.step(command)
        perception = infos["perception"]
        here = perception["sector"]
        seen = {r["rid"] for r in perception["robots"]}
        assert seen == {r.rid for r in env.model.robots_in(here)}
        robots_line = next(line for line in obs.splitlines() if line.startswith("ROBOTS HERE:"))
        for robot in env.model.robots.values():
            assert (robot.label in robots_line) == (robot.rid in seen)
        assert {m["mid"] for m in perception["modules"]} == {m.mid for m in env.model.modules_in(here)}


def test_wait_is_interrupted_when_a_robot_arrives():
    env = ColonyEnv("intercept", 2, 7)
    env.reset()
    env.step("go to charging station")
    env.step("go to landing pad")
    _, _, _, infos = env.step("wait 24")
    assert infos["ticks"] < 24 and "interrupted" in infos["feedback"]
    # El que llegó no estaba un tick antes y ahora sí
    previous = env.truth[-2]["robots"]
    arrived = [rid for rid, r in env.model.snapshot()["robots"].items()
               if r["sector"] == "landing pad" and previous[rid]["sector"] != "landing pad"]
    assert arrived and all(env.model.robots[rid].label in infos["feedback"] for rid in arrived)


def test_intercept_is_won_by_giving_the_part_to_m2():
    env = ColonyEnv("intercept", 0, 2)  # L0: M2 estacionado
    env.reset()
    target = env.model.robots["M2"].sector
    for sector in nx.shortest_path(env.model.graph, "habitat", target, weight="cost")[1:]:
        env.step(f"go to {sector}")
    assert "give part to M2" in env.admissible_commands()
    _, reward, done, infos = env.step("give part to M2")
    assert done and infos["won"] and reward == 1.0
    assert infos["admissible_commands"] == []


def test_giving_the_part_to_another_robot_does_not_win():
    env = ColonyEnv("intercept", 0, 2)
    env.reset()
    for seed in range(50):
        env.reset(seed=seed)
        m1 = env.model.robots["M1"].sector
        if m1 != env.model.robots["M2"].sector:
            break
    for sector in nx.shortest_path(env.model.graph, "habitat", m1, weight="cost")[1:]:
        env.step(f"go to {sector}")
    _, _, done, infos = env.step("give part to M1")
    assert not done and infos["valid"] and "spare part" in env.model.player.carrying


def test_intercept_is_lost_at_the_horizon():
    env = ColonyEnv("intercept", 2, 1)
    play(env, lambda e: "go to greenhouse" if e.model.player.sector == "habitat" else "go to habitat")
    assert env.lost and env.model.tick >= env.horizon


def test_keep_alive_is_winnable_with_full_information_and_lost_when_idle():
    for level in (1, 2):
        for seed in range(25):
            env = ColonyEnv("keep_alive", level, seed)
            play(env, greedy_keep_alive)
            assert env.won, (level, seed)
            idle = ColonyEnv("keep_alive", level, seed)
            play(idle, lambda e: "wait 12")
            assert idle.lost, (level, seed)


def test_keep_alive_level_0_is_static_and_won_by_recharging_every_low_module():
    env = ColonyEnv("keep_alive", 0, 3)
    env.reset()
    levels = {mid: m.level for mid, m in env.model.modules.items()}
    assert sum(level < missions.KEEP_THRESHOLD for level in levels.values()) >= 2
    env.step("wait 12")
    assert {mid: m.level for mid, m in env.model.modules.items()} == levels
    for sector in ["habitat", "greenhouse", "solar plant", "antenna"]:
        if env.model.player.sector != sector:
            env.step(f"go to {sector}")
        for module in env.model.modules_in(sector):
            if module.level < missions.KEEP_THRESHOLD and not env.done:
                env.step(f"recharge {module.mid}")
    assert env.won


def test_recharge_starts_a_timer_from_level_1():
    env = ColonyEnv("keep_alive", 1, 0)
    env.reset()
    _, _, _, infos = env.step("recharge habitat")
    assert infos["ticks"] == missions.RECHARGE_TICKS
    assert env.model.modules["habitat"].state["charge_left"] == missions.CHARGE_DELAY - missions.RECHARGE_TICKS
    assert not env.step("recharge habitat")[3]["valid"]  # ya está cargando


def test_truth_log_has_one_line_per_tick(tmp_path):
    path = tmp_path / "truth.jsonl"
    env = ColonyEnv("intercept", 2, 0, truth_log=path)
    play(env, lambda e: "wait 6")
    env.close()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "reset" and lines[0]["rules"]["robots"]["M2"]["primitive"] == "cycle"
    ticks = [line["tick"] for line in lines[1:]]
    assert ticks == list(range(env.model.tick + 1))
    assert lines[-1]["robots"]["M2"]["sector"] == env.model.robots["M2"].sector


def test_unknown_mission_or_level():
    with pytest.raises(ValueError):
        ColonyEnv("storm", 3, 0).reset()
    with pytest.raises(ValueError):
        ColonyEnv("intercept", 4, 0).reset()
