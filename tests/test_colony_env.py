import json

import networkx as nx
import pytest

import colony.missions as missions
from colony.env import MAX_WAIT, WAIT_COMMAND, ColonyEnv


def play(env: ColonyEnv, policy, limit: int = 200) -> None:
    env.reset()
    for _ in range(limit):
        if env.done:
            return
        env.step(policy(env))


def distance(env: ColonyEnv, target: str) -> float:
    """Horas desde donde está el jugador (un sector o un camino) hasta `target`, con el mapa verdadero."""
    model = env.model
    player = model.player
    if player.road is None:
        return nx.shortest_path_length(model.graph, player.sector, target, weight="cost")
    ticks = env.arrive_ticks(*player.road)
    return min(ticks + nx.shortest_path_length(model.graph, end, target, weight="cost") for end in player.road)


def step_toward(env: ColonyEnv, target: str) -> str:
    """El paso siguiente por la ruta más corta: subir al camino del próximo pasillo o bajar en el extremo que acerca."""
    model = env.model
    player = model.player
    if player.road is not None:
        return "go to " + min(player.road, key=lambda end: nx.shortest_path_length(model.graph, end, target,
                                                                                  weight="cost"))
    return f"go to road to {nx.shortest_path(model.graph, player.sector, target, weight='cost')[1]}"


def walk(env: ColonyEnv, target: str) -> None:
    while env.model.player.sector != target and not env.done:
        env.step(step_toward(env, target))


def greedy_keep_alive(env: ColonyEnv) -> str:
    """Política con información completa (para calibrar: que la misión se pueda ganar)."""
    model = env.model
    here = model.player.sector

    def slack(module):
        return (module.supply.time_to_empty(module.state) or 1e9) - distance(env, module.sector)

    for module in model.modules_in(here):
        if module.state["charge_left"] is None and module.level < 75:
            return f"recharge {module.mid}"
    urgent = min(model.modules.values(), key=slack)
    if model.player.road is not None or (urgent.sector != here and slack(urgent) < 8):
        return step_toward(env, urgent.sector)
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
        _, _, _, infos = env.step("go to road to charging station")  # habitat -> estación: esclusa
        assert infos["ticks"] == 1 and env.model.player.road == ("habitat", "charging station")
        _, _, _, infos = env.step("go to charging station")
        assert infos["ticks"] == cost - 1
        assert env.model.player.sector == "charging station" and env.model.tick == cost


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
    for command in ["wait 3", "go to road to workshop", "wait 2", "go to workshop", "wait 6", "go to road to ice mine",
                    "go to ice mine", "wait 12"]:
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
    walk(env, "landing pad")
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
    walk(env, env.model.robots["M2"].sector)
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
    walk(env, m1)
    _, _, done, infos = env.step("give part to M1")
    assert not done and infos["valid"] and "spare part" in env.model.player.carrying


def test_intercept_is_lost_at_the_horizon():
    env = ColonyEnv("intercept", 2, 1)
    play(env, lambda e: step_toward(e, "greenhouse" if e.model.player.road is None
                                     and e.model.player.sector == "habitat" else "habitat"))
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
        walk(env, sector)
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


# ---------------------------------------------------------------------- caminos y espera


def test_in_a_sector_the_only_moves_are_the_roads_to_its_neighbors():
    env = ColonyEnv("keep_alive", 1, 0)
    _, infos = env.reset()
    assert {c for c in infos["admissible_commands"] if c.startswith("go to ")} == {
        "go to road to greenhouse", "go to road to workshop", "go to road to charging station"}
    notes = infos["command_notes"]
    assert notes["go to road to greenhouse"] == "1 h onto the road, then 1 h to arrive, unexplored"
    assert notes["go to road to charging station"] == "1 h onto the road, then 2 h to arrive, airlock, unexplored"
    # Sin viajes largos ni bajar de un camino en el que no se está
    for command in ["go to antenna", "go to greenhouse", "go to road to antenna", "go to road to habitat"]:
        assert not env.step(command)[3]["valid"], command
    assert env.model.tick == 0


def test_on_the_road_you_get_off_at_either_end():
    env = ColonyEnv("keep_alive", 1, 0)
    env.reset()
    obs, _, _, infos = env.step("go to road to greenhouse (1 h onto the road, then 1 h to arrive)")  # La nota se ignora
    assert infos["valid"] and infos["ticks"] == 1
    perception = infos["perception"]
    assert perception["sector"] is None and perception["road"] == {
        "from": "habitat", "to": "greenhouse", "ticks": 1, "airlock": False}
    assert perception["modules"] == perception["robots"] == perception["exits"] == []
    assert "LOCATION: on the road between the habitat and the greenhouse." in obs
    assert "WAYS OFF THE ROAD: greenhouse (1 h), habitat (1 h)." in obs
    assert infos["admissible_commands"] == ["go to greenhouse", "go to habitat", WAIT_COMMAND]
    assert infos["command_notes"]["go to greenhouse"] == "1 h, unexplored"
    assert not env.step("recharge habitat")[3]["valid"]
    assert not env.step("go to road to solar plant")[3]["valid"]
    # De vuelta al hábitat: el invernadero sigue sin explorar
    _, _, _, infos = env.step("go to habitat")
    assert infos["ticks"] == 1 and "went back to the habitat" in infos["feedback"]
    assert env.model.player.sector == "habitat" and "greenhouse" not in env.visited


def test_getting_off_at_a_sector_discovers_its_exits():
    env = ColonyEnv("keep_alive", 1, 0)
    env.reset()
    env.step("go to road to greenhouse")
    _, _, _, infos = env.step("go to greenhouse")
    assert "arrived at the greenhouse" in infos["feedback"] and "greenhouse" in env.visited
    assert "go to road to solar plant" in infos["admissible_commands"]
    assert "recharge greenhouse" in infos["admissible_commands"]
    assert {e["sector"] for e in infos["perception"]["exits"]} == {"habitat", "solar plant"}


def test_the_only_wait_takes_the_hours_written():
    env = ColonyEnv("keep_alive", 1, 0)
    _, infos = env.reset()
    assert [c for c in infos["admissible_commands"] if c.startswith("wait")] == [WAIT_COMMAND]
    for command, ticks in (("wait 5", 5), ("wait 2 h", 2), ("wait 3 hours", 3)):
        _, _, _, infos = env.step(command)
        assert infos["valid"] and infos["ticks"] == ticks, command
    for command in ("wait 0", f"wait {MAX_WAIT + 1}", WAIT_COMMAND, "wait until habitat is full"):
        assert not env.step(command)[3]["valid"], command


def test_the_truth_log_shows_the_player_on_the_road_and_moving():
    env = ColonyEnv("keep_alive", 1, 0)
    env.reset()
    env.step("go to road to charging station")
    moving = env.truth[-1]["player"]
    assert moving["transit_from"] == "habitat" and moving["transit_to"] == ["habitat", "charging station"]
    assert env.model.snapshot()["player"]["road"] == ["habitat", "charging station"]
    env.step("go to charging station")
    assert env.truth[-1]["player"]["transit_from"] == ["habitat", "charging station"]
    assert env.model.snapshot()["player"]["sector"] == "charging station"


def test_exploration_level_has_five_reserves_and_a_longer_horizon():
    env = ColonyEnv("keep_alive", 3, 0)
    env.reset()
    assert len(env.model.modules) == 5 and env.horizon == missions.EXPLORE_HORIZON
    rates = sorted(m.supply.consume.rate for m in env.model.modules.values())
    assert rates == sorted(missions.EXPLORE_RATES)
    assert all(m.sector == m.mid for m in env.model.modules.values())
