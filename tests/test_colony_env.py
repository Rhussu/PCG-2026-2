import json

import networkx as nx
import pytest

from pathlib import Path

from ares_fijo import ARES_FIJO, fixed_env
import colony.missions as missions

from colony.env import MAX_WAIT, WAIT_COMMAND, ColonyEnv


def play(env: ColonyEnv, policy, limit: int = 200) -> None:
    env.reset()
    for _ in range(limit):
        if env.done:
            return
        env.step(policy(env))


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


def test_same_seed_same_world_and_different_seed_different_world():
    def truth(seed):
        env = fixed_env("1I", seed)
        play(env, lambda e: "wait 4")
        return env.truth

    assert truth(3) == truth(3)
    assert truth(3) != truth(4)


def test_moving_costs_the_corridor_ticks_and_an_airlock_one_hour_more():
    for level, cost in (("1K", 3), ("1I", 3), ("4", 3)):
        env = fixed_env(level, 0)
        env.reset()
        _, _, _, infos = env.step("go to road to charging station")  # habitat -> estación: esclusa
        assert infos["ticks"] == 1 and env.model.player.road == ("habitat", "charging station")
        _, _, _, infos = env.step("go to charging station")
        assert infos["ticks"] == cost - 1
        assert env.model.player.sector == "charging station" and env.model.tick == cost


def test_invalid_command_takes_no_time():
    env = fixed_env("1I", 0)
    env.reset()
    obs, _, _, infos = env.step("fly to the moon")
    assert not infos["valid"] and infos["ticks"] == 0 and env.model.tick == 0
    assert "not a valid command" in obs
    # Una acción de otra misión tampoco existe aquí
    assert not env.step("recharge habitat")[3]["valid"]


def test_perception_is_partial():
    env = fixed_env("1I", 5)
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
    env = fixed_env("1I", 7)
    env.reset()
    walk(env, "landing pad")
    _, _, _, infos = env.step("wait 24")
    assert infos["ticks"] < 24 and "interrupted" in infos["feedback"]
    # El que llegó no estaba un tick antes y ahora sí
    previous = env.truth[-2]["robots"]
    arrived = [rid for rid, r in env.model.snapshot()["robots"].items()
               if r["sector"] == "landing pad" and previous[rid]["sector"] != "landing pad"]
    assert arrived and all(env.model.robots[rid].label in infos["feedback"] for rid in arrived)


def parked_robots(tmp_path) -> Path:
    """Level 1I con los robots estacionados (para probar la entrega sin perseguirlos)."""
    path = tmp_path / "estacionados.yaml"
    path.write_text(f"extends: {ARES_FIJO}\nlevels:\n  1I: {{robot_mode: parked}}\n", encoding="utf-8")
    return path


def parked_delivery(tmp_path) -> ColonyEnv:
    """Una partida de Level 1I con D1 y M2 estacionados en sectores distintos y M1 lejos de M2."""
    world = parked_robots(tmp_path)
    for seed in range(100):
        env = fixed_env("1I", seed, world=world)
        env.reset()
        robots = env.model.robots
        if len({robots[r].sector for r in ("D1", "M2", "M1")}) == 3 and "habitat" not in {
                robots[r].sector for r in ("D1", "M2", "M1")}:
            return env
    raise AssertionError("ninguna semilla sirve")


def test_the_part_is_taken_from_one_robot_and_given_to_the_other(tmp_path):
    env = parked_delivery(tmp_path)
    assert env.holder == "D1" and not any(c.startswith(("take", "give")) for c in env.admissible_commands())
    assert not env.step("take spare part from D1")[3]["valid"]  # D1 no está aquí
    walk(env, env.model.robots["D1"].sector)
    obs = env._observe("")
    assert "Drone D1" in obs and "carrying the spare part" in obs
    assert "take spare part from D1" in env.admissible_commands()
    _, _, done, infos = env.step("take the part from D1")  # "part" a secas también vale
    assert infos["valid"] and not done and env.holder == "player" and "spare part" in env.model.player.carrying
    taken = env.model.tick
    assert not env.step("take spare part from D1")[3]["valid"]  # Ya no la tiene
    walk(env, env.model.robots["M2"].sector)
    assert "give spare part to M2" in env.admissible_commands()
    obs, reward, done, infos = env.step("give spare part to M2")
    assert done and infos["status"] == "delivered" and reward == 0.0 and "MISSION ACCOMPLISHED" in obs
    assert infos["admissible_commands"] == [] and env.holder == "M2" and not env.model.player.carrying
    assert env.outcome() == {"delivered": True, "delivery_hours": env.model.tick, "taken": True,
                             "pickup_hours": taken}
    assert env.truth[-1]["item"] == {"name": "spare part", "holder": "M2"}


def test_giving_the_part_to_another_robot_does_not_end_it(tmp_path):
    env = parked_delivery(tmp_path)
    walk(env, env.model.robots["D1"].sector)
    env.step("take spare part from D1")
    m1 = env.model.robots["M1"].sector
    walk(env, m1)
    _, _, done, infos = env.step("give spare part to M1")
    assert not done and infos["valid"] and infos["ticks"] == 1 and "does not need" in infos["feedback"]
    assert env.holder == "player"


def test_without_delivery_it_ends_at_the_horizon():
    env = fixed_env("1I", 1)
    play(env, lambda e: "wait 12")
    assert env.status == "time_up" and env.model.tick == env.horizon
    assert env.outcome() == {"delivered": False, "delivery_hours": env.horizon, "taken": False,
                             "pickup_hours": env.horizon}


def test_keep_alive_keeps_going_after_a_reserve_empties():
    from colony.calibration import POLICY_FUNCS
    from colony.calibration import play as play_policy

    for level in ("1K", "2K"):
        for seed in range(10):
            # Con información completa ninguna reserva se vacía
            game = play_policy(level, seed, POLICY_FUNCS["full"], world=ARES_FIJO)
            assert game["reserve_hours_at_zero"] == 0, (level, seed)
            idle = fixed_env(level, seed)
            play(idle, lambda e: "wait 12")
            # Quieto, las reservas se vacían, pero la partida no se corta: llega al plazo
            assert idle.status == "time_up" and idle.model.tick == idle.horizon, (level, seed)
            assert idle.outcome()["reserve_hours_at_zero"] > 0, (level, seed)


def test_an_empty_reserve_is_out_of_service_until_recharged():
    env = fixed_env("1K", 0)
    obs, _ = env.reset()
    module = env.model.modules_in("habitat")[0]
    module.state["level"] = 0.0
    obs, _, _, _ = env.step("wait 1")
    assert "OUT OF SERVICE" in obs and not env.done
    obs, _, _, _ = env.step("recharge habitat")
    assert "OUT OF SERVICE" not in obs and "charging" in obs


def test_running_out_of_decisions_lets_the_world_reach_the_horizon():
    env = fixed_env("1K", 0)
    env.reset()
    env.step("wait 2")
    env.run_out()
    assert env.done and env.ran_out and env.model.tick == env.horizon and len(env.truth) == env.horizon + 1


def test_recharge_starts_a_timer_from_level_1():
    env = fixed_env("1K", 0)
    env.reset()
    _, _, _, infos = env.step("recharge habitat")
    assert infos["ticks"] == missions.RECHARGE_TICKS
    assert env.model.modules["habitat"].state["charge_left"] == missions.CHARGE_DELAY - missions.RECHARGE_TICKS
    assert not env.step("recharge habitat")[3]["valid"]  # ya está cargando


def test_truth_log_has_one_line_per_tick(tmp_path):
    path = tmp_path / "truth.jsonl"
    env = fixed_env("1I", 0, truth_log=path)
    play(env, lambda e: "wait 6")
    env.close()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "reset" and lines[0]["rules"]["robots"]["M2"]["primitive"] == "cycle"
    ticks = [line["tick"] for line in lines[1:]]
    assert ticks == list(range(env.model.tick + 1))
    assert lines[-1]["robots"]["M2"]["sector"] == env.model.robots["M2"].sector


def test_unknown_level():
    with pytest.raises(ValueError):
        fixed_env("9", 0)
    with pytest.raises(ValueError):
        fixed_env("0", 0)  # Level 0 ya no existe


# ---------------------------------------------------------------------- caminos y espera


def test_in_a_sector_the_only_moves_are_the_roads_to_its_neighbors():
    env = fixed_env("1K", 0)
    _, infos = env.reset()
    assert {c for c in infos["admissible_commands"] if c.startswith("go to ")} == {
        "go to road to greenhouse", "go to road to workshop", "go to road to charging station"}
    notes = infos["command_notes"]  # Ares no trae manual: lo que no ha visitado está "unexplored"
    assert notes["go to road to greenhouse"] == "1 h onto the road, then 1 h to arrive, unexplored"
    assert notes["go to road to charging station"] == "1 h onto the road, then 2 h to arrive, airlock, unexplored"
    # Sin viajes largos ni bajar de un camino en el que no se está
    for command in ["go to antenna", "go to greenhouse", "go to road to antenna", "go to road to habitat"]:
        assert not env.step(command)[3]["valid"], command
    assert env.model.tick == 0


def test_on_the_road_you_get_off_at_either_end():
    env = fixed_env("1K", 0)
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
    # De vuelta al hábitat: el invernadero sigue sin visitar
    _, _, _, infos = env.step("go to habitat")
    assert infos["ticks"] == 1 and "went back to the habitat" in infos["feedback"]
    assert env.model.player.sector == "habitat" and "greenhouse" not in env.visited


def test_getting_off_at_a_sector_visits_it_and_shows_its_exits():
    env = fixed_env("1K", 0)
    env.reset()
    env.step("go to road to greenhouse")
    _, _, _, infos = env.step("go to greenhouse")
    assert "arrived at the greenhouse" in infos["feedback"] and "greenhouse" in env.visited
    assert "go to road to solar plant" in infos["admissible_commands"]
    assert "recharge greenhouse" in infos["admissible_commands"]
    assert {e["sector"] for e in infos["perception"]["exits"]} == {"habitat", "solar plant"}


def test_the_only_wait_takes_the_hours_written():
    env = fixed_env("1K", 0)
    _, infos = env.reset()
    assert [c for c in infos["admissible_commands"] if c.startswith("wait")] == [WAIT_COMMAND]
    for command, ticks in (("wait 5", 5), ("wait 2 h", 2), ("wait 3 hours", 3)):
        _, _, _, infos = env.step(command)
        assert infos["valid"] and infos["ticks"] == ticks, command
    for command in ("wait 0", f"wait {MAX_WAIT + 1}", WAIT_COMMAND, "wait until habitat is full"):
        assert not env.step(command)[3]["valid"], command


def test_the_truth_log_shows_the_player_on_the_road_and_moving():
    env = fixed_env("1K", 0)
    env.reset()
    env.step("go to road to charging station")
    moving = env.truth[-1]["player"]
    assert moving["transit_from"] == "habitat" and moving["transit_to"] == ["habitat", "charging station"]
    assert env.model.snapshot()["player"]["road"] == ["habitat", "charging station"]
    env.step("go to charging station")
    assert env.truth[-1]["player"]["transit_from"] == ["habitat", "charging station"]
    assert env.model.snapshot()["player"]["sector"] == "charging station"


def test_level_1k_has_five_reserves_no_robots_and_a_longer_horizon():
    env = fixed_env("1K", 0)
    env.reset()
    assert len(env.model.modules) == 5 and env.horizon == 72
    rates = sorted(m.supply.consume.rate for m in env.model.modules.values())
    assert rates == [0.5, 1.0, 1.5, 2.5, 4.0]
    assert all(m.sector == m.mid for m in env.model.modules.values()) and not env.model.robots


def test_level_3_keeps_going_after_the_delivery_and_reports_both(tmp_path):
    env = fixed_env("3", 0, world=parked_robots(tmp_path))  # 3 parte de 2I, que parte de 1I: estacionados
    env.reset()
    walk(env, env.model.robots["D1"].sector)
    env.step("take spare part from D1")
    walk(env, env.model.robots["M2"].sector)
    obs, _, done, infos = env.step("give spare part to M2")
    assert not done and infos["status"] is None and "MISSION ACCOMPLISHED" not in obs
    # Entregada, no se puede recuperar
    assert not any(c.startswith(("take", "give")) for c in infos["admissible_commands"])
    assert not env.step("take spare part from M2")[3]["valid"]
    env.run_out()
    outcome = env.outcome()
    assert env.status == "time_up" and outcome["delivered"] and "reserve_hours_at_zero" in outcome
