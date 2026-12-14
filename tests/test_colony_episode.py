"""Una partida completa: lo que recibe un agente, los sondeos, la consola y los lotes."""
import json

import pytest

from ares_fijo import fixed_env
from scripted_agent import ScriptedAgent
from agente import AGENTS, create_agent
from agente.random_agent import RandomAgent
from colony import batch, cli
from colony.episode import AGENT_INFO_KEYS, ColonyEpisode
from colony.probes import summarize_probes
from sim.belief import SimBelief, SnapshotBelief


def test_episode_feeds_each_perception_to_the_memory():
    agent = ScriptedAgent(["go to road to greenhouse", "go to greenhouse", "wait 3"], lambda rules: SnapshotBelief())
    env = fixed_env("1K", 0)
    episode = ColonyEpisode(agent, env, max_steps=3)
    episode.run()
    # Vio el invernadero al llegar (tick 2) y no lo volvió a ver: esperó ahí mismo, así que lo ve en su última
    # decisión (tick 5). Después se acabaron las decisiones y el mundo siguió solo hasta el plazo.
    assert agent.belief.module_seen["greenhouse"][0] == episode.transcript[-1]["tick"] == 5
    assert env.model.tick == env.horizon and episode.result()["status"] == "max_steps"
    decisions = [e for e in episode.transcript if e["role"] == "user"]
    assert [e["in_admissible"] for e in decisions] == [True] * 3
    assert all("estimate" in e and "reasoning" not in e["trace"] for e in decisions)


def test_the_agent_gets_only_the_allowed_infos_and_the_mission_apart():
    agent = ScriptedAgent(["wait 1"] * 3, SimBelief)
    env = fixed_env("1K", 0)
    episode = ColonyEpisode(agent, env, max_steps=3)
    episode.run()
    for observation, infos in agent.seen:
        assert set(infos) == set(AGENT_INFO_KEYS) and infos["objective"] == env.objective
        assert env.objective not in observation


def test_episode_probes_the_memory_against_the_truth():
    agent = ScriptedAgent(["wait 6"] * 3, SimBelief)
    episode = ColonyEpisode(agent, fixed_env("1K", 7), max_steps=3, probe_every=1, probe_seed=7)
    episode.run()
    assert episode.probes, "debería haber sondeos sobre lo percibido"
    for probe in episode.probes:
        assert probe["answer"] == "unknown" and probe["score"] == 0.0
        assert probe["type"] in {"where_is", "level", "predict"}
    summary = summarize_probes(episode.probes)
    assert summary["count"] == len(episode.probes) and summary["mean_score"] == 0.0


def test_random_agent_is_reproducible_with_its_seed():
    infos = {"admissible_commands": [f"cmd {i}" for i in range(20)]}
    a, b = RandomAgent(7), create_agent("random", 7)
    assert [a.answer("obs", infos) for _ in range(10)] == [b.answer("obs", infos) for _ in range(10)]
    assert a.get_metrics() == {"seed": 7, "decisions": 10}
    assert isinstance(RandomAgent().seed, int)
    with pytest.raises(ValueError, match="admissible_commands"):
        a.answer("obs", {"admissible_commands": []})


def test_unknown_agent_is_an_error():
    with pytest.raises(ValueError, match="desconocido"):
        create_agent("randon", 0)


def test_the_console_plays_and_saves_a_game(tmp_path):
    assert cli.run(["-l", "1I", "-s", "3", "--max-steps", "5", "-q", "-o", str(tmp_path)]) == 0
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert session["status"] == "completado" and session["agent"]["agent_type"] == "random"
    assert session["environment"]["seed"] == session["agent_metrics"]["seed"] == 3
    assert (tmp_path / "truth.jsonl").exists()


def test_a_batch_compares_registered_agents_in_the_same_seeds(tmp_path, monkeypatch):
    monkeypatch.setitem(AGENTS, "quieto", lambda seed: ScriptedAgent(["wait 24"] * 10, SimBelief))
    args = ["--agents", "random,quieto", "--seeds", "0-1", "-l", "1K", "--max-steps", "4", "--probe-every", "2"]
    assert batch.run([*args, "-o", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["runs_by_status"] == {"completado": 4}
    assert summary["paired"]["quieto - random"]["reserve_hours_at_zero"]["n"] == 2
    assert summary["agents"]["quieto"]["probe_mean"]["mean"] == 0.0
    assert batch.run(["--resume", str(tmp_path)]) == 0  # Ya está todo jugado
