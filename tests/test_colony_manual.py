"""El manual de la colonia: las reglas en texto, generadas desde el mundo, que se entregan al llegar y se pueden
releer con `read_manual` (la misma herramienta para todos los agentes LLM).
"""
import re
from pathlib import Path

from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.sim_memory_agent import SimOracleAgent, SimSnapshotAgent
from colony.config import ares_world, build_world, load_world
from colony.env import ColonyEnv
from colony.episode import ColonyEpisode
from colony.manual import build_manual
from tests.test_sim_oracle import OFFLINE, FakeToolModel, calls

ARES = Path(__file__).resolve().parents[1] / "worlds" / "ares"


def test_the_manual_has_the_rules_but_never_the_state():
    spec = build_world(load_world(ares_world("keep_alive", 4)), seed=8)
    text = build_manual(spec)
    for needle in ("MAP", "ROBOTS", "RESERVES", "STORMS", "Rover M2", "drains 4% per hour", "Dust storm S1",
                   "ice mine 3 h (airlock)", "daylight from 06:00 to 18:00"):
        assert needle in text, needle
    # Nada del estado: ni niveles iniciales ni dónde está cada robot o tormenta ahora
    for module in spec.modules:
        assert f"{module.level:g}%" not in text
    body = text.split("\n", 1)[1]  # Sin el encabezado, que advierte justamente que no trae el estado
    assert " now" not in body and "phase" not in body
    assert "MAP" not in build_manual(spec, ["robots"]) and "RESERVES" not in build_manual(spec, ["robots"])


def test_worlds_without_manual_do_not_change():
    env = ColonyEnv("keep_alive", 3, 1)
    obs, infos = env.reset()
    assert "COLONY MANUAL" not in obs and infos["manual"] is None and not env.oracle_rules()["known_map"]


def test_first_turn_puts_it_in_the_first_observation_only():
    env = ColonyEnv(world=ARES / "keep_alive_L3_manual.yaml", seed=1)
    obs, infos = env.reset()
    assert obs.startswith("COLONY MANUAL (Colonia Ares)") and "reread it at any time with read_manual" in obs
    assert infos["manual"]["show"] == "first_turn" and infos["manual"]["consult"]
    obs, _, _, _ = env.step("wait 1")
    assert "COLONY MANUAL" not in obs


def classic(*responses):
    agent = ClassicMemoryAgent(OFFLINE)
    agent._llm = FakeToolModel(responses=list(responses), received=[], offered=[])
    return agent


def test_any_agent_can_reread_the_manual_and_then_act():
    agent = classic(calls(("read_manual", {})), calls(("execute_action", {"command": "wait 2"})))
    env = ColonyEnv(world=ARES / "keep_alive_L3_manual.yaml", seed=1)
    episode = ColonyEpisode(agent, env, max_steps=1)
    episode.run()
    assert env.model.tick == 2 and agent.manual_reads == 1
    first, second = agent._llm.received
    assert "read_manual" in agent._llm.offered[0] and agent._llm.offered[1] == {"execute_action"}
    assert "handed to you on arrival" in first[0].content  # el prompt de sistema lo menciona
    assert second[-1].content.startswith("COLONY MANUAL")  # la respuesta de la herramienta es el manual
    assert agent.last_trace["manual_read"] and agent.get_metrics()["manual_reads"] == 1


def test_the_simulation_agent_reads_it_in_its_rounds_and_it_is_not_a_query():
    agent = SimOracleAgent(AgentConfig(**{**OFFLINE.__dict__, "sim_max_tool_rounds": 3}))
    agent._llm = FakeToolModel(responses=[calls(("read_manual", {})), calls(("execute_action", {"command": "wait 1"}))],
                               received=[], offered=[])
    env = ColonyEnv(world=ARES / "keep_alive_L4_manual.yaml", seed=8)
    ColonyEpisode(agent, env, max_steps=1).run()
    assert agent.manual_reads == 1 and agent.sim_queries == 0
    # Con el mapa en el manual, la memoria ya conoce todos los pasillos
    assert len(agent.belief.edges) == env.model.graph.number_of_edges()
    assert "no known route yet" not in agent.belief.summary()


def test_the_snapshot_gets_a_round_to_read_it_too():
    agent = SimSnapshotAgent(OFFLINE)
    agent._llm = FakeToolModel(responses=[calls(("read_manual", {})), calls(("execute_action", {"command": "wait 1"}))],
                               received=[], offered=[])
    env = ColonyEnv(world=ARES / "keep_alive_L4_manual.yaml", seed=8)
    ColonyEpisode(agent, env, max_steps=1).run()
    assert agent.manual_reads == 1 and env.model.tick == 1


def test_every_turn_puts_it_in_each_message_and_without_consult_there_is_no_tool(tmp_path):
    world = tmp_path / "every.yaml"
    world.write_text(f"extends: {ARES / 'keep_alive_L3.yaml'}\nmanual: {{show: every_turn, consult: false}}\n",
                     encoding="utf-8")
    agent = classic(calls(("execute_action", {"command": "wait 1"})), calls(("execute_action", {"command": "wait 1"})))
    env = ColonyEnv(world=world, seed=1)
    ColonyEpisode(agent, env, max_steps=2).run()
    assert all(offered == {"execute_action"} for offered in agent._llm.offered)
    for messages in agent._llm.received:
        assert len(re.findall("COLONY MANUAL", messages[-1].content)) == 1
