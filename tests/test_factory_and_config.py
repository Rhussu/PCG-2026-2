import pytest

from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.factory import AGENTS, create_agent
from agente.random_agent import RandomAgent
from agente.sim_memory_agent import SimOracleAgent, SimSnapshotAgent

# Puerto cerrado: los agentes LLM se construyen sin depender de un servidor real
OFFLINE = {"llm_base_url": "http://127.0.0.1:9/v1"}


@pytest.mark.parametrize(
    ("agent_type", "expected"),
    [
        ("random", RandomAgent),
        ("baseline", RandomAgent),
        ("classic_memory", ClassicMemoryAgent),
        ("historial", ClassicMemoryAgent),
        ("sim_oracle", SimOracleAgent),
        (" Snapshot ", SimSnapshotAgent),
    ],
)
def test_create_agent_aliases(agent_type, expected):
    assert isinstance(create_agent(agent_type, OFFLINE), expected)


def test_every_listed_agent_can_be_created():
    for name in AGENTS:
        agent = create_agent(name, OFFLINE)
        assert agent.agent_type == name
        assert "stats" in agent.get_representation()


def test_unknown_agent_type_raises():
    with pytest.raises(ValueError, match="desconocido"):
        create_agent("sim_orcale")


def test_config_reads_memory_parameters_from_env(monkeypatch):
    monkeypatch.setenv("CLASSIC_HISTORY_WINDOW", "6")
    monkeypatch.setenv("SIM_RECENT_WINDOW", "8")
    cfg = AgentConfig()
    assert cfg.classic_history_window == 6
    assert cfg.sim_recent_window == 8


def test_from_dict_ignores_unknown_and_none_values():
    cfg = AgentConfig.from_dict({"sim_recent_window": 2, "rag_top_k": 4, "llm_model": None})
    assert cfg.sim_recent_window == 2
    assert cfg.llm_model == AgentConfig().llm_model


def test_to_dict_masks_api_key():
    assert AgentConfig(llm_api_key="secreto").to_dict()["llm_api_key"] == "***"
    assert AgentConfig(llm_api_key="EMPTY").to_dict()["llm_api_key"] == "EMPTY"


def test_random_agent_is_reproducible_with_seed():
    infos = {"admissible_commands": [f"cmd {i}" for i in range(20)]}
    a, b = create_agent("random", {"agent_seed": 7}), create_agent("random", {"agent_seed": 7})
    assert [a.answer("obs", infos) for _ in range(10)] == [b.answer("obs", infos) for _ in range(10)]
    assert a.get_metrics()["seed"] == 7


def test_random_agent_generates_and_records_a_seed():
    agent = create_agent("random")
    assert isinstance(agent.get_metrics()["seed"], int)


def test_sampling_parameters_reach_the_llm_client():
    agent = create_agent("classic_memory", {**OFFLINE, "temperature": 0.6, "top_p": 0.95})
    assert agent._llm.temperature == 0.6
    assert agent._llm.top_p == 0.95
    assert agent.config.to_dict()["top_p"] == 0.95
