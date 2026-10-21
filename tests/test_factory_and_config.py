import pytest

from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.factory import create_agent, get_available_agents
from agente.rag_memory_agent import RAGMemoryAgent
from agente.random_agent import RandomAgent

# Puerto cerrado: los agentes LLM se construyen sin depender de un servidor real
OFFLINE = {
    "llm_base_url": "http://127.0.0.1:9/v1",
    "embedding_base_url": "http://127.0.0.1:9/v1",
}


@pytest.mark.parametrize(
    ("agent_type", "expected"),
    [
        ("random", RandomAgent),
        ("baseline", RandomAgent),
        ("classic_memory", ClassicMemoryAgent),
        ("historial", ClassicMemoryAgent),
        ("rag_memory", RAGMemoryAgent),
        (" RAG ", RAGMemoryAgent),
    ],
)
def test_create_agent_aliases(agent_type, expected):
    assert isinstance(create_agent(agent_type, OFFLINE), expected)


def test_every_listed_agent_can_be_created():
    for info in get_available_agents():
        agent = create_agent(info["id"], OFFLINE)
        assert agent.agent_type == info["id"]
        assert "stats" in agent.get_representation()


def test_unknown_agent_type_raises():
    with pytest.raises(ValueError, match="desconocido"):
        create_agent("rag_memroy")


def test_config_reads_memory_parameters_from_env(monkeypatch):
    monkeypatch.setenv("CLASSIC_HISTORY_WINDOW", "6")
    monkeypatch.setenv("RAG_TOP_K", "8")
    cfg = AgentConfig()
    assert cfg.classic_history_window == 6
    assert cfg.rag_top_k == 8


def test_from_dict_ignores_unknown_and_none_values():
    cfg = AgentConfig.from_dict({"rag_top_k": 2, "fallback_if_offline": False, "llm_model": None})
    assert cfg.rag_top_k == 2
    assert cfg.llm_model == AgentConfig().llm_model


def test_to_dict_masks_api_key():
    assert AgentConfig(llm_api_key="secreto").to_dict()["llm_api_key"] == "***"
    assert AgentConfig(llm_api_key="EMPTY").to_dict()["llm_api_key"] == "EMPTY"
