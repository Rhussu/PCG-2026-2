import glob

import pytest

from agente.factory import get_available_agents
from controllers.test_controller import (
    clean_observation,
    load_test_configuration,
    normalize_test_configuration,
)

VALID_AGENT_IDS = {a["id"] for a in get_available_agents()}


def test_legacy_nested_agent_keys_are_moved_to_top_level():
    legacy = {
        "test_config": {"num_iterations": 2, "agent_type": "rag_memory", "agent_config": {"rag_top_k": 3}},
    }
    cfg = normalize_test_configuration(legacy)
    assert cfg["agent_type"] == "rag_memory"
    assert cfg["agent_config"] == {"rag_top_k": 3}
    assert cfg["test_config"] == {"num_iterations": 2}


def test_top_level_agent_keys_take_precedence():
    cfg = normalize_test_configuration({
        "agent_type": "classic_memory",
        "agent_config": {"llm_model": "a"},
        "test_config": {"agent_type": "random", "agent_config": {"llm_model": "b"}},
    })
    assert cfg["agent_type"] == "classic_memory"
    assert cfg["agent_config"] == {"llm_model": "a"}


def test_missing_agent_defaults_to_random():
    cfg = normalize_test_configuration({})
    assert cfg["agent_type"] == "random"
    assert cfg["agent_config"] == {}


@pytest.mark.parametrize("path", sorted(glob.glob("test_configs/*.json")))
def test_bundled_configs_use_single_schema(path):
    cfg = load_test_configuration(path)
    assert cfg["agent_type"] in VALID_AGENT_IDS
    assert "agent_type" not in cfg["test_config"]
    assert "agent_config" not in cfg["test_config"]
    assert cfg["mode"] in {"custom", "challenge", "file"}


def test_clean_observation_removes_score_header():
    obs = ">Attic=-0/9\nYou are in the attic.\n\nThere is a key here."
    assert clean_observation(obs) == "You are in the attic.\n\nThere is a key here."
