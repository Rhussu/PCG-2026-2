import glob

import pytest

from agente.factory import get_available_agents
from experiments.engine import (
    load_test_configuration,
    normalize_test_configuration,
)
from experiments.episode import clean_observation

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


MATRIX_CONFIGS = sorted(glob.glob("test_configs/matrix*.json"))


@pytest.mark.parametrize("path", sorted(set(glob.glob("test_configs/*.json")) - set(MATRIX_CONFIGS)))
def test_bundled_configs_use_single_schema(path):
    cfg = load_test_configuration(path)
    assert cfg["agent_type"] in VALID_AGENT_IDS
    assert "agent_type" not in cfg["test_config"]
    assert "agent_config" not in cfg["test_config"]
    assert cfg["mode"] in {"custom", "challenge", "file"}


def test_clean_observation_removes_score_header():
    obs = ">Attic=-0/9\nYou are in the attic.\n\nThere is a key here."
    assert clean_observation(obs) == "You are in the attic.\n\nThere is a key here."


def test_metrics_delta_subtracts_counters_and_keeps_state():
    from experiments.engine import metrics_delta

    before = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "api_calls": 2,
              "total_latency_ms": 4000.0, "avg_inference_latency_ms": 2000.0, "total_memories_indexed": 9}
    after = {"prompt_tokens": 250, "completion_tokens": 40, "total_tokens": 290, "api_calls": 5,
             "total_latency_ms": 10000.0, "avg_inference_latency_ms": 2000.0, "total_memories_indexed": 4}
    delta = metrics_delta(before, after)
    assert (delta["prompt_tokens"], delta["completion_tokens"], delta["total_tokens"]) == (150, 30, 180)
    assert delta["api_calls"] == 3
    assert delta["total_latency_ms"] == 6000.0
    assert delta["avg_inference_latency_ms"] == 2000.0
    assert delta["total_memories_indexed"] == 4


def test_metrics_delta_without_calls():
    from experiments.engine import metrics_delta

    metrics = {"api_calls": 0, "total_latency_ms": 0.0, "avg_inference_latency_ms": 0.0, "seed": 3}
    assert metrics_delta(metrics, metrics) == metrics


def test_engine_does_not_import_qt():
    # El motor debe poder correr por SSH sin PySide6 (la GUI es obsoleta)
    import subprocess
    import sys

    code = "import sys, experiments.engine, experiments.cli; sys.exit('PySide6' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
