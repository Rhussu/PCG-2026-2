import json

import pytest

import agente.llm_profiles as llm_profiles
from agente.config import AgentConfig
from agente.llm_profiles import ProfileError, get_profile, load_profiles
from agente.sim_memory_agent import SimOracleAgent

PROFILES = {
    "default": "local",
    "profiles": {
        "local": {"base_url": "http://localhost:11434/v1", "model": "qwen3:8b"},
        "nube": {
            "base_url": "https://api.example.com/v1",
            "model": "modelo-nube",
            "api_key_env": "NUBE_API_KEY",
            "params": {"temperature": None, "max_tokens": 2048},
            "price_usd_per_mtok": {"input": 1.0, "output": 4.0},
        },
    },
}


@pytest.fixture(autouse=True)
def profiles_file(tmp_path, monkeypatch):
    path = tmp_path / "llm_profiles.json"
    path.write_text(json.dumps(PROFILES), encoding="utf-8")
    monkeypatch.setattr(llm_profiles, "PROFILES_PATH", path)
    for name in ("LLM_PROFILE", "NUBE_API_KEY", "LLM_TEMPERATURE", "LLM_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    return path


def test_default_profile_and_env_selection(monkeypatch):
    assert AgentConfig().llm_profile == "local"
    assert AgentConfig().llm_base_url == "http://localhost:11434/v1"
    monkeypatch.setenv("LLM_PROFILE", "nube")
    monkeypatch.setenv("NUBE_API_KEY", "sk-test")
    config = AgentConfig()
    assert (config.llm_profile, config.llm_model, config.llm_api_key) == ("nube", "modelo-nube", "sk-test")


def test_explicit_values_win_over_the_profile():
    config = AgentConfig(llm_profile="local", llm_model="otro", llm_base_url="http://otro:1/v1", temperature=0.2)
    assert (config.llm_model, config.llm_base_url, config.temperature) == ("otro", "http://otro:1/v1", 0.2)


def test_profile_params_override_defaults_and_none_means_not_sent(monkeypatch):
    monkeypatch.setenv("NUBE_API_KEY", "sk-test")
    config = AgentConfig(llm_profile="nube")
    assert config.temperature is None and config.max_tokens == 2048
    assert config.top_p == 0.95  # sin entrada en el perfil: el defecto


def test_missing_key_fails_only_when_the_llm_is_created():
    config = AgentConfig(llm_profile="nube", environment="colony")
    assert config.missing_api_key_env == "NUBE_API_KEY"
    with pytest.raises(ValueError, match="NUBE_API_KEY"):
        SimOracleAgent(config)


def test_cost_is_estimated_with_the_profile_price(monkeypatch):
    monkeypatch.setenv("NUBE_API_KEY", "sk-test")
    agent = SimOracleAgent(AgentConfig(llm_profile="nube", environment="colony"))
    agent.total_prompt_tokens, agent.total_completion_tokens = 1_000_000, 500_000
    assert agent.get_metrics()["estimated_cost_usd"] == pytest.approx(1.0 + 2.0)
    assert SimOracleAgent(AgentConfig(llm_profile="local", environment="colony")).estimated_cost_usd() == 0.0


def test_unknown_or_broken_profiles_are_explained(profiles_file):
    with pytest.raises(ProfileError, match="desconocido"):
        get_profile("nada")
    profiles_file.write_text(json.dumps({"default": "x", "profiles": {"x": {"base_url": "u"}}}), encoding="utf-8")
    with pytest.raises(ProfileError, match="model"):
        load_profiles()
    profiles_file.write_text(json.dumps({"default": "x", "profiles": {"x": {"base_url": "u", "model": "m",
                                                                             "clave": 1}}}), encoding="utf-8")
    with pytest.raises(ProfileError, match="desconocidas"):
        load_profiles()


def test_the_bundled_profiles_file_is_valid(monkeypatch):
    monkeypatch.setattr(llm_profiles, "PROFILES_PATH", llm_profiles.Path(__file__).resolve().parent.parent
                        / "llm_profiles.json")
    default, profiles = load_profiles()
    assert default in profiles and {"magi", "ollama"} <= set(profiles)
    assert all(p.api_key_env is None or p.api_key_env.isupper() for p in profiles.values())
