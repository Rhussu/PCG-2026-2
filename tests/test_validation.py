import glob

import pytest

from experiments.engine import load_test_configuration, normalize_test_configuration
from experiments.validation import (
    quest_breadth_max,
    validate_agent_config,
    validate_test_config,
    validate_world_config,
)

CUSTOM_WORLD = {
    "nb_rooms": 4, "nb_objects": 4, "quest_length": 3, "quest_breadth": 1, "nb_parallel_quests": 1,
    "subquests": False, "only_last_action": False, "blend_instructions": False, "theme": "house", "seed": 42,
}


def _config(**overrides) -> dict:
    cfg = {
        "mode": "challenge",
        "world_config": {"challenge_type": "tw-treasure_hunter", "level": 15, "seed": 40},
        "test_config": {"num_iterations": 2, "variation_mode": "same_world", "step_delay_ms": 0},
        "max_steps": 50,
        "agent_type": "classic_memory",
        "agent_config": {"llm_model": "pcg-qwen3-8b", "temperature": 0.6},
    }
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("path", sorted(set(glob.glob("test_configs/*.json")) - set(glob.glob("test_configs/matrix*.json"))))
def test_bundled_configs_are_valid(path):
    assert validate_test_config(load_test_configuration(path)) == []


def test_request_infos_is_dropped():
    cfg = normalize_test_configuration({"request_infos": {"facts": True}, "agent_type": "random"})
    assert "request_infos" not in cfg


def test_quest_breadth_max():
    assert [quest_breadth_max(n) for n in (1, 2, 3, 4, 6, 12)] == [1, 1, 2, 3, 5, 5]


def test_custom_world_rules_from_the_gui():
    assert validate_world_config("custom", CUSTOM_WORLD) == []
    too_wide = {**CUSTOM_WORLD, "quest_length": 2, "quest_breadth": 2, "subquests": True}
    assert any("amplitud máxima" in e for e in validate_world_config("custom", too_wide))
    no_subquests = {**CUSTOM_WORLD, "quest_breadth": 2}
    assert any("subquests" in e for e in validate_world_config("custom", no_subquests))
    one_room = {**CUSTOM_WORLD, "nb_rooms": 1, "nb_parallel_quests": 3}
    assert any("1 sala" in e for e in validate_world_config("custom", one_room))
    blend = {**CUSTOM_WORLD, "only_last_action": True, "blend_instructions": True}
    assert any("blend_instructions" in e for e in validate_world_config("custom", blend))
    assert validate_world_config("custom", {**CUSTOM_WORLD, "nb_rooms": 0})


def test_challenge_levels_depend_on_the_challenge():
    assert validate_world_config("challenge", {"challenge_type": "tw-coin_collector", "level": 200}) == []
    assert validate_world_config("challenge", {"challenge_type": "tw-treasure_hunter", "level": 31})
    assert validate_world_config("challenge", {"challenge_type": "tw-cooking", "level": 1})
    assert validate_world_config("challenge", {"challenge_type": "tw-treasure_hunter", "level": 3, "seed": -1})
    assert validate_world_config("challenge", {"challenge_type": "tw-treasure_hunter", "level": 3, "seed": None}) == []


def test_file_mode_needs_an_existing_file(tmp_path):
    game = tmp_path / "juego.z8"
    assert validate_world_config("file", {"file_path": str(game)})
    game.write_bytes(b"")
    assert validate_world_config("file", {"file_path": str(game)}) == []
    cfg = _config(mode="file", world_config={"file_path": str(game)},
                  test_config={"num_iterations": 2, "variation_mode": "distinct_seeds"})
    assert any("same_world" in e for e in validate_test_config(cfg))


def test_test_and_agent_errors():
    assert validate_test_config(_config()) == []
    errors = validate_test_config(_config(
        max_steps=0, agent_type="abm", test_config={"num_iterations": 0, "probe_every": -1}
    ))
    assert len(errors) == 4
    assert validate_test_config(_config(max_steps=True))  # bool no cuenta como entero


def test_agent_config_rejects_typos_and_bad_ranges():
    assert validate_agent_config({"temprature": 0.5}) == ["Claves desconocidas en 'agent_config': ['temprature']."]
    errors = validate_agent_config({"temperature": 3, "top_p": 0, "command_mode": "libre", "llm_model": " "})
    assert len(errors) == 4
    assert validate_agent_config({"command_mode": "free_guided", "rag_recent_window": 0}) == []
