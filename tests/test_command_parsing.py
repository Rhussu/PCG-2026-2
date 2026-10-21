from agente.base import BaseAgent

COMMANDS = ["go north", "take brass key", "open wooden door", "look"]


def match(raw: str, commands: list[str] = COMMANDS) -> str:
    return BaseAgent.clean_and_match_command(raw, commands)


def test_exact_match():
    assert match("take brass key") == "take brass key"


def test_case_and_quotes_are_ignored():
    assert match('"Take Brass Key"') == "take brass key"


def test_prefix_and_trailing_period_are_stripped():
    assert match("Action: go north.") == "go north"


def test_command_on_a_later_line():
    assert match("Sure! Here is my choice:\nopen wooden door") == "open wooden door"


def test_think_block_is_removed():
    raw = "<think>I should look for the key first, maybe go north</think>\ntake brass key"
    assert match(raw) == "take brass key"


def test_unclosed_think_block_keeps_text():
    assert match("<think>go north") == "go north"


def test_containment_match():
    assert match("take brass key please") == "take brass key"
    assert match("look") == "look"


def test_fuzzy_match():
    assert match("opn wooden dor") == "open wooden door"


def test_unrecognized_output_falls_back_to_first_command():
    assert match("xyzzy plugh") == COMMANDS[0]


def test_empty_output_falls_back_to_first_command():
    assert match("") == COMMANDS[0]


def test_no_valid_commands_returns_look():
    assert match("go north", []) == "look"


def test_extract_reasoning():
    assert BaseAgent.extract_reasoning("<think> plan </think>go north") == "plan"
    assert BaseAgent.extract_reasoning("go north") is None
