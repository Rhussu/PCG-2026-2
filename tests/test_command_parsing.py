from agente.base import BaseAgent

COMMANDS = ["go north", "take brass key", "open wooden door", "look"]


def match(raw: str, commands: list[str] = COMMANDS) -> tuple[str, str]:
    return BaseAgent.match_command(raw, commands)


def test_exact_match():
    assert match("take brass key") == ("take brass key", "exact")


def test_case_and_quotes_are_ignored():
    assert match('"Take Brass Key"') == ("take brass key", "exact")


def test_prefix_and_trailing_period_are_stripped():
    assert match("Action: go north.") == ("go north", "exact")


def test_command_on_a_later_line():
    assert match("Sure! Here is my choice:\nopen wooden door") == ("open wooden door", "fuzzy")


def test_think_block_is_removed():
    raw = "<think>I should look for the key first, maybe go north</think>\ntake brass key"
    assert match(raw) == ("take brass key", "exact")


def test_unclosed_think_block_keeps_text():
    assert match("<think>go north") == ("go north", "fuzzy")


def test_containment_match():
    assert match("take brass key please") == ("take brass key", "fuzzy")


def test_fuzzy_match():
    assert match("opn wooden dor") == ("open wooden door", "fuzzy")


def test_unrecognized_output_is_returned_as_is():
    assert match("xyzzy plugh") == ("xyzzy plugh", "unmatched")


def test_empty_output_is_unmatched():
    assert match("") == ("", "unmatched")


def test_no_valid_commands_is_unmatched():
    assert match("go north", []) == ("go north", "unmatched")


def test_extract_reasoning():
    assert BaseAgent.extract_reasoning("<think> plan </think>go north") == "plan"
    assert BaseAgent.extract_reasoning("go north") is None


def test_a_template_command_takes_the_number_written():
    commands = ["go to road to greenhouse", "wait <hours>"]
    assert match("wait 5", commands) == ("wait 5", "exact")
    assert match("Wait 12 h.", commands) == ("wait 12", "exact")
    assert match("I'll rest a bit.\nwait 3 hours", commands) == ("wait 3", "fuzzy")
    assert match("wait five", commands)[1] == "unmatched"


COLONY = ["go to road to greenhouse", "go to road to charging station", "recharge habitat", "wait <hours>"]


def strict(raw: str) -> tuple[str, str]:
    return BaseAgent.match_command(raw, COLONY, strict=True)


def test_strict_forgives_the_form():
    assert strict('"Recharge Habitat."') == ("recharge habitat", "exact")
    assert strict("go to the road to the greenhouse")[0] == "go to road to greenhouse"
    assert strict("go to road to greenhouse (1 h onto the road, then 1 h to arrive)")[0] == "go to road to greenhouse"
    assert strict("wait 5 hours")[0] == "wait 5"
    assert strict("I will go there.\nrecharge the habitat")[0] == "recharge habitat"


def test_strict_never_changes_the_target():
    for command in ("recharge antenna", "go to road to antenna", "go to greenhouse", "recharge", "wait", "wait five"):
        assert strict(command) == (command, "unmatched")
        assert BaseAgent.match_command(command, COLONY)[0] != ""  # TextWorld conserva su emparejamiento aproximado
