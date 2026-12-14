from agente.base import BaseAgent

COMMANDS = ["go to road to crater", "recharge habitat", "take spare part", "wait <hours>"]


def match(raw: str, commands: list[str] = COMMANDS) -> tuple[str, str]:
    return BaseAgent.match_command(raw, commands)


def test_exact_match():
    assert match("recharge habitat") == ("recharge habitat", "exact")


def test_case_and_quotes_are_ignored():
    assert match('"Recharge Habitat"') == ("recharge habitat", "exact")


def test_prefix_and_trailing_period_are_stripped():
    assert match("Action: go to road to crater.") == ("go to road to crater", "exact")


def test_command_on_a_later_line():
    assert match("Sure! Here is my choice:\ntake spare part") == ("take spare part", "fuzzy")


def test_think_block_is_removed():
    raw = "<think>I should check the crater first, maybe go to road to crater</think>\nrecharge habitat"
    assert match(raw) == ("recharge habitat", "exact")


def test_unclosed_think_block_is_not_guessed():
    # Una respuesta cortada a mitad del razonamiento no es una decisión: va tal cual y cuenta como inválida
    assert match("<think>go to road to crater")[1] == "unmatched"


def test_unrecognized_output_is_returned_as_is():
    assert match("xyzzy plugh") == ("xyzzy plugh", "unmatched")


def test_empty_output_is_unmatched():
    assert match("") == ("", "unmatched")


def test_no_valid_commands_is_unmatched():
    assert match("go to road to crater", []) == ("go to road to crater", "unmatched")


def test_extract_reasoning():
    assert BaseAgent.extract_reasoning("<think> plan </think>go to road to crater") == "plan"
    assert BaseAgent.extract_reasoning("go to road to crater") is None


def test_a_template_command_takes_the_number_written():
    commands = ["go to road to greenhouse", "wait <hours>"]
    assert match("wait 5", commands) == ("wait 5", "exact")
    assert match("Wait 12 h.", commands) == ("wait 12", "exact")
    assert match("I'll rest a bit.\nwait 3 hours", commands) == ("wait 3", "fuzzy")
    assert match("wait five", commands)[1] == "unmatched"


COLONY = ["go to road to greenhouse", "go to road to charging station", "recharge habitat", "wait <hours>"]


def colony(raw: str) -> tuple[str, str]:
    return match(raw, COLONY)


def test_the_form_is_forgiven():
    assert colony('"Recharge Habitat."') == ("recharge habitat", "exact")
    assert colony("go to the road to the greenhouse")[0] == "go to road to greenhouse"
    assert colony("go to road to greenhouse (1 h onto the road, then 1 h to arrive)")[0] == "go to road to greenhouse"
    assert colony("wait 5 hours")[0] == "wait 5"
    assert colony("I will go there.\nrecharge the habitat")[0] == "recharge habitat"


def test_the_target_is_never_changed():
    for command in ("recharge antenna", "go to road to antenna", "go to greenhouse", "recharge", "wait", "wait five"):
        assert colony(command) == (command, "unmatched")
