import pytest

from colony.episode import storable_trace
from colony.probes import normalize
from colony.stats import describe


def test_describe_mean_std_and_bootstrap_ci():
    stats = describe([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    assert stats["n"] == 10
    assert stats["mean"] == pytest.approx(0.7)
    assert stats["std"] == pytest.approx(0.4830, abs=1e-4)
    assert 0.3 < stats["ci_low"] < 0.7 < stats["ci_high"] <= 1.0
    # Reproducible: seed fija
    assert describe([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]) == stats


def test_describe_small_samples():
    assert describe([]) == {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    single = describe([3.0])
    assert (single["mean"], single["std"], single["ci_low"]) == (3.0, None, None)
    constant = describe([2.0, 2.0, 2.0])
    assert (constant["ci_low"], constant["ci_high"]) == (2.0, 2.0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("The Habitat.", "habitat"), ("on the dune field", "dune field"), ("in the ice mine", "ice mine"),
     ("dish-pit", "dish-pit")],
)
def test_normalize(answer, expected):
    assert normalize(answer) == expected


def test_stored_trace_drops_the_reasoning_and_keeps_its_length():
    trace = {"command": "wait 3", "tool_called": True, "reasoning": "x" * 23}
    assert storable_trace(trace) == {"command": "wait 3", "tool_called": True, "reasoning_chars": 23}
    assert storable_trace({"command": "wait 3", "reasoning": None})["reasoning_chars"] == 0
    assert storable_trace(None) is None
