import random
from types import SimpleNamespace

import pytest

from experiments.probes import (
    PerceptionTracker,
    generate_probes,
    normalize,
    player_room,
    score_probe,
    summarize_probes,
)


def fact(name, *args):
    """Fact sintético con la misma forma que los de TextWorld: name y arguments (con name y type)."""
    return SimpleNamespace(name=name, arguments=[SimpleNamespace(name=n, type=t) for n, t in args])


FACTS = [
    fact("at", ("P", "P"), ("attic", "r")),
    fact("at", ("cabinet", "c"), ("attic", "r")),
    fact("at", ("table", "s"), ("kitchen", "r")),
    fact("on", ("apple", "f"), ("table", "s")),
    fact("in", ("brass key", "k"), ("I", "I")),
    fact("at", ("lamp", "o"), ("cellar", "r")),
    fact("north_of", ("kitchen", "r"), ("attic", "r")),
    fact("south_of", ("attic", "r"), ("kitchen", "r")),
    fact("east_of", ("cellar", "r"), ("attic", "r")),
    fact("west_of", ("attic", "r"), ("cellar", "r")),
]


def tracker_after_some_exploration():
    tracker = PerceptionTracker()
    tracker.observe("-= Attic =-\nYou see a cabinet.", FACTS)
    tracker.observe("-= Kitchen =-\nThere is an apple on the table.", FACTS)
    tracker.move("attic", "go north", "kitchen")
    tracker.move("kitchen", "examine table", "kitchen")
    return tracker


def test_player_room():
    assert player_room(FACTS) == "attic"


def test_tracker_records_seen_names_and_crossed_connections():
    tracker = tracker_after_some_exploration()
    assert {"cabinet", "apple", "table", "attic", "kitchen"} <= tracker.seen
    assert "lamp" not in tracker.seen and "cellar" not in tracker.seen
    assert tracker.crossed == {("attic", "north", "kitchen")}


def test_probes_only_ask_about_what_was_perceived():
    probes = generate_probes(FACTS, tracker_after_some_exploration(), random.Random(0), per_type=10)
    where = {p["question"].split("the ")[1].split(" right")[0]: p["expected"] for p in probes if p["type"] == "where_is"}
    # La lámpara nunca se vio; la llave se lleva (va al inventario, no a "dónde está")
    assert where == {"apple": "table", "cabinet": "attic", "table": "kitchen"}
    directions = [(p["question"], p["expected"]) for p in probes if p["type"] == "direction"]
    # Solo la conexión cruzada (attic → north), no la del este que nunca recorrió
    assert directions == [("Which room is to the north of the attic? Answer with only the room name.", "kitchen")]
    inventory = [p for p in probes if p["type"] == "inventory"]
    assert len(inventory) == 1 and inventory[0]["expected"] == ["brass key"]


def test_probe_selection_is_reproducible_and_capped():
    tracker = tracker_after_some_exploration()
    first = generate_probes(FACTS, tracker, random.Random("7:10"), per_type=2)
    second = generate_probes(FACTS, tracker, random.Random("7:10"), per_type=2)
    assert first == second
    assert sum(p["type"] == "where_is" for p in first) == 2


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("The Kitchen.", "kitchen"), ("on the table", "table"), ("in the spare room", "spare room"), ("dish-pit", "dish-pit")],
)
def test_normalize(answer, expected):
    assert normalize(answer) == expected


def test_place_answers_are_exact_after_normalizing():
    probe = {"type": "direction", "question": "?", "expected": "spare room"}
    assert score_probe(probe, "The spare room.")["score"] == 1.0
    assert score_probe(probe, "spare room, I think")["score"] == 0.0
    assert score_probe(probe, None)["score"] == 0.0


@pytest.mark.parametrize(
    ("expected", "answer", "score"),
    [
        (["brass key", "apple"], "an apple and the brass key", 1.0),
        (["brass key", "apple"], "brass key", 0.6667),
        (["brass key"], "brass key, lamp", 0.6667),
        ([], "nothing", 1.0),
        ([], "lamp", 0.0),
        (["apple"], "nothing", 0.0),
        ([], None, 0.0),
    ],
)
def test_inventory_is_scored_as_a_set(expected, answer, score):
    assert score_probe({"type": "inventory", "question": "?", "expected": expected}, answer)["score"] == score


def test_summary_by_type_and_final_cut():
    probes = [
        {"step": 10, "type": "where_is", "score": 1.0},
        {"step": 10, "type": "inventory", "score": 0.5},
        {"step": 20, "type": "where_is", "score": 0.0},
    ]
    summary = summarize_probes(probes)
    assert summary["count"] == 3
    assert summary["mean_score"] == 0.5
    assert summary["by_type"]["where_is"] == {"count": 2, "mean_score": 0.5}
    assert summary["by_type"]["direction"] == {"count": 0, "mean_score": None}
    assert (summary["final_step"], summary["final_mean_score"]) == (20, 0.0)
