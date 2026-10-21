import pytest

from experiments.metrics import episode_metrics, invalid_action_metrics, is_rejection, loop_metrics, room_visits


def test_room_visits_count_entries_not_steps():
    # Quedarse en la sala (examine) no suma visitas; volver a ella sí
    assert room_visits(["attic", "attic", "kitchen", "attic", "attic"]) == {"attic": 2, "kitchen": 1}


def test_loop_flag_uses_the_threshold():
    rooms = ["a", "b"] * 10 + ["a"]
    actions = ["go east", "go west"] * 10
    metrics = loop_metrics(rooms, actions, threshold=10)
    assert metrics["max_room_visits"] == 11
    assert metrics["loop_flag"] is True
    assert loop_metrics(rooms[:9], actions[:8], threshold=10)["loop_flag"] is False


def test_repeated_actions_in_the_same_room():
    rooms = ["attic", "attic", "attic", "attic", "kitchen"]
    actions = ["examine cabinet", "Examine cabinet", "look", "go east"]
    metrics = loop_metrics(rooms, actions)
    assert metrics["repeated_actions"] == 1
    assert metrics["most_repeated_action"] == {"room": "attic", "action": "examine cabinet", "count": 2}
    assert loop_metrics(["a", "b"], ["go east"])["most_repeated_action"] is None


@pytest.mark.parametrize(
    "feedback",
    [
        "I beg your pardon?",
        "That's not a verb I recognise.",
        "You can't see any such thing.",
        "You can't go that way.",
        "(the stand)\nThat's fixed in place.",
        "It isn't something you can open.",
        "You'll have to say which compass direction to go in.",
    ],
)
def test_textworld_rejections_are_detected(feedback):
    assert is_rejection(feedback)


@pytest.mark.parametrize(
    "feedback",
    [
        "-= Cookery =-\nYou arrive in a cookery. You're not going to believe this, but you can't miss the stand.",
        "You are carrying nothing.",
        "The stand is solidly built.",
    ],
)
def test_normal_feedback_is_not_a_rejection(feedback):
    assert not is_rejection(feedback)


def test_invalid_actions_are_measured_separately():
    metrics = invalid_action_metrics([True, False, False, True], ["ok", "I beg your pardon?", "ok", "ok"])
    assert metrics == {
        "steps": 4,
        "outside_admissible": 2,
        "outside_admissible_rate": 0.5,
        "env_rejections": 1,
        "env_rejection_rate": 0.25,
    }


def test_episode_metrics_from_a_transcript():
    transcript = [
        {"role": "agent", "text": "-= Attic =-"},
        {"role": "user", "text": "fly", "in_admissible": False},
        {"role": "agent", "text": "That's not a verb I recognise."},
        {"role": "user", "text": "go east", "in_admissible": True},
        {"role": "agent", "text": "-= Kitchen =-"},
    ]
    metrics = episode_metrics(transcript, ["attic", "attic", "kitchen"])
    assert metrics["invalid_actions"]["outside_admissible"] == 1
    assert metrics["invalid_actions"]["env_rejections"] == 1
    assert metrics["loops"]["room_visits"] == {"attic": 1, "kitchen": 1}
