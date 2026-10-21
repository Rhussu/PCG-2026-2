import re

import pytest

from reports.html import fmt, pct
from reports.run_page import render_iteration_page
from reports.svg import crossings, line_chart, map_svg, nice_ticks


def test_fmt_spanish_numbers():
    assert fmt(None) == "—"
    assert fmt(1234) == "1.234"
    assert fmt(1232.727) == "1.232,73"
    assert fmt(0.5) == "0,50"
    assert fmt(54240) == "54,2K"
    assert pct(0.89) == "89 %"
    assert pct(None) == "—"


def test_nice_ticks_cover_the_maximum():
    assert nice_ticks(1) == [0, 0.25, 0.5, 0.75, 1.0]
    ticks = nice_ticks(1780)
    assert ticks[0] == 0 and ticks[-1] >= 1780
    assert nice_ticks(0) == [0.0, 1.0]


def test_crossings_count_room_changes_without_order():
    counts = crossings(["a", "b", "b", "a", "c", "a"])
    assert counts[frozenset(("a", "b"))] == 2
    assert counts[frozenset(("a", "c"))] == 2


def test_line_chart_breaks_on_missing_values():
    svg = line_chart([("x", [(1, 1.0), (2, None), (3, 2.0), (4, 3.0)])])
    # Dos tramos: el primero tiene un solo punto (sin línea) y el segundo, dos
    assert svg.count("<polyline") == 1
    assert line_chart([("x", [(1, None)])]).startswith("<p")


SNAPSHOT = {
    "grid_coords": {"kitchen": [0, 0], "hall": [1, 0], "attic": [1, -1]},
    "connections": [
        {"r1": "hall", "r2": "kitchen", "is_door": True, "door_name": "door", "door_state": "closed"},
        {"r1": "attic", "r2": "hall", "is_door": False},
    ],
    "visited_rooms": ["kitchen", "hall"],
}


def test_map_marks_unvisited_rooms_and_trajectory():
    svg = map_svg(SNAPSHOT, ["kitchen", "hall", "kitchen"], {"kitchen": 2, "hall": 1})
    assert "no visitada" in svg  # attic
    assert "kitchen ↔ hall: 2 cruce(s)" in svg or "hall ↔ kitchen: 2 cruce(s)" in svg
    assert "Puerta door (closed)" in svg
    assert map_svg({}, [], {}).startswith("<p")


def make_session(agent_type: str = "classic_memory") -> dict:
    llm = agent_type != "random"

    def action(step: int, text: str, in_admissible: bool = True, **trace) -> dict:
        entry = {"role": "user", "text": text, "in_admissible": in_admissible}
        if llm:
            entry["trace"] = {"step": step, "tool_called": True, "parse_status": "exact", "finish_reason": "tool_calls",
                              "prompt_tokens": 100 * step, "completion_tokens": 20, "decision_latency_ms": 1500.0,
                              "reasoning_chars": 300, **trace}
        return entry

    transcript = [
        {"role": "agent", "text": "-= Kitchen =- <script>alert(1)</script>"},
        action(1, "go east"),
        {"role": "agent", "text": "-= Hall =-"},
        action(2, "dance", in_admissible=False, tool_called=False, finish_reason="length"),
        {"role": "agent", "text": "That's not a verb I recognise."},
    ]
    probes = None
    if llm:
        probes = [{"step": 2, "type": "where_is", "question": "Where is the key?", "expected": "hall",
                   "answer": "kitchen", "correct": False, "score": 0.0, "trace": {"tool_called": True}}]
    return {
        "agent_type": agent_type, "agent_name": "Agente de prueba", "mode": "challenge",
        "world_config": {"challenge_type": "tw-treasure_hunter", "level": 3},
        "agent_effective_config": {"llm_model": "m", "command_mode": "admissible"},
        "iterations": [{
            "iteration": 1, "game_seed": 7, "status": "Límite de pasos", "complete": True, "won": False, "lost": False,
            "steps": 2, "max_steps": 2, "score": 0, "max_score": 1, "duration": 3.2, "rooms_discovered": 2,
            "total_rooms": 3, "room_trajectory": ["kitchen", "hall", "hall"],
            "metrics": {
                "loops": {"room_visits": {"kitchen": 1, "hall": 1}, "max_room_visits": 1, "loop_threshold": 10,
                          "loop_flag": False, "repeated_actions": 0, "most_repeated_action": None},
                "invalid_actions": {"outside_admissible_rate": 0.5, "env_rejection_rate": 0.5},
            },
            "probes": probes,
            "probe_summary": {"count": 1, "mean_score": 0.0, "final_mean_score": 0.0,
                              "by_type": {"where_is": {"count": 1, "mean_score": 0.0}}} if llm else None,
            "agent_metrics": {"prompt_tokens": 300, "completion_tokens": 40, "total_latency_ms": 3000.0,
                              "api_calls": 2} if llm else {"total_latency_ms": 0.0, "api_calls": 0},
            "transcript": transcript,
            "map_snapshot": SNAPSHOT,
        }],
    }


def test_run_page_llm_agent():
    html = render_iteration_page(make_session(), back_href="index.html")
    assert html.startswith("<!doctype html>")
    # Autocontenido: sin scripts ni recursos externos, y el texto del juego escapado
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert not re.search(r'(src|href)="https?://', html)
    assert 'href="index.html"' in html
    for text in ("Paso 2", "fuera de la lista", "rechazada por el entorno", "sin tool call", "respuesta cortada",
                 "Sondeo tras el paso 2", "Tokens de prompt por paso", "Sondeos por corte", "m · admissible"):
        assert text in html
    # El sondeo del paso 2 va después de su observación resultante
    assert html.index("That&#x27;s not a verb") < html.index("Sondeo tras el paso 2")


def test_run_page_random_agent_has_no_traces():
    html = render_iteration_page(make_session("random"))
    assert "Sin trazas" in html
    assert "sin LLM" in html
    assert "Sondeo tras" not in html
