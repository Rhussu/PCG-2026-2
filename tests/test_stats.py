import csv
import json
import os

import pytest

from experiments.stats import compute_stats, describe, game_metrics, write_stats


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


def session(won: bool, steps: int, probe_mean: float | None) -> dict:
    """Sesión mínima de una corrida, con los campos que lee game_metrics."""
    probes = None
    if probe_mean is not None:
        probes = {"mean_score": probe_mean, "final_mean_score": probe_mean, "by_type": {}}
    return {"iterations": [{
        "won": won, "lost": not won, "steps": steps, "score": int(won), "max_score": 1, "rooms_discovered": 3,
        "metrics": {
            "loops": {"loop_flag": False, "max_room_visits": 2, "repeated_actions": 0},
            "invalid_actions": {"outside_admissible_rate": 0.0, "env_rejection_rate": 0.1},
        },
        "probe_summary": probes,
        "agent_metrics": {"prompt_tokens": 100, "completion_tokens": 10, "total_latency_ms": 500.0, "api_calls": steps},
    }]}


@pytest.fixture
def matrix_dir(tmp_path):
    """Matriz sintética: random y classic en 3 seeds de treasure L1 con el modelo m; una corrida quedó en error."""
    runs, sessions = [], {}
    for seed in (1, 2, 3):
        for model, agent, won, probe in ((None, "random", False, None), ("m", "classic_memory", True, 0.5 + seed / 10)):
            run_id = f"{model or 'none'}__{agent}__admissible__treasure_hunter_L1_s{seed}"
            status = "error" if (agent == "classic_memory" and seed == 3) else "completado"
            runs.append({"run_id": run_id, "model": model, "agent": agent, "command_mode": "admissible",
                         "challenge": "tw-treasure_hunter", "level": 1, "seed": seed, "status": status})
            sessions[run_id] = session(won, 10 if won else 20, probe)
    manifest = {"matrix_id": "test", "config": {"matrix": {"agents": ["random", "classic_memory"]}}, "runs": runs}
    with open(tmp_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    for run_id, data in sessions.items():
        with open(tmp_path / f"{run_id}.json", "w", encoding="utf-8") as f:
            json.dump(data, f)
    return str(tmp_path)


def test_only_completed_runs_are_used(matrix_dir):
    stats = compute_stats(matrix_dir)
    assert (stats["runs_used"], stats["runs_total"], stats["complete"]) == (5, 6, False)
    assert stats["runs_by_status"] == {"completado": 5, "error": 1}


def test_cells_and_aggregates(matrix_dir):
    stats = compute_stats(matrix_dir)
    classic = next(c for c in stats["cells"] if c["agent"] == "classic_memory")
    assert classic["n_games"] == 2
    assert classic["metrics"]["won"]["mean"] == 1.0
    assert classic["metrics"]["steps_won"]["mean"] == 10.0
    assert classic["metrics"]["probe_mean"]["mean"] == pytest.approx(0.65)
    random_cell = next(c for c in stats["cells"] if c["agent"] == "random")
    # Random no se sondea: la métrica no aparece en vez de contarse como 0
    assert "probe_mean" not in random_cell["metrics"]
    assert {(a["model"], a["agent"]) for a in stats["aggregates"]} == {(None, "random"), ("m", "classic_memory")}


def test_paired_differences_use_shared_worlds_and_random_as_reference(matrix_dir):
    stats = compute_stats(matrix_dir)
    (pair,) = stats["paired_aggregates"]
    assert (pair["model"], pair["agent_a"], pair["agent_b"]) == ("m", "random", "classic_memory")
    # El mundo de la seed 3 no cuenta: classic no lo completó
    assert pair["n_worlds"] == 2
    assert pair["metrics"]["won"]["mean"] == 1.0
    assert pair["metrics"]["steps"]["mean"] == -10.0
    assert pair["metrics"]["lost"]["mean"] == -1.0
    # Random nunca gana: no hay mundos ganados por ambos para comparar la eficiencia
    assert "steps_won" not in pair["metrics"]
    assert "probe_mean" not in pair["metrics"]
    assert stats["paired_cells"][0]["level"] == 1


def decision(parse_status: str, tool_called: bool = True, finish_reason: str = "tool_calls", chars: int = 0) -> dict:
    return {"role": "user", "text": "go north", "trace": {
        "tool_called": tool_called, "parse_status": parse_status, "finish_reason": finish_reason,
        "reasoning_chars": chars}}


def test_per_decision_and_trace_metrics():
    data = session(True, 4, 1.0)
    it = data["iterations"][0]
    it.update(total_rooms=6, transcript=[
        {"role": "agent", "text": "obs"}, decision("exact", chars=100), decision("fuzzy", tool_called=False),
        decision("exact", finish_reason="length", chars=300), decision("unmatched"),
    ], probes=[{"trace": {"tool_called": True}}, {"trace": {"tool_called": False}}])
    it["metrics"]["loops"]["repeated_actions"] = 1
    it["agent_metrics"].update(probe_prompt_tokens=30, probe_completion_tokens=10, probe_calls=2)
    metrics = game_metrics(data)
    assert metrics["rooms_ratio"] == 0.5
    assert metrics["repeated_action_rate"] == 0.25
    assert (metrics["prompt_tokens_per_decision"], metrics["completion_tokens_per_decision"]) == (25.0, 2.5)
    assert metrics["probe_tokens_per_question"] == 20.0
    assert metrics["embedding_tokens_per_decision"] is None
    assert metrics["tool_call_rate"] == 0.75
    assert metrics["exact_match_rate"] == 0.5
    assert metrics["truncated_rate"] == 0.25
    assert metrics["reasoning_chars_per_decision"] == 100.0
    assert metrics["probe_tool_call_rate"] == 0.5


def test_trace_metrics_not_applicable():
    # Random: sin trazas ni llamadas al LLM
    random_game = session(False, 5, None)
    random_game["iterations"][0]["agent_metrics"] = {"total_latency_ms": 0.0, "api_calls": 0}
    metrics = game_metrics(random_game)
    for key in ("tool_call_rate", "exact_match_rate", "truncated_rate", "reasoning_chars_per_decision",
                "probe_tool_call_rate", "prompt_tokens_per_decision", "probe_tokens_per_question"):
        assert metrics[key] is None
    # free_guided: el comando va tal cual, no hay calce exacto que medir
    free = session(True, 2, 1.0)
    free["iterations"][0]["transcript"] = [decision("free"), decision("free")]
    metrics = game_metrics(free)
    assert metrics["exact_match_rate"] is None
    assert metrics["tool_call_rate"] == 1.0


def test_write_stats_creates_json_and_csv(matrix_dir):
    write_stats(matrix_dir)
    with open(os.path.join(matrix_dir, "stats.json"), encoding="utf-8") as f:
        assert json.load(f)["matrix_id"] == "test"
    with open(os.path.join(matrix_dir, "stats.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["kind"] for r in rows} == {"cell", "aggregate", "paired_cell", "paired_aggregate"}
    won = next(r for r in rows if r["kind"] == "paired_aggregate" and r["metric"] == "won")
    assert float(won["mean"]) == 1.0
