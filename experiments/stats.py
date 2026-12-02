"""Estadística de una matriz: media, desviación estándar e IC 95% por bootstrap, por celda y agregada, y
diferencias pareadas entre agentes que jugaron los mismos mundos.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from typing import Any

import numpy as np

from experiments.matrix import MANIFEST_NAME, NON_LLM_AGENTS

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95

# Claves de agrupación: una celda junta las seeds; el agregado junta además desafíos y niveles
CELL_KEYS = ("model", "agent", "command_mode", "challenge", "level")
AGGREGATE_KEYS = ("model", "agent", "command_mode")
WORLD_KEYS = ("challenge", "level", "seed")


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


ABM_METRICS = (
    "abm_rounds_per_decision", "abm_writes_per_decision", "abm_rejected_write_rate", "abm_queries_per_decision",
    "abm_budget_exhausted_rate",
)


def trace_metrics(it: dict) -> dict[str, float | None]:
    """Uso del protocolo según las trazas de las decisiones y los sondeos. None si no hay trazas (random) o si
    la métrica no aplica (calce exacto en free_guided, donde el comando va tal cual con parse_status 'free').
    """
    traces = [e["trace"] for e in it.get("transcript", []) if e.get("role") == "user" and e.get("trace")]
    matched = [t for t in traces if t.get("parse_status") in ("exact", "fuzzy", "unmatched")]
    probe_traces = [p["trace"] for p in it.get("probes") or [] if p.get("trace")]
    return {
        "tool_call_rate": _rate(sum(1 for t in traces if t.get("tool_called")), len(traces)),
        "exact_match_rate": _rate(sum(1 for t in matched if t["parse_status"] == "exact"), len(matched)),
        # Respuestas cortadas por max_tokens (el thinking puede consumirlas antes del tool call)
        "truncated_rate": _rate(sum(1 for t in traces if t.get("finish_reason") == "length"), len(traces)),
        "reasoning_chars_per_decision": (
            sum(t.get("reasoning_chars", 0) for t in traces) / len(traces) if traces else None
        ),
        "probe_tool_call_rate": _rate(sum(1 for t in probe_traces if t.get("tool_called")), len(probe_traces)),
    }


def abm_metrics(agent: dict, decisions: int) -> dict[str, float | None]:
    """Cuánto usó el LLM la memoria del ABM, para distinguir "el ABM no sirve" de "no lo usó". None en otros agentes."""
    if "abm_rounds" not in agent:
        return dict.fromkeys(ABM_METRICS)
    return {
        "abm_rounds_per_decision": _rate(agent["abm_rounds"], decisions),
        "abm_writes_per_decision": _rate(agent["abm_writes"], decisions),
        "abm_rejected_write_rate": _rate(agent["abm_rejected_writes"], agent["abm_writes"]),
        "abm_queries_per_decision": _rate(agent["abm_queries"], decisions),
        "abm_budget_exhausted_rate": _rate(agent["abm_budget_exhausted"], decisions),
    }


def game_metrics(session: dict) -> dict[str, float | None]:
    """Valores de una partida (la única de la sesión de una corrida). None = no aplica (ej. sondeos del random)."""
    it = session["iterations"][0]
    agent = it["agent_metrics"]
    loops = it["metrics"]["loops"]
    invalid = it["metrics"]["invalid_actions"]
    probes = it.get("probe_summary")
    by_type = probes["by_type"] if probes else {}
    api_calls = agent.get("api_calls", 0)
    probe_tokens = agent.get("probe_prompt_tokens", 0) + agent.get("probe_completion_tokens", 0)
    return {
        "won": float(it["won"]),
        "lost": float(it["lost"]),
        "steps": float(it["steps"]),
        # Pasos solo de las partidas ganadas (eficiencia): en una derrota temprana "menos pasos" no es mejor
        "steps_won": float(it["steps"]) if it["won"] else None,
        "score_norm": it["score"] / it["max_score"] if it["max_score"] else None,
        "rooms_discovered": float(it["rooms_discovered"]),
        "rooms_ratio": _rate(it["rooms_discovered"], it.get("total_rooms", 0)),
        "probe_mean": probes["mean_score"] if probes else None,
        "probe_final": probes["final_mean_score"] if probes else None,
        "probe_where_is": by_type.get("where_is", {}).get("mean_score"),
        "probe_direction": by_type.get("direction", {}).get("mean_score"),
        "probe_inventory": by_type.get("inventory", {}).get("mean_score"),
        "loop_flag": float(loops["loop_flag"]),
        "max_room_visits": float(loops["max_room_visits"]),
        "repeated_actions": float(loops["repeated_actions"]),
        "repeated_action_rate": _rate(loops["repeated_actions"], it["steps"]),
        "outside_admissible_rate": invalid["outside_admissible_rate"],
        "env_rejection_rate": invalid["env_rejection_rate"],
        "prompt_tokens": float(agent.get("prompt_tokens", 0)),
        "completion_tokens": float(agent.get("completion_tokens", 0)),
        "probe_tokens": float(probe_tokens),
        # Solo el RAG usa embeddings: para los demás no aplica
        "embedding_tokens": float(agent["embedding_tokens"]) if "embedding_tokens" in agent else None,
        # Por decisión o pregunta: comparables entre partidas de distinto largo (las derrotas tempranas son cortas)
        "prompt_tokens_per_decision": _rate(agent.get("prompt_tokens", 0), api_calls),
        "completion_tokens_per_decision": _rate(agent.get("completion_tokens", 0), api_calls),
        "probe_tokens_per_question": _rate(probe_tokens, agent.get("probe_calls", 0)),
        "embedding_tokens_per_decision": (
            _rate(agent["embedding_tokens"], api_calls) if "embedding_tokens" in agent else None
        ),
        "decision_latency_ms": agent["total_latency_ms"] / api_calls if api_calls else None,
        **trace_metrics(it),
        **abm_metrics(agent, api_calls),
    }


# Métricas de game_metrics, en el orden en que se reportan
METRICS = (
    "won", "lost", "steps", "steps_won", "score_norm", "rooms_discovered", "rooms_ratio", "probe_mean", "probe_final",
    "probe_where_is", "probe_direction", "probe_inventory", "loop_flag", "max_room_visits", "repeated_actions",
    "repeated_action_rate", "outside_admissible_rate", "env_rejection_rate", "prompt_tokens", "completion_tokens",
    "probe_tokens", "embedding_tokens", "prompt_tokens_per_decision", "completion_tokens_per_decision",
    "probe_tokens_per_question", "embedding_tokens_per_decision", "decision_latency_ms", "tool_call_rate",
    "exact_match_rate", "truncated_rate", "reasoning_chars_per_decision", "probe_tool_call_rate", *ABM_METRICS,
)


def describe(values: list[float], seed: int = BOOTSTRAP_SEED, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """n, media, desviación estándar muestral e IC 95% percentil por bootstrap de la media (sin IC si n < 2)."""
    data = np.asarray(values, dtype=float)
    n = len(data)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    result: dict[str, Any] = {"n": n, "mean": float(data.mean()), "std": None, "ci_low": None, "ci_high": None}
    if n >= 2:
        result["std"] = float(data.std(ddof=1))
        rng = np.random.default_rng(seed)
        means = data[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
        alpha = (1 - CONFIDENCE) / 2
        result["ci_low"], result["ci_high"] = (float(q) for q in np.quantile(means, [alpha, 1 - alpha]))
    return result


def load_rows(matrix_dir: str) -> tuple[dict, list[dict]]:
    """Manifest y una fila por corrida 'completado' (claves de la corrida + métricas de su partida)."""
    with open(os.path.join(matrix_dir, MANIFEST_NAME), encoding="utf-8") as f:
        manifest = json.load(f)
    rows = []
    for run in manifest["runs"]:
        if run["status"] != "completado":
            continue
        with open(os.path.join(matrix_dir, f"{run['run_id']}.json"), encoding="utf-8") as f:
            session = json.load(f)
        rows.append({**{k: run[k] for k in ("run_id", "agent", "command_mode", "challenge", "level", "seed")},
                     "model": run["model"], **game_metrics(session)})
    return manifest, rows


def _group_stats(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group_key, members in groups.items():
        stats = {}
        for metric in METRICS:
            values = [m[metric] for m in members if m[metric] is not None]
            if values:
                stats[metric] = describe(values)
        result.append({**dict(zip(keys, group_key)), "n_games": len(members), "metrics": stats})
    return result


def _comparison_groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Filas por (modelo, modo). Los agentes sin LLM (random, sin modelo y solo en admissible) entran como
    referencia en todos los grupos admissible de cada modelo.
    """
    models = sorted({r["model"] for r in rows if r["model"] is not None})
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["agent"] in NON_LLM_AGENTS:
            for model in models:
                groups[(model, row["command_mode"])].append(row)
        else:
            groups[(row["model"], row["command_mode"])].append(row)
    return groups


def _paired_stats(rows: list[dict], agent_order: list[str], by_cell: bool) -> list[dict]:
    """Diferencias pareadas (agente B − agente A) sobre los mismos mundos, por (modelo, modo) y, si `by_cell`,
    también por (desafío, nivel). Solo se usan los mundos que ambos agentes completaron.
    """
    result = []
    for (model, mode), members in sorted(_comparison_groups(rows).items(), key=lambda kv: str(kv[0])):
        scopes: dict[tuple, list[dict]] = defaultdict(list)
        for row in members:
            scopes[(row["challenge"], row["level"]) if by_cell else ()].append(row)
        for scope, scoped in scopes.items():
            by_agent: dict[str, dict[tuple, dict]] = defaultdict(dict)
            for row in scoped:
                by_agent[row["agent"]][tuple(row[k] for k in WORLD_KEYS)] = row
            agents = [a for a in agent_order if a in by_agent]
            for agent_a, agent_b in combinations(agents, 2):
                worlds = sorted(set(by_agent[agent_a]) & set(by_agent[agent_b]), key=str)
                stats = {}
                for metric in METRICS:
                    diffs = [
                        by_agent[agent_b][w][metric] - by_agent[agent_a][w][metric]
                        for w in worlds
                        if by_agent[agent_a][w][metric] is not None and by_agent[agent_b][w][metric] is not None
                    ]
                    if diffs:
                        stats[metric] = describe(diffs)
                entry = {"model": model, "command_mode": mode, "agent_a": agent_a, "agent_b": agent_b,
                         "n_worlds": len(worlds), "difference": "agent_b - agent_a", "metrics": stats}
                if by_cell:
                    entry.update(challenge=scope[0], level=scope[1])
                result.append(entry)
    return result


def compute_stats(matrix_dir: str) -> dict:
    manifest, rows = load_rows(matrix_dir)
    status_counts: dict[str, int] = defaultdict(int)
    for run in manifest["runs"]:
        status_counts[run["status"]] += 1
    agent_order = list(manifest["config"]["matrix"]["agents"])
    return {
        "matrix_id": manifest["matrix_id"],
        "generated": datetime.now().isoformat(),
        "runs_total": len(manifest["runs"]),
        "runs_used": len(rows),
        # Solo se usan las corridas 'completado'; si hay otras, la matriz está incompleta
        "runs_by_status": dict(status_counts),
        "complete": len(rows) == len(manifest["runs"]),
        "bootstrap": {"method": "percentile", "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                      "confidence": CONFIDENCE},
        "metrics": list(METRICS),
        "cells": _group_stats(rows, CELL_KEYS),
        "aggregates": _group_stats(rows, AGGREGATE_KEYS),
        "paired_cells": _paired_stats(rows, agent_order, by_cell=True),
        "paired_aggregates": _paired_stats(rows, agent_order, by_cell=False),
    }


def _csv_rows(stats: dict) -> list[dict]:
    rows = []
    sections = [("cell", "cells"), ("aggregate", "aggregates"), ("paired_cell", "paired_cells"),
                ("paired_aggregate", "paired_aggregates")]
    for kind, section in sections:
        for group in stats[section]:
            keys = {k: group.get(k) for k in ("model", "agent", "agent_a", "agent_b", "command_mode", "challenge", "level")}
            for metric, values in group["metrics"].items():
                rows.append({"kind": kind, **keys, "metric": metric, **values})
    return rows


def write_stats(matrix_dir: str) -> dict:
    """Calcula las estadísticas de la matriz y escribe stats.json y stats.csv en su carpeta."""
    stats = compute_stats(matrix_dir)
    with open(os.path.join(matrix_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    fields = ["kind", "model", "agent", "agent_a", "agent_b", "command_mode", "challenge", "level", "metric",
              "n", "mean", "std", "ci_low", "ci_high"]
    with open(os.path.join(matrix_dir, "stats.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(_csv_rows(stats))
    return stats
