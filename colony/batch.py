"""Lote de partidas en la colonia: varios agentes en las mismas semillas, para comparar en pares.

    python main.py colony-batch --agents classic_memory,sim_snapshot,sim_oracle --seeds 0-9 \\
        -l 1K --llm ollama --model qwen3.5:4b
    python main.py colony-batch --resume test_results/colony_batch_<id>

Deja `test_results/colony_batch_<id>/` con `batch.json` (configuración y estado de cada partida), una carpeta por
partida (`<agente>_s<semilla>/` con `session.json` y `truth.jsonl`) y `summary.json` (por agente y diferencias
pareadas con IC 95 % bootstrap). Las métricas principales (`PAIRED_METRICS`) son las horas-reserva en 0 y las horas
hasta entregar: en las dos, menos es mejor. Las partidas se juegan de a una, por semilla y luego por agente; al reanudar se
saltan las `completado`.
"""
from __future__ import annotations

import argparse
import itertools
import json
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from colony.calibration import parse_seeds
from colony.cli import DEFAULTS, RESULTS_DIR, new_session_id, play_one, save_json
from colony.config import level_name
from colony.env import ColonyEnv
from colony.outcome import describe_outcome, reserve_labels
from experiments.stats import describe

MAX_CONSECUTIVE_ERRORS = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py colony-batch", description="Lote de partidas en la colonia.")
    parser.add_argument("--resume", help="Carpeta de un lote para seguirlo.")
    parser.add_argument("--agents", default="classic_memory,sim_snapshot,sim_oracle")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("-l", "--level", help="Nivel del mundo: 1K, 1I, 2K, 2I, 3 o 4 (por defecto, el primero).")
    parser.add_argument("-w", "--world", help="Archivo de mundo (worlds/...yaml; por defecto Colonia Ares).")
    parser.add_argument("--llm", help="Perfil de LLM de llm_profiles.json.")
    parser.add_argument("--model", help="Modelo, si es distinto del que trae el perfil.")
    parser.add_argument("--max-steps", type=int, default=150)  # Paso a paso: ~60 en Level 1K
    parser.add_argument("--probe-every", type=int, default=10)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("-o", "--output", help="Carpeta del lote (por defecto test_results/colony_batch_<id>).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Imprimir cada paso.")
    return parser


def run_id(agent: str, seed: int) -> str:
    return f"{agent}_s{seed}"


def new_batch(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    batch_id = new_session_id()
    out_dir = Path(args.output) if args.output else RESULTS_DIR / f"colony_batch_{batch_id}"
    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    seeds = parse_seeds(args.seeds)
    agent_config: dict[str, Any] = {"environment": "colony"}
    if args.llm:
        agent_config["llm_profile"] = args.llm
    if args.model:
        agent_config["llm_model"] = args.model
    manifest = {
        "batch_id": batch_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {**DEFAULTS, "level": ColonyEnv(args.level, world=args.world).level, "world": args.world,
                     "max_steps": args.max_steps,
                     "probe_every": args.probe_every, "horizon": args.horizon},
        "agent_config": agent_config,
        "agents": agents,
        "seeds": seeds,
        "runs": {run_id(a, s): {"agent": a, "seed": s, "status": "pendiente"}
                 for s, a in itertools.product(seeds, agents)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "batch.json", manifest)
    return out_dir, manifest


# ---------------------------------------------------------------------- resumen

def run_metrics(session: dict[str, Any]) -> dict[str, Any]:
    """Métricas de una partida a partir de su session.json."""
    result = session["result"] or {}
    decisions = [e for e in session["transcript"] if e["role"] == "user"]
    traces = [e.get("trace") or {} for e in decisions]
    llm = bool(traces) and any(traces)
    probes = session.get("probe_summary") or {}
    latencies = [t["decision_latency_ms"] for t in traces if t.get("decision_latency_ms") is not None]
    metrics = session.get("agent_metrics") or {}
    return {
        "reserve_hours_at_zero": result.get("reserve_hours_at_zero"),
        "hours_any_at_zero": result.get("hours_any_at_zero"),
        "delivery_hours": result.get("delivery_hours"),
        "pickup_hours": result.get("pickup_hours"),
        "delivered": float(result["delivered"]) if "delivered" in result else None,
        "ran_out": float(result.get("status") == "max_steps"),
        "ticks": result.get("ticks"),
        "horizon": result.get("horizon"),
        "steps": result.get("steps"),
        "invalid_actions": result.get("invalid_actions"),
        "empty_actions": sum(1 for e in decisions if not (e.get("text") or "").strip()),
        "tool_call_rate": (sum(1 for t in traces if t.get("tool_called")) / len(traces)) if llm else None,
        "decision_latency_s": (sum(latencies) / len(latencies) / 1000.0) if latencies else None,
        "probe_mean": probes.get("mean_score"),
        "probe_discriminative": probes.get("discriminative_mean_score"),
        "sim_queries": metrics.get("sim_queries"),
    }


PAIRED_METRICS = ("reserve_hours_at_zero", "delivery_hours")  # Menos es mejor
SUMMARY_METRICS = (*PAIRED_METRICS, "hours_any_at_zero", "delivered", "pickup_hours", "ran_out", "ticks", "steps", "invalid_actions",
                   "empty_actions", "tool_call_rate", "decision_latency_s", "probe_mean", "probe_discriminative",
                   "sim_queries")


def summarize(out_dir: Path) -> dict[str, Any]:
    manifest = json.loads((out_dir / "batch.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in manifest["agents"]}
    for rid, run in manifest["runs"].items():
        path = out_dir / rid / "session.json"
        if run["status"] == "completado" and path.exists():
            rows[run["agent"]][run["seed"]] = run_metrics(json.loads(path.read_text(encoding="utf-8")))
    agents = {}
    for agent, by_seed in rows.items():
        agents[agent] = {"n": len(by_seed)}
        for metric in SUMMARY_METRICS:
            values = [r[metric] for r in by_seed.values() if r.get(metric) is not None]
            agents[agent][metric] = describe(values) if values else None
        agents[agent]["by_seed"] = {seed: {m: r[m] for m in PAIRED_METRICS if r.get(m) is not None}
                                    for seed, r in sorted(by_seed.items())}
    paired = {}
    for a, b in itertools.combinations(manifest["agents"], 2):
        seeds = sorted(set(rows[a]) & set(rows[b]))
        for metric in PAIRED_METRICS:
            diffs = [rows[b][s][metric] - rows[a][s][metric] for s in seeds
                     if rows[a][s].get(metric) is not None and rows[b][s].get(metric) is not None]
            if diffs:
                paired[f"{b} - {a}"] = paired.get(f"{b} - {a}", {})
                paired[f"{b} - {a}"][metric] = {**describe(diffs), "seeds": seeds}
    summary = {
        "batch_id": manifest["batch_id"],
        "settings": manifest["settings"],
        "agent_config": manifest["agent_config"],
        "runs_by_status": {s: sum(1 for r in manifest["runs"].values() if r["status"] == s)
                           for s in {r["status"] for r in manifest["runs"].values()}},
        "agents": agents,
        "paired": paired,
    }
    save_json(out_dir / "summary.json", summary)
    return summary


PAIRED_LABELS = {"reserve_hours_at_zero": "horas-reserva en 0", "delivery_hours": "horas hasta entregar"}


def print_summary(summary: dict[str, Any]) -> None:
    settings = summary["settings"]
    where = f"{settings.get('world') or 'Colonia Ares'} · {level_name(settings.get('level'))}"
    print(f"[lote] {where} · {summary['runs_by_status']}")
    for agent, stats in summary["agents"].items():
        def mean(metric: str) -> str:
            s = stats.get(metric)
            return "—" if not s else f"{s['mean']:.2f}"
        main = " ".join(f"{label} {mean(metric)}" for metric, label in PAIRED_LABELS.items() if stats.get(metric))
        print(f"  {agent:15s} n={stats['n']:2d} {main} sin decisiones {mean('ran_out')} "
              f"tool call {mean('tool_call_rate')} vacías {mean('empty_actions')} lat {mean('decision_latency_s')} s "
              f"sondeos {mean('probe_mean')} (discr. {mean('probe_discriminative')})")
    for pair, metrics in summary["paired"].items():
        parts = []
        for metric, label in PAIRED_LABELS.items():
            d = metrics.get(metric)
            if d:
                low, high = (f"{v:+.2f}" if v is not None else "—" for v in (d["ci_low"], d["ci_high"]))
                parts.append(f"Δ{label} {d['mean']:+.2f} IC95 [{low}, {high}] (n={d['n']})")
        if parts:
            print(f"  {pair:32s} " + " · ".join(parts))


# ---------------------------------------------------------------------- correr

def run(argv: list[str]) -> int:
    from agente.llm_base import LLMCallError

    args = build_parser().parse_args(argv)
    if args.resume:
        out_dir = Path(args.resume)
        manifest = json.loads((out_dir / "batch.json").read_text(encoding="utf-8"))
        if "mission" in manifest["settings"]:
            print("[ERROR] Este lote es del formato anterior (misión y nivel numérico, con ganar o perder): no se "
                  "puede reanudar con los niveles nuevos. Empieza un lote nuevo con -l.", file=sys.stderr)
            return 2
    else:
        out_dir, manifest = new_batch(args)

    def _cancel(signum, frame):
        raise KeyboardInterrupt
    for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _cancel)

    pending = [rid for rid, r in manifest["runs"].items() if r["status"] != "completado"]
    print(f"[lote] {out_dir} · {len(pending)} partidas por jugar de {len(manifest['runs'])}")
    errors = 0
    for rid in pending:
        run_info = manifest["runs"][rid]
        settings = {**manifest["settings"], "seed": run_info["seed"]}
        run_info["status"] = "en_curso"
        save_json(out_dir / "batch.json", manifest)
        try:
            data = play_one(settings, run_info["agent"], dict(manifest["agent_config"]), out_dir / rid,
                            quiet=not args.verbose)
        except KeyboardInterrupt:
            run_info["status"] = "cancelado"
            save_json(out_dir / "batch.json", manifest)
            print("\n[!] Lote cancelado; se reanuda con --resume.")
            summarize(out_dir)
            return 130
        except Exception as exc:  # noqa: BLE001 - se registra y se sigue (como la matriz)
            run_info.update(status="error", error=f"{type(exc).__name__}: {exc}")
            save_json(out_dir / "batch.json", manifest)
            print(f"  {rid}: ERROR {exc}", file=sys.stderr)
            errors += 1
            if isinstance(exc, LLMCallError) and errors >= MAX_CONSECUTIVE_ERRORS:
                print("[lote] Demasiados errores seguidos del LLM; se detiene.", file=sys.stderr)
                summarize(out_dir)
                return 1
            continue
        errors = 0
        run_info["status"] = "completado"
        save_json(out_dir / "batch.json", manifest)
        m = run_metrics(data)
        outcome = describe_outcome(data["result"], reserve_labels(data))
        print(f"  {rid:22s} {data['result']['status']}{' · ' + outcome if outcome else ''} "
              f"ticks {m['ticks']:>3}/{m['horizon']} "
              f"decisiones {m['steps']:>3} vacías {m['empty_actions']} "
              f"lat {m['decision_latency_s'] or 0:.1f} s sondeos {m['probe_mean']}", flush=True)
    print_summary(summarize(out_dir))
    return 0
