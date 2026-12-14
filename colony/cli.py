"""`main.py colony`: una partida en la colonia con un agente registrado en `agente.AGENTS`.

    python main.py colony -l 1I -s 7 -a random --probe-every 5
    python main.py colony --world worlds/mi_colonia.yaml -l 2K -s 3 -a random    # otro mundo (y uno de sus niveles)

El nivel (`-l 1K`, `1I`, `2K`, `2I`, `3`, `4`; ver `worlds/ares.yaml`) dice qué partes del mundo funcionan y cuál es
la misión.

Deja `test_results/colony_<id>/` con `session.json` (transcript, trazas, sondeos y métricas) y `truth.jsonl`
(estado verdadero en cada tick; lo usa el replay de la visualización).
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from agente import AGENTS, create_agent
from colony.env import ColonyEnv
from colony.episode import ColonyEpisode
from colony.config import WorldConfigError, level_name
from colony.outcome import describe_outcome, reserve_labels
from colony.probes import summarize_probes

DEFAULTS = {"level": None, "seed": 0, "max_steps": 150, "probe_every": 0, "horizon": None, "world": None}
RESULTS_DIR = Path("test_results")


def new_session_id() -> str:
    return f"{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py colony", description="Una partida en la Colonia Ares.")
    parser.add_argument("-l", "--level", help="Nivel del mundo: 1K, 1I, 2K, 2I, 3 o 4 (define la misión; por "
                                                "defecto, el primero del mundo).")
    parser.add_argument("-w", "--world", help="Archivo de mundo (worlds/...yaml; por defecto Colonia Ares).")
    parser.add_argument("-s", "--seed", type=int)
    parser.add_argument("-a", "--agent", default="random", choices=list(AGENTS),
                        help="Agente registrado en agente.AGENTS (por defecto, random).")
    parser.add_argument("--max-steps", type=int, help="Tope de decisiones (además del horizonte en ticks).")
    parser.add_argument("--probe-every", type=int, help="Sondear la memoria cada N decisiones (0 = nunca).")
    parser.add_argument("--horizon", type=int, help="Horizonte en ticks (por defecto, el de la misión).")
    parser.add_argument("-o", "--output", help="Carpeta de resultados (por defecto test_results/colony_<id>).")
    parser.add_argument("-q", "--quiet", action="store_true", help="No imprimir cada paso.")
    return parser


def load_settings(args: argparse.Namespace) -> dict[str, Any]:
    given = {key: getattr(args, key) for key in DEFAULTS}
    return {**DEFAULTS, **{key: value for key, value in given.items() if value is not None}}


def save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def session_data(session_id: str, status: str, settings: dict[str, Any], env: ColonyEnv,
                 episode: ColonyEpisode, agent) -> dict[str, Any]:
    data: dict[str, Any] = {
        "session_id": session_id,
        "status": status,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "name": "colony",
            "world": settings.get("world"),
            "mission": env.mission_id,
            "level": env.level,
            "level_title": getattr(env, "level_title", ""),
            "seed": settings["seed"],
            "horizon": getattr(env, "horizon", None),
            "max_steps": settings["max_steps"],
            "probe_every": settings["probe_every"],
            "objective": getattr(env, "objective", None),
            "rules": env.spec.rules_dict() if env.spec is not None else None,
        },
        "agent": agent.get_info(),
        "truth_log": "truth.jsonl",
        "result": episode.result() if env.model is not None else None,
        "transcript": episode.transcript,
        "probes": episode.probes,
        "probe_summary": summarize_probes(episode.probes),
        "agent_metrics": agent.get_metrics(),
        "representation_summary": agent.get_representation_summary(),
    }
    return data


def play_one(settings: dict[str, Any], agent_type: str, out_dir: Path,
             quiet: bool = True, session_id: str | None = None) -> dict[str, Any]:
    """Juega una partida y deja `session.json` y `truth.jsonl` en `out_dir`. Retorna los datos de la sesión.
    Guarda antes de cada decisión; si algo falla guarda `error` (o `cancelado` con Ctrl+C) y vuelve a levantar.
    """
    agent = create_agent(agent_type, int(settings["seed"]))  # La semilla de la partida: se puede repetir
    session_id = session_id or new_session_id()
    out_dir.mkdir(parents=True, exist_ok=True)
    session_path = out_dir / "session.json"
    env = ColonyEnv(settings["level"], settings["seed"], horizon=settings["horizon"],
                    truth_log=out_dir / "truth.jsonl", world=settings.get("world"))
    episode = ColonyEpisode(agent, env, settings["max_steps"], probe_every=settings["probe_every"],
                            probe_seed=settings["seed"])

    def save(status: str) -> dict[str, Any]:
        data = session_data(session_id, status, settings, env, episode, agent)
        save_json(session_path, data)
        return data

    try:
        episode.reset()
        save("en_curso")
        while not episode.done:
            action = episode.step()
            save("en_curso")
            if not quiet:
                print(f"  paso {episode.steps:>3} · tick {env.model.tick:>3} · {action} → {episode.infos['feedback']}")
    except KeyboardInterrupt:
        save("cancelado")
        raise
    except Exception:
        save("error")
        raise
    finally:
        env.close()
    return save("completado")


def run(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args)
    try:
        # Que el nivel exista; sin -l, el primero del mundo
        settings["level"] = ColonyEnv(settings["level"], settings["seed"], world=settings.get("world")).level
    except WorldConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    session_id = new_session_id()
    out_dir = Path(args.output) if args.output else RESULTS_DIR / f"colony_{session_id}"
    session_path = out_dir / "session.json"

    # SIGTERM y SIGHUP cancelan y guardan, igual que Ctrl+C
    def _cancel(signum, frame):
        raise KeyboardInterrupt
    for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _cancel)

    where = f"{settings['world'] or 'Colonia Ares'} · {level_name(settings['level'])}"
    print(f"[colony] {where} seed {settings['seed']} · agente {args.agent} · {out_dir}")
    try:
        data = play_one(settings, args.agent, out_dir, quiet=args.quiet, session_id=session_id)
    except KeyboardInterrupt:
        print("\n[!] Partida cancelada; se guardó lo jugado.")
        return 130

    result = data["result"]
    summary = data["probe_summary"]
    outcome = describe_outcome(result, reserve_labels(data))
    print(f"[colony] {result['status']}{' · ' + outcome if outcome else ''} · {result['steps']} decisiones · "
          f"{result['ticks']} ticks · sondeos {summary['count']} (acierto {summary['mean_score']})")
    print(f"[colony] {session_path}")
    return 0
