"""Runner de matriz de experimentos: combina desafíos × niveles × seeds × modelos × agentes × modos de comandos,
juega una partida por corrida (un JSON por partida) y se puede reanudar desde su manifest.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import datetime
from typing import Any

from agente.factory import get_available_agents
from agente.prompts import COMMAND_MODES
from experiments.engine import (
    LEVELED_CHALLENGES,
    REPRESENTATION_MODES,
    RUNS_DIR,
    TestRunnerEngine,
    compile_game,
    game_filename,
    new_session_id,
)
from experiments.validation import LEVEL_RANGES, validate_agent_config

MANIFEST_NAME = "manifest.json"
# Agentes que no usan un LLM: se juegan una sola vez por mundo, sin modelo y solo en modo admissible
NON_LLM_AGENTS = {"random"}
# Corridas con error seguidas tras las que se detiene la matriz (probablemente Ollama está caído)
MAX_CONSECUTIVE_ERRORS = 3
# Claves de una corrida que identifican qué se jugó (se copian a la metadata de su JSON)
RUN_KEYS = ("run_id", "model", "agent", "command_mode", "challenge", "level", "seed")


def validate_matrix_config(cfg: dict) -> dict:
    """Valida la configuración de una matriz y levanta ValueError con todos los problemas encontrados."""
    errors: list[str] = []
    matrix = cfg.get("matrix")
    if not isinstance(matrix, dict):
        raise ValueError("La configuración necesita un objeto 'matrix'.")

    challenges = matrix.get("challenges")
    if not isinstance(challenges, dict) or not challenges:
        errors.append("'challenges' debe ser un objeto {desafío: [niveles]} no vacío.")
    else:
        for challenge, levels in challenges.items():
            if challenge not in LEVELED_CHALLENGES:
                errors.append(f"Desafío no soportado: '{challenge}' (soportados: {', '.join(sorted(LEVELED_CHALLENGES))}).")
            low, high = LEVEL_RANGES.get(challenge, (1, None))
            if not isinstance(levels, list) or not levels or not all(
                isinstance(l, int) and l >= low and (high is None or l <= high) for l in levels
            ):
                errors.append(f"Los niveles de '{challenge}' deben ser una lista no vacía de enteros entre {low} y {high}.")
            elif len(set(levels)) != len(levels):
                errors.append(f"Los niveles de '{challenge}' tienen repetidos.")

    seeds = matrix.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) and s >= 0 for s in seeds):
        errors.append("'seeds' debe ser una lista no vacía de enteros no negativos.")
    elif len(set(seeds)) != len(seeds):
        errors.append("'seeds' tiene repetidas.")

    valid_agents = {a["id"] for a in get_available_agents()}
    agents = matrix.get("agents")
    if not isinstance(agents, list) or not agents:
        errors.append("'agents' debe ser una lista no vacía.")
    else:
        unknown = [a for a in agents if a not in valid_agents]
        if unknown:
            errors.append(f"Agentes desconocidos: {unknown} (válidos: {', '.join(sorted(valid_agents))}).")
        if len(set(agents)) != len(agents):
            errors.append("'agents' tiene repetidos.")

    modes = matrix.get("command_modes")
    if not isinstance(modes, list) or not modes or any(m not in COMMAND_MODES for m in modes):
        errors.append(f"'command_modes' debe ser una lista no vacía con valores de {COMMAND_MODES}.")

    llm_agents = [a for a in agents or [] if a not in NON_LLM_AGENTS]
    models = matrix.get("models", [])
    if llm_agents and (not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models)):
        errors.append("'models' debe ser una lista no vacía de nombres de modelo (hay agentes LLM).")

    max_steps = matrix.get("max_steps")
    if not isinstance(max_steps, int) or max_steps <= 0:
        errors.append("'max_steps' debe ser un entero positivo (el mismo para todas las corridas).")

    probe_every = matrix.get("probe_every", 10)
    if not isinstance(probe_every, int) or probe_every < 0:
        errors.append("'probe_every' debe ser un entero no negativo (0 = sin sondeos).")

    if matrix.get("representation", "summary") not in REPRESENTATION_MODES:
        errors.append(f"'representation' debe ser uno de {REPRESENTATION_MODES}.")

    agent_config = cfg.get("agent_config", {})
    if not isinstance(agent_config, dict):
        errors.append("'agent_config' debe ser un objeto.")
    else:
        fixed = [k for k in ("llm_model", "command_mode") if k in agent_config]
        if fixed:
            errors.append(f"'agent_config' no puede fijar {fixed}: los define cada corrida de la matriz.")
        errors += validate_agent_config(agent_config)

    if errors:
        raise ValueError("Configuración de matriz inválida:\n- " + "\n- ".join(errors))
    return cfg


def load_matrix_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate_matrix_config(json.load(f))


def _run(model: str | None, agent: str, mode: str, challenge: str, level: int, seed: int) -> dict:
    safe_model = (model or "none").replace(":", "-").replace("/", "-")
    run_id = "__".join([safe_model, agent, mode, f"{challenge.removeprefix('tw-')}_L{level}_s{seed}"])
    return {
        "run_id": run_id,
        "model": model,
        "agent": agent,
        "command_mode": mode,
        "challenge": challenge,
        "level": level,
        "seed": seed,
        "status": "pendiente",
    }


def expand_runs(cfg: dict) -> list[dict]:
    """Lista ordenada de corridas. Primero las de agentes sin LLM (una por mundo, en admissible); luego
    modelo → agente → modo → mundo, para cargar cada modelo en Ollama una sola vez.
    """
    matrix = cfg["matrix"]
    worlds = [
        (challenge, level, seed)
        for challenge, levels in matrix["challenges"].items()
        for level in levels
        for seed in matrix["seeds"]
    ]
    runs = [
        _run(None, agent, "admissible", *world)
        for agent in matrix["agents"] if agent in NON_LLM_AGENTS
        for world in worlds
    ]
    llm_agents = [a for a in matrix["agents"] if a not in NON_LLM_AGENTS]
    for model in matrix.get("models", []) if llm_agents else []:
        for agent in llm_agents:
            for mode in matrix["command_modes"]:
                runs += [_run(model, agent, mode, *world) for world in worlds]
    return runs


class MatrixRunner:
    """Ejecuta las corridas pendientes de una matriz, de a una, y mantiene su manifest al día.
    Cada corrida es una sesión de una partida con su propio JSON; reanudar salta las 'completado'.
    """

    def __init__(
        self,
        matrix_dir: str,
        manifest: dict,
        on_run_started: Callable[[int, int, dict], None] | None = None,
        on_run_finished: Callable[[int, int, dict, dict | None], None] | None = None,
    ) -> None:
        self.matrix_dir = matrix_dir
        self.manifest = manifest
        self.on_run_started = on_run_started
        self.on_run_finished = on_run_finished

    @classmethod
    def create(cls, cfg: dict, results_dir: str = "test_results", **callbacks: Any) -> MatrixRunner:
        """Crea una matriz nueva en <results_dir>/matrix_<id>/ con todas sus corridas pendientes."""
        validate_matrix_config(cfg)
        matrix_id = new_session_id()
        matrix_dir = os.path.abspath(os.path.join(results_dir, f"matrix_{matrix_id}"))
        os.makedirs(matrix_dir)
        manifest = {
            "matrix_id": matrix_id,
            "created": datetime.now().isoformat(),
            "config": cfg,
            # Cada mundo se compila una vez y lo comparten todas las corridas
            "games_dir": os.path.abspath(os.path.join(RUNS_DIR, f"matrix_{matrix_id}")),
            "runs": expand_runs(cfg),
        }
        runner = cls(matrix_dir, manifest, **callbacks)
        runner._save_manifest()
        return runner

    @classmethod
    def resume(cls, matrix_dir: str, **callbacks: Any) -> MatrixRunner:
        with open(os.path.join(matrix_dir, MANIFEST_NAME), encoding="utf-8") as f:
            manifest = json.load(f)
        return cls(os.path.abspath(matrix_dir), manifest, **callbacks)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for run in self.manifest["runs"]:
            counts[run["status"]] = counts.get(run["status"], 0) + 1
        return counts

    def run(self) -> dict[str, int]:
        """Juega las corridas que no están 'completado'. Ctrl+C marca la corrida en juego como 'cancelado'
        y vuelve a levantar la excepción; un error la marca 'error' y sigue, salvo que sean
        MAX_CONSECUTIVE_ERRORS seguidos. Al terminar escribe stats.json y stats.csv. Retorna cuántas
        corridas hay en cada estado.
        """
        pending = [run for run in self.manifest["runs"] if run["status"] != "completado"]
        consecutive_errors = 0
        for index, run in enumerate(pending, start=1):
            run["status"] = "en_curso"
            run.pop("error", None)
            run["started"] = datetime.now().isoformat()
            self._save_manifest()
            if self.on_run_started:
                self.on_run_started(index, len(pending), run)

            session: dict | None = None
            try:
                session = self._play(run)
                run["status"] = session["status"]
                consecutive_errors = 0
            except KeyboardInterrupt:
                run["status"] = "cancelado"
                raise
            except Exception as exc:
                run["status"] = "error"
                run["error"] = f"{type(exc).__name__}: {exc}"
                consecutive_errors += 1
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    raise RuntimeError(
                        f"{MAX_CONSECUTIVE_ERRORS} corridas seguidas terminaron con error; se detiene la matriz "
                        f"(¿Ollama está caído?). Último error: {run['error']}"
                    ) from exc
            finally:
                run["finished"] = datetime.now().isoformat()
                self._save_manifest()

            if self.on_run_finished:
                self.on_run_finished(index, len(pending), run, session)

        # Import local: stats importa constantes de este módulo
        from experiments.stats import write_stats

        write_stats(self.matrix_dir)
        return self.counts()

    def _play(self, run: dict) -> dict:
        """Compila el mundo si aún no existe y juega la corrida como una sesión de una partida."""
        cfg = self.manifest["config"]
        world_config = {**cfg.get("world_config", {}), "challenge_type": run["challenge"], "level": run["level"]}
        games_dir = self.manifest["games_dir"]
        game_path = os.path.join(games_dir, game_filename("challenge", world_config, run["seed"]))
        if not (os.path.exists(game_path) and os.path.exists(os.path.splitext(game_path)[0] + ".json")):
            game_path = compile_game("challenge", world_config, run["seed"], games_dir)

        agent_config = {**cfg.get("agent_config", {}), "command_mode": run["command_mode"]}
        if run["model"] is not None:
            agent_config["llm_model"] = run["model"]

        engine = TestRunnerEngine(
            mode="file",
            world_config={"file_path": game_path},
            test_config={
                "num_iterations": 1,
                "probe_every": cfg["matrix"].get("probe_every", 10),
                "probe_seed": run["seed"],
                "representation": cfg["matrix"].get("representation", "summary"),
            },
            max_steps=cfg["matrix"]["max_steps"],
            agent_type=run["agent"],
            agent_config=agent_config,
            output_path=os.path.join(self.matrix_dir, f"{run['run_id']}.json"),
            metadata={"matrix_id": self.manifest["matrix_id"], "run": {k: run[k] for k in RUN_KEYS}},
        )
        return engine.run()

    def _save_manifest(self) -> None:
        path = os.path.join(self.matrix_dir, MANIFEST_NAME)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
