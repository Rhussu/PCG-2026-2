"""Motor de experimentos sin dependencias de Qt: ejecuta sesiones de test y gestiona sus configuraciones y resultados."""
from __future__ import annotations

import glob
import json
import os
import random
import secrets
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from agente.base import BaseAgent
from agente.factory import create_agent
from experiments.episode import Episode
from experiments.metrics import episode_metrics
from experiments.probes import summarize_probes


# Carpeta donde se compilan y conservan los juegos de cada sesión: tw/runs/<session_id>/
RUNS_DIR = os.path.join("tw", "runs")


def new_session_id() -> str:
    """Fecha y hora más un sufijo aleatorio, para que dos sesiones que parten en el mismo segundo no choquen."""
    return f"{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"


# Cuánto de la representación de la memoria se guarda por partida
REPRESENTATION_MODES = ("summary", "full")

# Desafíos de TextWorld que se configuran con un nivel
LEVELED_CHALLENGES = {"tw-treasure_hunter", "tw-coin_collector"}


def game_filename(mode: str, world_config: dict, seed: int | None) -> str:
    """Nombre del archivo compilado. Nunca empieza con "tw-": Jericho trata esos archivos como juegos
    soportados y llena infos["location"] con sus objetos internos, lo que rompe el mapa de GraphController.
    """
    if mode == "challenge":
        challenge = world_config.get("challenge_type", "tw-treasure_hunter")
        level = f"_L{world_config['level']}" if challenge in LEVELED_CHALLENGES and "level" in world_config else ""
        return f"{challenge.removeprefix('tw-')}{level}_seed{seed}.z8"
    return f"custom_seed{seed}.z8"


def compile_game(mode: str, world_config: dict, seed: int | None, games_dir: str) -> str:
    """Compila un juego "custom" o "challenge" con esa seed dentro de games_dir y retorna la ruta del .z8."""
    if mode not in {"custom", "challenge"}:
        raise ValueError(f"Modo desconocido: {mode}")
    # Import diferido: TextWorld solo existe en Linux, y el resto del engine (configs, guardado) no lo necesita
    import textworld.generator as tw_gen

    opts = tw_gen.GameOptions()
    opts.seeds = seed
    opts.force_recompile = True
    opts.grammar.only_last_action = world_config.get("only_last_action", False)
    opts.path = os.path.abspath(os.path.join(games_dir, game_filename(mode, world_config, seed)))
    os.makedirs(os.path.dirname(opts.path), exist_ok=True)

    if mode == "custom":
        opts.nb_rooms = world_config["nb_rooms"]
        opts.nb_objects = world_config["nb_objects"]
        opts.quest_length = world_config["quest_length"]
        opts.quest_breadth = world_config["quest_breadth"]
        opts.nb_parallel_quests = world_config["nb_parallel_quests"]

        opts.chaining.subquests = world_config.get("subquests", False)
        opts.chaining.independent_chains = world_config.get("independent_chains", False)

        opts.grammar.theme = world_config.get("theme", "house")
        opts.grammar.include_adj = world_config.get("include_adj", False)
        opts.grammar.blend_descriptions = world_config.get("blend_descriptions", False)
        opts.grammar.blend_instructions = world_config.get("blend_instructions", False)
        opts.grammar.ambiguous_instructions = world_config.get("ambiguous_instructions", False)
        opts.grammar.allowed_variables_numbering = world_config.get("entity_numbering", False)

        game = tw_gen.make_game(opts)
    else:
        import textworld.challenges as challenges
        challenge = world_config.get("challenge_type", "tw-treasure_hunter")
        _, make_fn, _ = challenges.CHALLENGES[challenge]

        settings = {}
        if challenge in LEVELED_CHALLENGES:
            settings["level"] = int(world_config.get("level", 1))
        game = make_fn(settings, opts)

    return tw_gen.compile_game(game, opts)


class TestRunnerEngine:
    """Motor desacoplado para ejecutar benchmarks y suites de test de agentes TextWorld.
    Puede ejecutarse en terminal CLI pura (headless) o embebido dentro de hilos Qt.
    """

    def __init__(
        self,
        mode: str,
        world_config: dict,
        test_config: dict,
        max_steps: int = 50,
        agent_type: str = "random",
        agent_config: dict | None = None,
        output_path: str | None = None,
        metadata: dict | None = None,
        on_test_started: Callable[[int], None] | None = None,
        on_iteration_started: Callable[[int, int], None] | None = None,
        on_step_progress: Callable[[int, int, int], None] | None = None,
        on_iteration_completed: Callable[[dict], None] | None = None,
        on_progress_updated: Callable[[dict], None] | None = None,
        on_test_finished: Callable[[dict], None] | None = None,
        on_test_error: Callable[[str], None] | None = None,
    ) -> None:
        self.mode = mode
        self.world_config = dict(world_config or {})
        self.test_config = dict(test_config or {})
        self.max_steps = int(max_steps or 50)
        self.agent_type = agent_type or "random"
        self.agent_config = agent_config if agent_config is not None else {}
        # Ruta del JSON de la sesión (por defecto test_results/test_session_<session_id>.json)
        self.output_path = output_path
        # Datos extra que se guardan tal cual en la sesión (ej. la corrida de la matriz a la que pertenece)
        self.metadata = metadata

        self._is_cancelled: bool = False
        # Datos de la sesión en curso; se reescriben en disco después de cada partida
        self.session_data: dict | None = None
        self.session_id: str = ""
        # Seed de juego base (la de world_config o una generada); None en modo "file"
        self.base_seed: int | None = None
        self.num_iterations: int = int(self.test_config.get("num_iterations", 5))
        self.variation_mode: str = self.test_config.get("variation_mode", "same_world")
        self.step_delay_ms: int = int(self.test_config.get("step_delay_ms", 0))
        # Sondeos de memoria cada N pasos y al final (0 = sin sondeos)
        self.probe_every: int = int(self.test_config.get("probe_every", 10))
        # "summary": cada partida guarda solo un resumen de la representación de la memoria;
        # "full": además escribe la representación completa en un archivo aparte
        self.representation: str = self.test_config.get("representation", "summary")
        if self.representation not in REPRESENTATION_MODES:
            raise ValueError(f"'representation' debe ser uno de {REPRESENTATION_MODES}, no '{self.representation}'.")

        # Callbacks opcionales de reporte
        self.on_test_started = on_test_started
        self.on_iteration_started = on_iteration_started
        self.on_step_progress = on_step_progress
        self.on_iteration_completed = on_iteration_completed
        self.on_progress_updated = on_progress_updated
        self.on_test_finished = on_test_finished
        self.on_test_error = on_test_error

    def cancel(self) -> None:
        """Solicita la cancelación limpia del proceso de test."""
        self._is_cancelled = True

    def _game_seed(self, iteration: int) -> int | None:
        """Seed de juego de una partida: la base en same_world, base + iteración en distinct_seeds."""
        if self.base_seed is None:
            return None
        if self.variation_mode == "distinct_seeds":
            return self.base_seed + iteration
        return self.base_seed

    def _compile_game(self, seed: int | None) -> str:
        """Compila el juego con esa seed en tw/runs/<session_id>/ (o retorna el archivo en modo "file")."""
        if self.mode == "file":
            game_path = self.world_config.get("file_path", "")
            if not os.path.exists(game_path):
                raise FileNotFoundError(f"Archivo no encontrado: {game_path}")
            return game_path

        return compile_game(self.mode, self.world_config, seed, os.path.join(RUNS_DIR, self.session_id))

    def run(self) -> dict:
        """Ejecuta la sesión y reescribe el JSON después de cada partida, con `status` en_curso,
        completado, cancelado o error. Ante Ctrl+C (KeyboardInterrupt) o un error guarda lo jugado,
        incluida la partida a medias, y vuelve a levantar la excepción.
        """
        if self.on_test_started:
            self.on_test_started(self.num_iterations)
        start_wall_time = time.time()
        results: list[dict] = []
        agent: BaseAgent | None = None
        # Partida en juego: (iteración, episodio, métricas antes, inicio); None entre partidas
        current: tuple[int, Episode, dict, float] | None = None

        self.session_id = new_session_id()
        if self.mode != "file":
            # Sin seed en la config se genera una, y queda registrada para poder reproducir la sesión
            seed = self.world_config.get("seed")
            self.base_seed = int(seed) if seed is not None else random.randrange(1_000_000)

        try:
            agent = create_agent(self.agent_type, self.agent_config)
            self.session_data = self._new_session(agent)
            self._save_session(results, agent, start_wall_time)

            # Si es same_world, compilamos el juego una sola vez para máxima eficiencia
            shared_game_path: str | None = None
            if self.variation_mode == "same_world" or self.mode == "file":
                shared_game_path = self._compile_game(self._game_seed(0))

            for it in range(1, self.num_iterations + 1):
                if self._is_cancelled:
                    break

                if self.on_iteration_started:
                    self.on_iteration_started(it, self.num_iterations)
                it_start_time = time.time()

                game_file = shared_game_path or self._compile_game(self._game_seed(it))

                metrics_before = agent.get_metrics()
                # Seed de los sondeos: la del juego (o la que indique test_config, ej. la corrida de la matriz)
                probe_seed = self._game_seed(it)
                if probe_seed is None:
                    probe_seed = int(self.test_config.get("probe_seed", 0))
                episode = Episode(agent, game_file, self.max_steps, probe_every=self.probe_every, probe_seed=probe_seed)
                current = (it, episode, metrics_before, it_start_time)

                def on_step(step: int) -> None:
                    if self.step_delay_ms > 0 and step > 1:
                        time.sleep(self.step_delay_ms / 1000.0)
                    if self.on_step_progress:
                        self.on_step_progress(it, step, self.max_steps)

                try:
                    episode.run(on_step=on_step, should_stop=lambda: self._is_cancelled)
                finally:
                    episode.close()

                current = None
                iteration_data = self._iteration_data(it, episode, agent, metrics_before, it_start_time)
                results.append(iteration_data)
                self._save_session(results, agent, start_wall_time)
                if self.on_iteration_completed:
                    self.on_iteration_completed(iteration_data)

                if self.on_progress_updated:
                    self.on_progress_updated(self._progress(results, it, start_wall_time))

        except BaseException as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            if self.session_data is not None and agent is not None:
                if current is not None:
                    it, episode, metrics_before, it_start_time = current
                    results.append(self._iteration_data(it, episode, agent, metrics_before, it_start_time))
                self.session_data["status"] = "cancelado" if interrupted else "error"
                if not interrupted:
                    self.session_data["error"] = f"{type(exc).__name__}: {exc}"
                self._save_session(results, agent, start_wall_time)
            if self.on_test_error and not interrupted:
                self.on_test_error(str(exc))
            raise

        self.session_data["status"] = "cancelado" if self._is_cancelled else "completado"
        self._save_session(results, agent, start_wall_time)
        if self.on_test_finished:
            self.on_test_finished(self.session_data)
        return self.session_data

    def _new_session(self, agent: BaseAgent) -> dict:
        """Cabecera de la sesión; las partidas, el resumen y las métricas se completan al guardar."""
        saved_filepath = os.path.abspath(
            self.output_path or os.path.join("test_results", f"test_session_{self.session_id}.json")
        )
        os.makedirs(os.path.dirname(saved_filepath), exist_ok=True)
        session = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "status": "en_curso",
            "agent_type": self.agent_type,
            "agent_name": agent.name,
            "agent_config": self.agent_config,
            # Configuración realmente usada (incluye lo que vino de .env, como command_mode)
            "agent_effective_config": agent.config.to_dict(),
            "mode": self.mode,
            "world_config": self.world_config,
            # Seed de juego realmente usada (la de world_config o la generada); cada partida guarda la suya
            "base_seed": self.base_seed,
            "test_config": self.test_config,
            "summary": {},
            "agent_metrics": {},
            "iterations": [],
            "saved_filepath": saved_filepath,
        }
        if self.metadata is not None:
            session["metadata"] = self.metadata
        return session

    def _save_session(self, results: list[dict], agent: BaseAgent, start_wall_time: float) -> None:
        """Actualiza el resumen y reescribe el JSON de la sesión de forma atómica (archivo temporal + rename),
        para que un corte durante la escritura no deje un JSON a medias.
        """
        data = self.session_data
        data["summary"] = self._summary(results, round(time.time() - start_wall_time, 2))
        # Métricas acumuladas del agente durante la sesión
        data["agent_metrics"] = agent.get_metrics()
        data["iterations"] = results

        path = data["saved_filepath"]
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _iteration_data(
        self, it: int, episode: Episode, agent: BaseAgent, metrics_before: dict, it_start_time: float
    ) -> dict:
        """Resultado de una partida. Si no terminó (cancelación, Ctrl+C o error) queda con `complete: False`
        y status 'Interrumpido', y no cuenta en el resumen.
        """
        if episode.won:
            status_text = "Victoria"
        elif episode.lost:
            status_text = "Derrota"
        elif episode.done:
            status_text = "Límite de pasos"
        else:
            status_text = "Interrumpido"

        data = {
            "iteration": it,
            "game_seed": self._game_seed(it),
            "game_file": episode.game_file,
            "status": status_text,
            "complete": episode.done,
            "won": episode.won,
            "lost": episode.lost,
            "steps": episode.steps,
            "max_steps": self.max_steps,
            "score": episode.score,
            "max_score": episode.max_score,
            "duration": round(time.time() - it_start_time, 2),
            "rooms_discovered": len(episode.graph.visited_rooms),
            "total_rooms": len(episode.graph.rooms_data),
            "inventory": list(episode.graph.player_inventory),
            "agent_metrics": metrics_delta(metrics_before, agent.get_metrics()),
            "room_trajectory": episode.rooms,
            "metrics": episode_metrics(episode.transcript, episode.rooms),
            # Sondeos de memoria; None (N/A) si el agente no los responde
            "probes": episode.probes if agent.supports_probes and self.probe_every > 0 else None,
            "probe_summary": summarize_probes(episode.probes) if agent.supports_probes and self.probe_every > 0 else None,
            "transcript": episode.transcript,
            "map_snapshot": episode.graph.get_snapshot(),
            "representation_summary": agent.get_representation_summary(),
        }
        if self.representation == "full":
            data["representation_file"] = self._save_representation(it, agent)
        return data

    def _save_representation(self, it: int, agent: BaseAgent) -> str:
        """Escribe la representación completa de la memoria junto al JSON de la sesión y retorna su ruta."""
        base = os.path.splitext(self.session_data["saved_filepath"])[0]
        path = f"{base}.it{it}.representation.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(agent.get_representation(), f, ensure_ascii=False, indent=2)
        return path

    def _summary(self, results: list[dict], total_elapsed: float) -> dict:
        """Resumen de la sesión calculado solo con las partidas completas."""
        complete = [r for r in results if r["complete"]]
        n = len(complete)
        steps_list = [r["steps"] for r in complete]
        scores_list = [r["score"] for r in complete]
        rooms_list = [r["rooms_discovered"] for r in complete]
        wins = sum(1 for r in complete if r["won"])
        return {
            "total_runs": n,
            "incomplete_runs": len(results) - n,
            "target_runs": self.num_iterations,
            "total_duration_s": total_elapsed,
            "wins": wins,
            "losses": sum(1 for r in complete if r["lost"]),
            "timeouts": sum(1 for r in complete if not r["won"] and not r["lost"]),
            "win_rate_percent": round((wins / n) * 100, 1) if n else 0.0,
            "avg_steps": round(sum(steps_list) / n, 2) if n else 0,
            "min_steps": min(steps_list, default=0),
            "max_steps": max(steps_list, default=0),
            "avg_score": round(sum(scores_list) / n, 2) if n else 0.0,
            "max_score_achieved": max(scores_list, default=0),
            "avg_rooms_discovered": round(sum(rooms_list) / n, 1) if n else 0,
            "efficiency_ratio": round(sum(scores_list) / max(1, sum(steps_list)), 4),
        }

    def _progress(self, results: list[dict], it: int, start_wall_time: float) -> dict:
        """Avance de la sesión y ETA para los callbacks de progreso."""
        elapsed = time.time() - start_wall_time
        eta = round(elapsed / it * (self.num_iterations - it), 1)
        complete = [r for r in results if r["complete"]]
        n = max(1, len(complete))
        wins = sum(1 for r in complete if r["won"])
        return {
            "completed": len(complete),
            "total": self.num_iterations,
            "percent": round((len(complete) / self.num_iterations) * 100, 1),
            "elapsed_s": round(elapsed, 1),
            "eta_s": max(0.0, eta) if not self._is_cancelled else 0.0,
            "wins": wins,
            "win_rate": round((wins / n) * 100, 1),
            "avg_steps": round(sum(r["steps"] for r in complete) / n, 1),
            "avg_score": round(sum(r["score"] for r in complete) / n, 2),
            "is_cancelled": self._is_cancelled,
        }


# Contadores acumulados de get_metrics() que se pueden restar para obtener el gasto de una partida
CUMULATIVE_METRIC_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_token_calls",
    "api_calls",
    "total_latency_ms",
    "probe_prompt_tokens",
    "probe_completion_tokens",
    "probe_latency_ms",
    "probe_calls",
    "manual_reads",
    "probe_manual_reads",
    "embedding_calls",
    "embedding_tokens",
    "embedding_latency_ms",
    "probe_embedding_tokens",
    "abm_rounds",
    "abm_writes",
    "abm_rejected_writes",
    "abm_queries",
    "abm_budget_exhausted",
    "abm_ignored_calls",
    "abm_probe_rounds",
    "abm_probe_queries",
)


def metrics_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Métricas de una partida a partir de dos snapshots de get_metrics() (antes y después).
    Los contadores acumulados se restan; el resto (ej. memorias indexadas, seed) se toma del snapshot final.
    """
    delta = dict(after)
    for key in CUMULATIVE_METRIC_KEYS:
        if key in after:
            value = after[key] - before.get(key, 0)
            delta[key] = round(value, 1) if isinstance(value, float) else value
    if "avg_inference_latency_ms" in after:
        calls = delta.get("api_calls", 0)
        delta["avg_inference_latency_ms"] = round(delta.get("total_latency_ms", 0.0) / calls, 1) if calls else 0.0
    return delta


def normalize_test_configuration(data: dict) -> dict:
    """Lleva una configuración al esquema único: `agent_type` y `agent_config` solo en el nivel superior.
    Acepta el formato antiguo, donde también venían duplicados dentro de `test_config`, y descarta
    `request_infos` (los infos del entorno son fijos desde la Fase 3: ver ENV_INFO_KEYS en episode.py).
    """
    cfg = dict(data)
    cfg.pop("request_infos", None)
    test_config = dict(cfg.get("test_config", {}))
    nested_type = test_config.pop("agent_type", None)
    nested_config = test_config.pop("agent_config", None)
    cfg["test_config"] = test_config
    cfg["agent_type"] = cfg.get("agent_type") or nested_type or "random"
    cfg["agent_config"] = cfg.get("agent_config") or nested_config or {}
    return cfg


def load_test_configuration(filepath: str) -> dict:
    """Carga y valida un archivo de configuración JSON para pruebas."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo de configuración no encontrado: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("El archivo de configuración debe contener un objeto JSON válido.")

    return normalize_test_configuration(data)


def save_test_configuration(config_data: dict, filepath: str) -> str:
    """Guarda un diccionario de configuración de test en un archivo JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=2)
    return os.path.abspath(filepath)


def format_session_timestamp(timestamp_str: str) -> str:
    """Convierte un timestamp ISO o de sesión en una fecha y hora legible en español.
    Ejemplo: '2026-09-23T14:25:23.942355' -> '23/09/2026 14:25:23'
    """
    if not timestamp_str:
        return "Fecha desconocida"
    try:
        clean = timestamp_str.replace("Z", "")
        if "." in clean:
            clean = clean.split(".")[0]
        dt = datetime.fromisoformat(clean)
        return dt.strftime("%d/%m/%Y a las %H:%M:%S")
    except Exception:
        return timestamp_str[:19].replace("T", " ")


def list_saved_test_sessions() -> list[dict]:
    """Lista las sesiones de test guardadas en el directorio test_results."""
    os.makedirs("test_results", exist_ok=True)
    files = sorted(glob.glob("test_results/test_session_*.json"), reverse=True)
    sessions = []
    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                summary = data.get("summary", {})
                raw_ts = data.get("timestamp", "")
                raw_agent_type = data.get("agent_type", "random")
                raw_agent_name = data.get("agent_name") or (
                    "Agente Aleatorio (Baseline)" if raw_agent_type == "random" else raw_agent_type
                )
                sessions.append({
                    "filepath": os.path.abspath(filepath),
                    "filename": os.path.basename(filepath),
                    "timestamp": raw_ts,
                    "formatted_timestamp": format_session_timestamp(raw_ts),
                    "agent_type": raw_agent_type,
                    "agent_name": raw_agent_name,
                    "mode": data.get("mode", "unknown"),
                    "total_runs": summary.get("total_runs", 0),
                    "win_rate": summary.get("win_rate_percent", 0.0),
                    "avg_steps": summary.get("avg_steps", 0),
                })
        except Exception:
            continue
    return sessions


def load_test_session(filepath: str) -> dict:
    """Carga una sesión guardada desde un archivo JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
