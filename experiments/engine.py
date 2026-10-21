"""Motor de experimentos sin dependencias de Qt: ejecuta sesiones de test y gestiona sus configuraciones y resultados."""
from __future__ import annotations

import glob
import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import textworld.generator as tw_gen

from agente.factory import create_agent
from experiments.episode import Episode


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

        self._is_cancelled: bool = False
        self.num_iterations: int = int(self.test_config.get("num_iterations", 5))
        self.variation_mode: str = self.test_config.get("variation_mode", "same_world")
        self.step_delay_ms: int = int(self.test_config.get("step_delay_ms", 0))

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

    def _compile_or_get_game(self, iteration: int) -> str:
        """Obtiene o compila el archivo .z8 para la iteración actual."""
        os.makedirs("tw", exist_ok=True)
        os.makedirs("test_results", exist_ok=True)

        if self.mode == "custom":
            opts = tw_gen.GameOptions()
            opts.nb_rooms = self.world_config["nb_rooms"]
            opts.nb_objects = self.world_config["nb_objects"]
            opts.quest_length = self.world_config["quest_length"]
            opts.quest_breadth = self.world_config["quest_breadth"]
            opts.nb_parallel_quests = self.world_config["nb_parallel_quests"]

            opts.chaining.subquests = self.world_config.get("subquests", False)
            opts.chaining.independent_chains = self.world_config.get("independent_chains", False)

            opts.grammar.theme = self.world_config.get("theme", "house")
            opts.grammar.include_adj = self.world_config.get("include_adj", False)
            opts.grammar.blend_descriptions = self.world_config.get("blend_descriptions", False)
            opts.grammar.blend_instructions = self.world_config.get("blend_instructions", False)
            opts.grammar.only_last_action = self.world_config.get("only_last_action", False)
            opts.grammar.ambiguous_instructions = self.world_config.get("ambiguous_instructions", False)
            opts.grammar.allowed_variables_numbering = self.world_config.get("entity_numbering", False)

            base_seed = self.world_config.get("seed")
            if self.variation_mode == "distinct_seeds":
                opts.seeds = (int(base_seed) if base_seed is not None else 1000) + iteration
            else:
                if base_seed is not None:
                    opts.seeds = int(base_seed)

            output_path = os.path.abspath(f"tw/test_world_{iteration if self.variation_mode == 'distinct_seeds' else 'base'}.z8")
            opts.path = output_path
            opts.force_recompile = True

            game = tw_gen.make_game(opts)
            compiled_path = tw_gen.compile_game(game, opts)
            return compiled_path

        elif self.mode == "challenge":
            import textworld.challenges as challenges
            ch_type = self.world_config.get("challenge_type", "tw-treasure_hunter")
            name, make_fn, _ = challenges.CHALLENGES[ch_type]

            opts = tw_gen.GameOptions()
            opts.path = os.path.abspath(f"tw/test_{ch_type}_{iteration if self.variation_mode == 'distinct_seeds' else 'base'}.z8")
            opts.force_recompile = True
            opts.grammar.only_last_action = self.world_config.get("only_last_action", False)

            base_seed = self.world_config.get("seed")
            if self.variation_mode == "distinct_seeds":
                opts.seeds = (int(base_seed) if base_seed is not None else 1000) + iteration
            elif base_seed is not None:
                opts.seeds = int(base_seed)

            settings = {}
            if ch_type in {"tw-treasure_hunter", "tw-coin_collector"}:
                settings["level"] = int(self.world_config.get("level", 1))

            game = make_fn(settings, opts)
            compiled_path = tw_gen.compile_game(game, opts)
            return compiled_path

        elif self.mode == "file":
            game_path = self.world_config.get("file_path", "")
            if not os.path.exists(game_path):
                raise FileNotFoundError(f"Archivo no encontrado: {game_path}")
            return game_path

        raise ValueError(f"Modo desconocido: {self.mode}")

    def run(self) -> dict:
        try:
            if self.on_test_started:
                self.on_test_started(self.num_iterations)
            start_wall_time = time.time()
            results: list[dict] = []

            # Si es same_world, compilamos el juego una sola vez para máxima eficiencia
            shared_game_path: str | None = None
            if self.variation_mode == "same_world" and self.mode in {"custom", "challenge"}:
                shared_game_path = self._compile_or_get_game(0)

            total_wins = 0
            agent = create_agent(self.agent_type, self.agent_config)

            for it in range(1, self.num_iterations + 1):
                if self._is_cancelled:
                    break

                if self.on_iteration_started:
                    self.on_iteration_started(it, self.num_iterations)
                it_start_time = time.time()

                game_file = shared_game_path if shared_game_path else self._compile_or_get_game(it)

                metrics_before = agent.get_metrics()
                episode = Episode(agent, game_file, self.max_steps)

                def on_step(step: int) -> None:
                    if self.step_delay_ms > 0 and step > 1:
                        time.sleep(self.step_delay_ms / 1000.0)
                    if self.on_step_progress:
                        self.on_step_progress(it, step, self.max_steps)

                try:
                    episode.run(on_step=on_step, should_stop=lambda: self._is_cancelled)
                finally:
                    episode.close()

                won = episode.won
                lost = episode.lost
                score = episode.score
                step_count = episode.steps
                it_duration = round(time.time() - it_start_time, 2)

                if won:
                    total_wins += 1
                    status_text = "Victoria"
                elif lost:
                    status_text = "Derrota"
                elif episode.done:
                    status_text = "Límite de pasos"
                else:
                    status_text = "Interrumpido"

                iteration_data = {
                    "iteration": it,
                    "status": status_text,
                    "won": won,
                    "lost": lost,
                    "steps": step_count,
                    "max_steps": self.max_steps,
                    "score": score,
                    "max_score": episode.max_score,
                    "duration": it_duration,
                    "rooms_discovered": len(episode.graph.visited_rooms),
                    "total_rooms": len(episode.graph.rooms_data),
                    "inventory": list(episode.graph.player_inventory),
                    "agent_metrics": metrics_delta(metrics_before, agent.get_metrics()),
                    "transcript": episode.transcript,
                    "map_snapshot": episode.graph.get_snapshot(),
                    "representation_snapshot": agent.get_representation(),
                }
                results.append(iteration_data)
                if self.on_iteration_completed:
                    self.on_iteration_completed(iteration_data)

                # Calcular métricas globales intermedias y ETA
                elapsed = time.time() - start_wall_time
                avg_time_per_it = elapsed / it
                remaining_its = self.num_iterations - it
                eta = round(avg_time_per_it * remaining_its, 1)

                completed_count = len(results)
                win_rate = round((total_wins / completed_count) * 100, 1)
                avg_steps = round(sum(r["steps"] for r in results) / completed_count, 1)
                avg_score = round(sum(r["score"] for r in results) / completed_count, 2)

                if self.on_progress_updated:
                    self.on_progress_updated({
                        "completed": completed_count,
                        "total": self.num_iterations,
                        "percent": round((completed_count / self.num_iterations) * 100, 1),
                        "elapsed_s": round(elapsed, 1),
                        "eta_s": max(0.0, eta) if not self._is_cancelled else 0.0,
                        "wins": total_wins,
                        "win_rate": win_rate,
                        "avg_steps": avg_steps,
                        "avg_score": avg_score,
                        "is_cancelled": self._is_cancelled,
                    })

            # Generar resumen de sesión
            total_elapsed = round(time.time() - start_wall_time, 2)
            n_completed = len(results)

            if n_completed > 0:
                steps_list = [r["steps"] for r in results]
                scores_list = [r["score"] for r in results]
                rooms_list = [r["rooms_discovered"] for r in results]

                summary = {
                    "total_runs": n_completed,
                    "target_runs": self.num_iterations,
                    "status": "Cancelado" if self._is_cancelled else "Completado",
                    "total_duration_s": total_elapsed,
                    "wins": total_wins,
                    "losses": sum(1 for r in results if r["lost"]),
                    "timeouts": sum(1 for r in results if not r["won"] and not r["lost"]),
                    "win_rate_percent": round((total_wins / n_completed) * 100, 1),
                    "avg_steps": round(sum(steps_list) / n_completed, 2),
                    "min_steps": min(steps_list),
                    "max_steps": max(steps_list),
                    "avg_score": round(sum(scores_list) / n_completed, 2),
                    "max_score_achieved": max(scores_list),
                    "avg_rooms_discovered": round(sum(rooms_list) / n_completed, 1),
                    "efficiency_ratio": round(sum(scores_list) / max(1, sum(steps_list)), 4),
                }
            else:
                summary = {
                    "total_runs": 0,
                    "target_runs": self.num_iterations,
                    "status": "Cancelado sin partidas completadas",
                    "total_duration_s": total_elapsed,
                    "wins": 0,
                    "losses": 0,
                    "timeouts": 0,
                    "win_rate_percent": 0.0,
                    "avg_steps": 0,
                    "min_steps": 0,
                    "max_steps": 0,
                    "avg_score": 0.0,
                    "max_score_achieved": 0,
                    "avg_rooms_discovered": 0,
                    "efficiency_ratio": 0.0,
                }

            # Métricas acumuladas del agente durante la sesión
            agent_metrics = agent.get_metrics()

            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_filename = f"test_session_{timestamp_str}.json"
            saved_filepath = os.path.abspath(os.path.join("test_results", saved_filename))

            session_data = {
                "session_id": timestamp_str,
                "timestamp": datetime.now().isoformat(),
                "agent_type": self.agent_type,
                "agent_name": agent.name,
                "agent_config": self.agent_config,
                # Configuración realmente usada (incluye lo que vino de .env, como command_mode)
                "agent_effective_config": agent.config.to_dict(),
                "mode": self.mode,
                "world_config": self.world_config,
                "test_config": self.test_config,
                "summary": summary,
                "agent_metrics": agent_metrics,
                "iterations": results,
                "saved_filepath": saved_filepath,
            }

            # Guardar en disco
            with open(saved_filepath, "w", encoding="utf-8") as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)

            if self.on_test_finished:
                self.on_test_finished(session_data)

            return session_data

        except Exception as exc:
            if self.on_test_error:
                self.on_test_error(str(exc))
            raise


# Contadores acumulados de get_metrics() que se pueden restar para obtener el gasto de una partida
CUMULATIVE_METRIC_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_token_calls",
    "api_calls",
    "total_latency_ms",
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
    Acepta el formato antiguo, donde también venían duplicados dentro de `test_config`.
    """
    cfg = dict(data)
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
