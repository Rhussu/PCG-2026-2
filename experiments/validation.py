"""Validaciones puras de las configuraciones de test (las reglas que antes vivían en el panel de la GUI).
Cada función retorna la lista de errores encontrados (vacía si la configuración es válida); las usan la TUI
y la CLI (`main.py -c`).
"""
from __future__ import annotations

import os
from typing import Any

from agente.config import AgentConfig
from agente.factory import get_available_agents
from agente.prompts import COMMAND_MODES
from experiments.engine import REPRESENTATION_MODES

MODES = ("custom", "challenge", "file")
VARIATION_MODES = ("same_world", "distinct_seeds")
THEMES = ("house", "basic")
# Niveles que acepta cada desafío de TextWorld (sus generadores levantan un error fuera de estos rangos)
LEVEL_RANGES = {"tw-treasure_hunter": (1, 30), "tw-coin_collector": (1, 300)}
MAX_PARALLEL_QUESTS = 4
MAX_QUEST_BREADTH = 5


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def quest_breadth_max(quest_length: int) -> int:
    """Amplitud máxima de subquests para una longitud de misión: ramificar requiere al menos 3 pasos."""
    if quest_length <= 2:
        return 1
    return min(MAX_QUEST_BREADTH, quest_length - 1)


def _check_seed(world: dict, errors: list[str]) -> None:
    seed = world.get("seed")
    if seed is not None and not (_is_int(seed) and seed >= 0):
        errors.append("'seed' debe ser un entero no negativo o null (seed aleatoria).")


def validate_world_config(mode: str, world: dict) -> list[str]:
    """Reglas del mundo según el modo: viabilidad del mundo custom, nivel del desafío o archivo existente."""
    errors: list[str] = []
    if mode not in MODES:
        return [f"'mode' debe ser uno de {MODES}, no '{mode}'."]
    if not isinstance(world, dict):
        return ["'world_config' debe ser un objeto."]

    if mode == "custom":
        limits = {"nb_rooms": 1, "nb_objects": 0, "quest_length": 1, "quest_breadth": 1, "nb_parallel_quests": 1}
        for key, minimum in limits.items():
            if not (_is_int(world.get(key)) and world[key] >= minimum):
                errors.append(f"'{key}' debe ser un entero ≥ {minimum}.")
        if errors:
            return errors
        breadth_max = quest_breadth_max(world["quest_length"])
        if world["quest_breadth"] > breadth_max:
            errors.append(
                f"Con 'quest_length' {world['quest_length']} la amplitud máxima de subquests es {breadth_max} "
                "(ramificar requiere al menos 3 pasos)."
            )
        if world["quest_breadth"] > 1 and not world.get("subquests", False):
            errors.append("TextWorld exige 'subquests' cuando 'quest_breadth' es mayor que 1.")
        if world["nb_parallel_quests"] > MAX_PARALLEL_QUESTS:
            errors.append(f"'nb_parallel_quests' debe estar entre 1 y {MAX_PARALLEL_QUESTS}.")
        if world["nb_rooms"] == 1 and world["nb_parallel_quests"] > 2:
            errors.append("Un mundo de 1 sala no admite más de 2 misiones paralelas.")
        if world.get("only_last_action", False) and world.get("blend_instructions", False):
            errors.append("'blend_instructions' es incompatible con 'only_last_action' (no hay instrucciones que fusionar).")
        if world.get("theme", "house") not in THEMES:
            errors.append(f"'theme' debe ser uno de {THEMES}.")
        _check_seed(world, errors)

    elif mode == "challenge":
        challenge = world.get("challenge_type", "tw-treasure_hunter")
        if challenge not in LEVEL_RANGES:
            errors.append(f"Desafío no soportado: '{challenge}' (soportados: {', '.join(sorted(LEVEL_RANGES))}).")
        else:
            low, high = LEVEL_RANGES[challenge]
            level = world.get("level", 1)
            if not (_is_int(level) and low <= level <= high):
                errors.append(f"El nivel de '{challenge}' debe ser un entero entre {low} y {high}.")
        _check_seed(world, errors)

    else:
        path = world.get("file_path", "")
        if not path or not os.path.isfile(path):
            errors.append(f"El archivo de juego no existe: '{path}'.")
    return errors


def validate_agent_config(agent_config: dict) -> list[str]:
    """Claves conocidas de AgentConfig (un error de tipeo no debe ignorarse en silencio) y rangos de sus valores."""
    if not isinstance(agent_config, dict):
        return ["'agent_config' debe ser un objeto."]
    errors: list[str] = []
    valid_keys = set(AgentConfig.__dataclass_fields__)
    unknown = sorted(set(agent_config) - valid_keys)
    if unknown:
        errors.append(f"Claves desconocidas en 'agent_config': {unknown}.")

    def check(key: str, ok, message: str) -> None:
        if agent_config.get(key) is not None and not ok(agent_config[key]):
            errors.append(f"'{key}' {message}.")

    check("command_mode", lambda v: v in COMMAND_MODES, f"debe ser uno de {COMMAND_MODES}")
    check("temperature", lambda v: _is_number(v) and 0 <= v <= 2, "debe estar entre 0 y 2")
    check("top_p", lambda v: _is_number(v) and 0 < v <= 1, "debe estar en (0, 1]")
    check("max_tokens", lambda v: _is_int(v) and v >= 1, "debe ser un entero ≥ 1")
    check("request_timeout", lambda v: _is_number(v) and v > 0, "debe ser positivo")
    check("classic_history_window", lambda v: _is_int(v) and v >= 1, "debe ser un entero ≥ 1")
    check("rag_top_k", lambda v: _is_int(v) and v >= 1, "debe ser un entero ≥ 1")
    check("rag_recent_window", lambda v: _is_int(v) and v >= 0, "debe ser un entero ≥ 0")
    check("abm_recent_window", lambda v: _is_int(v) and v >= 0, "debe ser un entero ≥ 0")
    check("abm_max_tool_rounds", lambda v: _is_int(v) and v >= 1, "debe ser un entero ≥ 1")
    check("agent_seed", _is_int, "debe ser un entero")
    for key in ("llm_model", "llm_base_url", "embedding_model", "embedding_base_url"):
        check(key, lambda v: isinstance(v, str) and v.strip() != "", "no puede estar vacío")
    return errors


def validate_test_config(cfg: dict) -> list[str]:
    """Valida una configuración de test ya normalizada (ver `normalize_test_configuration`)."""
    errors = validate_world_config(cfg.get("mode", "custom"), cfg.get("world_config", {}))

    test = cfg.get("test_config", {})
    if not isinstance(test, dict):
        errors.append("'test_config' debe ser un objeto.")
        test = {}
    if not (_is_int(test.get("num_iterations", 5)) and test.get("num_iterations", 5) >= 1):
        errors.append("'num_iterations' debe ser un entero ≥ 1.")
    variation = test.get("variation_mode", "same_world")
    if variation not in VARIATION_MODES:
        errors.append(f"'variation_mode' debe ser uno de {VARIATION_MODES}.")
    elif variation == "distinct_seeds" and cfg.get("mode") == "file":
        errors.append("Con un archivo de juego solo se puede usar 'same_world' (no hay seed que variar).")
    for key, default in (("step_delay_ms", 0), ("probe_every", 10)):
        if not (_is_int(test.get(key, default)) and test.get(key, default) >= 0):
            errors.append(f"'{key}' debe ser un entero ≥ 0.")
    if test.get("representation", "summary") not in REPRESENTATION_MODES:
        errors.append(f"'representation' debe ser uno de {REPRESENTATION_MODES}.")

    max_steps = cfg.get("max_steps", 50)
    if not (_is_int(max_steps) and max_steps >= 1):
        errors.append("'max_steps' debe ser un entero ≥ 1.")

    valid_agents = {a["id"] for a in get_available_agents()}
    if cfg.get("agent_type") not in valid_agents:
        errors.append(f"Agente desconocido: '{cfg.get('agent_type')}' (válidos: {', '.join(sorted(valid_agents))}).")
    errors += validate_agent_config(cfg.get("agent_config", {}))
    return errors
