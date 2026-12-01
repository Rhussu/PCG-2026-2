from __future__ import annotations

from typing import Any

COMMAND_MODES = ("admissible", "free_guided")

# Prompt base común a todos los agentes LLM (en inglés para el modelo): solo cambia el bloque MEMORY.
# El bloque de comandos depende del modo: lista de comandos válidos o guía de verbos y plantillas.
_SYSTEM_PROMPT_TEMPLATE = """You are an autonomous agent playing an interactive text adventure game in TextWorld.
Your goal is to explore the environment, complete the quest, and win the game.

Each turn you receive:
- MEMORY: information about previous turns provided by your memory system (it may be empty).
- CURRENT OBSERVATION: what the game shows you now.
{commands_block}

RULES:
1. Act by calling the `execute_action` tool exactly once, with {command_rule}.
2. Do not write explanations: only the tool call is executed.
"""

_MODE_TEXT = {
    "admissible": {
        "commands_block": "- VALID COMMANDS: the commands you can use this turn.",
        "command_rule": "exactly one command from VALID COMMANDS",
    },
    "free_guided": {
        "commands_block": (
            "- COMMAND GUIDE: the verbs the game understands and command templates. In the templates, "
            "replace each placeholder with the name of something you have seen in the game: "
            "{o} object, {c} container, {d} door, {s} supporter (table, shelf...), {k} key, "
            "{f} food, {t} fixed thing."
        ),
        "command_rule": "exactly one command written following COMMAND GUIDE",
    },
}

EMPTY_MEMORY = "(empty)"


def validate_command_mode(mode: str) -> str:
    if mode not in COMMAND_MODES:
        raise ValueError(f"Modo de comandos desconocido: '{mode}'. Modos válidos: {', '.join(COMMAND_MODES)}")
    return mode


def build_system_prompt(mode: str) -> str:
    return _SYSTEM_PROMPT_TEMPLATE.format(**_MODE_TEXT[validate_command_mode(mode)])


def build_turn_message(memory_context: str, observation: str, mode: str, infos: dict[str, Any]) -> str:
    """Arma el mensaje del turno: memoria, observación actual y comandos válidos o guía de comandos."""
    if validate_command_mode(mode) == "admissible":
        commands_list_str = "\n".join(f"- {cmd}" for cmd in infos["admissible_commands"])
        commands_section = f"VALID COMMANDS:\n{commands_list_str}"
    else:
        templates_str = "\n".join(f"- {tpl}" for tpl in infos["command_templates"])
        commands_section = (
            f"COMMAND GUIDE:\nVerbs: {', '.join(infos['verbs'])}\nTemplates:\n{templates_str}"
        )
    return (
        f"MEMORY:\n{memory_context or EMPTY_MEMORY}\n\n"
        f"CURRENT OBSERVATION:\n{observation}\n\n"
        f"{commands_section}\n\n"
        "What is your next action?"
    )


# Prompt de los sondeos de memoria: preguntas sobre el juego que el agente responde con `answer_question`
PROBE_SYSTEM_PROMPT = """You are an autonomous agent playing an interactive text adventure game in TextWorld.
The game is paused and you are asked a question about it.

You receive:
- MEMORY: information about previous turns provided by your memory system (it may be empty).
- CURRENT OBSERVATION: what the game shows you now.
- QUESTION: what you must answer.

RULES:
1. Answer by calling the `answer_question` tool exactly once, with a short answer in the format the question asks for.
2. Use only what you know from MEMORY and CURRENT OBSERVATION. If you do not know, answer 'unknown'.
"""


# Bloque que solo tiene el agente ABM: describe su memoria y exige mantenerla, sin consejos de estrategia para jugar.
# Es la única diferencia de prompt entre los agentes (ver documents/diseno_abm.md).
ABM_DECISION_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY shows a map that only you maintain: your goal, what you carry, your current room, the rooms next to it and your most recent turns. It contains only what you write with these tools. Nothing is recorded automatically, not even your own moves.
- To write: move_player, set_exit, place_object, set_goal.
- To look up what MEMORY does not show: lookup, path_to.
You must keep the map up to date: every turn, before `execute_action`, write what CURRENT OBSERVATION shows that MEMORY does not have yet (your room, its exits and the objects you see).
You can call these tools during up to {memory_rounds} rounds, and you see each result before continuing. They do not use a game turn. A result starting with ERROR means nothing was written, and it explains why. `execute_action` ends your turn.
"""

ABM_PROBE_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY shows a map that you maintained during the game. To look up what it does not show, you can call lookup and path_to during up to {memory_rounds} rounds before `answer_question`.
"""


def build_abm_prompt(base_prompt: str, block: str, max_tool_rounds: int) -> str:
    """Agrega al prompt común el bloque del ABM. La última ronda de cada turno solo admite la herramienta final."""
    return base_prompt + block.format(memory_rounds=max(0, max_tool_rounds - 1))


def build_probe_message(memory_context: str, observation: str, question: str) -> str:
    """Arma el mensaje de un sondeo: memoria, observación actual y la pregunta."""
    return (
        f"MEMORY:\n{memory_context or EMPTY_MEMORY}\n\n"
        f"CURRENT OBSERVATION:\n{observation}\n\n"
        f"QUESTION:\n{question}"
    )
