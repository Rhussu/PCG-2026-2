from __future__ import annotations

from typing import Any

COMMAND_MODES = ("admissible", "free_guided")
ENVIRONMENTS = ("textworld", "colony")

# Introducción de cada entorno; el resto del prompt es común. La de TextWorld es la de siempre.
_INTROS = {
    "textworld": (
        "You are an autonomous agent playing an interactive text adventure game in TextWorld.\n"
        "Your goal is to explore the environment, complete the quest, and win the game."
    ),
    "colony": (
        "You are a maintenance robot working on the ground in a Mars colony. Earth is too far away to control you "
        "remotely and there are no global sensors: you only perceive the sector you are in. "
        "Your goal is to accomplish the MISSION.\n"
        "Every command takes colony time (hours), and the colony may keep changing while you act or travel. "
        "You discover the colony map as you move, one corridor at a time: in a sector, 'go to road to X' takes "
        "you onto the road to the neighboring sector X; on a road, 'go to X' takes you off it at either end. "
        "'wait <hours>' waits the hours you write (for example 'wait 5')."
    ),
}

# Prompt base común a todos los agentes LLM (en inglés para el modelo): solo cambia el bloque MEMORY.
# El bloque de comandos depende del modo: lista de comandos válidos o guía de verbos y plantillas.
_SYSTEM_PROMPT_TEMPLATE = """{intro}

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


def validate_environment(environment: str) -> str:
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Entorno desconocido: '{environment}'. Entornos válidos: {', '.join(ENVIRONMENTS)}")
    return environment


def build_system_prompt(mode: str, environment: str = "textworld") -> str:
    return _SYSTEM_PROMPT_TEMPLATE.format(intro=_INTROS[validate_environment(environment)],
                                          **_MODE_TEXT[validate_command_mode(mode)])


def build_turn_message(memory_context: str, observation: str, mode: str, infos: dict[str, Any],
                       mission: str | None = None, manual: str | None = None) -> str:
    """Arma el mensaje del turno: memoria, misión (solo en la colonia; en TextWorld recordarla es parte de lo que se
    mide), observación actual y comandos válidos o guía de comandos.
    """
    if validate_command_mode(mode) == "admissible":
        notes = infos.get("command_notes") or {}
        commands_list_str = "\n".join(
            f"- {cmd} ({notes[cmd]})" if notes.get(cmd) else f"- {cmd}" for cmd in infos["admissible_commands"]
        )
        commands_section = f"VALID COMMANDS:\n{commands_list_str}"
    else:
        templates_str = "\n".join(f"- {tpl}" for tpl in infos["command_templates"])
        commands_section = (
            f"COMMAND GUIDE:\nVerbs: {', '.join(infos['verbs'])}\nTemplates:\n{templates_str}"
        )
    mission_section = f"MISSION:\n{mission}\n\n" if mission else ""
    manual_section = f"{manual}\n\n" if manual else ""  # El manual en cada turno (manual.show: every_turn)
    return (
        f"MEMORY:\n{memory_context or EMPTY_MEMORY}\n\n"
        f"{mission_section}"
        f"{manual_section}"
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

_COLONY_PROBE_INTRO = """You are a maintenance robot working on the ground in a Mars colony.
The mission is paused and you are asked a question about the colony."""


def build_probe_system_prompt(environment: str = "textworld") -> str:
    """Prompt de los sondeos; en TextWorld es PROBE_SYSTEM_PROMPT tal cual."""
    if validate_environment(environment) == "textworld":
        return PROBE_SYSTEM_PROMPT
    first_two = "\n".join(PROBE_SYSTEM_PROMPT.split("\n")[:2])
    return PROBE_SYSTEM_PROMPT.replace(first_two, _COLONY_PROBE_INTRO, 1)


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


def build_probe_message(memory_context: str, observation: str, question: str, manual: str | None = None) -> str:
    """Arma el mensaje de un sondeo: memoria, (el manual, si va en cada turno), observación actual y la pregunta."""
    manual_section = f"{manual}\n\n" if manual else ""
    return (
        f"MEMORY:\n{memory_context or EMPTY_MEMORY}\n\n"
        f"{manual_section}"
        f"CURRENT OBSERVATION:\n{observation}\n\n"
        f"QUESTION:\n{question}"
    )


# Bloque del agente con memoria-simulación (reglas oráculo): describe la memoria y sus consultas, sin consejos de
# estrategia. Es la única diferencia de prompt con los demás agentes.
SIM_DECISION_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY includes COLONY ESTIMATE, a simulation of the colony that knows the colony's true rules: each robot's routine, how fast each reserve drains and how long a recharge takes. It is updated automatically with everything you perceive, and it projects what you saw before to the present. For what you have never seen, it only gives what the rules guarantee. It also shows how many hours away each reserve is by the routes you know, your TIME BUDGET (how long you can spend before you must start towards the reserve that would run out first) and the TIME BUDGET you would have ON ARRIVAL at each sector your next move leads to.
To ask the simulation about the future, you can call predict and next_visit during up to {memory_rounds} rounds, and you see each result before continuing. They do not use colony time. `execute_action` ends your turn.
"""

SIM_PROBE_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY includes COLONY ESTIMATE, a simulation of the colony projected to the present from what you perceived. To ask it about the future, you can call predict and next_visit during up to {memory_rounds} rounds before `answer_question`.
"""

# Bloque del control sin proyección (sim_snapshot): la misma memoria automática, sin reglas ni consultas.
SNAPSHOT_DECISION_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY includes COLONY RECORD: the last time you perceived each robot and reserve (where, what it was doing or its level, and how many hours ago), and how many hours away each reserve is by the routes you know. It is updated automatically with everything you perceive, and it keeps each record as it was until you perceive that robot or reserve again.
"""

SNAPSHOT_PROBE_BLOCK = """
YOUR MEMORY SYSTEM:
MEMORY includes COLONY RECORD: the last time you perceived each robot and reserve, and how many hours ago.
"""
