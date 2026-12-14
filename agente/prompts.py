from __future__ import annotations

from typing import Any

_INTRO = (
    "You are a maintenance robot working on the ground in a Mars colony. Earth is too far away to control you "
    "remotely and there are no global sensors: you only perceive the sector you are in. "
    "Your goal is to accomplish the MISSION.\n"
    "Every command takes colony time (hours), and the colony may keep changing while you act or travel. "
    "You move one corridor at a time: in a sector, 'go to road to X' takes "
    "you onto the road to the neighboring sector X; on a road, 'go to X' takes you off it at either end. "
    "'wait <hours>' waits the hours you write (for example 'wait 5')."
)

# Prompt base común a todos los agentes LLM (en inglés para el modelo): solo cambia el bloque MEMORY.
SYSTEM_PROMPT = _INTRO + """

Each turn you receive:
- MEMORY: information about previous turns provided by your memory system (it may be empty).
- CURRENT OBSERVATION: what the game shows you now.
- VALID COMMANDS: the commands you can use this turn.

RULES:
1. Act by calling the `execute_action` tool exactly once, with exactly one command from VALID COMMANDS.
2. Do not write explanations: only the tool call is executed.
"""

EMPTY_MEMORY = "(empty)"


def build_turn_message(memory_context: str, observation: str, infos: dict[str, Any], mission: str | None = None,
                       manual: str | None = None) -> str:
    """Arma el mensaje del turno: memoria, misión, (el manual, si va en cada turno), observación actual y comandos
    válidos.
    """
    notes = infos.get("command_notes") or {}
    commands_list_str = "\n".join(
        f"- {cmd} ({notes[cmd]})" if notes.get(cmd) else f"- {cmd}" for cmd in infos["admissible_commands"]
    )
    commands_section = f"VALID COMMANDS:\n{commands_list_str}"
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


# Prompt de los sondeos de memoria: preguntas sobre la colonia que el agente responde con `answer_question`
PROBE_SYSTEM_PROMPT = """You are a maintenance robot working on the ground in a Mars colony.
The mission is paused and you are asked a question about the colony.

You receive:
- MEMORY: information about previous turns provided by your memory system (it may be empty).
- CURRENT OBSERVATION: what the game shows you now.
- QUESTION: what you must answer.

RULES:
1. Answer by calling the `answer_question` tool exactly once, with a short answer in the format the question asks for.
2. Use only what you know from MEMORY and CURRENT OBSERVATION. If you do not know, answer 'unknown'.
"""


def build_memory_prompt(base_prompt: str, block: str, max_tool_rounds: int) -> str:
    """Agrega al prompt común el bloque que describe la memoria del agente. La última ronda de cada turno solo admite
    la herramienta final.
    """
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
