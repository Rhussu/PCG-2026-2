"""El texto que lee un agente de lenguaje en cada turno. Lo usan la visualización y la validación (cuánto ocupa un turno).
"""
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

# Prompt base, común a todos los agentes (en inglés para el modelo): solo cambia lo que va en MEMORY.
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
