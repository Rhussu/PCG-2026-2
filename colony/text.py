"""La percepción del robot en prosa (en inglés, como el resto del prompt)."""
from __future__ import annotations

from typing import Any

from colony.world import SECTORS


def describe_robot(robot: dict[str, Any]) -> str:
    activity = robot["activity"]
    if activity == "parked":
        return f"{robot['label']} ({robot['kind']}): parked."
    return f"{robot['label']} ({robot['kind']}): {activity}, {robot['ticks_left']} h before it moves on."


def describe_module(module: dict[str, Any]) -> str:
    text = f"{module['label']} at {module['level']}%"
    if module["charge_left"] is not None:
        text += f", charging (full in {module['charge_left']} h)"
    return text + "."


def render_observation(perception: dict[str, Any], objective: str, feedback: str) -> str:
    """Observación de un turno: misión (en cada turno), hora, resultado de la última acción y lo que hay en el
    sector. Solo muestra lo que el robot percibe: su sector y lo que hay en él.
    """
    daylight = perception["daylight"]
    light = "" if daylight is None else (" Daylight." if daylight else " Night.")
    sector = perception["sector"]
    exits = ", ".join(
        f"{e['sector']} ({e['ticks']} h{', airlock' if e['airlock'] else ''})" for e in perception["exits"]
    )
    robots = perception["robots"]
    modules = perception["modules"]
    lines = [
        f"MISSION: {objective}",
        f"TIME: {perception['clock']} (tick {perception['tick']}).{light}",
        f"LAST ACTION: {feedback}",
        f"LOCATION: {sector}, {SECTORS[sector].description}.",
        f"EXITS: {exits}.",
    ]
    if modules:
        lines.append("MODULE HERE: " + " ".join(describe_module(m) for m in modules))
    lines.append("ROBOTS HERE: " + (" ".join(describe_robot(r) for r in robots) if robots else "none."))
    carrying = perception["carrying"]
    lines.append(f"YOU CARRY: {', '.join(carrying) if carrying else 'nothing'}.")
    return "\n".join(lines)
