"""La percepción del robot en prosa (en inglés, como el resto del prompt)."""
from __future__ import annotations

from typing import Any


def describe_robot(robot: dict[str, Any]) -> str:
    activity = robot["activity"]
    carrying = "".join(f", carrying the {item}" for item in robot.get("carrying") or [])
    if robot.get("resting"):
        return (f"{robot['label']} ({robot['kind']}): resting for the night ({robot['resting']} h until sunrise); "
                f"then {activity}, {robot['ticks_left']} h before it moves on{carrying}.")
    if activity == "parked":
        return f"{robot['label']} ({robot['kind']}): parked{carrying}."
    return f"{robot['label']} ({robot['kind']}): {activity}, {robot['ticks_left']} h before it moves on{carrying}."


def describe_module(module: dict[str, Any]) -> str:
    text = f"{module['label']} at {module['level']}%"
    if module["charge_left"] is not None:
        text += f", charging (full in {module['charge_left']} h)"
    elif module["level"] <= 0:
        text += ", OUT OF SERVICE until you recharge it"
    return text + "."


def _location_lines(perception: dict[str, Any]) -> list[str]:
    road = perception.get("road")
    if road:
        airlock = ", which crosses an airlock" if road["airlock"] else ""
        return [
            f"LOCATION: on the road between the {road['from']} and the {road['to']}{airlock}. "
            f"You came from the {road['from']}.",
            f"WAYS OFF THE ROAD: {road['to']} ({road['ticks']} h), {road['from']} ({road['ticks']} h).",
        ]
    sector = perception["sector"]
    exits = ", ".join(
        f"{e['sector']} ({e['ticks']} h{', airlock' if e['airlock'] else ''})" for e in perception["exits"]
    )
    return [f"LOCATION: {sector}, {perception['description']}.", f"EXITS: {exits}."]


def _storm_lines(perception: dict[str, Any]) -> list[str]:
    """Las tormentas a la vista y los caminos que cierran (solo si hay alguna)."""
    here = perception.get("sector")
    storms = perception.get("storms") or []
    lines = []
    if storms:
        seen = []
        for storm in storms:
            where = "right here" if storm["sector"] == here else f"over the {storm['sector']}"
            seen.append(f"{storm['label']} {where}, it moves on in {storm['ticks_left']} h.")
        lines.append("STORMS IN SIGHT: " + " ".join(seen))
    closed = perception.get("closed_roads") or []
    if closed:
        lines.append("CLOSED ROADS: " + ", ".join(f"the road to the {c}" for c in closed)
                     + " (a storm closes every road into or out of the sector it is over).")
    return lines


def render_observation(perception: dict[str, Any], objective: str, feedback: str) -> str:
    """Observación de un turno: hora, resultado de la última acción y lo que hay donde está el robot (un sector o un
    camino). Solo muestra lo que el robot percibe. La misión (`objective`) no va aquí: el mensaje del turno la muestra
    una vez por turno; si fuera en cada observación, se repetiría en cada turno que guarda la memoria.
    """
    daylight = perception["daylight"]
    light = "" if daylight is None else (" Daylight." if daylight else " Night.")
    lines = [
        f"TIME: {perception['clock']} (tick {perception['tick']}).{light}",
        f"LAST ACTION: {feedback}",
        *_location_lines(perception),
    ]
    modules = perception["modules"]
    if modules:
        lines.append("MODULE HERE: " + " ".join(describe_module(m) for m in modules))
    lines += _storm_lines(perception)
    robots = perception["robots"]
    lines.append("ROBOTS HERE: " + (" ".join(describe_robot(r) for r in robots) if robots else "none."))
    carrying = perception["carrying"]
    lines.append(f"YOU CARRY: {', '.join(carrying) if carrying else 'nothing'}.")
    return "\n".join(lines)
