"""Cómo terminó una partida de la colonia: estadísticas en vez de ganar o perder (decisión del usuario, 9-dic).

- Reservas (keep_alive): una reserva en 0 queda fuera de servicio hasta que se la recarga, y la partida sigue hasta el
  plazo. La métrica principal es `reserve_hours_at_zero`: la suma, sobre las reservas, de las horas que pasó cada una
  en 0 (0 es perfecto; una reserva olvidada pesa más que varias que tocaron 0 un rato). Además, por reserva: el nivel
  mínimo, las horas en 0 y cuántas veces se vació; las horas con alguna reserva en 0 y la reserva más olvidada.
- Entrega: si se entregó y `delivery_hours`, las horas hasta entregar (el plazo si no se entregó); también
  `pickup_hours`, las horas hasta recogerlo.

Se calcula desde `env.truth` (un frame por hora, del tick 0 al último jugado): cada frame de la hora 1 en adelante
cuenta una hora con el estado que tenía el mundo al terminarla.
"""
from __future__ import annotations

from typing import Any


def reserve_stats(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Estadísticas de las reservas a lo largo de la partida (vacío si el mundo no tiene reservas)."""
    if not frames or not frames[0].get("modules"):
        return {}
    mids = list(frames[0]["modules"])
    per: dict[str, dict[str, Any]] = {
        mid: {"min_level": float(frames[0]["modules"][mid]["level"]), "hours_at_zero": 0, "times_emptied": 0}
        for mid in mids}
    any_zero = 0
    previous = {mid: frames[0]["modules"][mid]["level"] for mid in mids}
    for frame in frames[1:]:
        zero_now = False
        for mid in mids:
            level = frame["modules"][mid]["level"]
            stats = per[mid]
            stats["min_level"] = min(stats["min_level"], float(level))
            if level <= 0:
                stats["hours_at_zero"] += 1
                zero_now = True
                if previous[mid] > 0:
                    stats["times_emptied"] += 1
            previous[mid] = level
        any_zero += zero_now
    for stats in per.values():
        stats["min_level"] = round(stats["min_level"], 1)
    worst = max(mids, key=lambda mid: (per[mid]["hours_at_zero"], -per[mid]["min_level"]))
    return {
        "reserve_hours_at_zero": sum(s["hours_at_zero"] for s in per.values()),
        "hours_any_at_zero": any_zero,
        "most_forgotten": worst if per[worst]["hours_at_zero"] > 0 else None,
        "reserves": per,
    }


def delivery_stats(delivered_at: int | None, horizon: int, taken_at: int | None = None) -> dict[str, Any]:
    """Si se entregó y las horas hasta entregar (el plazo si no); también cuándo se recogió el objeto."""
    return {"delivered": delivered_at is not None,
            "delivery_hours": delivered_at if delivered_at is not None else horizon,
            "taken": taken_at is not None,
            "pickup_hours": taken_at if taken_at is not None else horizon}


def reserve_labels(session: dict[str, Any]) -> dict[str, str]:
    """El nombre de cada reserva según las reglas guardadas en un session.json."""
    rules = (session.get("environment") or {}).get("rules") or {}
    return {mid: m.get("label", mid) for mid, m in (rules.get("modules") or {}).items()}


def describe_outcome(outcome: dict[str, Any], labels: dict[str, str] | None = None) -> str:
    """Una línea en español para la consola y la visualización."""
    labels = labels or {}
    parts = []
    if "reserve_hours_at_zero" in outcome:
        hours = outcome["reserve_hours_at_zero"]
        text = f"{hours} horas-reserva en 0"
        if outcome.get("most_forgotten"):
            text += f" (la más olvidada: {labels.get(outcome['most_forgotten'], outcome['most_forgotten'])})"
        parts.append(text)
    if "delivered" in outcome:
        if outcome["delivered"]:
            parts.append(f"recogido a las {outcome['pickup_hours']} h y entregado a las {outcome['delivery_hours']} h")
        else:
            parts.append("recogido, sin entregar" if outcome.get("taken") else "sin recoger ni entregar")
    return " · ".join(parts)
