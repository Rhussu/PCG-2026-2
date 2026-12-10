"""Misiones: el objetivo y la condición de término de un mundo. Sus parámetros van en el archivo del mundo
(`mission:` en `worlds/...yaml`); aquí solo están las reglas de cada tipo.

- `intercept`: entregar `item` al robot `target` antes del plazo (hay que estar en su sector y usar `give part to X`).
- `keep_alive`: con `goal: survive`, que ninguna reserva llegue a 0 antes del plazo; con `goal: threshold`, subirlas
  todas sobre `threshold` antes del plazo.

Escalera de niveles de Colonia Ares (`worlds/ares/`, mismo mapa):
- L0: colonia quieta (control). Robots estacionados, reservas que no se gastan, sin esclusas.
- L1: esclusas (moverse por una cuesta más) y reservas que se gastan y se recargan con demora.
- L2: además, robots con rutina y ciclo de sol y noche.
- L3 (solo keep_alive, "exploración"): más reservas repartidas por la colonia, tasas más dispares y más tiempo. Una
  vuelta completa dura más de lo que aguanta la reserva más rápida: hay que volver a ella fuera de turno sabiendo
  cuánto le queda, mientras se explora un mapa que no se conoce.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from colony.world import ColonyModel, WorldSpec, format_clock

RECHARGE_TICKS = 2  # Lo que tarda el robot en conectar la recarga
CHARGE_DELAY = 3  # Las reservas de Colonia Ares quedan llenas 3 h después de conectarlas (desde L1)
KEEP_THRESHOLD = 80  # Meta de keep_alive en L0 de Colonia Ares
PART = "spare part"


def _deadline(spec: WorldSpec, horizon: int) -> str:
    return f"{format_clock(spec.start_hour, horizon)} (tick {horizon})"


def charge_hours(spec: WorldSpec) -> int | None:
    """Horas que tarda en llenarse una reserva después de conectarla (la de la primera que se recarga con demora)."""
    return next((m.supply.charge.duration for m in spec.modules if m.supply.charge is not None), None)


def objective_intercept(spec: WorldSpec, horizon: int) -> str:
    target = spec.mission["target"]
    robot = next(r for r in spec.robots if r.rid == target)
    item = spec.mission.get("item", PART)
    return (f"Deliver the {item} you carry to {robot.label}, a {robot.kind} that works around the colony, before "
            f"{_deadline(spec, horizon)}. You must be in the same sector as {target} and use "
            f"'give part to {target}'.")


def objective_keep_alive(spec: WorldSpec, horizon: int) -> str:
    names = ", ".join(f"the {m.label.lower()} ({m.sector})" for m in spec.modules)
    if spec.mission.get("goal") == "threshold":
        return (f"Bring every module reserve to at least {spec.mission['threshold']}% before "
                f"{_deadline(spec, horizon)}: {names}. Use 'recharge <module>' while you are in the module's sector.")
    delay = charge_hours(spec)
    refill = (f"a recharge fills the reserve {delay} h after you start it" if delay
              else "a recharge fills the reserve at once")
    return (f"Keep the colony alive until {_deadline(spec, horizon)}: {names} drain over time, each at its own "
            f"rate, and none may reach 0%. Use 'recharge <module>' while you are in the module's sector; {refill}.")


def status_intercept(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    if flags.get("delivered"):
        return "won"
    return "lost" if model.tick >= horizon else None


def status_keep_alive(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    levels = [m.level for m in model.modules.values()]
    if model.spec.mission.get("goal") == "threshold":
        if all(level >= model.spec.mission["threshold"] for level in levels):
            return "won"
        return "lost" if model.tick >= horizon else None
    if any(level <= 0 for level in levels):
        return "lost"
    return "won" if model.tick >= horizon else None


@dataclass(frozen=True)
class Mission:
    mid: str
    title: str
    actions: frozenset[str]  # Acciones propias de la misión, además de moverse y esperar
    objective: Callable[[WorldSpec, int], str]
    status: Callable[[ColonyModel, int, dict[str, Any]], str | None]
    primitives: tuple[str, ...]  # Las que necesita en su nivel más alto (para el informe)


MISSIONS: dict[str, Mission] = {m.mid: m for m in [
    Mission("intercept", "Interceptar al rover M2", frozenset({"give"}), objective_intercept, status_intercept,
            ("cycle",)),
    Mission("keep_alive", "Mantener vivos los módulos", frozenset({"recharge"}), objective_keep_alive,
            status_keep_alive, ("consume", "timer")),
]}


def get_mission(mid: str) -> Mission:
    if mid not in MISSIONS:
        raise ValueError(f"Misión desconocida: '{mid}'. Misiones: {', '.join(MISSIONS)}")
    return MISSIONS[mid]
