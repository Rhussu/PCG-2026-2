"""Misiones: el objetivo y cuándo termina la partida. Sus parámetros van en el archivo del mundo (`mission:` en
`worlds/...yaml`); aquí solo están las reglas de cada tipo. No hay ganar ni perder (decisión del usuario, 9-dic): la
partida termina y `colony.outcome` dice cómo le fue. `status` devuelve None mientras sigue, o el motivo del término:
`time_up` (llegó el plazo) o `delivered` (se entregó lo que había que entregar).

- `deliver`: llevar `item` del robot `from` al robot `to` (los dos siguen su rutina): recogerlo con
  `take <item> from X` y entregarlo con `give <item> to Y`, estando en el sector de cada uno. Termina al entregar o en
  el plazo; se mide en horas hasta entregar.
- `keep_alive`: mantener las reservas. Una reserva en 0 queda fuera de servicio hasta recargarla y la partida sigue
  hasta el plazo; se mide en horas-reserva en 0.
- Varias a la vez (`type: [keep_alive, deliver]`, Level 3 y 4): los objetivos y las acciones se juntan, y la partida
  termina solo en el plazo (la entrega no la termina); se mide con las métricas de cada una.

Los niveles de Colonia Ares (`worlds/ares.yaml`) eligen la misión y qué partes del mundo funcionan: Level 1K y 2K son
keep_alive; 1I y 2I, deliver; 3 y 4 juntan las dos (ver el comentario del archivo).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from colony.world import ColonyModel, WorldSpec, format_clock

RECHARGE_TICKS = 2  # Lo que tarda el robot en conectar la recarga
CHARGE_DELAY = 3  # Las reservas de Colonia Ares quedan llenas 3 h después de conectarlas
ITEM = "spare part"  # Lo que se entrega si la misión no dice otra cosa


def _deadline(spec: WorldSpec, horizon: int) -> str:
    return f"{format_clock(spec.start_hour, horizon)} (tick {horizon})"


def charge_hours(spec: WorldSpec) -> int | None:
    """Horas que tarda en llenarse una reserva después de conectarla (la de la primera que se recarga con demora)."""
    return next((m.supply.charge.duration for m in spec.modules if m.supply.charge is not None), None)


def _robot(spec: WorldSpec, rid: str):
    return next(r for r in spec.robots if r.rid == rid)


def objective_deliver(spec: WorldSpec, horizon: int) -> str:
    mission = spec.mission
    item = mission.get("item", ITEM)
    source, target = _robot(spec, mission["from"]), _robot(spec, mission["to"])
    alone = not isinstance(mission.get("type"), list)  # Con otra misión, la entrega no termina la partida
    when = (f"the mission ends with the delivery, at {_deadline(spec, horizon)} at the latest" if alone
            else f"deliver it by {_deadline(spec, horizon)}")
    return (f"{source.label}, a {source.kind}, carries the {item}. Take it from {source.rid} "
            f"('take {item} from {source.rid}' in the same sector) and deliver it to {target.label}, a {target.kind} "
            f"('give {item} to {target.rid}' in the same sector), as soon as you can: {when}. Both robots follow "
            f"their routines around the colony.")


def objective_keep_alive(spec: WorldSpec, horizon: int) -> str:
    names = ", ".join(f"the {m.label.lower()} ({m.sector})" for m in spec.modules)
    delay = charge_hours(spec)
    refill = (f"a recharge fills the reserve {delay} h after you start it" if delay
              else "a recharge fills the reserve at once")
    return (f"Keep the colony running until {_deadline(spec, horizon)}: {names} drain over time, each at its own "
            f"rate. A reserve at 0% is out of service until you recharge it: keep the hours that reserves spend at 0% "
            f"as low as possible. Use 'recharge <module>' while you are in the module's sector; {refill}.")


def status_deliver(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    if flags.get("delivered"):
        return "delivered"
    return "time_up" if model.tick >= horizon else None


def status_keep_alive(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    return "time_up" if model.tick >= horizon else None


@dataclass(frozen=True)
class Mission:
    mid: str
    title: str
    actions: frozenset[str]  # Acciones propias de la misión, además de moverse y esperar
    objective: Callable[[WorldSpec, int], str]
    status: Callable[[ColonyModel, int, dict[str, Any]], str | None]
    primitives: tuple[str, ...]  # Las que necesita en su nivel más alto (para el informe)


MISSIONS: dict[str, Mission] = {m.mid: m for m in [
    Mission("deliver", "Llevar una pieza de un robot a otro", frozenset({"take", "give"}), objective_deliver,
            status_deliver, ("cycle",)),
    Mission("keep_alive", "Mantener vivos los módulos", frozenset({"recharge"}), objective_keep_alive,
            status_keep_alive, ("consume", "timer")),
]}


def combine(parts: list[Mission]) -> Mission:
    """Varias misiones a la vez: se juntan los objetivos y las acciones; termina solo en el plazo."""
    def objective(spec: WorldSpec, horizon: int) -> str:
        return " ALSO: ".join(part.objective(spec, horizon) for part in parts)

    def status(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
        return "time_up" if model.tick >= horizon else None

    return Mission("+".join(p.mid for p in parts), " y ".join(p.title for p in parts),
                   frozenset().union(*(p.actions for p in parts)), objective, status,
                   tuple(dict.fromkeys(x for p in parts for x in p.primitives)))


def mission_id(kind: str | list[str]) -> str:
    """El id de la misión de un mundo: "keep_alive", "deliver" o, si son varias, "keep_alive+deliver"."""
    return "+".join(kind) if isinstance(kind, list) else str(kind)


def get_mission(mid: str) -> Mission:
    """Una misión por su id; con "+", varias a la vez (`combine`)."""
    parts = mid.split("+")
    for part in parts:
        if part not in MISSIONS:
            raise ValueError(f"Misión desconocida: '{part}'. Misiones: {', '.join(MISSIONS)}")
    return MISSIONS[mid] if len(parts) == 1 else combine([MISSIONS[p] for p in parts])
