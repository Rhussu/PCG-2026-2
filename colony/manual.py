"""El manual de la colonia: las reglas del mundo en texto, generadas desde el `WorldSpec` (nunca escritas a mano).

Es lo que le entregan al robot al llegar: el mapa, las rutinas de los robots, cómo se gastan y recargan las reservas,
las tormentas y el día y la noche. Trae **solo reglas, nunca estado**: no dice en qué parte de su rutina está cada
robot ni el nivel de cada reserva, y de una tormenta solo los rangos; lo demás hay que observarlo. Así todos los agentes pueden partir sabiendo
cómo funciona la colonia y la comparación mide cómo llevan el estado en el tiempo.

En el archivo del mundo:

    manual:
      contents: [map, robots, reserves, storms]   # qué trae (por defecto, todo)
      show: first_turn                            # first_turn | every_turn | never
      consult: true                               # invita a releerlo con read_manual: esa herramienta la ofrece
                                                  # el agente, con el texto que va en infos["manual"]
"""
from __future__ import annotations

from typing import Any

from colony.missions import RECHARGE_TICKS
from colony.processes import Cycle, RestingCycle, Supply, WanderRules
from colony.world import WorldSpec

CONTENTS = ("map", "robots", "reserves", "storms")
SHOW = ("first_turn", "every_turn", "never")


def settings(config: dict[str, Any]) -> dict[str, Any] | None:
    """La configuración del manual con sus valores por defecto, o None si el mundo no tiene manual."""
    manual = config.get("manual")
    if not manual:
        return None
    return {
        "contents": list(manual.get("contents", CONTENTS)),
        "show": manual.get("show", "first_turn"),
        "consult": bool(manual.get("consult", True)),
    }


def validate(manual: Any, errors: list[str]) -> None:
    if manual is None or manual is False:
        return
    if not isinstance(manual, dict):
        errors.append("manual: debe ser un mapa (contents, show, consult).")
        return
    for item in manual.get("contents", CONTENTS):
        if item not in CONTENTS:
            errors.append(f"manual.contents: '{item}' no es uno de {', '.join(CONTENTS)}.")
    if manual.get("show", "first_turn") not in SHOW:
        errors.append(f"manual.show: debe ser uno de {', '.join(SHOW)}.")


# ---------------------------------------------------------------------- cada pieza en texto

def describe_routine(cycle: Cycle) -> str:
    """Una rutina de robot: sus paradas con horas y lo que hace, y cada cuánto se repite."""
    if cycle.period == 1:
        return "it stays parked and does not move (where it is parked, you must find out)"
    stops = " -> ".join(f"{s.activity} at the {s.sector} ({s.ticks} h)" for s in cycle.waypoints())
    night = ""
    if isinstance(cycle, RestingCycle):
        night = (f"; at night ({cycle.clock.sunset:02d}:00 to {cycle.clock.sunrise:02d}:00) it stops wherever it is "
                 "and rests, and at sunrise it goes on with its routine from that same point")
    hours = "working h" if night else "h"
    return (f"{stops}, driving between stops by the shortest roads (the trip is part of the routine); "
            f"one full loop every {cycle.period} {hours}, repeated forever{night}")


def describe_storm(rules: WanderRules) -> str:
    def span(bounds: tuple[int, int]) -> str:
        return f"{bounds[0]}" if bounds[0] == bounds[1] else f"{bounds[0]} to {bounds[1]}"
    return (f"it appears over any sector, without warning; it stays {span(rules.hours)} h over each sector and crosses "
            f"{span(rules.sectors)} neighboring sectors before it vanishes; then it is calm for {span(rules.calm)} h. It "
            "follows no route and no schedule")


def describe_supply(supply: Supply) -> str:
    consume = supply.consume
    rate = consume.rate
    if consume.varies:
        drains = f"drains {rate:g}% per hour by day and {consume.night_rate:g}% per hour at night"
    else:
        drains = f"drains {rate:g}% per hour" if rate > 0 else "does not drain"
    if supply.charge is None:
        refill = "a recharge fills it at once"
    else:
        refill = f"a recharge takes you {RECHARGE_TICKS} h and the reserve is full {supply.charge.duration} h after you start it"
    if consume.varies or rate <= 0:
        return f"{drains}; {refill}"
    return f"{drains}, from 100% it lasts {consume.capacity / rate:.0f} h; {refill}"


# ---------------------------------------------------------------------- el manual completo

def build_manual(spec: WorldSpec, contents: list[str] | tuple[str, ...] = CONTENTS) -> str:
    """El manual de un mundo, con las secciones pedidas."""
    lines = [f"COLONY MANUAL{f' ({spec.name})' if spec.name else ''}: the rules of this colony. It never tells you "
             "the current state (where each robot or storm is now, or the level of each reserve): that you must "
             "observe."]
    graph = spec.graph
    if "map" in contents:
        lines.append("MAP (sectors and the roads between them, with the hours a whole road takes):")
        for name, sector in spec.sectors.items():
            kind = "pressurized module" if sector.pressurized else "outside"
            roads = ", ".join(
                f"{n} {int(graph.edges[name, n]['cost'])} h{' (airlock)' if graph.edges[name, n]['airlock'] else ''}"
                for n in sorted(graph.neighbors(name), key=lambda n: (graph.edges[name, n]["cost"], n)))
            lines.append(f"- {name} ({kind}): {sector.description}. Roads: {roads}.")
    if "robots" in contents and spec.robots:
        lines.append("ROBOTS (they follow their routine on their own; you do not control them):")
        for robot in spec.robots:
            lines.append(f"- {robot.label} ({robot.kind}): {describe_routine(robot.cycle)}.")
    if "reserves" in contents and spec.modules:
        lines.append("RESERVES (only you recharge them, with 'recharge <reserve>' in its sector):")
        for module in spec.modules:
            lines.append(f"- {module.label} ({module.sector}): {describe_supply(module.supply)}.")
    if "storms" in contents and spec.storms:
        lines.append("STORMS (while a storm is over a sector, every road into or out of that sector is closed; you "
                     "can see a storm from its sector and from the sectors next to it):")
        for storm in spec.storms:
            lines.append(f"- {storm.label}: {describe_storm(storm.wander.rules)}.")
    if spec.daynight is not None:
        lines.append(f"DAY AND NIGHT: daylight from {spec.daynight.sunrise:02d}:00 to {spec.daynight.sunset:02d}:00.")
    return "\n".join(lines)
