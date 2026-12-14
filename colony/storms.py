"""Lo que se puede suponer de las tormentas a partir de lo que se ve de ellas.

Una tormenta no avisa ni se puede proyectar: aparece, se mueve y se va al azar (`colony.processes.Wander`), y el robot ve
que está, no cuánto le queda. Lo único que dan las reglas es entre cuánto y cuánto dura sobre un sector. `StormWatch` lleva
esa cuenta; la usan la memoria-simulación, las políticas fijas y el techo.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

from colony.processes import WanderRules


@dataclass
class Sighting:
    """Lo último que se vio de una tormenta: sobre qué sector, desde y hasta qué hora, y si ya se vio que se fue."""

    sector: str
    first: int
    last: int
    gone: bool = False


class StormWatch:
    def __init__(self, rules: dict[str, WanderRules]) -> None:
        self.rules = rules
        self.seen: dict[str, Sighting] = {}

    def ingest(self, perception: dict[str, Any]) -> None:
        tick = int(perception["tick"])
        if perception.get("road"):
            in_sight = {perception["road"]["from"], perception["road"]["to"]}
        else:
            in_sight = {perception["sector"], *(e["sector"] for e in perception["exits"])}
        now = {storm["sid"]: storm["sector"] for storm in perception.get("storms", [])}
        for sid, sector in now.items():
            old = self.seen.get(sid)
            # Si pasó menos que la calma mínima, es la misma estadía (dentro de una aparición no repite sectores)
            if old and not old.gone and old.sector == sector and tick - old.last < max(1, self.rules[sid].calm[0]):
                old.last = tick
            else:
                self.seen[sid] = Sighting(sector, tick, tick)
        for sid, old in self.seen.items():
            if sid not in now and not old.gone and old.sector in in_sight:
                old.gone = True

    def until(self, sid: str) -> int | None:
        """La hora en que, a más tardar, deja el sector donde se la vio (None si no se ha visto o ya se fue)."""
        old = self.seen.get(sid)
        return None if old is None or old.gone else old.first + self.rules[sid].hours[1]

    def at_most(self, sid: str, now: int) -> int | None:
        """Cuántas horas más puede seguir donde se la vio, a lo más (None si ya no se sabe dónde está)."""
        until = self.until(sid)
        return None if until is None or until <= now else until - now

    def closed_until(self) -> dict[str, int]:
        """Para planificar: sector -> hora hasta la que conviene suponerlo cerrado. Es lo que una tormenta suele durar (el
        promedio de las reglas) desde que se la vio; si ya duró más y sigue ahí, una hora más cada vez.
        """
        closed: dict[str, int] = {}
        for sid, old in self.seen.items():
            if (limit := self.until(sid)) is not None:
                usual = old.first + ceil(sum(self.rules[sid].hours) / 2)
                closed[old.sector] = max(closed.get(old.sector, 0), min(limit, max(usual, old.last + 1)))
        return closed
