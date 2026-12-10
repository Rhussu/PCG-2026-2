"""Procesos dinámicos de la colonia: las primitivas con que se construye el mundo.

Cada proceso guarda solo sus parámetros (las reglas). Su estado es un dict aparte, y `advance(state, dt)` es una
función pura: no modifica el estado recibido y cumple advance(s, a + b) == advance(advance(s, a), b). Así el mismo
proceso sirve para el mundo verdadero (que avanza de a un tick) y para la simulación interna del agente (que
proyecta lo que vio hasta el presente o hacia el futuro).
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import networkx as nx


class Process(ABC):
    """Una primitiva de dinámica. `primitive` es su nombre en el catálogo (el que usa el informe)."""

    primitive: ClassVar[str]

    @abstractmethod
    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        """Estado inicial (puede depender de la semilla)."""

    @abstractmethod
    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        """Estado después de `dt` ticks. Pura: retorna un dict nuevo."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Parámetros del proceso, serializables."""


@dataclass(frozen=True)
class Stop:
    """Un tramo de una rutina: `ticks` horas en `sector` haciendo `activity`. Una tormenta en calma no está en ningún
    sector (`sector` None).
    """

    sector: str | None
    ticks: int
    activity: str


@dataclass(frozen=True)
class CycleView:
    """Dónde está una entidad con rutina en un estado dado."""

    sector: str
    activity: str
    ticks_left: int
    stop_index: int


class Cycle(Process):
    """Rutina periódica (primitiva `cycle`): una lista de tramos que se repite. Un robot estacionado es un ciclo
    de un solo tramo. Cada par (sector, actividad) es único, así que lo que se ve de la entidad (dónde está, qué
    hace y cuánto le queda) determina su fase.
    """

    primitive = "cycle"

    def __init__(self, stops: list[Stop]) -> None:
        if not stops:
            raise ValueError("Un ciclo necesita al menos un tramo.")
        if any(stop.ticks < 1 for stop in stops):
            raise ValueError("Cada tramo dura al menos un tick.")
        keys = [(stop.sector, stop.activity) for stop in stops]
        if len(set(keys)) != len(keys):
            raise ValueError("Cada (sector, actividad) debe ser único dentro de un ciclo.")
        self.stops = list(stops)
        self.period = sum(stop.ticks for stop in stops)
        # Tick del ciclo en que empieza cada tramo
        self._starts: list[int] = []
        start = 0
        for stop in self.stops:
            self._starts.append(start)
            start += stop.ticks

    @classmethod
    def parked(cls, sector: str, activity: str = "parked") -> Cycle:
        return cls([Stop(sector, 1, activity)])

    @classmethod
    def route(cls, graph: nx.Graph, waypoints: list[Stop]) -> Cycle:
        """Rutina que recorre `waypoints` en orden y vuelve al primero. El viaje entre dos paradas sigue el camino
        más corto del grafo (peso `cost`): cada salto u→v se pasa en u, saliendo hacia la parada siguiente.
        """
        stops: list[Stop] = []
        for i, waypoint in enumerate(waypoints):
            stops.append(waypoint)
            target = waypoints[(i + 1) % len(waypoints)]
            if target.sector == waypoint.sector:
                continue
            path = nx.shortest_path(graph, waypoint.sector, target.sector, weight="cost")
            for j, (u, v) in enumerate(zip(path, path[1:])):
                cost = int(graph.edges[u, v]["cost"])
                verb = "leaving for" if j == 0 else "driving to"
                stops.append(Stop(u, cost, f"{verb} {target.sector}"))
        return cls(stops)

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"phase": rng.randrange(self.period)}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        return {"phase": (int(state["phase"]) + int(dt)) % self.period}

    def locate(self, state: dict[str, Any]) -> CycleView:
        phase = int(state["phase"]) % self.period
        for index, (start, stop) in enumerate(zip(self._starts, self.stops)):
            if phase < start + stop.ticks:
                return CycleView(stop.sector, stop.activity, start + stop.ticks - phase, index)
        raise AssertionError("Fase fuera del ciclo")  # inalcanzable: phase < period

    def phase_of(self, sector: str, activity: str, ticks_left: int) -> int:
        """Fase que corresponde a lo observado (inversa de `locate`)."""
        for start, stop in zip(self._starts, self.stops):
            if stop.sector == sector and stop.activity == activity:
                return start + stop.ticks - int(ticks_left)
        raise ValueError(f"El ciclo no pasa por '{sector}' haciendo '{activity}'.")

    def next_visit(self, state: dict[str, Any], sector: str) -> tuple[int, int] | None:
        """Cuántos ticks faltan para la próxima vez que la entidad esté en `sector` (0 si ya está) y cuántos ticks
        seguidos se queda. None si su rutina no pasa por ahí.
        """
        if self.period == 1:
            return (0, 1) if self.stops[0].sector == sector else None
        phase = int(state["phase"]) % self.period
        for offset in range(self.period):
            here = self.locate({"phase": phase + offset}).sector == sector
            before = self.locate({"phase": phase + offset - 1}).sector == sector
            if here and (offset == 0 or not before):
                stay = 0
                while stay < self.period and self.locate({"phase": phase + offset + stay}).sector == sector:
                    stay += 1
                return offset, stay
        return None

    def waypoints(self) -> list[Stop]:
        """Los tramos que no son de viaje (para describir la rutina en pocas palabras)."""
        return [s for s in self.stops if not s.activity.startswith(("leaving for", "driving to"))]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive": self.primitive,
            "period": self.period,
            "stops": [{"sector": s.sector, "ticks": s.ticks, "activity": s.activity} for s in self.stops],
        }


class Consume(Process):
    """Recurso que se gasta a tasa constante (primitiva `consume`), entre 0 y `capacity`."""

    primitive = "consume"

    def __init__(self, rate: float, capacity: float = 100.0) -> None:
        if rate < 0:
            raise ValueError("La tasa de consumo no puede ser negativa.")
        self.rate = float(rate)
        self.capacity = float(capacity)

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"level": self.capacity}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        return {"level": max(0.0, float(state["level"]) - self.rate * int(dt))}

    def time_to_empty(self, state: dict[str, Any]) -> float | None:
        """Ticks hasta llegar a 0 (None si no se gasta)."""
        return float(state["level"]) / self.rate if self.rate > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {"primitive": self.primitive, "rate": self.rate, "capacity": self.capacity}


class Timer(Process):
    """Cuenta regresiva (primitiva `timer`). Inactivo = `remaining` None; dispara cuando llega a 0."""

    primitive = "timer"

    def __init__(self, duration: int) -> None:
        if duration < 0:
            raise ValueError("La duración no puede ser negativa.")
        self.duration = int(duration)

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"remaining": None}

    def start(self) -> dict[str, Any]:
        return {"remaining": self.duration}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        remaining = state["remaining"]
        return {"remaining": None if remaining is None else max(0, int(remaining) - int(dt))}

    def to_dict(self) -> dict[str, Any]:
        return {"primitive": self.primitive, "duration": self.duration}


class Supply(Process):
    """Reserva de un módulo (agua, oxígeno, batería): se gasta con `Consume` y se recarga con un `Timer`.
    Mientras carga no se gasta; cuando el timer dispara queda llena. Sin timer, la recarga es instantánea.
    Estado: `level` y `charge_left` (None si no está cargando).
    """

    primitive = "consume+timer"

    def __init__(self, consume: Consume, charge: Timer | None = None) -> None:
        self.consume = consume
        self.charge = charge

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"level": self.consume.capacity, "charge_left": None}

    def start_charge(self, state: dict[str, Any]) -> dict[str, Any]:
        if self.charge is None or self.charge.duration == 0:
            return {"level": self.consume.capacity, "charge_left": None}
        return {"level": float(state["level"]), "charge_left": self.charge.duration}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        dt = int(dt)
        level = float(state["level"])
        charge_left = state.get("charge_left")
        if charge_left is not None:
            if dt < charge_left:
                return {"level": level, "charge_left": charge_left - dt}
            dt -= charge_left
            level = self.consume.capacity
        return {"level": self.consume.advance({"level": level}, dt)["level"], "charge_left": None}

    def time_to_empty(self, state: dict[str, Any]) -> float | None:
        if self.consume.rate <= 0:
            return None
        charge_left = state.get("charge_left")
        if charge_left is not None:
            return charge_left + self.consume.capacity / self.consume.rate
        return self.consume.time_to_empty(state)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive": self.primitive,
            "consume": self.consume.to_dict(),
            "charge": None if self.charge is None else self.charge.to_dict(),
        }


class DayNight(Process):
    """Ciclo global de sol y noche (primitiva `cycle`, global). Estado: la hora del sol (0..sol_length-1)."""

    primitive = "cycle"

    def __init__(self, sol_length: int = 24, sunrise: int = 6, sunset: int = 18) -> None:
        self.sol_length = int(sol_length)
        self.sunrise = int(sunrise)
        self.sunset = int(sunset)

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"hour": self.sunrise}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        return {"hour": (int(state["hour"]) + int(dt)) % self.sol_length}

    def is_day(self, state: dict[str, Any]) -> bool:
        return self.sunrise <= int(state["hour"]) < self.sunset

    def to_dict(self) -> dict[str, Any]:
        return {"primitive": self.primitive, "sol_length": self.sol_length, "sunrise": self.sunrise,
                "sunset": self.sunset}
