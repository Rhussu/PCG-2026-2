"""Procesos dinámicos de la colonia: las primitivas con que se construye el mundo.

Cada proceso guarda solo sus parámetros (las reglas). Su estado es un dict aparte, y `advance(state, dt)` es una
función pura: no modifica el estado recibido y cumple advance(s, a + b) == advance(advance(s, a), b). Así el mismo
proceso sirve para el mundo verdadero (que avanza de a un tick) y para la simulación interna del agente (que
proyecta lo que vio hasta el presente o hacia el futuro).

El estado puede llevar `t`, el tick absoluto (horas desde el inicio de la partida): los procesos lo pasan avanzado y
los que dependen de la hora (de día o de noche, `NightClock`) lo usan. Sin `t`, un proceso que depende de la hora se
comporta como de día.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from bisect import bisect_right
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
    """Un tramo de una rutina: `ticks` horas en `sector` haciendo `activity`."""

    sector: str
    ticks: int
    activity: str


@dataclass(frozen=True)
class CycleView:
    """Dónde está una entidad con rutina en un estado dado. `resting`: horas que le quedan de descanso nocturno (0 si
    está trabajando); mientras descansa, `activity` y `ticks_left` son los del tramo en que se detuvo.
    """

    sector: str
    activity: str
    ticks_left: int
    stop_index: int
    resting: int = 0


def _with_t(new: dict[str, Any], state: dict[str, Any], dt: int) -> dict[str, Any]:
    """El estado nuevo con el reloj `t` avanzado, si el estado lo traía."""
    if "t" in state:
        new["t"] = int(state["t"]) + int(dt)
    return new


@dataclass(frozen=True)
class NightClock:
    """Cuándo es de noche: el reloj de la partida (`start_hour` es la hora del tick 0, sol de 24 h) y la luz."""

    start_hour: int
    sunrise: int
    sunset: int

    def is_night(self, t: int) -> bool:
        hour = (self.start_hour + int(t)) % 24
        return not self.sunrise <= hour < self.sunset

    def until_sunrise(self, t: int) -> int:
        """Horas que faltan para el amanecer, de noche (0 de día)."""
        hours = 0
        while self.is_night(int(t) + hours) and hours < 24:
            hours += 1
        return hours

    def day_hours(self, t: int, dt: int) -> int:
        """Cuántas de las horas [t, t + dt) son de día."""
        return sum(1 for h in range(int(dt)) if not self.is_night(int(t) + h))

    def to_dict(self) -> dict[str, Any]:
        return {"start_hour": self.start_hour, "sunrise": self.sunrise, "sunset": self.sunset}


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
        return _with_t({"phase": (int(state["phase"]) + int(dt)) % self.period}, state, dt)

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


class RestingCycle(Process):
    """Una rutina que se detiene de noche (`night: rest` en el archivo del mundo): al ponerse el sol el robot queda
    donde está, descansando, y al amanecer sigue su rutina desde el mismo punto. Estado: `phase` (la de su rutina) y
    `t` (el tick absoluto, para saber si es de noche). Lo que se ve de él (dónde está, qué hacía y cuánto le quedaba)
    sigue determinando su fase.
    """

    primitive = "cycle+night"
    REST = "resting for the night"

    def __init__(self, cycle: Cycle, clock: NightClock) -> None:
        self.cycle = cycle
        self.clock = clock
        self.stops = cycle.stops
        self.period = cycle.period

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {**self.cycle.initial_state(rng), "t": 0}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        t = int(state.get("t", 0))
        worked = self.clock.day_hours(t, dt) if "t" in state else int(dt)
        return _with_t({"phase": (int(state["phase"]) + worked) % self.period}, state, dt)

    def locate(self, state: dict[str, Any]) -> CycleView:
        view = self.cycle.locate(state)
        if "t" in state and self.clock.is_night(int(state["t"])):
            return CycleView(view.sector, view.activity, view.ticks_left, view.stop_index,
                             resting=self.clock.until_sunrise(int(state["t"])))
        return view

    def phase_of(self, sector: str, activity: str, ticks_left: int) -> int:
        return self.cycle.phase_of(sector, activity, ticks_left)

    def next_visit(self, state: dict[str, Any], sector: str) -> tuple[int, int] | None:
        """Como en `Cycle.next_visit`, contando las noches de descanso (simula hora a hora)."""
        if self.cycle.next_visit({"phase": state["phase"]}, sector) is None:
            return None
        limit = 3 * (self.period + 24)
        offset = 0
        current = dict(state)
        while offset < limit and self.locate(current).sector != sector:
            current = self.advance(current, 1)
            offset += 1
        stay = 0
        while stay < limit and self.locate(current).sector == sector:
            current = self.advance(current, 1)
            stay += 1
        return offset, stay

    def waypoints(self) -> list[Stop]:
        return self.cycle.waypoints()

    def to_dict(self) -> dict[str, Any]:
        return {**self.cycle.to_dict(), "primitive": self.primitive, "night": "rest", "clock": self.clock.to_dict()}


@dataclass(frozen=True)
class WanderRules:
    """Lo que se puede saber de algo que aparece al azar (una tormenta): solo rangos [mínimo, máximo]. Cuántos sectores
    recorre en cada aparición, cuántas horas pasa sobre cada uno y cuántas horas de calma hay entre una y la siguiente.
    """

    sectors: tuple[int, int]
    hours: tuple[int, int]
    calm: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {"primitive": Wander.primitive, "sectors": list(self.sectors), "hours": list(self.hours),
                "calm": list(self.calm)}


class Wander(Process):
    """Apariciones al azar (primitiva `random`): en cada una se sortean de nuevo el sector donde aparece, por qué vecinos
    sigue (sin repetir), cuánto dura sobre cada uno y la calma hasta la siguiente. No hay ciclo: haber visto una no dice
    dónde ni cuándo será la próxima.

    El recorrido sale de `rng`, así que la misma semilla lo repite exacto y no depende de lo que haga el agente. Estado:
    `t`, la hora de la partida. El recorrido es parte del mundo verdadero: a un agente solo se le dan las `rules`.
    """

    primitive = "random"

    def __init__(self, rules: WanderRules, neighbors: dict[str, list[str]], rng: random.Random) -> None:
        self.rules = rules
        self.neighbors = neighbors
        self._rng = rng
        self._ends: list[int] = []  # Hora en que termina cada tramo
        self._sectors: list[str | None] = []  # Sobre qué sector (None: calma)
        self._add(None, rng.randint(0, rules.calm[1]))  # La primera puede llegar en cualquier momento

    @classmethod
    def scripted(cls, rules: WanderRules, legs: list[tuple[str | None, int]]) -> Wander:
        """Un recorrido dado, [(sector o None, horas), ...], y después calma para siempre (para los tests y la
        validación).
        """
        wander = cls(rules, {}, random.Random(0))
        wander._ends, wander._sectors = [], []
        for sector, hours in (*legs, (None, 10 ** 9)):
            wander._add(sector, hours)
        return wander

    def _add(self, sector: str | None, hours: int) -> None:
        if hours > 0:
            self._ends.append((self._ends[-1] if self._ends else 0) + hours)
            self._sectors.append(sector)

    def _appear(self) -> None:
        """Sortea la aparición siguiente y la calma que la sigue."""
        rng, rules = self._rng, self.rules
        path = [rng.choice(list(self.neighbors))]
        for _ in range(rng.randint(*rules.sectors) - 1):
            options = [n for n in self.neighbors[path[-1]] if n not in path]
            if not options:
                break
            path.append(rng.choice(options))
        for sector in path:
            self._add(sector, rng.randint(*rules.hours))
        self._add(None, rng.randint(*rules.calm))

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"t": 0}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        return {"t": int(state["t"]) + int(dt)}

    def locate(self, state: dict[str, Any]) -> tuple[str | None, int]:
        """(sector o None si hay calma, horas que le quedan al tramo)."""
        t = int(state["t"])
        while not self._ends or t >= self._ends[-1]:
            self._appear()
        index = bisect_right(self._ends, t)
        return self._sectors[index], self._ends[index] - t

    def to_dict(self) -> dict[str, Any]:
        return self.rules.to_dict()  # El recorrido no es un parámetro: sale de la semilla


class Consume(Process):
    """Recurso que se gasta (primitiva `consume`), entre 0 y `capacity`: `rate` por hora, o `night_rate` en las horas
    de noche si la tiene (`night_factor` en el archivo del mundo). Con tasa de noche, el estado necesita `t`.
    """

    primitive = "consume"

    def __init__(self, rate: float, capacity: float = 100.0, night_rate: float | None = None,
                 clock: NightClock | None = None) -> None:
        if rate < 0 or (night_rate is not None and night_rate < 0):
            raise ValueError("La tasa de consumo no puede ser negativa.")
        self.rate = float(rate)
        self.capacity = float(capacity)
        self.clock = clock if night_rate is not None else None
        self.night_rate = float(night_rate) if self.clock is not None else None

    @property
    def varies(self) -> bool:
        """Si la tasa cambia de noche."""
        return self.night_rate is not None and self.night_rate != self.rate

    @property
    def min_rate(self) -> float:
        """La tasa más baja (para cotas: lo más que puede durar)."""
        return min(self.rate, self.night_rate) if self.varies else self.rate

    def rate_text(self) -> str:
        """La tasa en inglés, para el agente: "drains 1.5%/h (3%/h at night)"."""
        if self.rate <= 0 and not self.varies:
            return "does not drain"
        night = f" ({self.night_rate:g}%/h at night)" if self.varies else ""
        return f"drains {self.rate:g}%/h{night}"

    def lasts_from_full(self) -> float | None:
        """Horas que dura llena, empezando en el tick 0 (de noche gasta distinto, así que depende de la hora)."""
        return self.time_to_empty({"level": self.capacity, "t": 0})

    def rate_at(self, t: int | None) -> float:
        if self.varies and t is not None and self.clock.is_night(int(t)):
            return self.night_rate
        return self.rate

    def initial_state(self, rng: random.Random) -> dict[str, Any]:
        return {"level": self.capacity}

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        level = float(state["level"])
        if not self.varies or "t" not in state:
            return _with_t({"level": max(0.0, level - self.rate * int(dt))}, state, dt)
        t = int(state["t"])
        for h in range(int(dt)):
            level = max(0.0, level - self.rate_at(t + h))
        return _with_t({"level": level}, state, dt)

    def time_to_empty(self, state: dict[str, Any]) -> float | None:
        """Ticks hasta llegar a 0 (None si no se gasta)."""
        level = float(state["level"])
        if not self.varies or "t" not in state:
            return level / self.rate if self.rate > 0 else None
        if self.rate <= 0 and self.night_rate <= 0:
            return None
        t, hours = int(state["t"]), 0.0
        while level > 0 and hours < 100_000:
            rate = self.rate_at(t)
            if rate >= level:
                return hours + (level / rate)
            level -= rate
            hours += 1
            t += 1
        return hours

    def to_dict(self) -> dict[str, Any]:
        data = {"primitive": self.primitive, "rate": self.rate, "capacity": self.capacity}
        if self.varies:
            data["night_rate"] = self.night_rate
        return data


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
            return _with_t({"level": self.consume.capacity, "charge_left": None}, state, 0)
        return _with_t({"level": float(state["level"]), "charge_left": self.charge.duration}, state, 0)

    def advance(self, state: dict[str, Any], dt: int) -> dict[str, Any]:
        dt = int(dt)
        level = float(state["level"])
        charge_left = state.get("charge_left")
        clock: dict[str, Any] = {"t": int(state["t"])} if "t" in state else {}
        if charge_left is not None:
            if dt < charge_left:
                return _with_t({"level": level, "charge_left": charge_left - dt}, state, dt)
            dt -= charge_left
            level = self.consume.capacity
            if clock:
                clock["t"] += charge_left
        drained = self.consume.advance({"level": level, **clock}, dt)["level"]
        return _with_t({"level": drained, "charge_left": None}, state, int(dt) + (charge_left or 0))

    def time_to_empty(self, state: dict[str, Any]) -> float | None:
        if self.consume.rate <= 0 and not self.consume.varies:
            return None
        charge_left = state.get("charge_left")
        if charge_left is not None:
            full = {"level": self.consume.capacity}
            if "t" in state:
                full["t"] = int(state["t"]) + int(charge_left)
            rest = self.consume.time_to_empty(full)
            return None if rest is None else charge_left + rest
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
