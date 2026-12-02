"""`SimBelief`: la simulación interna con reglas oráculo.

Conoce las reglas verdaderas (los mismos procesos con que se construyó el mundo) pero su estado sale solo de lo que
el robot percibió: cada entidad queda con lo último que se vio de ella y el tick en que se vio. Para responder,
sincroniza cada entidad al presente con su proceso y corre un `ColonyModel` (Mesa) con lo conocido.

Nunca lee el mundo verdadero: solo `ingest(perception)`.
"""
from __future__ import annotations

import re
from typing import Any

from colony.processes import Cycle, Supply
from colony.world import ColonyModel, ModuleSpec, RobotSpec, WorldSpec, format_clock

MAX_HOURS = 72


class SimError(Exception):
    """Consulta que la simulación no puede responder (se le explica al LLM)."""


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class SimBelief:
    def __init__(self, rules: dict[str, Any]) -> None:
        self.rules = rules
        self.graph = rules["graph"]
        self.robots: dict[str, dict[str, Any]] = rules["robots"]
        self.modules: dict[str, dict[str, Any]] = rules["modules"]
        self.start_hour: int = rules["start_hour"]
        self.daynight = rules["daynight"]
        self.now = 0
        self.sector: str | None = None
        # Última observación de cada entidad: (tick, estado)
        self.robot_seen: dict[str, tuple[int, dict[str, Any]]] = {}
        self.module_seen: dict[str, tuple[int, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ escritura (automática)

    def ingest(self, perception: dict[str, Any]) -> None:
        """Carga lo percibido. La fase de un robot sale de dónde está, qué hace y cuánto le queda (con su rutina)."""
        tick = int(perception["tick"])
        self.now = max(self.now, tick)
        self.sector = perception["sector"]
        for robot in perception["robots"]:
            cycle: Cycle = self.robots[robot["rid"]]["cycle"]
            phase = cycle.phase_of(self.sector, robot["activity"], robot["ticks_left"])
            self.robot_seen[robot["rid"]] = (tick, {"phase": phase})
        for module in perception["modules"]:
            self.module_seen[module["mid"]] = (tick, {"level": float(module["level"]),
                                                      "charge_left": module["charge_left"]})

    # ------------------------------------------------------------------ proyección

    def _robot_state(self, rid: str, tick: int) -> dict[str, Any] | None:
        if rid not in self.robot_seen:
            return None
        seen_tick, state = self.robot_seen[rid]
        return self.robots[rid]["cycle"].advance(state, tick - seen_tick)

    def _module_state(self, mid: str, tick: int) -> dict[str, Any] | None:
        if mid not in self.module_seen:
            return None
        seen_tick, state = self.module_seen[mid]
        return self.modules[mid]["supply"].advance(state, tick - seen_tick)

    def simulate(self, hours: int = 0) -> ColonyModel:
        """Modelo Mesa con lo conocido, sincronizado al presente y corrido `hours` ticks hacia adelante."""
        robots = [
            RobotSpec(rid, info["label"], info["kind"], info["cycle"], self._robot_state(rid, self.now)["phase"])
            for rid, info in self.robots.items() if rid in self.robot_seen
        ]
        modules = [
            ModuleSpec(mid, info["label"], info["sector"], info["supply"], 0.0)
            for mid, info in self.modules.items() if mid in self.module_seen
        ]
        spec = WorldSpec(level=-1, graph=self.graph, robots=robots, modules=modules,
                         player_start=self.sector or next(iter(self.graph.nodes)), daynight=self.daynight,
                         start_hour=self.start_hour)
        model = ColonyModel(spec)
        model.tick = self.now
        for mid, module in model.modules.items():
            module.state = self._module_state(mid, self.now)
        for _ in range(hours):
            model.step()
        return model

    # ------------------------------------------------------------------ consultas

    def resolve(self, entity: str) -> tuple[str, str]:
        """('robot', id) o ('module', id) a partir de un nombre como 'M2', 'Rover M2', 'greenhouse'."""
        key = _key(entity)
        for rid, info in self.robots.items():
            if key in {rid.lower(), _key(info["label"])}:
                return "robot", rid
        for mid, info in self.modules.items():
            if key in {mid, _key(info["label"]), _key(info["sector"])}:
                return "module", mid
        names = [info["label"] for info in self.robots.values()] + [info["label"] for info in self.modules.values()]
        raise SimError(f"Unknown entity '{entity}'. Known entities: {', '.join(names)}.")

    def _check_hours(self, hours: Any) -> int:
        try:
            hours = int(hours)
        except (TypeError, ValueError):
            raise SimError("hours must be a whole number of hours.") from None
        if not 0 <= hours <= MAX_HOURS:
            raise SimError(f"hours must be between 0 and {MAX_HOURS}.")
        return hours

    def _when(self, hours: int) -> str:
        return f"in {hours} h ({format_clock(self.start_hour, self.now + hours)}, tick {self.now + hours})"

    def predict(self, entity: str, hours: Any) -> str:
        kind, eid = self.resolve(entity)
        hours = self._check_hours(hours)
        label = (self.robots if kind == "robot" else self.modules)[eid]["label"]
        seen = self.robot_seen if kind == "robot" else self.module_seen
        if eid not in seen:
            return f"Unknown: you have never observed {label}, so the simulation has no estimate."
        model = self.simulate(hours)
        if kind == "robot":
            view = model.robots[eid].view
            return f"{self._when(hours).capitalize()}: {label} at {view.sector}, {view.activity}."
        module = model.modules[eid]
        return f"{self._when(hours).capitalize()}: {label} at {module.level:.0f}%{self._empty_text(eid, module.state)}."

    def next_visit(self, entity: str, sector: str) -> str:
        kind, rid = self.resolve(entity)
        if kind != "robot":
            raise SimError("next_visit only works with robots; use predict for module reserves.")
        if sector not in self.graph:
            raise SimError(f"Unknown sector '{sector}'. Sectors: {', '.join(sorted(self.graph.nodes))}.")
        label = self.robots[rid]["label"]
        if rid not in self.robot_seen:
            return f"Unknown: you have never observed {label}, so the simulation has no estimate."
        cycle: Cycle = self.robots[rid]["cycle"]
        visit = cycle.next_visit(self._robot_state(rid, self.now), sector)
        if visit is None:
            return f"{label} never goes to the {sector}."
        wait, stay = visit
        if cycle.period == 1:
            return f"{label} does not move: it stays at the {sector}."
        if wait == 0:
            return f"{label} is at the {sector} now and stays {stay} more h."
        return f"{label} will be at the {sector} {self._when(wait)} and stay {stay} h."

    # ------------------------------------------------------------------ lo que ve el LLM

    def _empty_text(self, mid: str, state: dict[str, Any]) -> str:
        supply: Supply = self.modules[mid]["supply"]
        if state.get("charge_left") is not None:
            return f", charging (full in {state['charge_left']} h)"
        empty = supply.time_to_empty(state)
        return "" if empty is None else f", empty in {empty:.0f} h"

    @staticmethod
    def _routine(cycle: Cycle) -> str:
        if cycle.period == 1:
            return "it does not move"
        stops = " -> ".join(f"{s.sector} ({s.activity}, {s.ticks} h)" for s in cycle.waypoints())
        return f"{stops}, with travel in between; one loop every {cycle.period} h"

    def summary(self) -> str:
        lines = [f"COLONY ESTIMATE ({format_clock(self.start_hour, self.now)}, tick {self.now}), "
                 "projected to now from what you perceived:"]
        model = self.simulate(0)
        for rid, info in self.robots.items():
            label, cycle = info["label"], info["cycle"]
            if rid not in self.robot_seen:
                lines.append(f"- {label}: never seen. Routine: {self._routine(cycle)}.")
                continue
            seen_tick, seen_state = self.robot_seen[rid]
            then = cycle.locate(seen_state)
            now = model.robots[rid].view
            ago = self.now - seen_tick
            seen = "seen now" if ago == 0 else f"last seen {ago} h ago at {then.sector} ({then.activity})"
            moves = "" if cycle.period == 1 else f", moves on in {now.ticks_left} h"
            lines.append(f"- {label}: {seen}. Now: {now.sector}, {now.activity}{moves}.")
        for mid, info in self.modules.items():
            label, supply = info["label"], info["supply"]
            rate = supply.consume.rate
            drains = f"drains {rate:g}%/h" if rate > 0 else "does not drain"
            if mid not in self.module_seen:
                lines.append(f"- {label} ({info['sector']}): never seen; {drains}.")
                continue
            seen_tick, seen_state = self.module_seen[mid]
            ago = self.now - seen_tick
            charging = " (charging)" if seen_state["charge_left"] is not None else ""
            seen = "seen now" if ago == 0 else f"last seen {ago} h ago at {seen_state['level']:.0f}%{charging}"
            module = model.modules[mid]
            lines.append(f"- {label} ({info['sector']}): {seen}. Now: {module.level:.0f}%, {drains}"
                         f"{self._empty_text(mid, module.state)}.")
        return "\n".join(lines)

    def estimate(self) -> dict[str, Any]:
        """Lo que la simulación cree del presente, en datos (para la visualización: creencia vs verdad)."""
        model = self.simulate(0)
        return {
            "tick": self.now,
            "robots": {rid: {"sector": r.view.sector, "activity": r.view.activity} for rid, r in model.robots.items()},
            "modules": {mid: round(m.level, 1) for mid, m in model.modules.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "sector": self.sector,
            "robots_seen": {rid: {"tick": t, **s} for rid, (t, s) in self.robot_seen.items()},
            "modules_seen": {mid: {"tick": t, **s} for mid, (t, s) in self.module_seen.items()},
        }
