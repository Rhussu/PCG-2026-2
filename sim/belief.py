"""Memorias que se cargan solas con lo que el robot percibe (nunca leen el mundo verdadero: solo `ingest`).

- `SimBelief`: la simulación interna con reglas oráculo. Conoce las reglas verdaderas (los mismos procesos con que
  se construyó el mundo) pero su estado sale solo de lo percibido: cada entidad queda con lo último que se vio de ella
  y el tick en que se vio. Para responder, sincroniza cada entidad al presente con su proceso y corre un
  `ColonyModel` (Mesa) con lo conocido.
- `SnapshotBelief`: el control sin proyección. Guarda lo último que se vio de cada entidad y hace cuánto, sin
  reglas: no sabe cómo cambió desde entonces.

Las dos calculan las horas de viaje por los pasillos que el robot percibió (las salidas de los sectores donde estuvo),
desde donde está: un sector o un camino.
"""
from __future__ import annotations

import re
from typing import Any

import networkx as nx

from colony.processes import Cycle, RestingCycle, Supply
from colony.world import ColonyModel, ModuleSpec, RobotSpec, StormSpec, WorldSpec, format_clock

MAX_HOURS = 72


class SimError(Exception):
    """Consulta que la simulación no puede responder (se le explica al LLM)."""


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _ago(hours: int) -> str:
    return "now" if hours == 0 else f"{hours} h ago"


class PerceivedMemory:
    """Lo común a las memorias que se cargan solas: el presente, dónde está el robot (un sector, o un camino con sus
    dos extremos) y las horas de viaje por los pasillos percibidos.
    """

    def __init__(self, known_map: nx.Graph | None = None) -> None:
        self.now = 0
        self.clock = ""
        self.sector: str | None = None
        self.road: dict[str, Any] | None = None  # En un camino: {"from", "to", "ticks"} (horas para bajar en un extremo)
        self.edges: dict[frozenset[str], int] = {}  # Pasillos percibidos (salidas de los sectores donde estuvo)
        if known_map is not None:  # El manual trae el mapa: todos los pasillos se conocen desde el inicio
            self.edges = {frozenset((a, b)): int(known_map.edges[a, b]["cost"]) for a, b in known_map.edges}

    def _ingest_common(self, perception: dict[str, Any]) -> int:
        tick = int(perception["tick"])
        for exit_ in perception.get("exits", []):
            self.edges[frozenset((perception["sector"], exit_["sector"]))] = int(exit_["ticks"])
        if tick >= self.now:
            self.now = tick
            self.clock = perception["clock"]
            self.sector = perception["sector"]
            self.road = perception.get("road")
        return tick

    def distances_from(self, sector: str) -> dict[str, float]:
        """Horas desde `sector` a cada sector por los pasillos percibidos (el mismo mapa con que navega el robot)."""
        graph = nx.Graph()
        graph.add_node(sector)
        for edge, cost in self.edges.items():
            a, b = tuple(edge)
            graph.add_edge(a, b, cost=cost)
        return nx.single_source_dijkstra_path_length(graph, sector, weight="cost")

    def distances_here(self) -> dict[str, float]:
        """Horas desde donde está el robot a cada sector conocido. En un camino: bajar en el extremo que convenga y
        seguir desde ahí.
        """
        if self.road is None:
            return self.distances_from(self.sector) if self.sector else {}
        best: dict[str, float] = {}
        for end in (self.road["from"], self.road["to"]):
            for sector, hours in self.distances_from(end).items():
                best[sector] = min(best.get(sector, float("inf")), self.road["ticks"] + hours)
        return best

    def next_places(self) -> list[tuple[str, int]]:
        """Los sectores a los que lleva el próximo movimiento y las horas hasta llegar a cada uno: los vecinos por su
        camino (el pasillo completo) o, en un camino, sus dos extremos.
        """
        if self.road is not None:
            return [(self.road["to"], int(self.road["ticks"])), (self.road["from"], int(self.road["ticks"]))]
        places = [(next(iter(edge - {self.sector})), cost) for edge, cost in self.edges.items() if self.sector in edge]
        return sorted(places, key=lambda item: (item[1], item[0]))

    def travel_ticks(self, sector: str) -> int | None:
        """Horas de viaje desde aquí por los pasillos conocidos (0 si ya está ahí; None si aún no hay ruta)."""
        hours = self.distances_here().get(sector)
        return None if hours is None else int(hours)

    def travel_text(self, sector: str) -> str:
        ticks = self.travel_ticks(sector)
        if ticks == 0:
            return "you are here"
        return "no known route yet" if ticks is None else f"{ticks} h away"


def _resting(view) -> str:
    """Si el robot descansa de noche en ese momento: cuánto le falta para seguir."""
    return f" (resting for the night, {view.resting} h until sunrise)" if view.resting else ""


class SimBelief(PerceivedMemory):
    def __init__(self, rules: dict[str, Any]) -> None:
        super().__init__(rules["graph"] if rules.get("known_map") else None)
        self.rules = rules
        self.graph = rules["graph"]  # Solo para validar nombres de sectores: el mapa se conoce por el manual o al explorar
        self.robots: dict[str, dict[str, Any]] = rules["robots"]
        self.modules: dict[str, dict[str, Any]] = rules["modules"]
        self.start_hour: int = rules["start_hour"]
        self.daynight = rules["daynight"]
        self.clock = format_clock(self.start_hour, 0)
        self.storms: dict[str, dict[str, Any]] = rules.get("storms", {})
        # Última observación de cada entidad: (tick, estado)
        self.robot_seen: dict[str, tuple[int, dict[str, Any]]] = {}
        self.module_seen: dict[str, tuple[int, dict[str, Any]]] = {}
        self.storm_seen: dict[str, tuple[int, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ escritura (automática)

    def ingest(self, perception: dict[str, Any]) -> None:
        """Carga lo percibido. La fase de un robot sale de dónde está, qué hace y cuánto le queda (con su rutina)."""
        tick = self._ingest_common(perception)
        sector = perception["sector"]
        for robot in perception["robots"]:
            cycle: Cycle = self.robots[robot["rid"]]["cycle"]
            phase = cycle.phase_of(sector, robot["activity"], robot["ticks_left"])
            self.robot_seen[robot["rid"]] = (tick, {"phase": phase, "t": tick})
        for module in perception["modules"]:
            self.module_seen[module["mid"]] = (tick, {"level": float(module["level"]),
                                                      "charge_left": module["charge_left"], "t": tick})
        for storm in perception.get("storms", []):
            # Igual que un robot: dónde está, qué hace y cuánto le queda determinan su fase
            cycle: Cycle = self.storms[storm["sid"]]["cycle"]
            phase = cycle.phase_of(storm["sector"], storm["activity"], storm["ticks_left"])
            self.storm_seen[storm["sid"]] = (tick, {"phase": phase, "t": tick})

    # ------------------------------------------------------------------ proyección

    def _robot_state(self, rid: str, tick: int) -> dict[str, Any] | None:
        if rid not in self.robot_seen:
            return None
        seen_tick, state = self.robot_seen[rid]
        return self.robots[rid]["cycle"].advance(state, tick - seen_tick)

    def _storm_state(self, sid: str, tick: int) -> dict[str, Any] | None:
        if sid not in self.storm_seen:
            return None
        seen_tick, state = self.storm_seen[sid]
        return self.storms[sid]["cycle"].advance(state, tick - seen_tick)

    def module_state(self, mid: str, tick: int | None = None) -> dict[str, Any] | None:
        """Estado proyectado de una reserva al tick dado (por defecto, ahora); None si nunca se vio."""
        if mid not in self.module_seen:
            return None
        seen_tick, state = self.module_seen[mid]
        return self.modules[mid]["supply"].advance(state, (self.now if tick is None else tick) - seen_tick)

    def time_to_empty(self, mid: str) -> float | None:
        state = self.module_state(mid)
        return None if state is None else self.modules[mid]["supply"].time_to_empty(state)

    def margin(self, mid: str) -> float | None:
        """Horas de holgura: lo que le queda a la reserva menos el viaje hasta ella (None si falta un dato)."""
        empty = self.time_to_empty(mid)
        travel = self.travel_ticks(self.modules[mid]["sector"])
        return None if empty is None or travel is None else empty - travel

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
        storms = [
            StormSpec(sid, info["label"], info["cycle"], self._storm_state(sid, self.now)["phase"])
            for sid, info in self.storms.items() if sid in self.storm_seen
        ]
        spec = WorldSpec(level=-1, graph=self.graph, robots=robots, modules=modules,
                         player_start=self.sector or (self.road or {}).get("from") or next(iter(self.graph.nodes)), daynight=self.daynight,
                         start_hour=self.start_hour, storms=storms)
        model = ColonyModel(spec)
        model.tick = self.now
        for mid, module in model.modules.items():
            module.state = self.module_state(mid, self.now)
        for rid, robot in model.robots.items():
            robot.state = self._robot_state(rid, self.now)  # Con su reloj (`t`): de noche, un robot puede descansar
        for sid, storm in model.storms.items():
            storm.state = self._storm_state(sid, self.now)
        for _ in range(hours):
            model.step()
        return model

    # ------------------------------------------------------------------ cotas para lo nunca visto (solo reglas)

    def _lasts_from_full(self, mid: str) -> str:
        supply: Supply = self.modules[mid]["supply"]
        lasts = supply.consume.lasts_from_full()
        if lasts is None:
            return "it does not drain"
        return f"it {supply.consume.rate_text()}, so even full it lasts at most {lasts:.0f} h"

    def _max_wait(self, cycle: Cycle, sector: str) -> tuple[int, int] | None:
        """(espera máxima, estadía mínima) en `sector` sobre todas las fases posibles; None si no pasa por ahí."""
        visits = [cycle.next_visit({"phase": phase, "t": self.now}, sector) for phase in range(cycle.period)]
        if any(v is None for v in visits):
            return None
        return max(v[0] for v in visits), min(v[1] for v in visits)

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
        for sid, info in self.storms.items():
            if key in {sid.lower(), _key(info["label"])}:
                return "storm", sid
        names = [info["label"] for group in (self.robots, self.modules, self.storms) for info in group.values()]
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
        if kind == "storm":
            label = self.storms[eid]["label"]
            if eid not in self.storm_seen:
                return (f"Unknown position: you have never observed {label}. Its route: "
                        f"{self._storm_route(self.storms[eid]['cycle'])}.")
            sector = self.simulate(hours).storms[eid].sector
            where = f"over the {sector} (its roads closed)" if sector else "calm, over no sector"
            return f"{self._when(hours).capitalize()}: {label} {where}."
        label = (self.robots if kind == "robot" else self.modules)[eid]["label"]
        seen = self.robot_seen if kind == "robot" else self.module_seen
        if eid not in seen:
            if kind == "module":
                return f"Unknown level: the {label.lower()} was {self._never_seen_reserve(eid)} now."
            return (f"Unknown position: you have never observed {label}. Its routine: "
                    f"{self._routine(self.robots[eid]['cycle'])}.")
        model = self.simulate(hours)
        if kind == "robot":
            view = model.robots[eid].view
            return f"{self._when(hours).capitalize()}: {label} at {view.sector}, {view.activity}{_resting(view)}."
        module = model.modules[eid]
        return f"{self._when(hours).capitalize()}: {label} at {module.level:.0f}%{self._empty_text(eid, module.state)}."

    def next_visit(self, entity: str, sector: str) -> str:
        kind, rid = self.resolve(entity)
        if kind == "module":
            raise SimError("next_visit only works with robots and storms; use predict for module reserves.")
        if sector not in self.graph:
            known = sorted({s for edge in self.edges for s in edge} | ({self.sector} if self.sector else set()))
            raise SimError(f"Unknown sector '{sector}'. Sectors you know: {', '.join(known)}.")
        group, seen_group = (self.robots, self.robot_seen) if kind == "robot" else (self.storms, self.storm_seen)
        label = group[rid]["label"]
        cycle: Cycle = group[rid]["cycle"]
        if rid not in seen_group:
            if cycle.period == 1:
                # Dónde está estacionado es estado, no regla: no se revela
                return f"Unknown: you have never observed {label}, and it does not move."
            bound = self._max_wait(cycle, sector)
            if bound is None:
                return f"{label} never goes to the {sector}."
            wait, stay = bound
            return (f"Unknown phase: you have never observed {label}. Its routine passes by the {sector} once every "
                    f"{cycle.period} h and stays at least {stay} h, so it will be there within {wait} h at most.")
        state = self._robot_state(rid, self.now) if kind == "robot" else self._storm_state(rid, self.now)
        visit = cycle.next_visit(state, sector)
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
        night = "; it stops and rests at night, wherever it is" if isinstance(cycle, RestingCycle) else ""
        return f"{stops}, with travel in between; one loop every {cycle.period} working h{night}" if night else \
            f"{stops}, with travel in between; one loop every {cycle.period} h"

    @staticmethod
    def _storm_route(cycle: Cycle) -> str:
        legs = [f"over the {s.sector} {s.ticks} h" if s.sector else f"calm {s.ticks} h" for s in cycle.stops]
        return f"{' -> '.join(legs)}; one loop every {cycle.period} h"

    def _storm_lines(self, model: ColonyModel) -> list[str]:
        """Dónde está cada tormenta ahora (proyectada si se vio) y qué caminos cierra."""
        lines = []
        for sid, info in self.storms.items():
            label, cycle = info["label"], info["cycle"]
            if sid not in self.storm_seen:
                lines.append(f"- {label}: never seen. Route: {self._storm_route(cycle)}.")
                continue
            seen_tick, seen_state = self.storm_seen[sid]
            then = cycle.locate(seen_state)
            ago = self.now - seen_tick
            seen = "seen now" if ago == 0 else f"last seen {ago} h ago over the {then.sector}"
            now = model.storms[sid].view
            following = cycle.locate(cycle.advance(model.storms[sid].state, now.ticks_left))
            nxt = f"then over the {following.sector}" if following.sector else "then calm"
            if now.sector:
                lines.append(f"- {label}: {seen}. Now: over the {now.sector}, so every road into or out of it is "
                             f"closed for {now.ticks_left} more h; {nxt}.")
            else:
                lines.append(f"- {label}: {seen}. Now: calm (no roads closed) for {now.ticks_left} more h; {nxt}.")
        return lines

    def _travel_and_margin(self, mid: str) -> str:
        sector = self.modules[mid]["sector"]
        text = self.travel_text(sector)
        margin = self.margin(mid)
        if margin is not None and sector != self.sector:
            text += f" (margin {margin:.0f} h: hours left minus the trip)"
        return text

    def _at_most_left(self, mid: str) -> float | None:
        """Cota para una reserva nunca vista: ninguna supera su capacidad y solo el robot las recarga, así que ahora le
        quedan a lo más capacidad/tasa − horas transcurridas. None si no se gasta.
        """
        supply: Supply = self.modules[mid]["supply"]
        lasts = supply.consume.lasts_from_full()  # Llena en el tick 0, lo más que pudo tener
        return None if lasts is None else max(0.0, lasts - self.now)

    def _never_seen_reserve(self, mid: str) -> str:
        supply: Supply = self.modules[mid]["supply"]
        if self._at_most_left(mid) is None:
            return "never seen; it does not drain"
        return (f"never seen; it {supply.consume.rate_text()} and only you recharge it, so it has at most "
                f"{self._at_most_left(mid):.0f} h left")

    def _shown(self, kind: str, eid: str, seen: dict[str, Any]) -> bool:
        """Lo visto siempre se muestra; lo nunca visto, solo si la misión lo nombra (lo demás se puede consultar)."""
        if eid in seen:
            return True
        focus = self.rules.get("focus")
        return focus is None or eid in focus.get(kind, ())

    def _deadlines(self, model: ColonyModel) -> dict[str, float]:
        """Horas que le quedan a cada reserva mostrada que se gasta: la proyección si se vio; si nunca se vio, la cota
        de las reglas (lo más que le puede quedar).
        """
        deadlines = {}
        for mid, info in self.modules.items():
            if not self._shown("modules", mid, self.module_seen):
                continue
            seen_it = mid in self.module_seen
            left = info["supply"].time_to_empty(model.modules[mid].state) if seen_it else self._at_most_left(mid)
            if left is not None:
                deadlines[mid] = left
        return deadlines

    def _budget(self, deadlines: dict[str, float], dist: dict[str, float],
                after: float = 0.0) -> tuple[float, str] | None:
        """(horas, reserva): cuánto se puede gastar, saliendo después de `after` horas desde el sector con distancias
        `dist`, antes de tener que partir hacia alguna reserva (lo que le queda menos el viaje hasta ella; si aún no se
        conoce la ruta, el viaje no se cuenta), y la reserva que lo limita.
        """
        best: tuple[float, str] | None = None
        for mid, left in deadlines.items():
            slack = left - after - dist.get(self.modules[mid]["sector"], 0.0)
            if best is None or slack < best[0]:
                best = (slack, mid)
        return best

    def _budget_lines(self, deadlines: dict[str, float]) -> list[str]:
        """El presupuesto de tiempo de ahora y el que quedaría al llegar a cada destino conocido (proyección de un
        paso: el viaje, más el camino desde allá a cada reserva).
        """
        here = self.distances_here()
        budget = self._budget(deadlines, here)
        if budget is None:
            return []
        slack, mid = budget
        label, sector = self.modules[mid]["label"].lower(), self.modules[mid]["sector"]
        left = deadlines[mid]
        how = (f"it empties in {left:.0f} h" if mid in self.module_seen
               else f"never seen: it has at most {left:.0f} h left")
        travel = here.get(sector)
        where = ("you are at the " + sector if travel == 0
                 else f"the {sector} is {travel:.0f} h away" if travel is not None
                 else f"you have not found the way to the {sector} yet, so the trip is not counted")
        lines = [f"TIME BUDGET: {max(0.0, slack):.0f} h. That is how long you can spend before you must start towards "
                 f"the {label}, the first to run out ({how}; {where})."]
        places = self.next_places()
        if places:
            lines.append("TIME BUDGET ON ARRIVAL, for each sector your next move leads to (it counts the trip and then "
                         "the way from there to every reserve):")
            for dest, ticks in places:
                slack, mid = self._budget(deadlines, self.distances_from(dest), after=ticks)
                label = self.modules[mid]["label"].lower()
                there = self.modules[mid]["sector"] == dest
                if slack < 0:
                    text = (f"too late: the {label} would run out before you "
                            + ("arrive" if there else "could reach it"))
                else:
                    text = f"{slack:.0f} h left, the {label}{' (which is there)' if there else ''} runs out first"
                how_to = f"off the road at the {dest}" if self.road else f"to the {dest} by its road"
                lines.append(f"- {how_to} ({ticks} h in all): {text}.")
        return lines

    def summary(self) -> str:
        lines = [f"COLONY ESTIMATE ({format_clock(self.start_hour, self.now)}, tick {self.now}), "
                 "projected to now from what you perceived (reserves with the least time left first):"]
        model = self.simulate(0)
        reserves: list[tuple[float, str]] = []
        lines += self._budget_lines(self._deadlines(model))
        for mid, info in self.modules.items():
            if not self._shown("modules", mid, self.module_seen):
                continue
            label, supply = info["label"], info["supply"]
            seen_it = mid in self.module_seen
            left = self._at_most_left(mid) if not seen_it else supply.time_to_empty(model.modules[mid].state)
            if not seen_it:
                reserves.append((float("inf") if left is None else left,
                                 f"- {label} ({info['sector']}): {self._never_seen_reserve(mid)}; "
                                 f"{self.travel_text(info['sector'])}."))
                continue
            drains = supply.consume.rate_text()
            seen_tick, seen_state = self.module_seen[mid]
            ago = self.now - seen_tick
            charging = " (charging)" if seen_state["charge_left"] is not None else ""
            seen = "seen now" if ago == 0 else f"last seen {ago} h ago at {seen_state['level']:.0f}%{charging}"
            module = model.modules[mid]
            reserves.append((float("inf") if left is None else left,
                             f"- {label} ({info['sector']}): {seen}. Now: {module.level:.0f}%, {drains}"
                             f"{self._empty_text(mid, module.state)}; {self._travel_and_margin(mid)}."))
        lines += [text for _, text in sorted(reserves, key=lambda item: item[0])]
        for rid, info in self.robots.items():
            if not self._shown("robots", rid, self.robot_seen):
                continue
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
            if now.resting:
                moves = f" (resting for the night, {now.resting} h until sunrise; then it moves on in {now.ticks_left} h)"
            lines.append(f"- {label}: {seen}. Now: {now.sector}, {now.activity}{moves}.")
        lines += self._storm_lines(model)
        return "\n".join(lines)

    def estimate(self) -> dict[str, Any]:
        """Lo que la simulación cree del presente, en datos (para la visualización: creencia vs verdad)."""
        model = self.simulate(0)
        return {
            "tick": self.now,
            "robots": {rid: {"sector": r.view.sector, "activity": r.view.activity} for rid, r in model.robots.items()},
            "modules": {mid: round(m.level, 1) for mid, m in model.modules.items()},
            "storms": {sid: t.sector for sid, t in model.storms.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "sector": self.sector,
            "road": self.road,
            "robots_seen": {rid: {"tick": t, **s} for rid, (t, s) in self.robot_seen.items()},
            "modules_seen": {mid: {"tick": t, **s} for mid, (t, s) in self.module_seen.items()},
            "storms_seen": {sid: {"tick": t, **s} for sid, (t, s) in self.storm_seen.items()},
        }


class SnapshotBelief(PerceivedMemory):
    """Memoria sin reglas ni proyección: lo último que se percibió de cada robot y reserva, dónde y hace cuánto."""

    def __init__(self, known_map: nx.Graph | None = None) -> None:
        super().__init__(known_map)
        self.robot_seen: dict[str, tuple[int, str, dict[str, Any]]] = {}  # rid -> (tick, sector, lo visto)
        self.module_seen: dict[str, tuple[int, str, dict[str, Any]]] = {}
        self.storm_seen: dict[str, tuple[int, dict[str, Any]]] = {}  # sid -> (tick, lo visto)

    def ingest(self, perception: dict[str, Any]) -> None:
        tick = self._ingest_common(perception)
        sector = perception["sector"]
        for robot in perception["robots"]:
            self.robot_seen[robot["rid"]] = (tick, sector, dict(robot))
        for module in perception["modules"]:
            self.module_seen[module["mid"]] = (tick, sector, dict(module))
        for storm in perception.get("storms", []):
            self.storm_seen[storm["sid"]] = (tick, dict(storm))

    def summary(self) -> str:
        lines = [f"COLONY RECORD ({self.clock}, tick {self.now}): the last time you perceived each robot and reserve. "
                 "It is not updated until you perceive them again."]
        if not self.robot_seen and not self.module_seen:
            lines.append("(nothing perceived yet)")
        for rid, (tick, sector, robot) in sorted(self.robot_seen.items()):
            resting = (f" (resting for the night, {robot['resting']} h until sunrise)" if robot.get("resting")
                       else "")
            lines.append(f"- {robot['label']} ({robot['kind']}): seen {_ago(self.now - tick)} at the {sector}, "
                         f"{robot['activity']}{resting}.")
        for mid, (tick, sector, module) in self.module_seen.items():
            charging = "" if module["charge_left"] is None else f", charging (full in {module['charge_left']} h)"
            lines.append(f"- {module['label']} ({sector}): seen {_ago(self.now - tick)} at {module['level']}%"
                         f"{charging}; {self.travel_text(sector)}.")
        for sid, (tick, storm) in sorted(self.storm_seen.items()):
            lines.append(f"- {storm['label']}: seen {_ago(self.now - tick)} over the {storm['sector']}.")
        return "\n".join(lines)

    def estimate(self) -> dict[str, Any]:
        """Lo que la memoria tiene del presente: lo último visto, tal cual (para la visualización)."""
        return {
            "tick": self.now,
            "robots": {rid: {"sector": sector, "activity": robot["activity"]}
                       for rid, (_, sector, robot) in self.robot_seen.items()},
            "modules": {mid: float(module["level"]) for mid, (_, _, module) in self.module_seen.items()},
            "storms": {sid: storm["sector"] for sid, (_, storm) in self.storm_seen.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "now": self.now,
            "sector": self.sector,
            "road": self.road,
            "robots_seen": {rid: {"tick": t, "sector": s, **r} for rid, (t, s, r) in self.robot_seen.items()},
            "modules_seen": {mid: {"tick": t, "sector": s, **m} for mid, (t, s, m) in self.module_seen.items()},
        }
