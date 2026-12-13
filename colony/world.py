"""El mundo verdadero de la colonia: un modelo Mesa construido con las primitivas de `colony.processes`.

`WorldSpec` describe un mundo completo (mapa, robots, módulos y sus procesos); `colony.config.build_world` lo arma
desde un archivo de `worlds/` y una semilla. `ColonyModel` lo ejecuta tick a tick. La simulación interna del agente usa
estas mismas clases.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

import mesa
import networkx as nx
from mesa.space import NetworkGrid

from colony.processes import Cycle, CycleView, DayNight, Supply


@dataclass(frozen=True)
class Sector:
    name: str
    pressurized: bool
    pos: tuple[float, float]  # Solo para dibujar el mapa
    description: str
    icon: str = ""  # Ilustración de la visualización (`colony.viz_map.SECTOR_ICONS`); vacío = genérica


@dataclass
class RobotSpec:
    rid: str  # "M2"
    label: str  # "Rover M2"
    kind: str  # "mining rover"
    cycle: Cycle
    phase: int


@dataclass
class ModuleSpec:
    mid: str  # "greenhouse"
    label: str  # "Greenhouse water reserve"
    sector: str
    supply: Supply
    level: float


@dataclass
class StormSpec:
    """Una tormenta: recorre sectores con una rutina (`Cycle`; los tramos de calma no tienen sector). Mientras está
    sobre un sector, los caminos que llegan o salen de él están cerrados.
    """

    sid: str  # "S1"
    label: str  # "Dust storm S1"
    cycle: Cycle
    phase: int


@dataclass
class WorldSpec:
    """Un mundo completo, construido con primitivas. Las reglas (procesos) y el estado inicial van juntos;
    `rules()` entrega solo las reglas, que es lo que recibe la simulación con reglas oráculo.
    """

    level: str | None  # El id del nivel ("1K"), o None en un mundo de un solo nivel
    graph: nx.Graph
    robots: list[RobotSpec]
    modules: list[ModuleSpec]
    player_start: str
    carrying: list[str] = field(default_factory=list)
    daynight: DayNight | None = None
    start_hour: int = 6
    sectors: dict[str, Sector] = field(default_factory=dict)  # Descripción, posición e ícono de cada sector
    mission: dict[str, Any] = field(default_factory=dict)  # Tipo de misión y sus parámetros (ver `colony.missions`)
    horizon: int = 48
    name: str = ""
    reserve_icons: dict[str, str] = field(default_factory=dict)  # Solo para dibujar
    robot_colors: dict[str, str] = field(default_factory=dict)  # Solo para dibujar
    storms: list[StormSpec] = field(default_factory=list)
    generation: dict[str, Any] = field(default_factory=dict)  # Cómo se generó (variante, ritmo, rechazos); solo al log

    def rules(self) -> dict[str, Any]:
        """Reglas verdaderas, sin estado inicial: procesos de cada entidad, mapa y reloj (copias)."""
        return {
            "graph": self.graph.copy(),
            "robots": {r.rid: {"label": r.label, "kind": r.kind, "cycle": copy.deepcopy(r.cycle)} for r in self.robots},
            "modules": {m.mid: {"label": m.label, "sector": m.sector, "supply": copy.deepcopy(m.supply)}
                        for m in self.modules},
            "daynight": copy.deepcopy(self.daynight),
            "start_hour": self.start_hour,
            "storms": {t.sid: {"label": t.label, "cycle": copy.deepcopy(t.cycle)} for t in self.storms},
        }

    def rules_dict(self) -> dict[str, Any]:
        """Las reglas en JSON (para el log y el informe)."""
        return {
            "level": self.level,
            "robots": {r.rid: {"label": r.label, "kind": r.kind, **r.cycle.to_dict()} for r in self.robots},
            "modules": {m.mid: {"label": m.label, "sector": m.sector, **m.supply.to_dict()} for m in self.modules},
            "daynight": None if self.daynight is None else self.daynight.to_dict(),
            "airlocks": [list(e) for e in self.graph.edges if self.graph.edges[e]["airlock"]],
            "costs": {f"{a}|{b}": self.graph.edges[a, b]["cost"] for a, b in self.graph.edges},
            # Lo que necesita el replay para dibujar un mundo cualquiera
            "name": self.name,
            "mission": self.mission,
            "sectors": {s.name: {"pressurized": s.pressurized, "pos": list(s.pos), "description": s.description,
                                 "icon": s.icon} for s in self.sectors.values()},
            "corridors": [[a, b, self.graph.edges[a, b].get("label_at", 0.5)]
                          for a, b in self.graph.graph.get("corridors") or self.graph.edges],
            "reserve_icons": self.reserve_icons,
            "robot_colors": self.robot_colors,
            "storms": {t.sid: {"label": t.label, **t.cycle.to_dict()} for t in self.storms},
            **({"generation": self.generation} if self.generation else {}),
        }


def clock(start_hour: int, tick: int) -> tuple[int, int]:
    """(sol, hora) de un tick. El tick 0 es el sol 1 a las `start_hour`."""
    absolute = start_hour + tick
    return 1 + absolute // 24, absolute % 24


def format_clock(start_hour: int, tick: int) -> str:
    sol, hour = clock(start_hour, tick)
    return f"sol {sol}, {hour:02d}:00"


class NPCRobot(mesa.Agent):
    """Robot con rutina (o estacionado). Avanza su ciclo un tick por paso."""

    def __init__(self, model: ColonyModel, spec: RobotSpec) -> None:
        super().__init__(model)
        self.rid = spec.rid
        self.label = spec.label
        self.kind = spec.kind
        self.cycle = spec.cycle
        self.state: dict[str, Any] = {"phase": spec.phase, "t": model.tick}  # `t`: el reloj (ver colony.processes)

    @property
    def view(self) -> CycleView:
        return self.cycle.locate(self.state)

    @property
    def sector(self) -> str:
        return self.view.sector

    def step(self) -> None:
        self.state = self.cycle.advance(self.state, 1)
        self.model.grid.move_agent(self, self.sector)


class Module(mesa.Agent):
    """Módulo con una reserva que se gasta y se recarga."""

    def __init__(self, model: ColonyModel, spec: ModuleSpec) -> None:
        super().__init__(model)
        self.mid = spec.mid
        self.label = spec.label
        self.sector = spec.sector
        self.supply = spec.supply
        self.state: dict[str, Any] = {"level": float(spec.level), "charge_left": None, "t": model.tick}

    @property
    def level(self) -> float:
        return float(self.state["level"])

    def start_charge(self) -> None:
        self.state = self.supply.start_charge(self.state)

    def step(self) -> None:
        self.state = self.supply.advance(self.state, 1)


class PlayerRobot(mesa.Agent):
    """El robot que maneja el LLM. No tiene proceso propio: se mueve con las acciones del entorno, un pasillo a la
    vez. Está en un sector (`sector`) o en el camino de un pasillo (`road` = (de dónde entró, hacia dónde)); en la
    grilla de Mesa queda en el último sector donde estuvo.
    """

    def __init__(self, model: ColonyModel, sector: str, carrying: list[str]) -> None:
        super().__init__(model)
        self.sector: str | None = sector
        self.road: tuple[str, str] | None = None
        self.carrying = list(carrying)
        # A dónde va mientras se mueve: un sector, o un camino (tupla) al subir a él. En tránsito no percibe nada.
        self.transit_to: str | tuple[str, str] | None = None


class Storm(mesa.Agent):
    """Una tormenta que avanza por su rutina un tick por paso. No ocupa la grilla: solo cierra caminos."""

    def __init__(self, model: ColonyModel, spec: StormSpec) -> None:
        super().__init__(model)
        self.sid = spec.sid
        self.label = spec.label
        self.cycle = spec.cycle
        self.state: dict[str, Any] = {"phase": spec.phase, "t": model.tick}

    @property
    def view(self) -> CycleView:
        return self.cycle.locate(self.state)

    @property
    def sector(self) -> str | None:
        """El sector sobre el que está, o None si está en calma."""
        return self.view.sector

    def step(self) -> None:
        self.state = self.cycle.advance(self.state, 1)


class ColonyModel(mesa.Model):
    """La colonia verdadera. Un `step()` es un tick (una hora marciana)."""

    def __init__(self, spec: WorldSpec, seed: int | None = None) -> None:
        super().__init__(rng=seed)
        self.spec = spec
        self.graph = spec.graph.copy()  # NetworkGrid guarda sus agentes en los nodos: las reglas (`spec.graph`) quedan limpias
        self.grid = NetworkGrid(self.graph)
        self.tick = 0
        self.daynight = spec.daynight
        self.robots: dict[str, NPCRobot] = {}
        for robot_spec in spec.robots:
            robot = NPCRobot(self, robot_spec)
            self.robots[robot.rid] = robot
            self.grid.place_agent(robot, robot.sector)
        self.modules: dict[str, Module] = {}
        for module_spec in spec.modules:
            module = Module(self, module_spec)
            self.modules[module.mid] = module
            self.grid.place_agent(module, module.sector)
        self.storms: dict[str, Storm] = {t.sid: Storm(self, t) for t in spec.storms}
        self.player = PlayerRobot(self, spec.player_start, spec.carrying)
        self.grid.place_agent(self.player, self.player.sector)

    @property
    def hour(self) -> int:
        return clock(self.spec.start_hour, self.tick)[1]

    @property
    def daylight(self) -> bool | None:
        """None si el nivel no tiene ciclo de día y noche."""
        if self.daynight is None:
            return None
        return self.daynight.is_day({"hour": self.hour})

    def step(self) -> None:
        self.tick += 1
        for robot in self.robots.values():
            robot.step()
        for module in self.modules.values():
            module.step()
        for storm in self.storms.values():
            storm.step()

    def storm_sectors(self) -> set[str]:
        """Los sectores que tienen una tormenta encima ahora."""
        return {t.sector for t in self.storms.values() if t.sector is not None}

    def road_closed(self, a: str, b: str) -> bool:
        """Un camino está cerrado si uno de sus extremos tiene una tormenta encima."""
        stormy = self.storm_sectors()
        return a in stormy or b in stormy

    def move_player(self, sector: str) -> None:
        self.player.sector = sector
        self.player.road = None
        self.player.transit_to = None
        self.grid.move_agent(self.player, sector)

    def put_player_on_road(self, start: str, end: str) -> None:
        """El jugador queda en el camino entre `start` (de donde salió) y `end`."""
        self.player.sector = None
        self.player.road = (start, end)
        self.player.transit_to = None

    def robots_in(self, sector: str) -> list[NPCRobot]:
        return [r for r in self.robots.values() if r.sector == sector]

    def modules_in(self, sector: str) -> list[Module]:
        return [m for m in self.modules.values() if m.sector == sector]

    def snapshot(self) -> dict[str, Any]:
        """Estado verdadero completo (una línea del log)."""
        sol, hour = clock(self.spec.start_hour, self.tick)
        return {
            "tick": self.tick,
            "sol": sol,
            "hour": hour,
            "daylight": self.daylight,
            "player": self._player_snapshot(),
            "robots": {
                rid: {"sector": v.sector, "activity": v.activity, "ticks_left": v.ticks_left,
                      "phase": r.state["phase"], **({"resting": v.resting} if v.resting else {})}
                for rid, r in self.robots.items() for v in [r.view]
            },
            "modules": {
                mid: {"sector": m.sector, "level": round(m.level, 2), "charge_left": m.state["charge_left"]}
                for mid, m in self.modules.items()
            },
            "storms": {
                sid: {"sector": v.sector, "activity": v.activity, "ticks_left": v.ticks_left, "phase": t.state["phase"]}
                for sid, t in self.storms.items() for v in [t.view]
            },
        }

    def _player_snapshot(self) -> dict[str, Any]:
        """Dónde está el jugador: en un sector, en un camino (`road`, [de dónde salió, hacia dónde]) o moviéndose
        (`transit_from` → `transit_to`; cada uno es un sector o un camino).
        """
        player = self.player
        place: str | list[str] | None = list(player.road) if player.road else player.sector
        moving = player.transit_to is not None
        target = player.transit_to
        return {
            "sector": None if moving or player.road else player.sector,
            "road": list(player.road) if player.road and not moving else None,
            "transit_from": place if moving else None,
            "transit_to": (list(target) if isinstance(target, tuple) else target) if moving else None,
            "carrying": list(player.carrying),
        }


def seeded_rng(seed: int | str, salt: str) -> random.Random:
    """Generador independiente por uso, para que agregar un uso no cambie los demás."""
    return random.Random(f"{seed}:{salt}")
