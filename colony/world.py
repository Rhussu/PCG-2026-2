"""El mundo verdadero de la colonia: un modelo Mesa construido con las primitivas de `colony.processes`.

`WorldSpec` describe un mundo completo (mapa, robots, módulos y sus procesos); las misiones lo arman según la semilla
y el nivel. `ColonyModel` lo ejecuta tick a tick. La simulación interna del agente usa estas mismas clases.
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


SECTORS: dict[str, Sector] = {s.name: s for s in [
    Sector("habitat", True, (0.0, 1.0), "the crew habitat, a pressurized module"),
    Sector("greenhouse", True, (-1.6, 1.9), "the greenhouse, a pressurized module full of crops"),
    Sector("workshop", True, (1.6, 1.9), "the workshop, a pressurized module with the ice processor"),
    Sector("charging station", False, (0.0, -0.4), "the charging station, a row of charging pads"),
    Sector("solar plant", False, (-2.0, -0.4), "the solar plant, rows of solar panels"),
    Sector("antenna", False, (-1.6, -1.9), "the antenna that talks to Earth"),
    Sector("landing pad", False, (0.6, -1.9), "the landing pad"),
    Sector("crater", False, (2.4, -1.2), "the exploration crater"),
    Sector("ice mine", False, (2.8, 0.6), "the ice mine"),
]}

CORRIDORS: list[tuple[str, str]] = [
    ("habitat", "greenhouse"),
    ("habitat", "workshop"),
    ("habitat", "charging station"),
    ("workshop", "ice mine"),
    ("greenhouse", "solar plant"),
    ("charging station", "solar plant"),
    ("charging station", "landing pad"),
    ("solar plant", "antenna"),
    ("landing pad", "antenna"),
    ("landing pad", "crater"),
    ("crater", "ice mine"),
]

MOVE_TICKS = 2
AIRLOCK_TICKS = 3  # Moverse a través de una esclusa (entre un sector presurizado y uno exterior)


def build_graph(airlocks: bool) -> nx.Graph:
    """Mapa de la colonia. Una arista es esclusa si une un sector presurizado con uno exterior; con `airlocks`
    cruzarla cuesta AIRLOCK_TICKS en vez de MOVE_TICKS.
    """
    graph = nx.Graph()
    for sector in SECTORS.values():
        graph.add_node(sector.name, pressurized=sector.pressurized, pos=sector.pos)
    for a, b in CORRIDORS:
        airlock = SECTORS[a].pressurized != SECTORS[b].pressurized
        graph.add_edge(a, b, airlock=airlock, cost=AIRLOCK_TICKS if (airlock and airlocks) else MOVE_TICKS)
    return graph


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
class WorldSpec:
    """Un mundo completo, construido con primitivas. Las reglas (procesos) y el estado inicial van juntos;
    `rules()` entrega solo las reglas, que es lo que recibe la simulación con reglas oráculo.
    """

    level: int
    graph: nx.Graph
    robots: list[RobotSpec]
    modules: list[ModuleSpec]
    player_start: str
    carrying: list[str] = field(default_factory=list)
    daynight: DayNight | None = None
    start_hour: int = 6

    def rules(self) -> dict[str, Any]:
        """Reglas verdaderas, sin estado inicial: procesos de cada entidad, mapa y reloj (copias)."""
        return {
            "graph": self.graph.copy(),
            "robots": {r.rid: {"label": r.label, "kind": r.kind, "cycle": copy.deepcopy(r.cycle)} for r in self.robots},
            "modules": {m.mid: {"label": m.label, "sector": m.sector, "supply": copy.deepcopy(m.supply)}
                        for m in self.modules},
            "daynight": copy.deepcopy(self.daynight),
            "start_hour": self.start_hour,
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
        self.state: dict[str, Any] = {"phase": spec.phase}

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
        self.state: dict[str, Any] = {"level": float(spec.level), "charge_left": None}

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


class ColonyModel(mesa.Model):
    """La colonia verdadera. Un `step()` es un tick (una hora marciana)."""

    def __init__(self, spec: WorldSpec, seed: int | None = None) -> None:
        super().__init__(rng=seed)
        self.spec = spec
        self.graph = spec.graph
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
                      "phase": r.state["phase"]}
                for rid, r in self.robots.items() for v in [r.view]
            },
            "modules": {
                mid: {"sector": m.sector, "level": round(m.level, 2), "charge_left": m.state["charge_left"]}
                for mid, m in self.modules.items()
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


def seeded_rng(seed: int, salt: str) -> random.Random:
    """Generador independiente por uso, para que agregar un uso no cambie los demás."""
    return random.Random(f"{seed}:{salt}")
