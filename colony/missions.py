"""Misiones: un mismo mundo con distintos procesos activos según el nivel, y un objetivo con su condición de término.

Escalera de niveles (mismo mapa):
- L0: colonia quieta (control). Robots estacionados, reservas que no se gastan, sin esclusas.
- L1: esclusas (moverse por una cuesta más) y reservas que se gastan y se recargan con demora.
- L2: además, robots con rutina y ciclo de sol y noche.
- L3 (solo keep_alive, "exploración"): más reservas repartidas por la colonia, tasas más dispares y más tiempo. Una
  vuelta completa dura más de lo que aguanta la reserva más rápida: hay que volver a ella fuera de turno sabiendo
  cuánto le queda, mientras se explora un mapa que no se conoce.
Las tormentas y todo interactuando quedan para después.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from colony.processes import Consume, Cycle, DayNight, Stop, Supply, Timer
from colony.world import ColonyModel, ModuleSpec, RobotSpec, WorldSpec, build_graph, format_clock, seeded_rng

LEVELS = (0, 1, 2)
RECHARGE_TICKS = 2  # Lo que tarda el robot en conectar la recarga
CHARGE_DELAY = 3  # Desde L1, la reserva queda llena 3 h después de conectarla (timer)
KEEP_THRESHOLD = 80  # Meta de keep_alive en L0
PART = "spare part"

# Rutinas de los robots: (etiqueta, tipo, paradas). El viaje entre paradas se agrega solo (camino más corto).
ROUTINES: dict[str, tuple[str, str, list[Stop]]] = {
    "M1": ("Rover M1", "mining rover", [
        Stop("ice mine", 4, "loading ice"),
        Stop("workshop", 3, "unloading ice"),
    ]),
    "M2": ("Rover M2", "mining rover", [
        Stop("ice mine", 3, "loading ice"),
        Stop("charging station", 4, "recharging"),
    ]),
    "D1": ("Drone D1", "maintenance drone", [
        Stop("solar plant", 2, "cleaning panels"),
        Stop("antenna", 2, "inspecting the dish"),
        Stop("landing pad", 1, "inspecting the pad"),
        Stop("charging station", 2, "recharging"),
    ]),
    "E1": ("Rover E1", "explorer rover", [
        Stop("landing pad", 6, "waiting for the next trip"),
        Stop("crater", 5, "collecting samples"),
    ]),
}

# Módulos con reserva: (id, etiqueta, sector)
MODULES: list[tuple[str, str, str]] = [
    ("greenhouse", "Greenhouse water reserve", "greenhouse"),
    ("habitat", "Habitat oxygen reserve", "habitat"),
    ("antenna", "Antenna battery", "antenna"),
]
DRAIN_RATES = [1.5, 2.0, 3.0]  # % por hora, repartidas al azar entre los módulos (calibradas: ver tests)

# L3 (exploración): calibrado con `main.py colony-calibrate -m keep_alive -l 3`
EXPLORE_MODULES: list[tuple[str, str, str]] = MODULES + [
    ("ice mine", "Ice mine drill battery", "ice mine"),
    ("crater", "Crater sample freezer", "crater"),
]
EXPLORE_RATES = [0.5, 1.0, 1.5, 2.5, 4.0]
EXPLORE_START = (80, 100)
EXPLORE_HORIZON = 72


def _robots(seed: int, level: int, graph) -> list[RobotSpec]:
    rng = seeded_rng(seed, "robots")
    robots = []
    for rid, (label, kind, waypoints) in ROUTINES.items():
        if level >= 2:
            cycle = Cycle.route(graph, waypoints)
            phase = rng.randrange(cycle.period)
        else:
            cycle = Cycle.parked(rng.choice(waypoints).sector)
            phase = 0
        robots.append(RobotSpec(rid, label, kind, cycle, phase))
    return robots


def _modules(seed: int, draining: bool, levels: list[float], table: list[tuple[str, str, str]] | None = None,
             drain_rates: list[float] | None = None) -> list[ModuleSpec]:
    rates = list(DRAIN_RATES if drain_rates is None else drain_rates)
    seeded_rng(seed, "rates").shuffle(rates)
    specs = []
    for (mid, label, sector), rate, start in zip(MODULES if table is None else table, rates, levels):
        supply = Supply(Consume(rate if draining else 0.0), Timer(CHARGE_DELAY) if draining else None)
        specs.append(ModuleSpec(mid, label, sector, supply, float(start)))
    return specs


def _base(seed: int, level: int) -> tuple[Any, list[RobotSpec], DayNight | None]:
    graph = build_graph(airlocks=level >= 1)
    return graph, _robots(seed, level, graph), DayNight() if level >= 2 else None


def build_intercept(seed: int, level: int) -> WorldSpec:
    graph, robots, daynight = _base(seed, level)
    rng = seeded_rng(seed, "modules")
    modules = _modules(seed, draining=False, levels=[rng.randint(60, 100) for _ in MODULES])
    return WorldSpec(level, graph, robots, modules, player_start="habitat", carrying=[PART], daynight=daynight)


def build_keep_alive(seed: int, level: int) -> WorldSpec:
    graph, robots, daynight = _base(seed, level)
    rng = seeded_rng(seed, "modules")
    if level >= 3:
        levels = [rng.randint(*EXPLORE_START) for _ in EXPLORE_MODULES]
        modules = _modules(seed, draining=True, levels=levels, table=EXPLORE_MODULES, drain_rates=EXPLORE_RATES)
        return WorldSpec(level, graph, robots, modules, player_start="habitat", daynight=daynight)
    if level == 0:
        # Quietos: al menos dos bajo la meta, para que haya que recorrer la colonia
        levels = [rng.randint(30, 70), rng.randint(30, 70), rng.randint(30, 100)]
        rng.shuffle(levels)
    else:
        levels = [rng.randint(55, 90) for _ in MODULES]
    modules = _modules(seed, draining=level >= 1, levels=levels)
    return WorldSpec(level, graph, robots, modules, player_start="habitat", daynight=daynight)


def _deadline(spec: WorldSpec, horizon: int) -> str:
    return f"{format_clock(spec.start_hour, horizon)} (tick {horizon})"


def objective_intercept(spec: WorldSpec, horizon: int) -> str:
    return (f"Deliver the spare part you carry to Rover M2, a mining rover that works around the colony, before "
            f"{_deadline(spec, horizon)}. You must be in the same sector as M2 and use 'give part to M2'.")


def objective_keep_alive(spec: WorldSpec, horizon: int) -> str:
    names = ", ".join(f"the {m.label.lower()} ({m.sector})" for m in spec.modules)
    if spec.level == 0:
        return (f"Bring every module reserve to at least {KEEP_THRESHOLD}% before {_deadline(spec, horizon)}: "
                f"{names}. Use 'recharge <module>' while you are in the module's sector.")
    return (f"Keep the colony alive until {_deadline(spec, horizon)}: {names} drain over time, each at its own "
            f"rate, and none may reach 0%. Use 'recharge <module>' while you are in the module's sector; "
            f"a recharge fills the reserve {CHARGE_DELAY} h after you start it.")


def status_intercept(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    if flags.get("delivered"):
        return "won"
    return "lost" if model.tick >= horizon else None


def status_keep_alive(model: ColonyModel, horizon: int, flags: dict[str, Any]) -> str | None:
    levels = [m.level for m in model.modules.values()]
    if model.spec.level == 0:
        if all(level >= KEEP_THRESHOLD for level in levels):
            return "won"
        return "lost" if model.tick >= horizon else None
    if any(level <= 0 for level in levels):
        return "lost"
    return "won" if model.tick >= horizon else None


@dataclass(frozen=True)
class Mission:
    mid: str
    title: str
    levels: tuple[int, ...]
    horizon: int
    actions: frozenset[str]  # Acciones propias de la misión, además de moverse y esperar
    build: Callable[[int, int], WorldSpec]
    objective: Callable[[WorldSpec, int], str]
    status: Callable[[ColonyModel, int, dict[str, Any]], str | None]
    primitives: tuple[str, ...]  # Las que necesita en su nivel más alto (para el informe)
    horizons: dict[int, int] = field(default_factory=dict)  # Horizonte propio de algunos niveles

    def horizon_for(self, level: int) -> int:
        return self.horizons.get(level, self.horizon)


MISSIONS: dict[str, Mission] = {m.mid: m for m in [
    Mission("intercept", "Interceptar al rover M2", LEVELS, 48, frozenset({"give"}),
            build_intercept, objective_intercept, status_intercept, ("cycle",)),
    Mission("keep_alive", "Mantener vivos los módulos", (*LEVELS, 3), 48, frozenset({"recharge"}),
            build_keep_alive, objective_keep_alive, status_keep_alive, ("consume", "timer"),
            horizons={3: EXPLORE_HORIZON}),
]}


def get_mission(mid: str) -> Mission:
    if mid not in MISSIONS:
        raise ValueError(f"Misión desconocida: '{mid}'. Misiones: {', '.join(MISSIONS)}")
    return MISSIONS[mid]
