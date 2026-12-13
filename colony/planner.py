"""El techo de la colonia: un planificador con información completa, fuera de línea (nunca lo ve un agente).

    plan = solve(spec)                  # WorldSpec de una semilla
    plan.zero_hours, plan.delivery_hours, plan.proven
    play_plan(env, plan)                # lo ejecuta en ColonyEnv: el techo es un resultado jugado

Sirve para dos cosas: medir el techo de una partida (`colony-validate`) y decidir si un mundo generado es viable
(`colony.generator`). Busca primero las menos horas-reserva en 0 y, a igualdad, la entrega más temprana:
- Solo entrega: es exacto. Para cada sector por donde pasa el robot de origen, lo antes que se lo puede encontrar ahí;
  desde ahí, lo antes que se encuentra al de destino (llegar antes nunca perjudica, porque se puede esperar).
- Con reservas: beam search en orden de tiempo sobre macroacciones (ir a una reserva y recargarla, al llegar o
  justo antes de que se vacíe; ir a donde estará el robot y recoger o entregar). No garantiza el óptimo, pero trae una cota inferior: si el plan la alcanza (por ejemplo,
  0 horas en 0), está demostrado que no se puede mejorar (`proven`).
"""
from __future__ import annotations

import heapq
import itertools
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from colony.missions import RECHARGE_TICKS
from colony.world import WorldSpec

BEAM = 20  # Estados que se conservan por hora, etapa de la entrega y criterio
ZERO = 0.005  # El log redondea el nivel a 2 decimales: hasta aquí cuenta como 0
MAX_WAIT = 24  # Lo más que se espera con un solo comando (`colony.env.MAX_WAIT`)


class Forecast:
    """Dónde estarán las tormentas dentro de `t` horas, desde el estado de cada una ahora (su rutina y su fase)."""

    def __init__(self, storms: list[tuple[Any, dict[str, Any]]]) -> None:
        self.storms = storms
        self._cache: dict[int, frozenset[str]] = {}
        self._earliest: dict[tuple[int, str, int], dict[str, tuple[int, str | None, int]]] = {}

    def stormy(self, t: int) -> frozenset[str]:
        if t not in self._cache:
            self._cache[t] = frozenset(
                sector for cycle, state in self.storms
                if (sector := cycle.locate(cycle.advance(state, t)).sector) is not None)
        return self._cache[t]

    def departure(self, a: str, b: str, t: int, limit: int = 48) -> int | None:
        """La primera hora desde `t` en que se puede subir al camino a–b (ninguno de sus extremos con tormenta)."""
        for when in range(t, t + limit + 1):
            stormy = self.stormy(when)
            if a not in stormy and b not in stormy:
                return when
        return None

    def earliest(self, graph: nx.Graph, src: str, t0: int) -> dict[str, tuple[int, str | None, int]]:
        """Llegada más temprana a cada sector saliendo de `src` a la hora `t0`, esperando donde haga falta: sector ->
        (hora de llegada, primer pasillo de la ruta, hora en que se sube a él). Dijkstra con tiempos que dependen de
        la hora (esperar nunca hace llegar antes, así que es exacto).
        """
        key = (id(graph), src, int(t0))
        if key in self._earliest:
            return self._earliest[key]
        best: dict[str, tuple[int, str | None, int]] = {src: (int(t0), None, int(t0))}
        heap = [(int(t0), src)]
        while heap:
            t, node = heapq.heappop(heap)
            if t > best[node][0]:
                continue
            for nxt in graph.neighbors(node):
                depart = self.departure(node, nxt, t)
                if depart is None:
                    continue
                arrive = depart + int(graph.edges[node, nxt]["cost"])
                if nxt not in best or arrive < best[nxt][0]:
                    hop, hop_depart = (nxt, depart) if node == src else best[node][1:]
                    best[nxt] = (arrive, hop, hop_depart)
                    heapq.heappush(heap, (arrive, nxt))
        self._earliest[key] = best
        return best


def best_cycle(places: list[str], dist: dict[str, dict[str, float]]) -> list[str]:
    """El ciclo más corto por `places`: exacto hasta 7 lugares; con más, agregándolos de a uno donde menos alargan."""
    def length(cycle) -> float:
        return sum(dist[a][b] for a, b in zip(cycle, (*cycle[1:], cycle[0])))
    if len(places) <= 7:
        return list(min(((places[0], *rest) for rest in itertools.permutations(places[1:])), key=length))
    cycle = places[:2]
    for place in places[2:]:
        cycle = min(([*cycle[:i], place, *cycle[i:]] for i in range(1, len(cycle) + 1)), key=length)
    return cycle


# ---------------------------------------------------------------------- resultado

@dataclass
class Plan:
    """Un plan con información completa. `commands`: (hora, comando); entre uno y otro se espera. Las cotas son lo
    mejor que podría lograr cualquiera: si se alcanzan, el plan es óptimo (`proven`).
    """

    commands: list[tuple[int, str]]
    zero_hours: int | None = None  # None si la misión no tiene reservas
    delivery_hours: int | None = None  # None si no hay entrega o no se logra en el plazo
    delivers: bool = False
    zero_bound: int | None = None
    delivery_bound: int | None = None

    @property
    def solved(self) -> bool:
        """Ninguna reserva llega a 0 y la entrega se hace dentro del plazo."""
        return not self.zero_hours and (not self.delivers or self.delivery_hours is not None)

    @property
    def proven(self) -> bool:
        return (self.zero_hours == self.zero_bound
                and (not self.delivers or self.delivery_hours == self.delivery_bound))


# ---------------------------------------------------------------------- el mundo, precalculado

class _Reserve:
    """Cuándo llega a 0 una reserva según cuándo se llenó (con su tasa de día y de noche)."""

    def __init__(self, module, horizon: int) -> None:
        self.mid, self.sector = module.mid, module.sector
        supply = module.supply
        self.delay = supply.charge.duration if supply.charge is not None else 0
        self.never = horizon + 1
        self.drained = [0.0]
        for t in range(horizon + 1):
            self.drained.append(self.drained[-1] + supply.consume.rate_at(t))
        self.first_empty = self.empty_from(float(module.level), 0)
        self.refilled = [self.empty_from(supply.consume.capacity, t) for t in range(horizon + 1)]

    def empty_from(self, level: float, t: int) -> int:
        """La primera hora en que está en 0, si a la hora `t` tiene `level`."""
        return min(self.never, bisect_left(self.drained, self.drained[t] + level - ZERO, lo=t))

    def recharge(self, start: int, empty: int) -> tuple[int, int, int]:
        """Al conectarla a la hora `start`: (horas que pasó en 0, cuándo queda llena, cuándo vuelve a vaciarse)."""
        full = start + self.delay
        # Con demora sigue en 0 hasta quedar llena; sin ella, la hora `start` ya se contó
        dead = max(0, (full if self.delay else start + 1) - empty) if empty <= start else 0
        return dead, full, self.refilled[full] if full < len(self.refilled) else self.never


class _World:
    def __init__(self, spec: WorldSpec, horizon: int) -> None:
        self.spec, self.horizon, self.graph = spec, horizon, spec.graph
        self.forecast = Forecast([(s.cycle, {"phase": s.phase, "t": 0}) for s in spec.storms])
        self.dist = {a: {b: int(d) for b, d in row.items()}
                     for a, row in nx.all_pairs_dijkstra_path_length(spec.graph, weight="cost")}
        self.reserves = [_Reserve(m, horizon) for m in spec.modules]
        kinds = spec.mission.get("type")
        kinds = kinds if isinstance(kinds, list) else [kinds]
        self.delivers = "deliver" in kinds
        if "keep_alive" not in kinds:
            self.reserves = []
        self.legs: list[tuple[str, dict[str, list[int]]]] = []
        if self.delivers:
            item = spec.mission.get("item", "spare part")
            robots = {r.rid: r for r in spec.robots}
            for rid, verb in ((spec.mission["from"], "take {} from {}"), (spec.mission["to"], "give {} to {}")):
                robot, hours = robots[rid], {}
                for t in range(horizon):  # En la última hora ya no alcanza
                    sector = robot.cycle.locate(robot.cycle.advance({"phase": robot.phase, "t": 0}, t)).sector
                    hours.setdefault(sector, []).append(t)
                self.legs.append((verb.format(item, rid), hours))

    def arrivals(self, src: str, t: int) -> dict[str, int]:
        """La hora más temprana a la que se llega a cada sector saliendo de `src` a la hora `t`."""
        if not self.forecast.storms:
            return {b: t + d for b, d in self.dist[src].items()}
        return {b: reached[0] for b, reached in self.forecast.earliest(self.graph, src, t).items()}

    def meetings(self, leg: int, src: str, t: int) -> list[tuple[int, str]]:
        """(hora, sector): lo antes que se encuentra al robot de esta etapa en cada sector por donde pasa."""
        reach, found = self.arrivals(src, t), []
        for sector, hours in self.legs[leg][1].items():
            if sector in reach:
                i = bisect_left(hours, reach[sector])
                if i < len(hours):
                    found.append((hours[i], sector))
        return sorted(found)

    def route(self, src: str, dst: str, t: int) -> list[tuple[int, str]]:
        """Los comandos para ir de `src` a `dst` lo antes posible saliendo a la hora `t`."""
        commands = []
        while src != dst:
            if self.forecast.storms:
                _, hop, t = self.forecast.earliest(self.graph, src, t)[dst]
            else:
                hop = min(self.graph.neighbors(src),
                          key=lambda n: (int(self.graph.edges[src, n]["cost"]) + self.dist[n][dst], n))
            commands += [(t, f"go to road to {hop}"), (t + 1, f"go to {hop}")]
            t += int(self.graph.edges[src, hop]["cost"])
            src = hop
        return commands


# ---------------------------------------------------------------------- búsqueda

def _best_delivery(world: _World) -> tuple[int, list[tuple[int, str, str]]] | None:
    """La entrega más temprana posible y sus pasos (hora, sector, comando). Exacta."""
    best = None
    for t, sector in world.meetings(0, world.spec.player_start, 0):
        if best is not None and t >= best[0]:
            break
        after = world.meetings(1, sector, t + 1)
        if after and (best is None or after[0][0] + 1 < best[0]):
            best = (after[0][0] + 1, [(t, sector, world.legs[0][0]), (*after[0], world.legs[1][0])])
    return best


@dataclass
class _Node:
    t: int
    sector: str
    stage: int  # Etapa de la entrega: 0 falta recoger, 1 falta entregar, 2 lista (siempre 2 si no hay entrega)
    empty: tuple[int, ...]  # Cuándo llega a 0 cada reserva si nadie la recarga
    ready: tuple[int, ...]  # Desde cuándo se puede recargar cada una (mientras carga, no)
    dead: int  # Horas en 0 ya cerradas (de reservas que se volvieron a llenar)
    delivered: int | None
    step: tuple[int, str, str] | None = None  # (hora, sector, comando) que llevó aquí
    parent: _Node | None = field(default=None, repr=False)

    def steps(self) -> list[tuple[int, str, str]]:
        node, steps = self, []
        while node.step is not None:
            steps.append(node.step)
            node = node.parent
        return steps[::-1]


def _score(world: _World, node: _Node) -> tuple[float, float]:
    """Para ordenar el haz (menos es mejor): horas en 0 ya seguras o inevitables yendo directo a cada reserva, y qué
    tan justas quedan las demás.
    """
    row, dead, tight = world.dist[node.sector], node.dead, 0.0
    for reserve, empty, ready in zip(world.reserves, node.empty, node.ready):
        if empty > world.horizon:
            continue
        slack = empty - max(node.t + row[reserve.sector], ready)
        if slack < 0:
            dead -= slack
        tight += 1.0 / (1.0 + max(0.0, slack)) ** 2
    return dead, tight


def _delivery_outlook(world: _World, node: _Node) -> int:
    """Cuándo se entregó o, si todavía no, lo antes que se encuentra al robot que sigue."""
    if not world.delivers:
        return 0
    if node.stage == 2:
        return node.delivered
    found = world.meetings(node.stage, node.sector, node.t)
    return found[0][0] if found else world.horizon + 1


def _search(world: _World, beam: int) -> _Node:
    """La mejor partida encontrada, con sus horas en 0 hasta el plazo en `dead`."""
    horizon, reserves = world.horizon, world.reserves
    start = _Node(0, world.spec.player_start, 0 if world.delivers else 2, tuple(r.first_empty for r in reserves),
                  (0,) * len(reserves), 0, None)
    buckets: dict[int, dict[tuple, _Node]] = {0: {(start.sector, start.stage, start.empty, start.ready): start}}
    best: tuple[tuple, _Node] | None = None

    def close(node: _Node) -> None:
        nonlocal best
        dead = node.dead + sum(max(0, horizon - e + 1) for e in node.empty)
        key = (dead, node.delivered if node.delivered is not None else horizon + 1 if world.delivers else 0)
        if best is None or key < best[0]:
            best = (key, _Node(node.t, node.sector, node.stage, node.empty, node.ready, dead, node.delivered,
                               node.step, node.parent))

    def push(node: _Node) -> None:
        bucket = buckets.setdefault(node.t, {})
        key = (node.sector, node.stage, node.empty, node.ready)
        other = bucket.get(key)
        rank = (node.dead, node.delivered or 0)
        if other is None or rank < (other.dead, other.delivered or 0):
            bucket[key] = node

    for t in range(horizon + 1):
        nodes = buckets.pop(t, None)
        if not nodes:
            continue
        kept: list[_Node] = []
        for stage in (0, 1, 2):
            ranked = [(*_score(world, n), _delivery_outlook(world, n), n.sector, n.empty, n.ready, n)
                      for n in nodes.values() if n.stage == stage]
            ranked.sort(key=lambda r: r[:-1])
            kept += [r[-1] for r in ranked[:beam]]
            if world.delivers and len(ranked) > beam:  # Y los que entregan antes, aunque dejen las reservas más justas
                rest = sorted(ranked[beam:], key=lambda r: (r[0], r[2], r[1], *r[3:-1]))
                kept += [r[-1] for r in rest[:beam]]
        for node in kept:
            close(node)
            if best is not None and node.dead > best[0][0]:
                continue
            reach = world.arrivals(node.sector, t)
            for i, reserve in enumerate(reserves):
                if node.empty[i] > horizon or reserve.sector not in reach:
                    continue  # Llega al plazo sin recargarla
                soon = max(reach[reserve.sector], node.ready[i])
                # Apenas se puede, o esperar ahí hasta justo antes de que se vacíe (así dura más)
                for at in {soon, max(soon, node.empty[i] - 1)}:
                    if at + RECHARGE_TICKS > horizon:
                        continue
                    dead, full, empty = reserve.recharge(at, node.empty[i])
                    push(_Node(at + RECHARGE_TICKS, reserve.sector, node.stage,
                               (*node.empty[:i], empty, *node.empty[i + 1:]),
                               (*node.ready[:i], full, *node.ready[i + 1:]), node.dead + dead, node.delivered,
                               (at, reserve.sector, f"recharge {reserve.mid}"), node))
            if node.stage < 2:
                for at, sector in world.meetings(node.stage, node.sector, t):
                    push(_Node(at + 1, sector, node.stage + 1, node.empty, node.ready, node.dead,
                               at + 1 if node.stage == 1 else None, (at, sector, world.legs[node.stage][0]), node))
    return best[1]


def solve(spec: WorldSpec, horizon: int | None = None, beam: int = BEAM) -> Plan:
    """El mejor plan encontrado para un mundo, con todo a la vista (mapa, fases, tasas y tormentas)."""
    world = _World(spec, int(horizon or spec.horizon))
    delivery = _best_delivery(world) if world.delivers else None
    bound = delivery[0] if delivery else None
    if not world.reserves:
        steps = delivery[1] if delivery else []
        return Plan(_commands(world, steps), None, bound, world.delivers, None, bound)
    best = _search(world, beam)
    reach = world.arrivals(spec.player_start, 0)
    zero_bound = sum(min(r.recharge(reach[r.sector], r.first_empty)[0], max(0, world.horizon - r.first_empty + 1))
                     for r in world.reserves)
    return Plan(_commands(world, best.steps()), best.dead, best.delivered, world.delivers, zero_bound, bound)


def _commands(world: _World, steps: list[tuple[int, str, str]]) -> list[tuple[int, str]]:
    commands, t, sector = [], 0, world.spec.player_start
    for at, target, command in steps:
        commands += [*world.route(sector, target, t), (at, command)]
        t, sector = at + (RECHARGE_TICKS if command.startswith("recharge") else 1), target
    return commands


def play_plan(env, plan: Plan) -> dict[str, Any]:
    """Ejecuta el plan en un `ColonyEnv` ya reiniciado y devuelve `env.outcome()`. Falla si el entorno rechaza algo."""
    for at, command in plan.commands:
        while env.model.tick < at and not env.done:
            env.step(f"wait {min(MAX_WAIT, at - env.model.tick)}")
        if env.done:
            break
        _, _, _, infos = env.step(command)
        if not infos["valid"]:
            raise RuntimeError(f"El plan no se puede ejecutar en la hora {at}: {infos['feedback']}")
    env.run_out()
    return env.outcome()
