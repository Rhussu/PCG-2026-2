"""Generador de mundos: arma una colonia viable desde unas pocas cantidades y una semilla (parecido a TextWorld).

    generate:
      sectors: 9              # cuántos lugares (hasta 20)
      extra_corridors: 0.35   # pasillos además de los que conectan todo, como fracción de los sectores
      robots: 4
      reserves: 5
      routine: {stops: [2, 3], hours: [2, 6], reach: 6}   # paradas, horas en cada una y viaje máximo entre ellas
      pace: auto              # cuánto más lento va todo según el tamaño del mapa; un número lo fija
      attempts: 50            # variantes de la semilla antes de rendirse

`expand(config, seed)` convierte ese bloque en la configuración explícita de siempre (mapa, rutinas, reservas, misión):
los `sectors`, `robots` y `reserves` del archivo son el catálogo de donde elige. Lo demás (entorno, memorias, manual,
visualización) no distingue un mundo generado de uno escrito a mano.

Un mundo se acepta si es viable: el planificador (`colony.planner`, con todo a la vista) no deja ninguna reserva en 0 y
entrega dentro del plazo; y si hay entrega, los dos robots no pasan nunca por un mismo sector, ni siquiera de viaje (si
no, bastaría esperarlos ahí sin recordar nada). Si la semilla no sirve se prueba la variante siguiente (7, 7.1, 7.2...),
siempre en el mismo orden: la misma semilla da siempre el mismo mundo.

Ritmo (`pace`): en un mapa más grande los viajes son más largos. Se mide con la ronda, las horas de recorrer todas las
reservas y recargarlas (5 sectores cualesquiera si no hay), promediada sobre mapas de referencia de ese tamaño y
comparada con la del primer Ares (`REFERENCE_ROUND`). El consumo se divide por el ritmo y el plazo se multiplica por él:
así un mapa grande no es imposible ni trivial. Es el mismo para todas las semillas de una configuración, para que sus
partidas duren lo mismo.
"""
from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from functools import lru_cache
from typing import Any

import networkx as nx

from colony.missions import RECHARGE_TICKS
from colony.planner import best_cycle
from colony.processes import Cycle, Stop
from colony.world import seeded_rng

MAX_SECTORS = 20
REFERENCE_ROUND = 28.0  # Horas de la ronda en el primer Ares (9 sectores, 5 reservas), con el que se calibró
PACE_MAPS = 50
QUICK_BEAM = 4  # Para saber si es viable suele bastar una búsqueda angosta
MIN_GAP = 0.75  # Distancia mínima entre dos sectores (1 = la separación media), para que el mapa se lea
DEFAULTS: dict[str, Any] = {"sectors": 9, "extra_corridors": 0.35, "robots": 4, "reserves": 5, "pace": "auto",
                            "attempts": 50}
ROUTINE: dict[str, Any] = {"stops": [2, 3], "hours": [2, 6], "reach": 6}
ROUTINE_TRIES = 40  # Veces que se vuelven a sortear las rutinas en un mismo mapa hasta que no se crucen


class Rejected(Exception):
    """Esta variante de la semilla no sirve (el mensaje dice por qué)."""


def settings(config: dict[str, Any]) -> dict[str, Any]:
    """El bloque `generate` con sus valores por defecto."""
    given = config.get("generate") or {}
    return {**DEFAULTS, **given, "routine": {**ROUTINE, **(given.get("routine") or {})}}


def _missions(config: dict[str, Any]) -> list[str]:
    kinds = (config.get("mission") or {}).get("type")
    return kinds if isinstance(kinds, list) else [kinds]


def check(config: dict[str, Any], errors: list[str]) -> None:
    """Errores que no dependen de la semilla: cantidades imposibles."""
    given = config["generate"]
    if not isinstance(given, dict):
        errors.append("generate: debe ser un mapa (sectors, robots, reserves...).")
        return
    for key in given:
        if key not in (*DEFAULTS, "routine"):
            errors.append(f"generate.{key}: no existe (claves: {', '.join((*DEFAULTS, 'routine'))}).")
    gen = settings(config)
    catalogs = {key: config.get(key) or {} for key in ("sectors", "robots", "reserves")}
    for key, low in (("sectors", 3), ("robots", 0), ("reserves", 0), ("attempts", 1)):
        if isinstance(gen[key], bool) or not isinstance(gen[key], int) or gen[key] < low:
            errors.append(f"generate.{key}: debe ser un entero de al menos {low}, y se dio {gen[key]!r}.")
            return
    if gen["sectors"] > MAX_SECTORS:
        errors.append(f"generate.sectors: a lo más {MAX_SECTORS}, y se pidieron {gen['sectors']}.")
    for key, catalog in catalogs.items():
        if gen[key] > len(catalog):
            errors.append(f"generate.{key}: se pidieron {gen[key]} y el catálogo tiene {len(catalog)}.")
    if gen["reserves"] > gen["sectors"]:
        errors.append(f"generate.reserves: {gen['reserves']} reservas no caben en {gen['sectors']} sectores.")
    extra = gen["extra_corridors"]
    if isinstance(extra, bool) or not isinstance(extra, (int, float)) or extra < 0:
        errors.append(f"generate.extra_corridors: debe ser una fracción de 0 en adelante, y se dio {extra!r}.")
    if gen["pace"] != "auto" and (isinstance(gen["pace"], bool) or not isinstance(gen["pace"], (int, float))
                                  or gen["pace"] <= 0):
        errors.append(f"generate.pace: debe ser 'auto' o un número mayor que 0, y se dio {gen['pace']!r}.")
    for key, low in (("stops", 2), ("hours", 1)):
        bounds = gen["routine"][key]
        if not (isinstance(bounds, list) and len(bounds) == 2 and all(isinstance(b, int) for b in bounds)
                and low <= bounds[0] <= bounds[1]):
            errors.append(f"generate.routine.{key}: debe ser [mínimo, máximo], al menos {low}, y se dio {bounds!r}.")
    if not isinstance(gen["routine"]["reach"], int) or gen["routine"]["reach"] < 2:
        errors.append("generate.routine.reach: debe ser un entero de al menos 2 (horas de viaje entre paradas).")
    if (config.get("player") or {}).get("start") not in catalogs["sectors"]:
        errors.append("player.start: no está en el catálogo de sectores.")
    for mid, reserve in catalogs["reserves"].items():
        if (reserve or {}).get("sector") not in catalogs["sectors"]:
            errors.append(f"reserves.{mid}: su 'sector' no está en el catálogo de sectores.")
    names = list(catalogs["sectors"])
    for a, b in itertools.permutations(names, 2):
        if f" {a} " in f" {b} ":
            errors.append(f"sectors: '{a}' está contenido en '{b}'; se confundirían en los comandos y los sondeos.")
    kinds = _missions(config)
    if "keep_alive" in kinds and gen["reserves"] < 1:
        errors.append("generate.reserves: la misión keep_alive necesita al menos una.")
    if "deliver" in kinds:
        if gen["robots"] < 2:
            errors.append("generate.robots: la entrega necesita al menos dos.")
        if gen["sectors"] < 4:
            errors.append("generate.sectors: la entrega necesita al menos 4 (dos rutinas que no se crucen).")


# ---------------------------------------------------------------------- mapa

def _positions(n: int, rng: random.Random) -> list[tuple[float, float]]:
    """`n` puntos repartidos: cada uno es el más alejado de los anteriores entre varios al azar. Cerca de un sector por
    unidad de área, en la proporción del dibujo (más ancho que alto). Se repite si dos quedan casi encima.
    """
    width, height = math.sqrt(n * 1.35), math.sqrt(n / 1.35)
    best: tuple[float, list[tuple[float, float]]] = (-1.0, [])
    for _ in range(30):
        points: list[tuple[float, float]] = []
        for _ in range(n):
            options = [(rng.uniform(0, width), rng.uniform(0, height)) for _ in range(14)]
            points.append(max(options, key=lambda p: min((math.dist(p, q) for q in points), default=0.0)))
        gap = min(math.dist(p, q) for p, q in itertools.combinations(points, 2))
        if gap > best[0]:
            best = (gap, points)
        if gap >= MIN_GAP:
            break
    return [(round(x, 2), round(y, 2)) for x, y in best[1]]


def _crosses(p, q, a, b) -> bool:
    def side(u, v, w) -> float:
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


def _near_segment(p, a, b) -> float:
    """Distancia de `p` al segmento a–b (para que un pasillo no pase por encima de otro sector)."""
    length = math.dist(a, b) ** 2
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / length))
    return math.dist(p, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))


def _map(config: dict[str, Any], gen: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Sectores del catálogo con su posición y pasillos: un árbol que conecta todo, con los pares más cercanos (y algo
    de azar), y unos pasillos extra. Los pasillos no se cruzan ni pasan por encima de otro sector.
    """
    catalog, start, n = config["sectors"], config["player"]["start"], gen["sectors"]
    names = [start, *rng.sample([s for s in catalog if s != start], n - 1)]
    rng.shuffle(names)
    pos = dict(zip(names, _positions(n, rng)))
    pairs = sorted(itertools.combinations(names, 2), key=lambda e: math.dist(pos[e[0]], pos[e[1]]) * rng.uniform(0.8, 1.25))
    pairs = [(a, b) for a, b in pairs if all(_near_segment(pos[c], pos[a], pos[b]) > 0.3 for c in names if c not in (a, b))]
    graph = nx.Graph()
    graph.add_nodes_from(names)

    def fits(a: str, b: str) -> bool:
        return not any(_crosses(pos[a], pos[b], pos[c], pos[d]) for c, d in graph.edges if not {a, b} & {c, d})

    for a, b in pairs:
        if not nx.has_path(graph, a, b) and fits(a, b):
            graph.add_edge(a, b)
    if not nx.is_connected(graph):
        raise Rejected("no se pudo conectar el mapa")
    extra = round(gen["extra_corridors"] * n)
    for a, b in pairs:
        if extra > 0 and not graph.has_edge(a, b) and fits(a, b):
            graph.add_edge(a, b)
            extra -= 1
    return {"sectors": {name: {**catalog[name], "pos": list(pos[name])} for name in names},
            "corridors": [_corridor(a, b, pos) for a, b in graph.edges]}


def _corridor(a: str, b: str, pos: dict[str, tuple[float, float]]) -> Any:
    """Un pasillo. En uno casi vertical, la etiqueta de horas va más abajo: al medio la taparía el medidor de la reserva
    del sector de arriba.
    """
    top, bottom = sorted((a, b), key=lambda s: -pos[s][1])
    if abs(pos[a][0] - pos[b][0]) < 0.5 * abs(pos[a][1] - pos[b][1]):
        return {"between": [top, bottom], "label_at": 0.7}
    return [a, b]


# ---------------------------------------------------------------------- ritmo

def _round_hours(dist: dict[str, dict[str, float]], places: list[str]) -> float:
    """Horas de recorrer `places` en el mejor ciclo y recargar en cada uno."""
    cycle = best_cycle(places, dist)
    return sum(dist[a][b] for a, b in zip(cycle, (*cycle[1:], cycle[0]))) + RECHARGE_TICKS * len(places)


@lru_cache(maxsize=64)
def _auto_pace(key: str) -> float:
    from colony.config import build_graph
    config = json.loads(key)
    gen = config["generate"]
    rounds = []
    for i in range(PACE_MAPS):
        rng = random.Random(f"pace:{i}")
        try:
            world = {**config, **_map(config, gen, rng)}
        except Rejected:
            continue
        dist = dict(nx.all_pairs_dijkstra_path_length(build_graph(world), weight="cost"))
        places = min(gen["reserves"] or 5, gen["sectors"])
        rounds.append(_round_hours(dist, rng.sample(list(world["sectors"]), places)))
    return round(sum(rounds) / len(rounds) / REFERENCE_ROUND, 2) if rounds else 1.0


def pace(config: dict[str, Any]) -> float:
    """Cuánto más lento va un mundo de este tamaño que el Ares de referencia (1 = igual)."""
    gen = settings(config)
    if gen["pace"] != "auto":
        return float(gen["pace"])
    relevant = {"generate": {k: gen[k] for k in ("sectors", "extra_corridors", "reserves")},
                "player": {"start": config["player"]["start"]}, "travel": config.get("travel"),
                "airlocks": config.get("airlocks"),
                "sectors": {s: {"pressurized": bool(i.get("pressurized"))} for s, i in config["sectors"].items()}}
    return _auto_pace(json.dumps(relevant))


# ---------------------------------------------------------------------- robots, reservas y misión

def _routine(sectors: dict[str, Any], dist: dict[str, dict[str, float]], rules: dict[str, Any],
             rng: random.Random) -> list[dict[str, Any]]:
    """Paradas en sectores distintos, cada una a lo más a `reach` horas de la anterior."""
    stops = [rng.choice(list(sectors))]
    for _ in range(rng.randint(*rules["stops"]) - 1):
        options = [s for s in sectors if s not in stops and dist[stops[-1]][s] <= rules["reach"]]
        if not options:
            break
        stops.append(rng.choice(options))
    if len(stops) < 2:
        raise Rejected("un robot no tiene a dónde ir cerca")
    return [{"sector": s, "hours": rng.randint(*rules["hours"]), "activity": sectors[s].get("activity", "working")}
            for s in stops]


def _footprint(graph: nx.Graph, routine: list[dict[str, Any]]) -> set[str]:
    """Todos los sectores por donde pasa un robot, viajes incluidos."""
    return {s.sector for s in Cycle.route(graph, [Stop(r["sector"], r["hours"], r["activity"]) for r in routine]).stops}


def _robots(config: dict[str, Any], gen: dict[str, Any], sectors: dict[str, Any], graph: nx.Graph,
            rng: random.Random) -> tuple[dict[str, Any], dict[str, str]]:
    """Los robots con su rutina y, si hay entrega, quién lleva el objeto y quién lo necesita."""
    if not gen["robots"]:
        return {}, {}
    catalog = config["robots"]
    chosen = set(rng.sample(list(catalog), gen["robots"]))
    ids = [rid for rid in catalog if rid in chosen]
    dist = dict(nx.all_pairs_dijkstra_path_length(graph, weight="cost"))
    for _ in range(ROUTINE_TRIES):
        routines = {rid: _routine(sectors, dist, gen["routine"], rng) for rid in ids}
        robots = {rid: {"start": "random", **catalog[rid], "routine": routines[rid]} for rid in ids}
        if "deliver" not in _missions(config):
            return robots, {}
        paths = {rid: _footprint(graph, routines[rid]) for rid in ids}
        pairs = [(a, b) for a, b in itertools.permutations(ids, 2) if not paths[a] & paths[b]]
        if pairs:
            source, target = rng.choice(pairs)
            return robots, {"from": source, "to": target}
    raise Rejected("las rutinas de los robots siempre se cruzan")


def _spread(pool: list[float], n: int) -> list[float]:
    """`n` valores repartidos sobre el rango de `pool` (los mismos si calza), para cualquier cantidad de reservas."""
    values = sorted(float(v) for v in pool)
    if n == len(values) or len(values) == 1:
        return values if n == len(values) else values * n
    if n == 1:
        return [values[len(values) // 2]]
    result = []
    for i in range(n):
        x = i * (len(values) - 1) / (n - 1)
        low = min(int(x), len(values) - 2)
        result.append(round(values[low] + (x - low) * (values[low + 1] - values[low]), 2))
    return result


def _draw(config: dict[str, Any], gen: dict[str, Any], rng: random.Random, slow: float) -> dict[str, Any]:
    """Una variante: la configuración explícita de un mundo (todavía sin comprobar si es viable)."""
    from colony.config import build_graph
    world = {k: v for k, v in config.items() if k != "generate"}
    world.update(_map(config, gen, rng))
    robots, pair = _robots(config, gen, world["sectors"], build_graph(world), rng)
    at = {info["sector"]: mid for mid, info in config.get("reserves", {}).items()}
    places = [s for s in world["sectors"] if s in at]
    if len(places) < gen["reserves"]:
        raise Rejected("no hay suficientes sectores con reserva")
    used = {at[s] for s in rng.sample(places, gen["reserves"])}
    reserves = {mid: dict(info) for mid, info in config.get("reserves", {}).items() if mid in used}
    if not config.get("daynight"):  # Sin noche, sus reglas no aplican
        reserves = {mid: {k: v for k, v in info.items() if k != "night_factor"} for mid, info in reserves.items()}
        robots = {rid: {k: v for k, v in info.items() if k != "night"} for rid, info in robots.items()}
    rules = {**(config.get("reserve_rules") or {}), "use": list(reserves)}
    for key in ("start", "drain"):
        if isinstance(rules.get(key), dict) and "shuffle" in rules[key] and reserves:
            rules[key] = {"shuffle": _spread(rules[key]["shuffle"], len(reserves))}
    world.update(robots=robots, reserves=reserves, reserve_rules=rules, pace=slow,
                 mission={**config["mission"], **pair, "horizon": round(config["mission"]["horizon"] * slow)})
    return world


# ---------------------------------------------------------------------- la semilla completa

@lru_cache(maxsize=1024)
def _expand(key: str, seed: int) -> dict[str, Any]:
    from colony.config import WorldConfigError, build_explicit, validate
    from colony.planner import solve
    config = json.loads(key)
    gen, slow = settings(config), pace(config)
    rejected: list[str] = []
    for variant in range(gen["attempts"]):
        draw = f"{seed}.{variant}" if variant else str(seed)
        try:
            world = _draw(config, gen, seeded_rng(seed, f"gen:{variant}"), slow)
            world["draw"] = draw  # Los demás sorteos (fases, niveles, tasas, tormentas) también son de la variante
            if variant == 0:
                validate(world, "mundo generado")
            spec = build_explicit(world, seed)
            plan = solve(spec, beam=QUICK_BEAM)
            if not plan.solved:
                plan = solve(spec)  # Antes de descartarla, una búsqueda más ancha
            if plan.zero_hours:
                raise Rejected("ni con información completa se evita que una reserva llegue a 0")
            if not plan.solved:
                raise Rejected("la entrega no alcanza a hacerse en el plazo")
        except Rejected as reason:
            rejected.append(str(reason))
            continue
        world["generation"] = {"variant": variant, "rejected": rejected, "pace": slow,
                               **{k: gen[k] for k in ("sectors", "extra_corridors", "robots", "reserves", "routine")}}
        return world
    why = "; ".join(f"{reason} ({n} veces)" for reason, n in Counter(rejected).most_common())
    raise WorldConfigError(
        f"No se pudo generar un mundo viable con la semilla {seed} en {gen['attempts']} intentos: {why}. Prueba con "
        "menos reservas o robots, más sectores, un consumo menor ('reserve_rules.drain'), un plazo más largo o más "
        "'generate.attempts'.")


def expand(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """La configuración explícita del mundo de una semilla (no modificarla: se comparte entre llamadas)."""
    return _expand(json.dumps(config), int(seed))
