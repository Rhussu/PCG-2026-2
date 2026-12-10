"""Mundos desde archivos de configuración (YAML): la herramienta para construir colonias sin programar.

    config = load_world("worlds/ares/keep_alive_L3.yaml")
    spec = build_world(config, seed=8)          # WorldSpec listo para ColonyModel

Un archivo describe un mundo completo: sectores y pasillos, robots con su rutina, reservas con su consumo y su
recarga, reloj, el robot del agente y la misión. Con `extends` un archivo parte de otro (mezcla profunda: un mapa se
combina clave a clave, una lista o un valor se reemplaza entero y `null` borra la clave). El formato está comentado en
`worlds/ares/base.yaml`.

Los valores sorteados (`{random: [a, b]}`, `{shuffle: [...]}`, `start: random`, `parked_at: random`) usan la semilla
de la partida con un generador por clase de sorteo (`robots`, `modules`, `rates`): con Colonia Ares salen exactamente
los mismos mundos que cuando estaba escrita en el código (test de huella en `tests/test_colony_worlds.py`).
"""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from colony.processes import Consume, Cycle, DayNight, Stop, Supply, Timer
from colony.world import ModuleSpec, RobotSpec, Sector, StormSpec, WorldSpec, seeded_rng

WORLDS_DIR = Path(__file__).resolve().parents[1] / "worlds"
ARES_DIR = WORLDS_DIR / "ares"
MISSION_TYPES = ("intercept", "keep_alive")
GOALS = ("survive", "threshold")

_CACHE: dict[tuple[str, float], dict[str, Any]] = {}


class WorldConfigError(ValueError):
    """Un archivo de mundo que no se puede construir; el mensaje dice qué y dónde."""


# ---------------------------------------------------------------------- archivos

def ares_world(mission: str, level: int) -> Path:
    """El archivo de un nivel de Colonia Ares."""
    return ARES_DIR / f"{mission}_L{int(level)}.yaml"


def ares_levels(mission: str) -> list[int]:
    """Los niveles de Colonia Ares que tiene una misión (los archivos `<misión>_L<n>.yaml`)."""
    levels = []
    for path in ARES_DIR.glob(f"{mission}_L*.yaml"):
        suffix = path.stem[len(mission) + 2:]
        if suffix.isdigit():
            levels.append(int(suffix))
    return sorted(levels)


def merge(base: Any, override: Any) -> Any:
    """Mezcla profunda: los mapas se combinan clave a clave; lo demás se reemplaza; `None` borra la clave."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif key in merged:
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    if path in seen:
        raise WorldConfigError(f"{path.name}: 'extends' forma un ciclo ({' → '.join(p.name for p in (*seen, path))}).")
    if not path.exists():
        raise WorldConfigError(f"No existe el archivo de mundo '{path}'.")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise WorldConfigError(f"{path.name}: YAML inválido: {exc}") from exc
    if not isinstance(data, dict):
        raise WorldConfigError(f"{path.name}: el archivo debe ser un mapa de claves (sectors, robots, ...).")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return merge(_read((path.parent / parent).resolve(), (*seen, path)), data)


def load_world(path: str | Path) -> dict[str, Any]:
    """Lee un mundo (resolviendo `extends`) y lo valida. Devuelve la configuración completa, con `source`."""
    path = Path(path).resolve()
    key = (str(path), path.stat().st_mtime if path.exists() else 0.0)
    if key not in _CACHE:
        config = _read(path)
        config["source"] = str(path)
        validate(config, path.name)
        _CACHE[key] = config
    return copy.deepcopy(_CACHE[key])


# ---------------------------------------------------------------------- validación

def _is_random(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"random"}


def _is_shuffle(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"shuffle"}


def _check_number(value: Any, where: str, errors: list[str], minimum: float | None = 0) -> None:
    """Un número, `{random: [a, b]}` o (si se permite) `{shuffle: [...]}` con números o sorteos dentro."""
    if _is_random(value):
        bounds = value["random"]
        if (not isinstance(bounds, list) or len(bounds) != 2 or not all(isinstance(b, int) for b in bounds)
                or bounds[0] > bounds[1]):
            errors.append(f"{where}: 'random' necesita dos enteros [mínimo, máximo], y se dio {bounds!r}.")
        elif minimum is not None and bounds[0] < minimum:
            errors.append(f"{where}: no puede ser menor que {minimum} ({bounds!r}).")
    elif _is_shuffle(value):
        pool = value["shuffle"]
        if not isinstance(pool, list) or not pool:
            errors.append(f"{where}: 'shuffle' necesita una lista de valores.")
        else:
            for i, item in enumerate(pool):
                if _is_shuffle(item):
                    errors.append(f"{where}: un 'shuffle' no puede ir dentro de otro.")
                else:
                    _check_number(item, f"{where}[{i}]", errors, minimum)
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{where}: se esperaba un número, {{random: [a, b]}} o {{shuffle: [...]}}, y se dio {value!r}.")
    elif minimum is not None and value < minimum:
        errors.append(f"{where}: no puede ser menor que {minimum} ({value!r}).")


def validate(config: dict[str, Any], name: str = "mundo") -> None:
    """Revisa que el mundo se pueda construir. Junta todos los errores en un solo mensaje."""
    errors: list[str] = []
    sectors = config.get("sectors")
    if not isinstance(sectors, dict) or not sectors:
        raise WorldConfigError(f"{name}: falta 'sectors' (los lugares del mapa).")
    for sector, info in sectors.items():
        if not isinstance(info, dict):
            errors.append(f"sectors.{sector}: debe ser un mapa (pressurized, pos, description...).")
            continue
        pos = info.get("pos")
        if pos is not None and (not isinstance(pos, list) or len(pos) != 2
                                or not all(isinstance(v, (int, float)) for v in pos)):
            errors.append(f"sectors.{sector}.pos: debe ser [x, y], y se dio {pos!r}.")

    pairs: list[tuple[str, str]] = []
    for i, corridor in enumerate(config.get("corridors") or []):
        ends = corridor.get("between") if isinstance(corridor, dict) else corridor
        if not isinstance(ends, list) or len(ends) != 2:
            errors.append(f"corridors[{i}]: debe ser [sector, sector] o {{between: [a, b], ...}}.")
            continue
        for end in ends:
            if end not in sectors:
                errors.append(f"corridors[{i}]: el sector '{end}' no está en 'sectors'.")
        if ends[0] == ends[1]:
            errors.append(f"corridors[{i}]: un pasillo une dos sectores distintos.")
        if frozenset(ends) in {frozenset(p) for p in pairs}:
            errors.append(f"corridors[{i}]: el pasillo {ends[0]}–{ends[1]} está repetido.")
        pairs.append((ends[0], ends[1]))
        if isinstance(corridor, dict) and "hours" in corridor:
            _check_number(corridor["hours"], f"corridors[{i}].hours", errors, minimum=2)
    if pairs and not errors:
        graph = nx.Graph(pairs)
        graph.add_nodes_from(sectors)
        if not nx.is_connected(graph):
            errors.append("corridors: el mapa no está conectado (hay sectores a los que no se puede llegar).")

    robot_mode = config.get("robot_mode", "routine")
    for rid, robot in (config.get("robots") or {}).items():
        where = f"robots.{rid}"
        if not isinstance(robot, dict):
            errors.append(f"{where}: debe ser un mapa (label, kind, routine...).")
            continue
        routine = robot.get("routine") or []
        if not routine:
            errors.append(f"{where}.routine: un robot necesita al menos una parada.")
        for j, stop in enumerate(routine):
            if not isinstance(stop, dict) or stop.get("sector") not in sectors:
                errors.append(f"{where}.routine[{j}]: el sector {stop.get('sector') if isinstance(stop, dict) else stop!r}"
                              " no está en 'sectors'.")
            elif not isinstance(stop.get("hours"), int) or stop["hours"] < 1:
                errors.append(f"{where}.routine[{j}].hours: debe ser un entero de al menos 1.")
        mode = robot.get("mode", robot_mode)
        if mode not in ("routine", "parked"):
            errors.append(f"{where}.mode: debe ser 'routine' o 'parked', y se dio {mode!r}.")
        parked = robot.get("parked_at", "random")
        if mode == "parked" and parked != "random" and parked not in sectors:
            errors.append(f"{where}.parked_at: el sector '{parked}' no está en 'sectors'.")

    reserves = config.get("reserves") or {}
    for mid, reserve in reserves.items():
        if not isinstance(reserve, dict) or reserve.get("sector") not in sectors:
            errors.append(f"reserves.{mid}: su 'sector' no está en 'sectors'.")
    rules = config.get("reserve_rules") or {}
    used = rules.get("use", list(reserves))
    for mid in used:
        if mid not in reserves:
            errors.append(f"reserve_rules.use: la reserva '{mid}' no está en 'reserves'.")
    for key in ("start", "drain"):
        if key in rules:
            _check_number(rules[key], f"reserve_rules.{key}", errors)
            if _is_shuffle(rules[key]) and len(rules[key]["shuffle"]) != len(used):
                errors.append(f"reserve_rules.{key}: 'shuffle' necesita un valor por reserva usada "
                              f"({len(used)}), y tiene {len(rules[key]['shuffle'])}.")
        for mid in used:
            if mid in reserves and key in reserves[mid]:
                if _is_shuffle(rules.get(key)):
                    errors.append(f"reserves.{mid}.{key}: no se puede fijar si reserve_rules.{key} se reparte "
                                  "con 'shuffle'.")
                _check_number(reserves[mid][key], f"reserves.{mid}.{key}", errors)
        if key not in rules and any(key not in reserves.get(mid, {}) for mid in used):
            errors.append(f"reserve_rules.{key}: falta (o fíjalo en cada reserva).")

    for sid, storm in (config.get("storms") or {}).items():
        _check_storm(sid, storm, sectors, errors)
    from colony.manual import validate as validate_manual
    validate_manual(config.get("manual"), errors)

    player = config.get("player") or {}
    if player.get("start") not in sectors:
        errors.append(f"player.start: el sector {player.get('start')!r} no está en 'sectors'.")

    mission = config.get("mission")
    if not isinstance(mission, dict):
        errors.append("mission: falta (type, horizon y lo propio de cada tipo).")
    else:
        kind = mission.get("type")
        if kind not in MISSION_TYPES:
            errors.append(f"mission.type: debe ser uno de {', '.join(MISSION_TYPES)}, y se dio {kind!r}.")
        if not isinstance(mission.get("horizon"), int) or mission["horizon"] < 1:
            errors.append("mission.horizon: debe ser un entero positivo (horas de partida).")
        if kind == "intercept":
            if mission.get("target") not in (config.get("robots") or {}):
                errors.append(f"mission.target: el robot {mission.get('target')!r} no está en 'robots'.")
            if mission.get("item", "spare part") not in (player.get("carrying") or []):
                errors.append("mission.item: el robot del agente debe llevarlo (player.carrying).")
        if kind == "keep_alive":
            if not used:
                errors.append("keep_alive necesita al menos una reserva (reserve_rules.use).")
            if mission.get("goal", "survive") not in GOALS:
                errors.append(f"mission.goal: debe ser uno de {', '.join(GOALS)}.")
            if mission.get("goal") == "threshold" and not isinstance(mission.get("threshold"), (int, float)):
                errors.append("mission.threshold: falta el umbral (un número entre 0 y 100).")
    if errors:
        raise WorldConfigError(f"{name}: " + "\n  ".join(["el mundo tiene errores:", *errors]))


def _check_range(value: Any, where: str, errors: list[str], minimum: int = 1) -> None:
    """Un entero, o [mínimo, máximo] para sortearlo."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value < minimum:
            errors.append(f"{where}: debe ser al menos {minimum}.")
    elif not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) for v in value)
              and minimum <= value[0] <= value[1]):
        errors.append(f"{where}: debe ser un entero o [mínimo, máximo] (al menos {minimum}), y se dio {value!r}.")


def _check_storm(sid: str, storm: Any, sectors: dict[str, Any], errors: list[str]) -> None:
    where = f"storms.{sid}"
    if not isinstance(storm, dict):
        errors.append(f"{where}: debe ser un mapa (label, route, calm...).")
        return
    route = storm.get("route")
    if isinstance(route, dict) and set(route) == {"random"}:
        spec = route["random"] or {}
        _check_range(spec.get("stops", 3), f"{where}.route.random.stops", errors)
        _check_range(spec.get("hours", [3, 6]), f"{where}.route.random.hours", errors)
    elif isinstance(route, list) and route:
        names = []
        for j, stop in enumerate(route):
            if not isinstance(stop, dict) or stop.get("sector") not in sectors:
                errors.append(f"{where}.route[{j}]: el sector no está en 'sectors'.")
            elif not isinstance(stop.get("hours"), int) or stop["hours"] < 1:
                errors.append(f"{where}.route[{j}].hours: debe ser un entero de al menos 1.")
            else:
                names.append(stop["sector"])
        if len(set(names)) != len(names):
            errors.append(f"{where}.route: una tormenta no pasa dos veces por el mismo sector en su ruta.")
    else:
        errors.append(f"{where}.route: debe ser una lista de paradas ({{sector, hours}}) o {{random: {{...}}}}.")
    if "calm" in storm:
        _check_range(storm["calm"], f"{where}.calm", errors, minimum=0)


# ---------------------------------------------------------------------- construcción

def resolve(value: Any, rng: random.Random) -> Any:
    """Un valor fijo, o uno sorteado con `rng` si es `{random: [a, b]}`."""
    if _is_random(value):
        low, high = value["random"]
        return rng.randint(low, high)
    return value


def assign(values: list[Any], spec: Any, rng: random.Random) -> list[Any]:
    """El valor de cada entidad, en orden. `values[i]` es el propio de la entidad (o None); si no tiene, se usa
    `spec`, sorteado para cada una. Con `{shuffle: [...]}` se sortean los elementos y se reparten al azar.
    """
    if _is_shuffle(spec):
        pool = [resolve(item, rng) for item in spec["shuffle"]]
        rng.shuffle(pool)
        return pool
    return [resolve(spec if own is None else own, rng) for own in values]


def build_graph(config: dict[str, Any]) -> nx.Graph:
    """El mapa. Un pasillo es esclusa si une un sector presurizado con uno exterior; con `airlocks` cuesta
    `travel.airlock_hours` en vez de `travel.hours` (si el pasillo no fija sus horas).
    """
    sectors = config["sectors"]
    travel = config.get("travel") or {}
    hours, airlock_hours = int(travel.get("hours", 2)), int(travel.get("airlock_hours", 3))
    airlocks = bool(config.get("airlocks", False))
    graph = nx.Graph()
    for name, info in sectors.items():
        graph.add_node(name, pressurized=bool(info.get("pressurized", False)), pos=tuple(info.get("pos") or (0, 0)))
    for corridor in config.get("corridors") or []:
        a, b = corridor["between"] if isinstance(corridor, dict) else corridor
        airlock = bool(sectors[a].get("pressurized", False)) != bool(sectors[b].get("pressurized", False))
        cost = corridor.get("hours") if isinstance(corridor, dict) else None
        if cost is None:
            cost = airlock_hours if (airlock and airlocks) else hours
        attrs = {"airlock": airlock, "cost": int(cost)}
        if isinstance(corridor, dict) and "label_at" in corridor:
            attrs["label_at"] = float(corridor["label_at"])
        graph.add_edge(a, b, **attrs)
        graph.graph.setdefault("corridors", []).append((a, b))  # El orden y sentido del archivo (para dibujar)
    return graph


def _robots(config: dict[str, Any], graph: nx.Graph, seed: int) -> list[RobotSpec]:
    rng = seeded_rng(seed, "robots")
    default_mode = config.get("robot_mode", "routine")
    robots = []
    for rid, info in (config.get("robots") or {}).items():
        stops = [Stop(s["sector"], int(s["hours"]), s.get("activity", "working")) for s in info["routine"]]
        if info.get("mode", default_mode) == "routine":
            cycle = Cycle.route(graph, stops)
            start = info.get("start", "random")
            phase = rng.randrange(cycle.period) if start == "random" else int(start) % cycle.period
        else:
            parked = info.get("parked_at", "random")
            sector = rng.choice(stops).sector if parked == "random" else parked
            cycle, phase = Cycle.parked(sector), 0
        robots.append(RobotSpec(rid, info.get("label", rid), info.get("kind", "robot"), cycle, phase))
    return robots


def _modules(config: dict[str, Any], seed: int) -> list[ModuleSpec]:
    reserves = config.get("reserves") or {}
    rules = config.get("reserve_rules") or {}
    used = list(rules.get("use", list(reserves)))
    own = [[reserves[mid].get(key) for mid in used] for key in ("start", "drain", "charge_hours")]
    starts = assign(own[0], rules.get("start"), seeded_rng(seed, "modules"))
    rates = assign(own[1], rules.get("drain"), seeded_rng(seed, "rates"))
    modules = []
    for i, mid in enumerate(used):
        info = reserves[mid]
        charge = own[2][i] if own[2][i] is not None else rules.get("charge_hours")
        supply = Supply(Consume(float(rates[i])), Timer(int(charge)) if charge else None)
        modules.append(ModuleSpec(mid, info.get("label", mid), info["sector"], supply, float(starts[i])))
    return modules


def _draw(value: Any, rng: random.Random) -> int:
    """Un entero fijo, o uno sorteado si es [mínimo, máximo]."""
    return rng.randint(value[0], value[1]) if isinstance(value, list) else int(value)


def _storms(config: dict[str, Any], graph: nx.Graph, seed: int) -> list[StormSpec]:
    """Cada tormenta con su rutina: una ruta fija, o una caminata al azar por sectores vecinos sin repetir (con su
    generador propio, `storms`, para no cambiar los demás sorteos). Al final de la ruta, `calm` horas sin tormenta.
    """
    rng = seeded_rng(seed, "storms")
    storms = []
    for sid, info in (config.get("storms") or {}).items():
        route = info["route"]
        if isinstance(route, dict):
            spec = route["random"] or {}
            stops, hours = _draw(spec.get("stops", 3), rng), spec.get("hours", [3, 6])
            path = [rng.choice(list(graph.nodes))]
            while len(path) < stops:
                options = [n for n in graph.neighbors(path[-1]) if n not in path]
                if not options:
                    break
                path.append(rng.choice(options))
            legs = [Stop(sector, _draw(hours, rng), "raging") for sector in path]
        else:
            legs = [Stop(stop["sector"], int(stop["hours"]), "raging") for stop in route]
        calm = _draw(info.get("calm", 0), rng)
        if calm > 0:
            legs.append(Stop(None, calm, "calm"))
        cycle = Cycle(legs)
        start = info.get("start", "random")
        phase = rng.randrange(cycle.period) if start == "random" else int(start) % cycle.period
        storms.append(StormSpec(sid, info.get("label", f"Storm {sid}"), cycle, phase))
    return storms


def build_world(config: dict[str, Any], seed: int) -> WorldSpec:
    """El mundo de una semilla: reglas y estado inicial, listos para `ColonyModel`."""
    graph = build_graph(config)
    daynight = config.get("daynight")
    sectors = {
        name: Sector(name, bool(info.get("pressurized", False)), tuple(info.get("pos") or (0.0, 0.0)),
                     info.get("description", name), info.get("icon", ""))
        for name, info in config["sectors"].items()
    }
    player = config.get("player") or {}
    mission = dict(config["mission"])
    return WorldSpec(
        level=int(config.get("level", 0)),
        graph=graph,
        robots=_robots(config, graph, seed),
        modules=_modules(config, seed),
        player_start=player["start"],
        carrying=list(player.get("carrying") or []),
        daynight=None if not daynight else DayNight(**daynight),
        start_hour=int((config.get("clock") or {}).get("start_hour", 6)),
        sectors=sectors,
        mission=mission,
        horizon=int(mission["horizon"]),
        name=config.get("name", ""),
        reserve_icons={mid: (config.get("reserves") or {})[mid].get("icon", "")
                       for mid in (config.get("reserve_rules") or {}).get("use", config.get("reserves") or {})},
        robot_colors={rid: info["color"] for rid, info in (config.get("robots") or {}).items() if "color" in info},
        storms=_storms(config, graph, seed),
    )
