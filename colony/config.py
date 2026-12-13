"""Mundos desde archivos de configuración (YAML): la herramienta para construir colonias sin programar.

    config = load_world("worlds/ares.yaml", "1K")
    spec = build_world(config, seed=8)          # WorldSpec listo para ColonyModel

Un archivo describe un mundo completo: sectores y pasillos, robots con su rutina, reservas con su consumo y su
recarga, reloj, el robot del agente, el manual y la misión. Sus niveles (`levels`) dicen qué partes funcionan en cada
uno: cada nivel es un cambio sobre el mundo, y puede partir de otro nivel con `extends: <nivel>`. Con `extends` en el
archivo, un archivo parte de otro. En los dos casos es una mezcla profunda: un mapa se combina clave a clave, una
lista o un valor se reemplaza entero y `null` borra la clave. El formato está comentado en `worlds/ares.yaml`.

Los valores sorteados (`{random: [a, b]}`, `{shuffle: [...]}`, `start: random`, `parked_at: random`) usan la semilla
de la partida con un generador por clase de sorteo (`robots`, `modules`, `rates`, `storms`): cambiar uno no cambia
los demás.
"""
from __future__ import annotations

import copy
import random
import re
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from colony.processes import Consume, Cycle, DayNight, NightClock, RestingCycle, Stop, Supply, Timer
from colony.world import ModuleSpec, RobotSpec, Sector, StormSpec, WorldSpec, seeded_rng

WORLDS_DIR = Path(__file__).resolve().parents[1] / "worlds"
ARES_WORLD = WORLDS_DIR / "ares.yaml"
MISSION_TYPES = ("deliver", "keep_alive")

_CACHE: dict[tuple[str, float, str | None], dict[str, Any]] = {}


class WorldConfigError(ValueError):
    """Un archivo de mundo que no se puede construir; el mensaje dice qué y dónde."""


# ---------------------------------------------------------------------- archivos

def level_name(level: str | None) -> str:
    """Cómo se muestra un nivel: "Level 1K"."""
    return f"Level {level}" if level else "nivel único"


def world_levels(path: str | Path = ARES_WORLD) -> list[str]:
    """Los niveles de un mundo, en el orden del archivo (vacío si es un mundo de un solo nivel)."""
    return [str(key) for key in (_read(Path(path).resolve()).get("levels") or {})]


def _level_override(levels: dict[str, Any], level: str, name: str, seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """El cambio que hace un nivel sobre el mundo, con el de los niveles de los que parte (`extends`)."""
    if level not in levels:
        raise WorldConfigError(f"{name}: no hay nivel '{level}' (niveles: {', '.join(levels)}).")
    if level in seen:
        raise WorldConfigError(f"{name}: los niveles forman un ciclo con 'extends' ({' → '.join((*seen, level))}).")
    override = dict(levels[level] or {})
    parents = override.pop("extends", None)
    if parents is None:
        return override
    merged: dict[str, Any] = {}
    for parent in parents if isinstance(parents, list) else [parents]:  # Varios: se mezclan en orden
        merged = merge(merged, _level_override(levels, str(parent), name, (*seen, level)))
    return merge(merged, override)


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


def load_world(path: str | Path = ARES_WORLD, level: str | None = None) -> dict[str, Any]:
    """Lee un mundo (resolviendo `extends`), le aplica el nivel `level` y lo valida. Devuelve la configuración
    completa, con `source`, `level` y `level_title`. Un mundo con `levels` necesita el nivel; uno sin ellos es de un
    solo nivel (el suyo, si dice `level`).
    """
    path = Path(path).resolve()
    level = None if level is None else str(level)
    key = (str(path), path.stat().st_mtime if path.exists() else 0.0, level)
    if key not in _CACHE:
        config = _read(path)
        levels = {str(k): v for k, v in (config.pop("levels", None) or {}).items()}
        if levels:
            if level is None:
                raise WorldConfigError(f"{path.name}: elige un nivel (niveles: {', '.join(levels)}).")
            override = _level_override(levels, level, path.name)
            title = override.pop("title", "")
            config = merge(config, override)
        else:
            if level is not None and str(config.get("level", level)) != level:
                raise WorldConfigError(f"{path.name}: es un mundo de un solo nivel ({config.get('level')}), "
                                       f"no tiene el nivel '{level}'.")
            title = config.get("title", "")
        config["level"] = level if levels else (str(config["level"]) if "level" in config else None)
        config["level_title"] = title
        config["source"] = str(path)
        validate(config, path.name if not levels else f"{path.name} ({level_name(level)})")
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


def _check_factor(value: Any, where: str, errors: list[str]) -> None:
    """Un multiplicador fijo, de 0 en adelante (cuánto cambia el gasto de noche: 2 = el doble)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        errors.append(f"{where}: debe ser un número de 0 en adelante (2 = de noche gasta el doble), y se dio {value!r}.")


def validate(config: dict[str, Any], name: str = "mundo") -> None:
    """Revisa que el mundo se pueda construir. Junta todos los errores en un solo mensaje."""
    errors: list[str] = []
    sectors = config.get("sectors")
    if not isinstance(sectors, dict) or not sectors:
        raise WorldConfigError(f"{name}: falta 'sectors' (los lugares del mapa).")
    if "generate" in config:  # Un catálogo y cantidades: el mundo de cada semilla se valida al generarlo
        from colony.generator import check
        check(config, errors)
        _check_names(config, errors)
        if errors:
            raise WorldConfigError(f"{name}: " + "\n  ".join(["el mundo tiene errores:", *errors]))
        return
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
        if robot.get("night", "work") not in ("work", "rest"):
            errors.append(f"{where}.night: debe ser 'work' (sigue su rutina) o 'rest' (descansa de noche).")

    reserves = config.get("reserves") or {}
    for mid, reserve in reserves.items():
        if not isinstance(reserve, dict) or reserve.get("sector") not in sectors:
            errors.append(f"reserves.{mid}: su 'sector' no está en 'sectors'.")
        elif "night_factor" in reserve:
            _check_factor(reserve["night_factor"], f"reserves.{mid}.night_factor", errors)
    rules = config.get("reserve_rules") or {}
    if "night_factor" in rules:
        _check_factor(rules["night_factor"], "reserve_rules.night_factor", errors)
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

    daynight = config.get("daynight")
    if daynight and int(daynight.get("sol_length", 24)) != 24:
        errors.append("daynight.sol_length: el reloj de la colonia usa soles de 24 h.")
    night_rules = [f"reserves.{mid}.night_factor" for mid, r in reserves.items()
                   if isinstance(r, dict) and r.get("night_factor", 1) != 1 and mid in used]
    night_rules += [f"robots.{rid}.night" for rid, r in (config.get("robots") or {}).items()
                    if isinstance(r, dict) and r.get("night", "work") == "rest"]
    if night_rules and not daynight:
        errors.append(f"{', '.join(night_rules)}: hay reglas de noche pero el mundo no tiene 'daynight'.")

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
        kinds = mission.get("type") if isinstance(mission.get("type"), list) else [mission.get("type")]
        for kind in kinds:
            if kind not in MISSION_TYPES:
                errors.append(f"mission.type: debe ser uno de {', '.join(MISSION_TYPES)} (o una lista de ellos), "
                              f"y se dio {kind!r}.")
        if not isinstance(mission.get("horizon"), int) or mission["horizon"] < 1:
            errors.append("mission.horizon: debe ser un entero positivo (horas de partida).")
        if "deliver" in kinds:
            robots = config.get("robots") or {}
            for key in ("from", "to"):
                if mission.get(key) not in robots:
                    errors.append(f"mission.{key}: el robot {mission.get(key)!r} no está en 'robots'.")
            if mission.get("from") is not None and mission.get("from") == mission.get("to"):
                errors.append("mission.from y mission.to deben ser robots distintos.")
            if not isinstance(mission.get("item", "spare part"), str) or not mission.get("item", "spare part").strip():
                errors.append("mission.item: debe ser el nombre de lo que se entrega.")
        if "keep_alive" in kinds:
            if not used:
                errors.append("keep_alive necesita al menos una reserva (reserve_rules.use).")
            if "goal" in mission or "threshold" in mission:
                errors.append("mission.goal y mission.threshold ya no existen: keep_alive se mide en horas-reserva "
                              "en 0 y siempre llega al plazo.")
    _check_names(config, errors)
    if errors:
        raise WorldConfigError(f"{name}: " + "\n  ".join(["el mundo tiene errores:", *errors]))


def _check_names(config: dict[str, Any], errors: list[str]) -> None:
    """Los nombres que se escriben en los comandos: el entorno los lee en minúsculas (los robots, en mayúsculas)."""
    for key in ("sectors", "reserves"):
        for name in config.get(key) or {}:
            if not re.fullmatch(r"[a-z0-9]+(?: [a-z0-9]+)*", str(name)):
                errors.append(f"{key}.{name}: usa minúsculas, números y espacios simples (es parte de los comandos).")
    for rid in config.get("robots") or {}:
        if not re.fullmatch(r"[A-Z0-9_]+", str(rid)):
            errors.append(f"robots.{rid}: usa mayúsculas y números, sin espacios (es parte de los comandos).")
    mission = config.get("mission")
    item = mission.get("item") if isinstance(mission, dict) else None
    if isinstance(item, str) and item != " ".join(item.lower().split()):
        errors.append(f"mission.item: usa minúsculas y espacios simples, y se dio {item!r}.")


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


def night_clock(config: dict[str, Any]) -> NightClock | None:
    """El reloj de día y noche del mundo (None si no tiene `daynight`)."""
    daynight = config.get("daynight")
    if not daynight:
        return None
    return NightClock(int((config.get("clock") or {}).get("start_hour", 6)), int(daynight.get("sunrise", 6)),
                      int(daynight.get("sunset", 18)))


def _robots(config: dict[str, Any], graph: nx.Graph, seed: int | str) -> list[RobotSpec]:
    rng = seeded_rng(seed, "robots")
    clock = night_clock(config)
    default_mode = config.get("robot_mode", "routine")
    robots = []
    for rid, info in (config.get("robots") or {}).items():
        stops = [Stop(s["sector"], int(s["hours"]), s.get("activity", "working")) for s in info["routine"]]
        if info.get("mode", default_mode) == "routine":
            cycle = Cycle.route(graph, stops)
            if clock is not None and info.get("night", "work") == "rest":
                cycle = RestingCycle(cycle, clock)  # De noche se detiene donde está
            start = info.get("start", "random")
            phase = rng.randrange(cycle.period) if start == "random" else int(start) % cycle.period
        else:
            parked = info.get("parked_at", "random")
            sector = rng.choice(stops).sector if parked == "random" else parked
            cycle, phase = Cycle.parked(sector), 0
        robots.append(RobotSpec(rid, info.get("label", rid), info.get("kind", "robot"), cycle, phase))
    return robots


def _modules(config: dict[str, Any], seed: int | str) -> list[ModuleSpec]:
    reserves = config.get("reserves") or {}
    rules = config.get("reserve_rules") or {}
    clock = night_clock(config)
    used = list(rules.get("use", list(reserves)))
    own = [[reserves[mid].get(key) for mid in used] for key in ("start", "drain", "charge_hours")]
    starts = assign(own[0], rules.get("start"), seeded_rng(seed, "modules"))
    pace = float(config.get("pace", 1))  # Un mundo generado grande gasta más lento (ver `colony.generator`)
    rates = [round(float(r) / pace, 2) for r in assign(own[1], rules.get("drain"), seeded_rng(seed, "rates"))]
    modules = []
    for i, mid in enumerate(used):
        info = reserves[mid]
        charge = own[2][i] if own[2][i] is not None else rules.get("charge_hours")
        factor = info.get("night_factor", rules.get("night_factor", 1))
        night = float(rates[i]) * float(factor) if clock is not None and factor != 1 else None
        supply = Supply(Consume(float(rates[i]), night_rate=night, clock=clock), Timer(int(charge)) if charge else None)
        modules.append(ModuleSpec(mid, info.get("label", mid), info["sector"], supply, float(starts[i])))
    return modules


def _draw(value: Any, rng: random.Random) -> int:
    """Un entero fijo, o uno sorteado si es [mínimo, máximo]."""
    return rng.randint(value[0], value[1]) if isinstance(value, list) else int(value)


def _storms(config: dict[str, Any], graph: nx.Graph, seed: int | str) -> list[StormSpec]:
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
    """El mundo de una semilla: reglas y estado inicial, listos para `ColonyModel`. Si el archivo trae `generate`, lo
    arma el generador (`colony.generator`).
    """
    if "generate" in config:
        from colony.generator import expand
        config = expand(config, seed)
    return build_explicit(config, seed)


def build_explicit(config: dict[str, Any], seed: int | str) -> WorldSpec:
    """Un mundo con todo dicho (mapa, rutinas, reservas y misión), sin generador."""
    seed = config.get("draw", seed)  # Un mundo generado sortea con su variante de la semilla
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
        level=config.get("level"),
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
        generation=dict(config.get("generation") or {}),
    )
