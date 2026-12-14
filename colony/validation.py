"""`main.py colony-validate`: ¿sirve la colonia como entorno de pruebas? Lo mide sin LLM ni GPU.

    python main.py colony-validate                              # todos los niveles, semillas 0-99
    python main.py colony-validate -l 1K,3 --seeds 100-199      # dos niveles, otras semillas
    python main.py colony-validate --only fugas,reglas          # solo algunos bloques

Deja `test_results/colony_validation_<id>/` con `validation.json` (todos los números) y `validation.md` (las tablas y si
cada criterio se cumple). Los bloques:
- `dificultad`: piso (aleatorio) y techo (`colony.planner`, jugado en el entorno), con las demás políticas fijas en medio.
  El puntaje normalizado es 0 para el aleatorio y 1 para el techo. El techo lo conoce todo menos las tormentas: en los
  niveles que las tienen no es una cota, y se le pide ganar en promedio y resolver al menos STORM_SOLVED.
- `fugas`: cambiar lo que el robot no ve no cambia lo que recibe el agente; el texto no nombra sectores que no conoce;
  el agente recibe solo los infos permitidos; las reglas no llevan objetos vivos del mundo.
- `atajos`: bots que ganarían si los mundos se repitieran o se resolvieran esperando en un lugar.
- `diversidad`: cuántos mundos y mapas distintos salen, y cuántas variantes hubo que descartar.
- `tamano`: lo mismo en mapas de 6 a 20 sectores.
- `determinismo`: la misma semilla da la misma partida en procesos distintos.
- `reglas`: todo comando de la lista se acepta, un texto cualquiera no rompe ni gasta tiempo, y el estado es coherente.
- `costo`: tiempo de generar, reiniciar y dar un paso, tamaño del log y tokens del mensaje de un turno.

La sensibilidad a la memoria no es un criterio: la brecha entre políticas con y sin memoria se informa y nada más.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mesa
import networkx as nx

from agente.base import BaseAgent
from agente.prompts import build_system_prompt, build_turn_message
from colony.calibration import POLICY_FUNCS, _deliver_now, en_route, heading, parse_seeds, play
from colony.config import world_levels
from colony.env import PLAYER, ColonyEnv
from colony.episode import AGENT_INFO_KEYS, ColonyEpisode
from colony.planner import play_ceiling
from colony.processes import Wander
from sim.belief import SimBelief

BLOCKS = ("dificultad", "fugas", "atajos", "diversidad", "tamano", "determinismo", "reglas", "costo")
POLICIES = ("idle", "random", "memoryless", "tour", "snapshot_learn", "projection", "full")
CEILING = "planner"
CEILING_BEAM = 60  # Más ancho que el que decide la viabilidad: aquí importa la calidad, no el tiempo
SIZES = (6, 9, 15, 20)
HASH_SEEDS = ("0", "1", "2")
MAX_STEPS = 400  # De sobra para cualquier plazo: aquí no se mide el tope de decisiones
METRICS = ("reserve_hours_at_zero", "delivery_hours")  # Menos es mejor

# Umbrales de los criterios
STORM_SOLVED = 0.80  # Con tormentas el techo no las conoce hasta verlas: no siempre se puede salvar la partida
RANDOM_DELIVERED = 0.05
SHORTCUT_SCORE = 0.30
UNIQUE_WORLDS = 0.99
REJECTED = 0.50
STEP_P95_MS = 5.0
GENERATE_MS = {9: 2000.0, 20: 5000.0}


def criterion(block: str, name: str, level: str, value: Any, limit: str, ok: bool) -> dict[str, Any]:
    return {"block": block, "name": name, "level": level, "value": value, "limit": limit, "ok": bool(ok)}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], q: float) -> float:
    return sorted(values)[min(len(values) - 1, int(q * len(values)))]


# ---------------------------------------------------------------------- partidas

def ceiling(level: str, seed: int, world: str | None = None, generate: dict[str, Any] | None = None) -> dict[str, Any]:
    """El techo de una semilla, jugado en el entorno (`colony.planner.play_ceiling`)."""
    env = ColonyEnv(level, seed, world=world, generate=generate)
    env.reset()
    top = play_ceiling(env, beam=CEILING_BEAM)
    return {**top.outcome, "solved": top.solved, "proven": top.proven, "horizon": env.horizon,
            "zero_bound": top.zero_bound, "delivery_bound": top.delivery_bound}


def camp(place: str):
    """Sin recordar nada: va a `place` y se queda ahí, recargando, recogiendo o entregando lo que se pueda. El lugar se
    elige después de jugar (`best_camp`): es lo mejor que podría lograr cualquiera que solo acampa.
    """
    def policy(env, infos, state) -> str:
        if (command := _deliver_now(env, infos)) is not None:
            return command
        if (command := en_route(env, state, env.model.graph)) is not None:
            return command
        for module in infos["perception"]["modules"]:
            if module["charge_left"] is None and module["level"] < 60:
                return f"recharge {module['mid']}"
        if env.model.player.sector == place:
            return "wait 6"
        return heading(env, state, place, env.model.graph)
    return policy


def best_camp(level: str, seed: int, world: str | None = None) -> dict[str, Any]:
    """El mejor resultado de acampar en un solo sector, probándolos todos."""
    env = ColonyEnv(level, seed, world=world)
    env.reset()
    games = [play(level, seed, camp(place), MAX_STEPS, world) for place in sorted(env.model.graph.nodes)]
    return min(games, key=lambda g: tuple(g.get(m, 0) for m in METRICS))


def replay(level: str, seed: int, other: int, world: str | None = None) -> dict[str, Any]:
    """Juega en `seed` lo que hizo el techo en `other`, de memoria: lo que no calza, el entorno lo rechaza."""
    source = ColonyEnv(level, other, world=world)
    source.reset()
    commands = play_ceiling(source).commands
    env = ColonyEnv(level, seed, world=world)
    env.reset()
    for at, command in commands:
        while env.model.tick < at and not env.done:
            env.step(f"wait {min(24, at - env.model.tick)}")
        if env.done:
            break
        env.step(command)
    env.run_out()
    return env.outcome()


def _game(task: tuple) -> dict[str, Any]:
    level, seed, name, world, generate = task
    if name == CEILING:
        return ceiling(level, seed, world, generate)
    if name == "camp":
        return best_camp(level, seed, world)
    if name.startswith("replay:"):
        return replay(level, seed, int(name.split(":")[1]), world)
    return play(level, seed, POLICY_FUNCS[name], MAX_STEPS, world, generate)


def play_all(pool, level: str, seeds: list[int], names, world: str | None,
             generate: dict[str, Any] | None = None) -> dict[str, list[dict[str, Any]]]:
    tasks = [(level, seed, name, world, generate) for name in names for seed in seeds]
    results = list(pool.map(_game, tasks, chunksize=4))
    return {name: results[i * len(seeds):(i + 1) * len(seeds)] for i, name in enumerate(names)}


def summarize(games: list[dict[str, Any]]) -> dict[str, Any]:
    from experiments.stats import describe
    result: dict[str, Any] = {"games": len(games)}
    for metric in METRICS:
        values = [float(g[metric]) for g in games if g.get(metric) is not None]
        if values:
            result[metric] = describe(values)
    if "reserve_hours_at_zero" in games[0]:
        result["clean_rate"] = _mean([float(g["reserve_hours_at_zero"] == 0) for g in games])
    if "delivered" in games[0]:
        result["delivered_rate"] = _mean([float(g["delivered"]) for g in games])
    return result


def score(value: dict[str, Any], floor: dict[str, Any], top: dict[str, Any]) -> dict[str, float]:
    """Puntaje normalizado por métrica: 0 = el aleatorio, 1 = el techo."""
    result = {}
    for metric in METRICS:
        if metric in value:
            low, high = floor[metric]["mean"], top[metric]["mean"]
            result[metric] = round((low - value[metric]["mean"]) / (low - high), 3) if low != high else 0.0
    return result


def _beats(game: dict[str, Any], top: dict[str, Any]) -> bool:
    """Si una partida supera al techo (primero las horas en 0, después la entrega)."""
    def key(g):
        return tuple(g[m] for m in METRICS if m in g)
    return key(game) < key(top)


# ---------------------------------------------------------------------- 1. dificultad y atajos

def check_difficulty(pool, level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    games = play_all(pool, level, seeds, (*POLICIES, CEILING), world)
    table = {name: summarize(g) for name, g in games.items()}
    for name in table:
        table[name]["score"] = score(table[name], table["random"], table[CEILING])
    top = games[CEILING]
    beaten = Counter(name for name in POLICIES for g, best in zip(games[name], top) if _beats(g, best))
    gaps = [g["delivery_hours"] - g["delivery_bound"] for g in top if g.get("delivery_bound") is not None]
    info = {"policies": table, "horizon": top[0]["horizon"], "ceiling_solved": _mean([float(g["solved"]) for g in top]),
            "ceiling_proven": _mean([float(g["proven"]) for g in top]), "ceiling_delivery_gap": _mean(gaps),
            "ceiling_beaten_by": dict(beaten), "storms": bool(_config(world, level).get("storms"))}
    if info["storms"]:
        better = [f"{name}: {m}" for name in POLICIES for m in METRICS
                  if m in table[name] and table[name][m]["mean"] < table[CEILING][m]["mean"]]
        criteria = [criterion("dificultad", "el techo resuelve la partida", level, info["ceiling_solved"],
                              f"≥ {STORM_SOLVED:.0%}", info["ceiling_solved"] >= STORM_SOLVED),
                    criterion("dificultad", "ninguna política supera al techo en promedio", level, len(better),
                              "= 0 medias", not better)]
    else:
        criteria = [criterion("dificultad", "el techo resuelve la partida", level, info["ceiling_solved"], "= 100 %",
                              info["ceiling_solved"] == 1.0),
                    criterion("dificultad", "ninguna política supera al techo", level, sum(beaten.values()),
                              "= 0 partidas", not beaten)]
    if "clean_rate" in table["random"]:
        criteria.append(criterion("dificultad", "el aleatorio no salva ninguna partida", level,
                                  table["random"]["clean_rate"], "= 0 %", table["random"]["clean_rate"] == 0))
    if "delivered_rate" in table["random"]:
        criteria.append(criterion("dificultad", "el aleatorio casi nunca entrega", level,
                                  table["random"]["delivered_rate"], f"≤ {RANDOM_DELIVERED:.0%}",
                                  table["random"]["delivered_rate"] <= RANDOM_DELIVERED))
    return info, criteria


def check_shortcuts(pool, level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    names = {"camp": "acampar en el mejor sector", "replay": "repetir el plan de otra semilla"}
    games = play_all(pool, level, seeds, ("random", "camp", CEILING), world)
    tasks = [(level, seed, f"replay:{seeds[(i + 1) % len(seeds)]}", world, None) for i, seed in enumerate(seeds)]
    games["replay"] = list(pool.map(_game, tasks, chunksize=4))
    table = {name: summarize(g) for name, g in games.items()}
    info: dict[str, Any] = {}
    criteria = []
    for name, label in names.items():
        table[name]["score"] = score(table[name], table["random"], table[CEILING])
        info[name] = table[name]
        worst = max(table[name]["score"].values())
        criteria.append(criterion("atajos", label, level, worst, f"puntaje ≤ {SHORTCUT_SCORE}", worst <= SHORTCUT_SCORE))
    return info, criteria


# ---------------------------------------------------------------------- 3. fugas

def visible(env: ColonyEnv) -> str:
    """Todo lo que puede llegar a un agente ahora: la observación, los infos permitidos y la percepción."""
    observation = env._observe("x")
    infos = env._infos("x", valid=True, ticks=0)
    return json.dumps([observation, {k: infos[k] for k in AGENT_INFO_KEYS}, infos["perception"]], sort_keys=True)


def scramble_hidden(env: ColonyEnv, rng: random.Random) -> int:
    """Cambia al azar todo lo que el robot no tiene a la vista (estado y reglas). Retorna cuántas cosas cambió."""
    model, here = env.model, env.model.player.sector
    near = set(env.model.player.road or ()) | ({here, *model.graph.neighbors(here)} if here else set())
    changed = 0

    def elsewhere(entity, forbidden) -> bool:
        for _ in range(60):
            state = {**entity.state, "phase": rng.randrange(entity.cycle.period)}
            if entity.cycle.locate(state).sector not in forbidden:
                entity.state = state
                return True
        return False
    for robot in model.robots.values():
        if here is None or robot.sector != here:
            changed += elsewhere(robot, {here})
    for storm in model.storms.values():
        # Todo su futuro y lo que le queda donde está (aunque se la vea); si no está a la vista, también dónde está
        hidden = [None, *(s for s in sorted(model.graph.nodes) if s not in near)]
        sector = storm.sector if storm.sector in near else rng.choice(hidden)
        storm.wander = Wander.scripted(storm.wander.rules, [
            (sector, model.tick + rng.randint(1, 8)), (rng.choice(sorted(model.graph.nodes)), rng.randint(1, 8))])
        changed += 1
    for module in model.modules.values():
        if here is None or module.sector != here:
            module.state = {**module.state, "level": rng.uniform(1, 100), "charge_left": rng.choice([None, 1, 2])}
            changed += 1
        module.supply.consume.rate = rng.uniform(0.1, 9)  # Las tasas nunca se ven
    return changed


def unknown_names(env: ColonyEnv, text: str) -> set[str]:
    """Sectores que el texto nombra y el robot no tendría cómo conocer: ni los visitó, ni son salidas que vio, ni los
    nombra la misión, ni se los dijo la actividad de un robot que tiene al frente ("driving to the X").
    """
    known = set(env.nav_graph().nodes)
    said = " ".join([env.objective, *(r["activity"] for r in env._perception["robots"])])
    return {s for s in env.model.graph.nodes if s not in known
            and re.search(rf"\b{re.escape(s)}\b", text) and not re.search(rf"\b{re.escape(s)}\b", said)}


class _Spy(BaseAgent):
    """Un agente que solo anota qué le pasan."""

    def __init__(self) -> None:
        super().__init__("espía", "random", "anota los infos que recibe")
        self.keys: set[str] = set()
        self.perceived = 0

    def answer(self, observation: str, infos: dict[str, Any]) -> str:
        self.keys |= set(infos)
        return infos["admissible_commands"][0].replace("<hours>", "3")

    def perceive(self, perception: dict[str, Any]) -> None:
        self.perceived += 1

    def reset(self) -> None: ...
    def get_metrics(self) -> dict[str, Any]: return {}
    def get_representation(self) -> dict[str, Any]: return {}


def live_objects(value: Any, seen: set[int] | None = None) -> list[str]:
    """Agentes o modelos de Mesa alcanzables desde `value` (las reglas que recibe la simulación no deben llevar)."""
    seen = set() if seen is None else seen
    if id(value) in seen or isinstance(value, (str, int, float, bool, type(None))):
        return []
    seen.add(id(value))
    if isinstance(value, (mesa.Agent, mesa.Model)):
        return [type(value).__name__]
    if isinstance(value, nx.Graph):
        children = [value.graph, *(d for _, d in value.nodes(data=True)), *(d for *_, d in value.edges(data=True))]
    elif isinstance(value, dict):
        children = [*value.keys(), *value.values()]
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = list(value)
    else:
        children = [vars(value)] if hasattr(value, "__dict__") else []
    return [found for child in children for found in live_objects(child, seen)]


def _wander(env: ColonyEnv, rng: random.Random, steps: int) -> None:
    for _ in range(steps):
        if env.done:
            return
        env.step(rng.choice(env.admissible_commands()).replace("<hours>", str(rng.randint(1, 6))))


def _leaks(task: tuple) -> dict[str, int]:
    level, seed, world = task
    found = Counter()
    rng = random.Random(f"leaks:{seed}")
    env = ColonyEnv(level, seed, world=world)
    observation, infos = env.reset()
    for _ in range(40):
        text = observation + json.dumps([infos["admissible_commands"], infos["command_notes"]])
        found["textos"] += 1
        found["nombres"] += bool(unknown_names(env, text))
        if env.done:
            break
        observation, _, _, infos = env.step(
            rng.choice(infos["admissible_commands"]).replace("<hours>", str(rng.randint(1, 6))))
    for part in range(4):
        env = ColonyEnv(level, seed, world=world)
        env.reset()
        _wander(env, rng, rng.randint(0, 25))
        if env.done:
            continue
        before = visible(env)
        found["cambios"] += scramble_hidden(env, rng)
        found["casos"] += 1
        found["interferencia"] += before != visible(env)
    env = ColonyEnv(level, seed, world=world)
    env.reset()
    _wander(env, rng, 3)
    found["objetos vivos"] += bool(live_objects(env.oracle_rules()))
    spy = _Spy()
    episode = ColonyEpisode(spy, ColonyEnv(level, seed, world=world), max_steps=5)
    episode.run()
    found["infos de más"] += bool(spy.keys - set(AGENT_INFO_KEYS)) or spy.perceived > 0
    return dict(found)


def check_leaks(pool, level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    total = Counter()
    for found in pool.map(_leaks, [(level, s, world) for s in seeds], chunksize=2):
        total.update(found)
    checks = {"interferencia": f"cambiar lo oculto no cambia lo visible ({total['casos']} casos)",
              "nombres": f"el texto no nombra sectores desconocidos ({total['textos']} textos)",
              "infos de más": "el agente recibe solo los infos permitidos",
              "objetos vivos": "las reglas no llevan objetos del mundo"}
    return dict(total), [criterion("fugas", label, level, total[key], "= 0", total[key] == 0)
                         for key, label in checks.items()]


# ---------------------------------------------------------------------- 3. diversidad y tamaño

def _world_facts(task: tuple) -> dict[str, Any]:
    level, seed, world, generate = task
    env = ColonyEnv(level, seed, world=world, generate=generate)
    start = time.perf_counter()
    env.reset()
    elapsed = time.perf_counter() - start
    spec = env.spec
    rules = spec.rules_dict()
    generation = rules.pop("generation", {})
    state = [[r.phase for r in spec.robots], [m.level for m in spec.modules], 
             [[s.wander.locate({"t": t})[0] for t in range(spec.horizon)] for s in spec.storms]]
    edges = sorted(sorted(e) for e in spec.graph.edges)
    plain = nx.Graph(list(spec.graph.edges))
    nx.set_node_attributes(plain, {n: str(d) for n, d in plain.degree}, "degree")
    shape = nx.weisfeiler_lehman_graph_hash(plain, node_attr="degree")  # El mapa sin nombres ni posiciones
    return {"world": hashlib.sha256(json.dumps([rules, state], sort_keys=True).encode()).hexdigest(),
            "map": json.dumps(edges), "shape": shape, "sectors": sorted(spec.graph.nodes), "reset_s": elapsed,
            "pair": [spec.mission.get("from"), spec.mission.get("to")], "horizon": spec.horizon,
            "variant": generation.get("variant", 0), "rejected": generation.get("rejected", []),
            "pace": generation.get("pace")}


def _describe_worlds(facts: list[dict[str, Any]]) -> dict[str, Any]:
    rejected = Counter(reason for f in facts for reason in f["rejected"])
    tried = len(facts) + sum(rejected.values())
    return {"worlds": len(facts), "unique_worlds": len({f["world"] for f in facts}),
            "unique_maps": len({f["map"] for f in facts}), "unique_shapes": len({f["shape"] for f in facts}),
            "sectors_used": len({s for f in facts for s in f["sectors"]}),
            "pairs": len({tuple(f["pair"]) for f in facts if f["pair"][0]}),
            "rejected": dict(rejected), "rejection_rate": sum(rejected.values()) / tried,
            "max_variant": max(f["variant"] for f in facts), "pace": facts[0]["pace"], "horizon": facts[0]["horizon"]}


def check_diversity(pool, level: str, count: int, world: str | None) -> tuple[dict[str, Any], list[dict]]:
    facts = list(pool.map(_world_facts, [(level, s, world, None) for s in range(count)], chunksize=8))
    info = _describe_worlds(facts)
    share = info["unique_worlds"] / count
    return info, [criterion("diversidad", f"mundos distintos en {count} semillas", level, share,
                            f"≥ {UNIQUE_WORLDS:.0%}", share >= UNIQUE_WORLDS)]


def check_sizes(pool, level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    info, criteria = {}, []
    needed = STORM_SOLVED if _config(world, level).get("storms") else 1.0
    for size in SIZES:
        generate = {"sectors": size}
        facts = list(pool.map(_world_facts, [(level, s, world, generate) for s in seeds], chunksize=2))
        games = play_all(pool, level, seeds, ("idle", "random", "tour", "projection", CEILING), world, generate)
        table = {name: summarize(g) for name, g in games.items()}
        for name in table:
            table[name]["score"] = score(table[name], table["random"], table[CEILING])
        worlds = _describe_worlds(facts)
        info[str(size)] = {"worlds": worlds, "policies": table}
        rate = worlds["rejection_rate"]
        criteria.append(criterion("tamano", f"rechazo con {size} sectores", level, rate, f"< {REJECTED:.0%}",
                                  rate < REJECTED))
        solved = _mean([float(g["solved"]) for g in games[CEILING]])
        lost = max(table["random"].get("clean_rate", 0), table["idle"].get("clean_rate", 0),
                   table["idle"].get("delivered_rate", 0))
        criteria.append(criterion("tamano", f"con {size} sectores el techo resuelve y el piso no", level,
                                  [solved, lost], f"{'≥ ' if needed < 1 else ''}{needed:.0%} y 0 %".replace("%", " %").replace("  ", " "),
                                  solved >= needed and lost == 0))
    return info, criteria


# ---------------------------------------------------------------------- 4. determinismo

def fingerprint(level: str, seed: int, world: str | None = None) -> str:
    """Huella de una semilla: el mundo, lo que ve el agente y el estado verdadero hora a hora, con tres políticas."""
    digest = hashlib.sha256()
    for name in ("random", "projection", CEILING):
        env = ColonyEnv(level, seed, world=world)
        observation, infos = env.reset()
        digest.update(json.dumps([env.spec.rules_dict(), env.objective, observation]).encode())
        if name == CEILING:
            digest.update(json.dumps(play_ceiling(env).commands).encode())
        else:
            state: dict[str, Any] = {}
            for _ in range(MAX_STEPS):
                if env.done:
                    break
                command = POLICY_FUNCS[name](env, infos, state)
                observation, _, _, infos = env.step(command)
                digest.update(json.dumps([command, observation, infos["admissible_commands"]]).encode())
        digest.update(json.dumps(env.truth).encode())
    return digest.hexdigest()


def check_determinism(level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    """En procesos nuevos y con otro `PYTHONHASHSEED`: así se ve si algo depende del orden de un conjunto."""
    code = ("import sys, json; from colony.validation import fingerprint; "
            "level, world, *seeds = json.loads(sys.argv[1]); "
            "print(json.dumps([fingerprint(level, s, world) for s in seeds]))")
    root = Path(__file__).resolve().parents[1]
    runs = [subprocess.Popen([sys.executable, "-c", code, json.dumps([level, world, *seeds])], cwd=root, text=True,
                             stdout=subprocess.PIPE, env={**os.environ, "PYTHONHASHSEED": h}) for h in HASH_SEEDS]
    results = []
    for run in runs:
        out, _ = run.communicate()
        if run.returncode != 0:
            raise RuntimeError(f"Falló el proceso de determinismo de {level}.")
        results.append(json.loads(out.strip().splitlines()[-1]))
    different = [seed for i, seed in enumerate(seeds) if len({r[i] for r in results}) > 1]
    return {"seeds": len(seeds), "processes": len(HASH_SEEDS), "different": different}, [
        criterion("determinismo", f"misma partida en {len(HASH_SEEDS)} procesos ({len(seeds)} semillas)", level,
                  len(different), "= 0 semillas distintas", not different)]


# ---------------------------------------------------------------------- 4. parser y reglas

JUNK = ("", "   ", "look", "go", "go to", "go to road to", "go to road to nowhere", "go to habitat and wait 5", "wait",
        "wait 0", "wait -3", "wait 25", "wait 1.5", "wait five", "wait <hours>", "recharge", "recharge everything",
        "take", "take part from", "give spare part to nobody", "take spare part from X9", "'; drop table", "go to " * 40,
        "esperar 5", "🚀", "wait 5\nwait 5", "(", "go to road to (", "\\d+", "wait 99999999999999999999")


def _forms(command: str) -> list[str]:
    """La misma acción escrita de otras formas que el parser debe entender."""
    forms = [command.upper(), f'"{command}"', f"{command}.", f"Action: {command}", f"`{command}`"]
    forms += [command.replace("road to ", "the road to the ")] if "road to " in command else []
    forms += [f"{command} hours", f"{command} h"] if command.startswith("wait ") else []
    return forms


def _broken_rules(env: ColonyEnv, before: dict[str, Any] | None) -> list[str]:
    """Incoherencias del estado verdadero en la última hora (y entre esa y la anterior)."""
    model, frame = env.model, env.truth[-1]
    broken = [f"{mid} fuera de 0-100" for mid, m in frame["modules"].items() if not 0 <= m["level"] <= 100]
    if env.delivers and env.holder not in (PLAYER, *model.robots):
        broken.append("el objeto no lo tiene nadie")
    if env.delivers and (env.holder == PLAYER) != (env.item in model.player.carrying):
        broken.append("lo que lleva el jugador no calza con quién tiene el objeto")
    if (model.player.sector is None) == (model.player.road is None):
        broken.append("el jugador no está en un solo lugar")
    if before is not None:
        for rid, robot in frame["robots"].items():
            a, b = before["robots"][rid]["sector"], robot["sector"]
            if a != b and not model.graph.has_edge(a, b):
                broken.append(f"{rid} saltó de {a} a {b}")
        for mid, module in frame["modules"].items():
            if module["level"] > before["modules"][mid]["level"] and before["modules"][mid]["charge_left"] is None:
                broken.append(f"{mid} subió sin recargarse")
    return broken


def _rules(task: tuple) -> dict[str, Any]:
    level, seed, world = task
    count, examples = Counter(), []
    rng = random.Random(f"rules:{seed}")
    env = ColonyEnv(level, seed, world=world)
    _, infos = env.reset()
    commands_elsewhere: set[str] = set()

    def note(kind: str, detail: str) -> None:
        count[kind] += 1
        if len(examples) < 3:
            examples.append(f"{level} s{seed}: {detail}")

    step = 0
    while not env.done and step < 80:
        listed = infos["admissible_commands"]
        options = [c.replace("<hours>", str(rng.randint(1, 8))) for c in listed]
        if step % 6 == 0:  # Cada comando de la lista, en una copia del entorno
            for command in options:
                count["comandos"] += 1
                _, _, _, after = copy.deepcopy(env).step(command)
                if not after["valid"] or (command.startswith(("go", "wait")) and not after["ticks"]):
                    note("rechazados", f"rechazó '{command}', que estaba en la lista")
        frozen = json.dumps([env.model.snapshot(), env.holder, env.flags], sort_keys=True)
        for text in (*rng.sample(JUNK, 4), *rng.sample(sorted(commands_elsewhere), min(2, len(commands_elsewhere)))):
            if text in options or env.done:
                continue
            count["textos"] += 1
            try:
                _, _, _, after = env.step(text)
            except Exception as exc:  # noqa: BLE001 - cualquier excepción es una falla del parser
                note("excepciones", f"'{text[:30]}' lanzó {type(exc).__name__}")
                continue
            if after["valid"] or after["ticks"] \
                    or frozen != json.dumps([env.model.snapshot(), env.holder, env.flags], sort_keys=True):
                note("inválidos con efecto", f"'{text[:30]}' tuvo efecto")
        for command in options:
            for form in _forms(command):
                count["formas"] += 1
                if BaseAgent.match_command(form, listed, strict=True)[0] != command:
                    note("formas mal leídas", f"'{form}' se leyó como '{BaseAgent.match_command(form, listed, True)[0]}'")
        for command in commands_elsewhere - set(options):
            count["ajenos"] += 1
            if BaseAgent.match_command(command, listed, strict=True)[0] != command:
                note("acciones cambiadas", f"'{command}' se cambió por otra")
        commands_elsewhere |= {c for c in options if not c.startswith("wait")}
        mark = len(env.truth)
        _, _, _, infos = env.step(rng.choice(options))
        for i in range(mark, len(env.truth)):
            count["horas"] += 1
            if env.truth[i]["tick"] != env.truth[i - 1]["tick"] + 1:
                note("incoherencias", "el reloj saltó")
        for problem in _broken_rules(env, env.truth[-2] if len(env.truth) == mark + 1 else None):
            note("incoherencias", problem)
        step += 1
    return {"count": dict(count), "examples": examples}


def check_rules(pool, level: str, seeds: list[int], world: str | None) -> tuple[dict[str, Any], list[dict]]:
    total, examples = Counter(), []
    for found in pool.map(_rules, [(level, s, world) for s in seeds], chunksize=2):
        total.update(found["count"])
        examples += found["examples"]
    checks = {"rechazados": f"todo comando de la lista se acepta ({total['comandos']} probados)",
              "excepciones": f"ningún texto rompe el entorno ({total['textos']} textos)",
              "inválidos con efecto": "un texto inválido no gasta tiempo ni cambia nada",
              "formas mal leídas": f"el parser perdona la forma ({total['formas']} variantes)",
              "acciones cambiadas": f"el parser no cambia una acción por otra ({total['ajenos']} casos)",
              "incoherencias": f"el estado es coherente ({total['horas']} horas)"}
    return {"count": dict(total), "examples": examples[:10]}, [
        criterion("reglas", label, level, total[key], "= 0", total[key] == 0) for key, label in checks.items()]


# ---------------------------------------------------------------------- 4. costo

def _cost(level: str, seeds: list[int], world: str | None, size: int | None) -> dict[str, Any]:
    """Tiempos de un proceso solo (sin paralelismo) y tamaño de lo que deja y de lo que lee el agente por turno."""
    from colony import generator
    generate = {"sectors": size} if size else None
    made, resets, steps, episodes, logs, turns, plain, oracle = [], [], [], [], [], [], [], []
    system = len(build_system_prompt("admissible", "colony"))
    with tempfile.TemporaryDirectory() as folder:
        for seed in seeds:
            log = Path(folder) / "truth.jsonl"
            env = ColonyEnv(level, seed, world=world, generate=generate, truth_log=log)
            generator._expand.cache_clear()
            start = time.perf_counter()
            env.reset()
            made.append(time.perf_counter() - start)
            start = time.perf_counter()
            observation, infos = env.reset()
            resets.append(time.perf_counter() - start)
            belief, state, spent = SimBelief(env.oracle_rules()), {}, 0.0
            while not env.done and len(state.setdefault("done", [])) < MAX_STEPS:
                belief.ingest(infos["perception"])
                for sizes, memory in ((plain, ""), (oracle, belief.summary())):
                    sizes.append(system + len(build_turn_message(memory, observation, "admissible", infos,
                                                                 env.objective)))
                command = POLICY_FUNCS["projection"](env, infos, state)
                start = time.perf_counter()
                observation, _, _, infos = env.step(command)
                steps.append(time.perf_counter() - start)
                spent += steps[-1]
                state["done"].append(1)
            turns.append(len(state["done"]))
            episodes.append(spent)
            env.close()
            logs.append(log.stat().st_size)
    return {"generate_ms": 1e3 * _mean(made), "generate_max_ms": 1e3 * max(made), "reset_ms": 1e3 * _mean(resets),
            "step_p50_ms": 1e3 * _percentile(steps, 0.5), "step_p95_ms": 1e3 * _percentile(steps, 0.95),
            "episode_ms": 1e3 * _mean(episodes), "decisions": _mean(turns), "log_kb": _mean(logs) / 1024,
            "tokens_without_memory": _mean(plain) / 4, "tokens_sim_oracle": _mean(oracle) / 4}


def check_cost(level: str, seeds: list[int], world: str | None, sizes) -> tuple[dict[str, Any], list[dict]]:
    info, criteria = {}, []
    for size in sizes:
        cost = info[str(size)] = _cost(level, seeds, world, size)
        criteria.append(criterion("costo", f"paso con {size} sectores (p95)", level, cost["step_p95_ms"],
                                  f"< {STEP_P95_MS:g} ms", cost["step_p95_ms"] < STEP_P95_MS))
        limit = GENERATE_MS[9] if size <= 9 else GENERATE_MS[20]
        criteria.append(criterion("costo", f"generar un mundo de {size} sectores (el más lento)", level,
                                  cost["generate_max_ms"], f"< {limit / 1000:g} s", cost["generate_max_ms"] < limit))
    return info, criteria


# ---------------------------------------------------------------------- informe

NAMES = {"idle": "quieto", "random": "aleatorio (piso)", "memoryless": "sin memoria", "tour": "recorrido fijo",
         "snapshot_learn": "último visto", "projection": "proyección", "full": "información completa, sin planificar",
         CEILING: "planificador (techo)", "camp": "acampar en el mejor sector", "replay": "plan de otra semilla"}


def _value(item: dict[str, Any]) -> str:
    def one(v: Any) -> str:
        if isinstance(v, bool) or v is None:
            return str(v)
        if "%" in item["limit"]:
            return f"{100 * v:.1f} %"
        if "ms" in item["limit"]:
            return f"{v:.2f} ms"
        return f"{v / 1000:.2f} s" if item["limit"].endswith(" s") else f"{v:.2f}" if isinstance(v, float) else str(v)
    return " y ".join(map(one, item["value"])) if isinstance(item["value"], list) else one(item["value"])


def _policy_rows(policies: dict[str, Any]) -> list[str]:
    rows = []
    for name, stats in policies.items():
        cells = [NAMES.get(name, name)]
        for metric, rate in (("reserve_hours_at_zero", "clean_rate"), ("delivery_hours", "delivered_rate")):
            s = stats.get(metric)
            if s is None:
                cells += ["—", "—", "—"]
                continue
            low, high = s.get("ci_low"), s.get("ci_high")
            interval = f" [{low:.1f}; {high:.1f}]" if low is not None and high is not None else ""
            cells += [f"{s['mean']:.1f}{interval}", f"{stats[rate]:.0%}", f"{stats.get('score', {}).get(metric, 0):.2f}"]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


POLICY_HEADER = ["| Política | Horas-reserva en 0 | Sin ninguna | Puntaje | Horas hasta entregar | Entregadas | Puntaje |",
                 "|---|---|---|---|---|---|---|"]


def render(report: dict[str, Any]) -> str:
    """El informe en Markdown: primero los criterios y después las tablas."""
    criteria = report["criteria"]
    failed = [c for c in criteria if not c["ok"]]
    settings = report["settings"]
    lines = ["# Validación de la colonia", "",
             f"Mundo: {settings['world'] or 'Colonia Ares'} · niveles {', '.join(settings['levels'])} · semillas "
             f"{settings['seeds']} · {report['created_at']}", "",
             f"**{len(criteria) - len(failed)} de {len(criteria)} criterios se cumplen.**", ""]
    if failed:
        lines += ["## No se cumplen", "", "| Bloque | Nivel | Criterio | Valor | Límite |", "|---|---|---|---|---|"]
        lines += [f"| {c['block']} | {c['level']} | {c['name']} | {_value(c)} | {c['limit']} |" for c in failed] + [""]
    lines += ["## Criterios", "", "| | Bloque | Nivel | Criterio | Valor | Límite |", "|---|---|---|---|---|---|"]
    lines += [f"| {'✅' if c['ok'] else '❌'} | {c['block']} | {c['level']} | {c['name']} | {_value(c)} | {c['limit']} |"
              for c in criteria]
    blocks = report["blocks"]
    if "dificultad" in blocks:
        lines += ["", "## Dificultad", "", "Puntaje: 0 = aleatorio, 1 = techo. Entre corchetes, IC 95 % bootstrap."]
        for level, info in blocks["dificultad"].items():
            gap = info["ceiling_delivery_gap"]
            lines += ["", f"### Level {level} (plazo {info['horizon']} h)", "", *POLICY_HEADER,
                      *_policy_rows(info["policies"]), "",
                      f"Techo demostrado como óptimo en {info['ceiling_proven']:.0%} de las semillas"
                      + (f"; su entrega queda en promedio a {gap:.1f} h de la cota inferior." if gap is not None else ".")]
            if info.get("storms"):
                games = info["policies"][CEILING]["games"]
                beaten = ", ".join(f"{NAMES[name]} {count / games:.0%}" for name, count in info["ceiling_beaten_by"].items())
                lines += ["", f"El techo no conoce las tormentas hasta verlas: resuelve el {info['ceiling_solved']:.0%} de las "
                          f"partidas y no es una cota. Partidas en que otra política lo supera: {beaten or 'ninguna'}."]
    if "atajos" in blocks:
        lines += ["", "## Atajos"]
        for level, info in blocks["atajos"].items():
            lines += ["", f"### Level {level}", "", *POLICY_HEADER, *_policy_rows(info)]
    if "diversidad" in blocks:
        lines += ["", "## Diversidad", "", "| Nivel | Mundos | Distintos | Mapas distintos | Formas distintas | Sectores "
                  "usados | Pares de la entrega | Rechazo |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {level} | {d['worlds']} | {d['unique_worlds']} | {d['unique_maps']} | {d['unique_shapes']} | "
                  f"{d['sectors_used']} | {d['pairs'] or '—'} | {d['rejection_rate']:.1%} |"
                  for level, d in blocks["diversidad"].items()]
    if "tamano" in blocks:
        lines += ["", "## Tamaño"]
        for level, sizes in blocks["tamano"].items():
            for size, info in sizes.items():
                w = info["worlds"]
                lines += ["", f"### Level {level}, {size} sectores (ritmo {w['pace']}, plazo {w['horizon']} h, rechazo "
                          f"{w['rejection_rate']:.0%})", "", *POLICY_HEADER, *_policy_rows(info["policies"])]
    if "costo" in blocks:
        lines += ["", "## Costo", "", "Un solo proceso. Tokens: caracteres del mensaje de un turno divididos por 4.", "",
                  "| Nivel | Sectores | Generar (ms, máx.) | Reset (ms) | Paso p50 / p95 (ms) | Partida (ms) | Decisiones "
                  "| Log (KB) | Tokens sin memoria | Tokens con simulación |", "|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {level} | {size} | {c['generate_ms']:.0f} ({c['generate_max_ms']:.0f}) | {c['reset_ms']:.2f} | "
                  f"{c['step_p50_ms']:.2f} / {c['step_p95_ms']:.2f} | {c['episode_ms']:.0f} | {c['decisions']:.0f} | "
                  f"{c['log_kb']:.0f} | {c['tokens_without_memory']:.0f} | {c['tokens_sim_oracle']:.0f} |"
                  for level, sizes in blocks["costo"].items() for size, c in sizes.items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- correr

def validate_world(levels: list[str], seeds: list[int], world: str | None = None, only=BLOCKS, diversity: int = 1000,
                   few: int = 20, workers: int | None = None, say=lambda text: None) -> dict[str, Any]:
    """Corre los bloques `only`. `few`: semillas de los bloques más caros (tamaño, determinismo y costo)."""
    generated = "generate" in _config(world, levels[0])
    blocks: dict[str, dict[str, Any]] = {}
    criteria: list[dict[str, Any]] = []
    some = seeds[:few]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block in only:
            if not generated and block in ("diversidad", "tamano"):
                say(f"{block}: se omite (el mundo no se genera)")
                continue
            blocks[block] = {}
            for level in levels:
                start = time.perf_counter()
                if block == "dificultad":
                    info, found = check_difficulty(pool, level, seeds, world)
                elif block == "atajos":
                    info, found = check_shortcuts(pool, level, seeds, world)
                elif block == "fugas":
                    info, found = check_leaks(pool, level, seeds, world)
                elif block == "diversidad":
                    info, found = check_diversity(pool, level, diversity, world)
                elif block == "tamano":
                    info, found = check_sizes(pool, level, some, world)
                elif block == "determinismo":
                    info, found = check_determinism(level, some, world)
                elif block == "reglas":
                    info, found = check_rules(pool, level, seeds, world)
                else:
                    info, found = check_cost(level, some, world, (9, 15, 20) if generated else (None,))
                blocks[block][level] = info
                criteria += found
                bad = [c["name"] for c in found if not c["ok"]]
                say(f"{block} · Level {level}: {'cumple' if not bad else 'NO cumple: ' + '; '.join(bad)} "
                    f"({time.perf_counter() - start:.0f} s)")
    return {"blocks": blocks, "criteria": criteria}


def _config(world: str | None, level: str) -> dict[str, Any]:
    from colony.config import ARES_WORLD, load_world
    return load_world(world or ARES_WORLD, level)


def run(argv: list[str]) -> int:
    from datetime import datetime

    from colony.cli import RESULTS_DIR, new_session_id, save_json
    from colony.config import ARES_WORLD, WorldConfigError

    parser = argparse.ArgumentParser(prog="main.py colony-validate",
                                     description="Valida la colonia como entorno de pruebas (sin LLM ni GPU).")
    parser.add_argument("-l", "--levels", default="all", help="Niveles separados por comas, o all.")
    parser.add_argument("-w", "--world", help="Archivo de mundo (por defecto Colonia Ares).")
    parser.add_argument("--seeds", default="0-99")
    parser.add_argument("--few", type=int, default=20, help="Semillas de los bloques caros (tamaño, determinismo, costo).")
    parser.add_argument("--diversity", type=int, default=1000, help="Semillas para contar mundos distintos.")
    parser.add_argument("--only", default=",".join(BLOCKS), help=f"Bloques: {', '.join(BLOCKS)}.")
    parser.add_argument("--workers", type=int, help="Procesos en paralelo (por defecto, uno por núcleo).")
    parser.add_argument("-o", "--output", help="Carpeta (por defecto test_results/colony_validation_<id>).")
    args = parser.parse_args(argv)
    only = [b.strip() for b in args.only.split(",") if b.strip()]
    if unknown := [b for b in only if b not in BLOCKS]:
        parser.error(f"bloque desconocido: {', '.join(unknown)} (bloques: {', '.join(BLOCKS)})")
    try:
        levels = world_levels(args.world or ARES_WORLD) if args.levels == "all" else args.levels.split(",")
        for level in levels:
            _config(args.world, level)
    except WorldConfigError as exc:
        parser.error(str(exc))
    out_dir = Path(args.output) if args.output else RESULTS_DIR / f"colony_validation_{new_session_id()}"
    report = {"created_at": datetime.now().isoformat(timespec="seconds"),
              "settings": {"world": args.world, "levels": levels, "seeds": args.seeds, "few": args.few,
                           "diversity": args.diversity, "only": only},
              **validate_world(levels, parse_seeds(args.seeds), args.world, only, args.diversity, args.few, args.workers,
                               say=lambda text: print(f"[validación] {text}", flush=True))}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "validation.json", report)
    (out_dir / "validation.md").write_text(render(report), encoding="utf-8")
    failed = sum(not c["ok"] for c in report["criteria"])
    print(f"[validación] {len(report['criteria']) - failed} de {len(report['criteria'])} criterios se cumplen · "
          f"{out_dir / 'validation.md'}")
    return 1 if failed else 0
