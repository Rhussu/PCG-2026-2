"""Calibración de las misiones con políticas fijas (sin LLM ni GPU).

    python main.py colony-calibrate -m keep_alive -l 3 --seeds 0-99

Una misión sirve para comparar memorias solo si la memoria importa: sin memoria se pierde, recordando lo último que se
vio no alcanza y proyectando con las reglas se gana. Estas políticas lo miden en muchas semillas antes de gastar GPU.
Usan los mismos comandos y las mismas memorias (`SimBelief`, `SnapshotBelief`) que los agentes LLM; solo cambia
quién decide. Se mueven como todos, un pasillo a la vez, pero siguen hacia el destino que eligieron hasta llegar y solo
ahí vuelven a planificar (como cuando `go to X` recorría la ruta entera). Replanificar en cada sector intermedio las
hace oscilar: una reserva recién recargada deja de verse "cargando" a mitad de camino y vuelve a entrar al plan.

Políticas de keep_alive:
- `idle`: espera siempre. `random`: comandos al azar.
- `memoryless`: va a destinos al azar y recarga lo que ve bajo el umbral (sin memoria de nada).
- `tour`: explora y luego recorre los módulos en un orden fijo (mapa sí, memoria temporal no).
- `snapshot_guess`, `snapshot_learn`: planifican con lo último visto; para el tiempo que le queda a una reserva suponen
  una tasa fija o la estiman de dos observaciones (lo mejor que puede hacer una memoria sin reglas).
- `projection`: planifica con la simulación con reglas oráculo (lo que tiene `sim_oracle`).
- `projection_noisy`: lo mismo con un 15 % de decisiones al azar (los errores sueltos de un LLM).
- `full`: información completa (mapa y estado verdaderos): el techo de la misión.

Con tormentas (keep_alive L4), `projection` y `full` planifican con un pronóstico (`Forecast`): el viaje depende de la
hora de salida, porque un camino cerrado obliga a esperar o a rodear. `full` usa las tormentas verdaderas; `projection`,
las que su simulación proyecta desde lo que vio (una tormenta nunca vista no entra). Las demás no saben de tormentas:
solo esquivan los caminos cerrados que tienen a la vista.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import networkx as nx

from colony.env import ColonyEnv
from colony.missions import CHARGE_DELAY, RECHARGE_TICKS
from sim.belief import SimBelief, SnapshotBelief

RECHARGE_AT = 85  # Recarga un módulo que ve bajo este nivel
SAFETY = 2  # Horas de holgura que se reserva al planificar
GUESS_RATE = 2.0  # Tasa supuesta (%/h) cuando no se conoce la de una reserva
PLAN_DEPTH = 4  # Reservas por plan de visitas
POLICIES = ("idle", "random", "memoryless", "tour", "snapshot_guess", "snapshot_learn", "projection", "projection_noisy",
            "full")
NOISE = 0.15  # Fracción de decisiones al azar de `projection_noisy` (la tasa de error que se vio en qwen3.5:4b)

Policy = Callable[[ColonyEnv, dict[str, Any], dict[str, Any]], str]


# ---------------------------------------------------------------------- lo que cada memoria cree de las reservas

@dataclass
class ReserveView:
    """Lo que una política cree de una reserva: dónde está, horas hasta vaciarse, su tasa y si está cargando."""

    sector: str
    left: float
    rate: float
    charging: bool


class LevelRecord:
    """Lo que una memoria sin reglas sabe de cada reserva: sus observaciones (tick, nivel, carga pendiente)."""

    def __init__(self) -> None:
        self.seen: dict[str, list[tuple[int, float, int | None]]] = {}

    def ingest(self, perception: dict[str, Any]) -> None:
        for module in perception["modules"]:
            self.seen.setdefault(module["mid"], []).append(
                (int(perception["tick"]), float(module["level"]), module["charge_left"]))

    def rate(self, mid: str, learn: bool) -> float:
        """Tasa estimada: la de las dos últimas observaciones sin recarga entre medio, o la supuesta."""
        if learn:
            obs = self.seen.get(mid, [])
            for (t0, l0, c0), (t1, l1, c1) in zip(reversed(obs[:-1]), reversed(obs[1:])):
                if t1 > t0 and c0 is None and c1 is None and l1 < l0:
                    return (l0 - l1) / (t1 - t0)
        return GUESS_RATE

    def view(self, mid: str, sector: str, now: int, learn: bool) -> ReserveView | None:
        if mid not in self.seen:
            return None
        tick, level, charge_left = self.seen[mid][-1]
        rate = self.rate(mid, learn)
        age = now - tick
        if charge_left is not None:
            # Se llena cuando termina la carga y desde ahí baja
            return ReserveView(sector, charge_left - age + 100.0 / rate, rate, charge_left > age)
        return ReserveView(sector, level / rate - age, rate, False)


# ---------------------------------------------------------------------- pronóstico de tormentas y viajes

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


def _travel(dist: dict[str, dict[str, float]], graph: nx.Graph | None, forecast: Forecast | None):
    """Horas de viaje de `a` a `b` saliendo a la hora `t`: con pronóstico, contando esperas y rodeos."""
    if forecast is None or not forecast.storms:
        return lambda a, b, t: dist[a][b]

    def travel(a: str, b: str, t: float) -> float:
        reached = forecast.earliest(graph, a, int(t)).get(b)
        return dist[a][b] if reached is None else reached[0] - int(t)
    return travel


def _module_sectors(env: ColonyEnv) -> dict[str, str]:
    """Dónde está cada módulo: lo dice el objetivo de la misión."""
    return {m.mid: m.sector for m in env.spec.modules}


def _true_view(env: ColonyEnv, mid: str) -> ReserveView:
    module = env.model.modules[mid]
    return ReserveView(module.sector, module.supply.time_to_empty(module.state), module.supply.consume.rate,
                       module.state["charge_left"] is not None)


def _sim_view(belief: SimBelief, mid: str) -> ReserveView | None:
    state = belief.module_state(mid)
    if state is None:
        return None
    supply = belief.modules[mid]["supply"]
    return ReserveView(belief.modules[mid]["sector"], supply.time_to_empty(state), supply.consume.rate,
                       state["charge_left"] is not None)


# ---------------------------------------------------------------------- planificador común

def plan_slack(here: str, seq: tuple[str, ...], views: dict[str, ReserveView],
               dist: dict[str, dict[str, float]], travel=None) -> tuple[float, float]:
    """(holgura mínima al terminar la secuencia de visitas, duración). La holgura de una reserva es lo que le queda
    al final del plan; si se vacía antes de que llegue el robot, cuánto le faltó (negativa).
    """
    t, pos = 0.0, here
    refilled: dict[str, float] = {}
    dead: dict[str, float] = {}
    travel = travel or (lambda a, b, _t: dist[a][b])
    for mid in seq:
        view = views[mid]
        t += travel(pos, view.sector, t)
        if view.left - t <= 0:
            dead[mid] = view.left - t
        t += RECHARGE_TICKS
        refilled[mid] = t + (CHARGE_DELAY - RECHARGE_TICKS)
        pos = view.sector
    worst = float("inf")
    for mid, view in views.items():
        if mid in dead:
            slack = dead[mid]
        elif mid in refilled:
            slack = refilled[mid] + 100.0 / view.rate - t
        else:
            slack = view.left - t
        worst = min(worst, slack)
    return worst, t


def best_plan(here: str, views: dict[str, ReserveView], dist: dict[str, dict[str, float]], travel=None) -> list[str]:
    """La secuencia de visitas (hasta PLAN_DEPTH reservas que no estén cargando) con mayor holgura mínima al final;
    a igual holgura, la más corta.
    """
    targets = [mid for mid, view in views.items() if not view.charging]
    best: list[str] = []
    best_key: tuple[float, float] | None = None
    for seq in itertools.permutations(targets, min(PLAN_DEPTH, len(targets))):
        worst, duration = plan_slack(here, seq, views, dist, travel)
        key = (worst, -duration)
        if best_key is None or key > best_key:
            best, best_key = list(seq), key
    return best


def plan_keep_alive(env: ColonyEnv, infos: dict[str, Any], views: dict[str, ReserveView],
                    dist: dict[str, dict[str, float]], unexplored: list[tuple[int, str]],
                    go: Callable[[str], str], travel=None) -> str:
    """Si faltan reservas por encontrar, explora mientras alcance a volver a todas las conocidas; si no, sigue el
    mejor plan de visitas (recarga si el primer objetivo está aquí). Las reservas nunca vistas no entran al plan.
    """
    here = infos["perception"]["sector"]
    sectors = _module_sectors(env)
    unseen = {sectors[mid] for mid in sectors if mid not in views}
    plan = best_plan(here, views, dist, travel) if views else []
    if unseen and unexplored:
        ticks, sector = min(unexplored, key=lambda item: (item[1] not in unseen, item[0]))
        # Alcanza si el mejor plan, empezado después de ir y volver, todavía deja holgura
        later = {mid: replace(v, left=v.left - 2 * ticks) for mid, v in views.items()}
        if not plan or plan_slack(here, tuple(best_plan(here, later, dist, travel)), later, dist, travel)[0] >= SAFETY:
            return go(sector)
    if not plan:
        return go(min(unexplored)[1]) if unexplored else "wait 1"
    first = views[plan[0]]
    if first.sector == here:
        return f"recharge {plan[0]}"
    return go(first.sector)


def _unexplored(env: ColonyEnv, dist: dict[str, dict[str, float]]) -> list[tuple[float, str]]:
    """Los sectores conocidos sin explorar (vistos como salida) y las horas hasta cada uno desde aquí."""
    here = env.model.player.sector
    return [(ticks, sector) for sector, ticks in dist[here].items() if sector not in env.visited]


def _nav_dist(env: ColonyEnv) -> dict[str, dict[str, float]]:
    return dict(nx.all_pairs_dijkstra_path_length(env.nav_graph(), weight="cost"))


def _feed(memory, infos: dict[str, Any]) -> None:
    memory.ingest(infos["perception"])


def step_toward(env: ColonyEnv, target: str, graph: nx.Graph | None = None, forecast: Forecast | None = None) -> str:
    """El paso siguiente hacia `target` por la ruta más corta de `graph` (por defecto, el mapa descubierto): en un
    sector, subir al camino del próximo pasillo; en un camino, bajar en el extremo más cercano a `target`. Los caminos
    del sector cerrados por una tormenta (se ven desde ahí) no se usan; si no queda ruta, espera una hora.
    """
    graph = env.nav_graph() if graph is None else graph
    player = env.model.player
    if forecast is not None and forecast.storms:
        return _step_with_forecast(env, target, graph, forecast)
    if player.road is not None:
        def hours(end: str) -> float:
            try:
                return nx.shortest_path_length(graph, end, target, weight="cost")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return float("inf")
        return "go to " + min(player.road, key=hours)
    closed = [(player.sector, n) for n in graph.neighbors(player.sector) if env.model.road_closed(player.sector, n)]
    if closed:
        graph = graph.copy()
        graph.remove_edges_from(closed)
    try:
        return f"go to road to {nx.shortest_path(graph, player.sector, target, weight='cost')[1]}"
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return "wait 1"


def _step_with_forecast(env: ColonyEnv, target: str, graph: nx.Graph, forecast: Forecast) -> str:
    """El paso siguiente por la ruta que llega antes según el pronóstico: subir al camino, o esperar a que abra."""
    player = env.model.player
    if player.road is not None:
        ticks = env.arrive_ticks(*player.road)

        def arrival(end: str) -> float:
            reached = forecast.earliest(graph, end, ticks).get(target)
            return float("inf") if reached is None else reached[0]
        return "go to " + min(player.road, key=arrival)
    reached = forecast.earliest(graph, player.sector, 0).get(target)
    if reached is None or reached[1] is None:
        return "wait 1"
    _, hop, depart = reached
    return f"wait {min(depart, 24)}" if depart > 0 else f"go to road to {hop}"


def heading(env: ColonyEnv, state: dict[str, Any], target: str, graph: nx.Graph | None = None) -> str:
    """Parte hacia `target` y lo recuerda: `en_route` sigue hacia allá hasta llegar."""
    state["heading"] = target
    return step_toward(env, target, graph, state.get("forecast"))


def en_route(env: ColonyEnv, state: dict[str, Any], graph: nx.Graph | None = None) -> str | None:
    """El paso siguiente hacia el destino elegido, o None si ya llegó (o no tenía): ahí la política vuelve a
    planificar. En un camino siempre hay que bajar; sin destino (un paso al azar de `noisy`), sigue adelante.
    """
    player = env.model.player
    target = state.get("heading")
    if player.road is not None:
        return step_toward(env, target or player.road[1], graph, state.get("forecast"))
    if target is None or target == player.sector:
        state["heading"] = None
        return None
    return step_toward(env, target, graph, state.get("forecast"))


def _fill(command: str, rng: random.Random) -> str:
    """Completa una plantilla de la lista ("wait <hours>") con horas al azar."""
    return command.replace("<hours>", str(rng.randint(1, 12)))


# ---------------------------------------------------------------------- políticas

def idle(env, infos, state) -> str:
    return "wait 12"


def random_policy(env, infos, state) -> str:
    rng = state.setdefault("rng", random.Random(env.seed))
    return _fill(rng.choice(infos["admissible_commands"]), rng)


def memoryless(env, infos, state) -> str:
    for module in infos["perception"]["modules"]:
        if module["charge_left"] is None and module["level"] < RECHARGE_AT:
            return f"recharge {module['mid']}"
    rng = state.setdefault("rng", random.Random(env.seed))
    return rng.choice([c for c in infos["admissible_commands"] if c.startswith("go to ")] or ["wait 1"])


def tour(env, infos, state) -> str:
    """Explora hasta encontrar todos los módulos y después los recorre en el mejor ciclo fijo, recargando al pasar."""
    if command := en_route(env, state):
        return command
    perception = infos["perception"]
    for module in perception["modules"]:
        if module["charge_left"] is None and module["level"] < RECHARGE_AT:
            return f"recharge {module['mid']}"
    dist = _nav_dist(env)
    here = perception["sector"]
    unexplored = _unexplored(env, dist)
    order = sorted(set(_module_sectors(env).values()))
    missing = [s for s in order if s not in env.visited]
    if missing:
        reachable = [s for s in missing if s in dist[here]]
        if reachable:
            return heading(env, state, min(reachable, key=dist[here].get))
        return heading(env, state, min(unexplored)[1]) if unexplored else "wait 1"
    if "order" not in state:
        # El mejor ciclo por los sectores de los módulos (con el mapa ya descubierto)
        first, rest = order[0], order[1:]
        best = min(itertools.permutations(rest),
                   key=lambda p: sum(dist[a][b] for a, b in zip((first, *p), (*p, first))))
        state["order"] = [first, *best]
    order = state["order"]
    i = state.get("next", 0)
    if here == order[i % len(order)]:
        i += 1
        state["next"] = i
    return heading(env, state, order[i % len(order)])


def snapshot(learn: bool) -> Policy:
    def policy(env, infos, state) -> str:
        record = state.setdefault("record", LevelRecord())
        _feed(record, infos)
        now = infos["perception"]["tick"]
        sectors = _module_sectors(env)
        if command := en_route(env, state):
            return command
        views = {mid: v for mid in sectors if (v := record.view(mid, sectors[mid], now, learn)) is not None}
        dist = _nav_dist(env)
        return plan_keep_alive(env, infos, views, dist, _unexplored(env, dist), lambda s: heading(env, state, s))
    return policy


def projection(env, infos, state) -> str:
    belief = state.setdefault("belief", SimBelief(env.oracle_rules()))
    _feed(belief, infos)
    # Las tormentas que la simulación sigue, proyectadas a ahora (las nunca vistas no se conocen)
    state["forecast"] = Forecast([(belief.storms[sid]["cycle"], belief._storm_state(sid, belief.now))
                                  for sid in belief.storm_seen])
    if command := en_route(env, state):
        return command
    views = {mid: v for mid in _module_sectors(env) if (v := _sim_view(belief, mid)) is not None}
    dist = _nav_dist(env)
    travel = _travel(dist, env.nav_graph(), state["forecast"])
    return plan_keep_alive(env, infos, views, dist, _unexplored(env, dist), lambda s: heading(env, state, s), travel)


def full(env, infos, state) -> str:
    """Mapa y estado verdaderos (tormentas incluidas). Mantiene el destino elegido hasta llegar, para no oscilar."""
    model = env.model
    state["forecast"] = Forecast([(t.cycle, dict(t.state)) for t in model.storms.values()])
    if command := en_route(env, state, model.graph):
        return command
    dist = dict(nx.all_pairs_dijkstra_path_length(model.graph, weight="cost"))
    views = {mid: _true_view(env, mid) for mid in _module_sectors(env)}
    travel = _travel(dist, model.graph, state["forecast"])
    return plan_keep_alive(env, infos, views, dist, [], lambda s: heading(env, state, s, model.graph), travel)


def noisy(policy: Policy, rate: float = NOISE) -> Policy:
    """La misma política, pero una fracción de sus decisiones es un viaje o una recarga al azar: imita los errores
    sueltos de un LLM. Sirve para pedir que el nivel perdone errores y no solo premie al que no se equivoca nunca.
    """
    def wrapped(env, infos, state) -> str:
        command = policy(env, infos, state)  # Siempre se llama: su memoria debe cargar lo percibido
        rng = state.setdefault("noise_rng", random.Random(f"noise:{env.seed}"))
        if rng.random() < rate:
            options = [c for c in infos["admissible_commands"] if c.startswith(("go to ", "recharge "))]
            if options:
                return rng.choice(options)
        return command
    return wrapped


POLICY_FUNCS: dict[str, Policy] = {
    "idle": idle,
    "random": random_policy,
    "memoryless": memoryless,
    "tour": tour,
    "snapshot_guess": snapshot(learn=False),
    "snapshot_learn": snapshot(learn=True),
    "projection": projection,
    "projection_noisy": noisy(projection),
    "full": full,
}


# ---------------------------------------------------------------------- correr y resumir

def play(mission: str, level: int, seed: int, policy: Policy, max_steps: int = 200,
         world: str | None = None) -> dict[str, Any]:
    env = ColonyEnv(mission, level, seed, world=world)
    _, infos = env.reset()
    state: dict[str, Any] = {}
    steps = 0
    while not env.done and steps < max_steps:
        _, _, _, infos = env.step(policy(env, infos, state))
        steps += 1
    return {"status": env.status or "max_steps", "ticks": env.model.tick, "steps": steps, "horizon": env.horizon}


def calibrate(mission: str, level: int, seeds, policies=POLICIES, world: str | None = None) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for name in policies:
        games = [play(mission, level, seed, POLICY_FUNCS[name], world=world) for seed in seeds]
        status = Counter(g["status"] for g in games)
        results[name] = {
            "games": len(games),
            "win_rate": status["won"] / len(games),
            "status": dict(status),
            "mean_ticks": sum(g["ticks"] for g in games) / len(games),
            "mean_steps": sum(g["steps"] for g in games) / len(games),
        }
    return results


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        elif part.strip():
            seeds.append(int(part))
    return seeds


def run(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="main.py colony-calibrate",
                                     description="Victorias de políticas fijas en una misión (sin LLM).")
    parser.add_argument("-m", "--mission", default="keep_alive")
    parser.add_argument("-l", "--level", type=int)
    parser.add_argument("-w", "--world", help="Archivo de mundo (worlds/...yaml); reemplaza a --mission y --level.")
    parser.add_argument("--seeds", default="0-99")
    parser.add_argument("--policies", default=",".join(POLICIES))
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    if args.level is None and not args.world:
        parser.error("falta --level (o --world)")
    results = calibrate(args.mission, args.level or 0, seeds, [p.strip() for p in args.policies.split(",")],
                        world=args.world)
    where = args.world or f"{args.mission} L{args.level}"
    print(f"[calibración] {where} · {len(seeds)} semillas")
    for name, r in results.items():
        print(f"  {name:15s} victorias {r['win_rate']:6.1%}  ticks {r['mean_ticks']:5.1f}  "
              f"decisiones {r['mean_steps']:5.1f}  {r['status']}")
    return 0
