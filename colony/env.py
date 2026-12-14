"""`ColonyEnv`: la colonia como entorno de texto con API tipo gym.

    env = ColonyEnv("1K")                                       # un nivel de Colonia Ares (worlds/ares.yaml)
    env = ColonyEnv("2I", world="worlds/mi_colonia.yaml")       # un nivel de otro mundo
    obs, infos = env.reset(seed=7)
    obs, reward, done, infos = env.step("go to road to workshop")

Cada acción cuesta ticks y el mundo avanza mientras tanto. La misión sale del nivel. Si el manual del mundo trae el
mapa (en Colonia Ares, siempre), el robot conoce todos los sectores y pasillos desde el inicio, pero no su estado; si
no, lo descubre al percibir las salidas de cada sector. Se mueve un pasillo a la vez (decisión del usuario, 2-dic):
- Desde un sector, `go to road to X` lo sube al camino hacia un sector vecino X (ENTER_TICKS horas).
- Desde el camino, `go to X` o `go to <de donde vino>` lo baja en ese extremo: el resto del pasillo (1 h, o 2 h si
  el pasillo cruza una esclusa). El total por pasillo es su costo (2 h, o 3 h con esclusa).
- `wait <hours>` espera las horas que se le indiquen (1 a MAX_WAIT) y se corta si llega un robot a su sector o si una
  tormenta a la vista llega, se mueve o se va.
- En la entrega: `take <item> from X` recoge el objeto del robot X y `give <item> to Y` se lo da al robot Y (los dos en
  el sector del jugador; 1 h cada uno).

No hay ganar ni perder: la partida termina en el plazo (o, en la entrega, al entregar) y `outcome()` dice cómo le fue
(`colony.outcome`). Si el agente se queda sin decisiones antes, `run_out()` deja correr el mundo hasta el plazo sin él,
para que todas las partidas se midan sobre las mismas horas.

`infos["perception"]` es lo que dice la observación, en forma estructurada; solo lo leen las memorias que se cargan
solas (`reads_perception`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

from colony.config import ARES_WORLD, build_world, level_name, load_world, merge, validate, world_levels
from colony.manual import build_manual
from colony.manual import settings as manual_settings
from colony.missions import ITEM, RECHARGE_TICKS, Mission, get_mission, mission_id
from colony.outcome import delivery_stats, reserve_stats
from colony.text import render_observation
from colony.world import ColonyModel, WorldSpec, format_clock

MAX_WAIT = 24
WAIT_COMMAND = "wait <hours>"  # El único comando de espera de la lista: el agente escribe las horas ("wait 5")
ENTER_TICKS = 1  # Subir al camino; bajar en un extremo cuesta el resto del pasillo
GIVE_TICKS = 1
TAKE_TICKS = 1
PLAYER = "player"  # Quién tiene el objeto de la entrega cuando lo lleva el jugador

_GO_ROAD = re.compile(r"^go to (?:the )?road to (?:the )?(.+)$")
_GO = re.compile(r"^go to (?:the )?(.+)$")
_WAIT = re.compile(r"^wait (\d+)(?: ?h| hours?)?$")
_RECHARGE = re.compile(r"^recharge (?:the )?(.+)$")
_TAKE = re.compile(r"^take (?:the )?(.+?) from (?:the )?(\w+)$")
_GIVE = re.compile(r"^give (?:the )?(.+?) to (?:the )?(\w+)$")
_NOTE = re.compile(r"\s*\([^()]*\)$")  # La nota de la lista, "go to road to antenna (1 h, ...)", no es parte del comando


class ColonyEnv:
    def __init__(self, level: str | None = None, seed: int = 0, horizon: int | None = None,
                 truth_log: str | Path | None = None, world: str | Path | None = None,
                 generate: dict[str, Any] | None = None) -> None:
        """El nivel `level` del mundo `world` (por defecto, Colonia Ares). Sin `level`: el primer nivel del mundo, o
        el único si el mundo no tiene niveles. `generate` cambia cantidades del generador, como {"sectors": 15}.
        """
        self.generate = dict(generate or {})
        self.world_path = Path(world) if world else ARES_WORLD
        if level is None and (levels := world_levels(self.world_path)):
            level = levels[0]
        self.level = None if level is None else str(level)
        self.seed = int(seed)
        config = load_world(self.world_path, self.level)
        self.level, self.level_title = config["level"], config["level_title"]
        self.mission_id = mission_id(config["mission"]["type"])
        self.horizon_override = horizon
        self.truth_log_path = Path(truth_log) if truth_log else None
        self._log_file = None
        self.mission: Mission = get_mission(self.mission_id)
        self.spec: WorldSpec | None = None
        self.model: ColonyModel | None = None
        self.flags: dict[str, Any] = {}
        self.status: str | None = None
        self.ran_out = False
        self.holder: str | None = None  # En la entrega: quién tiene el objeto (un robot o PLAYER)
        self.decision = 0
        self.truth: list[dict[str, Any]] = []
        self._current_action: str | None = None
        # Mapa conocido: sectores visitados y pasillos con su costo (todos si el manual trae el mapa; si no, las
        # salidas de cada sector visitado)
        self.visited: set[str] = set()
        self.known_edges: dict[frozenset[str], int] = {}
        self.map_known = False

    # ------------------------------------------------------------------ API tipo gym

    def reset(self, seed: int | None = None, level: str | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        if level is not None:
            self.level = str(level)
        config = load_world(self.world_path, self.level)
        self.mission_id = mission_id(config["mission"]["type"])
        self.level, self.level_title = config["level"], config["level_title"]
        self.mission = get_mission(self.mission_id)
        if self.generate:
            config = merge(config, {"generate": self.generate})
            validate(config, f"{self.world_path.name} ({self.level_name})")
        self.spec = build_world(config, self.seed)
        manual = manual_settings(config)
        self.manual: dict[str, Any] | None = None if manual is None else {
            **manual, "text": build_manual(self.spec, manual["contents"])}
        self.model = ColonyModel(self.spec, seed=self.seed)
        self.horizon = int(self.horizon_override or self.spec.horizon)
        self.objective = self.mission.objective(self.spec, self.horizon)
        self.flags = {}
        self.status = None
        self.ran_out = False
        self.holder = self.spec.mission.get("from") if self.delivers else None
        self.decision = 0
        self.truth = []
        self._current_action = None
        self.visited = set()
        self.known_edges = {}
        self.map_known = bool(self.manual and "map" in self.manual["contents"])
        if self.map_known:  # El manual trae el mapa: todos los pasillos se conocen desde el inicio
            self.known_edges = {frozenset(e): int(self.model.graph.edges[e]["cost"]) for e in self.model.graph.edges}
        self._discover(self.model.player.sector)
        self._open_log()
        self._log({"event": "reset", "mission": self.mission_id, "level": self.level, "seed": self.seed,
                   "horizon": self.horizon, "map_known": self.map_known, "rules": self.spec.rules_dict()})
        self._record_tick()
        feedback = "The mission starts."
        observation = self._observe(feedback)
        if self.manual is not None and self.manual["show"] == "first_turn":
            # El manual se entrega al llegar: va en la primera observación (cada memoria lo guarda a su manera)
            reread = " You can reread it at any time with read_manual." if self.manual["consult"] else ""
            observation = f"{self.manual['text']}\n(This manual was handed to you on arrival.{reread})\n\n{observation}"
        return observation, self._infos(feedback, valid=True, ticks=0)

    def step(self, command: str) -> tuple[str, float, bool, dict[str, Any]]:
        if self.model is None:
            raise RuntimeError("Llama a reset() antes de step().")
        if self.done:
            raise RuntimeError("La partida ya terminó.")
        self.decision += 1
        command = " ".join((command or "").strip().lower().rstrip(".").split())
        command = _NOTE.sub("", command)
        self._current_action = command
        start_tick = self.model.tick
        feedback, valid = self._execute(command)
        self._current_action = None
        ticks = self.model.tick - start_tick
        if self.status is None and self.model.tick >= self.horizon:
            self.status = self.mission.status(self.model, self.horizon, self.flags)
        if self.status == "delivered":
            feedback += " MISSION ACCOMPLISHED: the delivery is done."
        elif self.status == "time_up":
            feedback += " TIME IS UP: the mission is over."
        # Sin recompensa: lo que cuenta es `outcome()` al final
        return self._observe(feedback), 0.0, self.done, self._infos(feedback, valid=valid, ticks=ticks)

    @property
    def done(self) -> bool:
        return self.status is not None

    def run_out(self) -> None:
        """El agente se quedó sin decisiones: el mundo sigue hasta el plazo sin él (el robot queda quieto donde
        estaba). Así las métricas cuentan las mismas horas en todas las partidas.
        """
        if self.done or self.model is None:
            return
        self.ran_out = True
        self._current_action = None
        self._advance(max(0, self.horizon - self.model.tick))
        if self.status is None:
            self.status = self.mission.status(self.model, self.horizon, self.flags)

    def outcome(self) -> dict[str, Any]:
        """Cómo le fue a la partida (`colony.outcome`): reservas y entrega, según lo que pide la misión."""
        result: dict[str, Any] = {}
        if "recharge" in self.mission.actions:
            result.update(reserve_stats(self.truth))
        if self.delivers:
            result.update(delivery_stats(self.flags.get("delivered_at"), self.horizon, self.flags.get("taken_at")))
        return result

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    @property
    def level_name(self) -> str:
        return level_name(self.level)

    @property
    def delivers(self) -> bool:
        """Si la misión tiene una entrega."""
        return "give" in self.mission.actions

    @property
    def item(self) -> str:
        """Lo que hay que entregar."""
        return self.spec.mission.get("item", ITEM) if self.spec else ITEM

    @property
    def source(self) -> str | None:
        """El robot que tiene el objeto al empezar (None si no hay entrega)."""
        return self.spec.mission.get("from") if self.spec and self.delivers else None

    @property
    def target(self) -> str | None:
        """El robot al que hay que entregarlo (None si no hay entrega)."""
        return self.spec.mission.get("to") if self.spec and self.delivers else None

    def oracle_rules(self) -> dict[str, Any]:
        """Las reglas verdaderas del mundo (copias), sin su estado: lo que recibe la sim con reglas oráculo. `focus`
        son las entidades que nombra el objetivo de la misión (las demás no aparecen en su resumen hasta verlas).
        """
        assert self.spec is not None
        rules = self.spec.rules()
        rules["known_map"] = self.map_known  # El manual trae el mapa
        rules["focus"] = {
            "robots": [self.source, self.target] if self.delivers else [],
            "modules": [m.mid for m in self.spec.modules] if "recharge" in self.mission.actions else [],
        }
        return rules

    # ------------------------------------------------------------------ mapa descubierto

    def _discover(self, sector: str) -> None:
        """El robot está en `sector`: lo marca como visitado y aprende sus pasillos."""
        model = self._require_model()
        self.visited.add(sector)
        for neighbor in model.graph.neighbors(sector):
            self.known_edges[frozenset((sector, neighbor))] = int(model.graph.edges[sector, neighbor]["cost"])

    def nav_graph(self) -> nx.Graph:
        """El mapa que conoce el robot (pasillos conocidos, peso = horas). Lo usan las políticas fijas y la viz."""
        graph = nx.Graph()
        graph.add_nodes_from(self.visited)
        for edge, cost in self.known_edges.items():
            a, b = tuple(edge)
            graph.add_edge(a, b, cost=cost)
        return graph

    def _corridor(self, a: str, b: str) -> tuple[int, bool]:
        """(horas del pasillo a–b, si cruza una esclusa)."""
        edge = self._require_model().graph.edges[a, b]
        return int(edge["cost"]), bool(edge["airlock"])

    def arrive_ticks(self, a: str, b: str) -> int:
        """Lo que cuesta bajar del camino a–b en cualquiera de sus extremos: el resto del pasillo."""
        return self._corridor(a, b)[0] - ENTER_TICKS

    # ------------------------------------------------------------------ comandos

    def admissible_commands(self) -> list[str]:
        return [command for command, _ in self._command_list()]

    def command_notes(self) -> dict[str, str]:
        """Nota de cada comando que la tiene (horas, esclusa y, si el mapa no se conoce, si el destino está sin
        explorar).
        """
        return {command: note for command, note in self._command_list() if note}

    def _command_list(self) -> list[tuple[str, str]]:
        model = self._require_model()
        player = model.player
        commands: list[tuple[str, str]] = []

        def unexplored(sector: str) -> str:
            return "" if self.map_known or sector in self.visited else ", unexplored"

        if player.road is None:
            neighbors = sorted(model.graph.neighbors(player.sector),
                               key=lambda n: (self._corridor(player.sector, n)[0], n))
            for neighbor in neighbors:
                if model.road_closed(player.sector, neighbor):
                    continue  # Cerrado por una tormenta: la observación lo dice
                cost, airlock = self._corridor(player.sector, neighbor)
                note = f"{ENTER_TICKS} h onto the road, then {cost - ENTER_TICKS} h to arrive"
                note += (", airlock" if airlock else "") + unexplored(neighbor)
                commands.append((f"go to road to {neighbor}", note))
        else:
            start, end = player.road
            ticks = self.arrive_ticks(start, end)
            for sector in sorted(player.road, key=lambda s: (s != end, s)):
                commands.append((f"go to {sector}", f"{ticks} h{unexplored(sector)}"))
        commands.append((WAIT_COMMAND, f"write the hours, from 1 to {MAX_WAIT}; for example 'wait 5'"))
        if "recharge" in self.mission.actions:
            commands += [(f"recharge {m.mid}", "") for m in model.modules_in(player.sector)
                         if m.state["charge_left"] is None]  # Mientras carga, el entorno la rechazaría
        if self.delivers and player.road is None:
            if self.holder == PLAYER:
                commands += [(f"give {self.item} to {r.rid}", "") for r in model.robots_in(player.sector)]
            elif self.holder == self.source and self.holder in {r.rid for r in model.robots_in(player.sector)}:
                commands.append((f"take {self.item} from {self.holder}", ""))  # Solo del robot que la tiene al empezar
        return commands

    def _execute(self, command: str) -> tuple[str, bool]:
        model = self._require_model()
        player = model.player
        if match := _GO_ROAD.match(command):
            target = match.group(1)
            if player.road is not None or target not in model.graph or not model.graph.has_edge(player.sector, target):
                return self._invalid(command)
            if model.road_closed(player.sector, target):
                return (f"The road to the {target} is closed by a storm. Nothing happens (no time passed).", False)
            return self._enter_road(target), True

        if match := _GO.match(command):
            target = match.group(1)
            if player.road is None or target not in player.road:
                return self._invalid(command)
            return self._leave_road(target), True

        if match := _WAIT.match(command):
            hours = int(match.group(1))
            if not 1 <= hours <= MAX_WAIT:
                return self._invalid(command)
            waited, reasons = self._advance(hours, watching=True)
            if reasons:
                return f"You waited {waited} h; the wait was interrupted because {' and '.join(reasons)}.", True
            return f"You waited {waited} h.", True

        if (match := _RECHARGE.match(command)) and "recharge" in self.mission.actions:
            module = self._module_named(match.group(1))
            if module is None or module.sector != player.sector:
                return self._invalid(command)
            if module.state["charge_left"] is not None:
                return f"The {module.label.lower()} is already charging. Nothing happens.", False
            module.start_charge()
            self._advance(RECHARGE_TICKS)
            when = ("it is full now" if module.state["charge_left"] is None
                    else f"it will be full in {module.state['charge_left']} h")
            return f"You started recharging the {module.label.lower()} ({RECHARGE_TICKS} h); {when}.", True

        if (match := _TAKE.match(command)) and self.delivers:
            robot = model.robots.get(match.group(2).upper())
            if (not self._is_item(match.group(1)) or robot is None or player.road is not None
                    or robot.sector != player.sector or self.holder != robot.rid or robot.rid != self.source):
                return self._invalid(command)
            self.holder = PLAYER
            player.carrying.append(self.item)
            self._advance(TAKE_TICKS)
            self.flags["taken_at"] = self.model.tick
            return f"You took the {self.item} from {robot.label} ({TAKE_TICKS} h).", True

        if (match := _GIVE.match(command)) and self.delivers:
            robot = model.robots.get(match.group(2).upper())
            if (not self._is_item(match.group(1)) or robot is None or player.road is not None
                    or robot.sector != player.sector or self.holder != PLAYER):
                return self._invalid(command)
            if robot.rid != self.target:
                self._advance(GIVE_TICKS)
                return f"{robot.label} does not need the {self.item} ({GIVE_TICKS} h).", True
            player.carrying.remove(self.item)
            self.holder = robot.rid
            self.flags["delivered"] = True
            self._advance(GIVE_TICKS)
            self.flags["delivered_at"] = self.model.tick
            if self.status is None:
                self.status = self.mission.status(self.model, self.horizon, self.flags)
            return f"You gave the {self.item} to {robot.label} ({GIVE_TICKS} h).", True

        return self._invalid(command)

    def _is_item(self, name: str) -> bool:
        """Si `name` nombra el objeto de la entrega ("spare part" o solo "part")."""
        name = name.strip().lower()
        return name in {self.item.lower(), self.item.lower().split()[-1]}

    def _module_named(self, name: str):
        """Un módulo por su id ('habitat') o su nombre ('habitat oxygen reserve')."""
        model = self._require_model()
        name = name.strip().lower()
        for module in model.modules.values():
            if name in {module.mid, module.label.lower()}:
                return module
        return None

    def _enter_road(self, target: str) -> str:
        """Sube al camino hacia el sector vecino `target`."""
        model = self._require_model()
        start = model.player.sector
        model.player.transit_to = (start, target)
        elapsed, _ = self._advance(ENTER_TICKS)
        model.put_player_on_road(start, target)
        return f"You left the {start} and are on the road to the {target} ({elapsed} h)."

    def _leave_road(self, target: str) -> str:
        """Baja del camino en el extremo `target` (adelante o de vuelta) y descubre sus salidas."""
        model = self._require_model()
        start, end = model.player.road
        model.player.transit_to = target
        elapsed, _ = self._advance(self.arrive_ticks(start, end))
        model.move_player(target)
        self._discover(target)
        verb = "went back to" if target == start else "arrived at"
        return f"You {verb} the {target} ({elapsed} h)."

    @staticmethod
    def _invalid(command: str) -> tuple[str, bool]:
        return f"Nothing happens: '{command}' is not a valid command here (no time passed).", False

    def _advance(self, ticks: int, watching: bool = False) -> tuple[int, list[str]]:
        """Avanza el mundo hasta `ticks` ticks. Se corta si la misión termina (el plazo) o, con `watching` (al esperar),
        si llega un robot al sector del jugador o cambia algo en las tormentas que ve. Retorna las horas y los motivos.
        """
        model = self._require_model()
        sector = model.player.sector
        for elapsed in range(1, ticks + 1):
            before = {r.rid for r in model.robots_in(sector)}
            storms = self._storms_in_sight() if watching else []
            model.step()
            self._record_tick()
            if self.status is None:
                self.status = self.mission.status(model, self.horizon, self.flags)
            if self.status is not None:
                return elapsed, []
            if watching:
                arrived = sorted({r.rid for r in model.robots_in(sector)} - before)
                reasons = [f"{', '.join(model.robots[rid].label for rid in arrived)} arrived"] if arrived else []
                if reasons := reasons + self._storm_changes(storms, self._storms_in_sight()):
                    return elapsed, reasons
        return ticks, []

    @staticmethod
    def _storm_changes(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[str]:
        """Qué cambió en las tormentas a la vista, sin decir a dónde fue una que se perdió de vista."""
        then, now = ({s["sid"]: s for s in storms} for storms in (before, after))
        changes = []
        for sid in sorted(then | now):
            a, b = then.get(sid), now.get(sid)
            if a is None:
                changes.append(f"{b['label']} arrived over the {b['sector']}")
            elif b is None:
                changes.append(f"{a['label']} left the {a['sector']}")
            elif a["sector"] != b["sector"]:
                changes.append(f"{a['label']} moved from the {a['sector']} to the {b['sector']}")
        return changes

    # ------------------------------------------------------------------ percepción

    def perceive(self) -> dict[str, Any]:
        """Lo que el robot ve ahora. En un sector: el sector, sus salidas, robots y módulos ahí y lo que lleva. En un
        camino (`sector` None): sus dos extremos y lo que cuesta bajar en cada uno (`road`); ahí no hay salidas,
        módulos ni robots.
        """
        model = self._require_model()
        player = model.player
        sector = player.sector
        base = {
            "tick": model.tick,
            "clock": format_clock(model.spec.start_hour, model.tick),
            "daylight": model.daylight,
            "carrying": list(player.carrying),
        }
        if player.road is not None:
            start, end = player.road
            return {**base, "sector": None, "exits": [], "robots": [], "modules": [],
                    "road": {"from": start, "to": end, "ticks": self.arrive_ticks(start, end),
                             "airlock": self._corridor(start, end)[1]},
                    "storms": self._storms_in_sight(), "closed_roads": []}
        return {
            **base,
            "sector": sector,
            "description": self.spec.sectors[sector].description,
            "road": None,
            "exits": [
                {"sector": n, "ticks": int(model.graph.edges[sector, n]["cost"]),
                 "airlock": bool(model.graph.edges[sector, n]["airlock"])}
                for n in sorted(model.graph.neighbors(sector))
            ],
            "robots": [
                {"rid": r.rid, "label": r.label, "kind": r.kind, "activity": v.activity, "ticks_left": v.ticks_left,
                 "resting": v.resting, "carrying": [self.item] if self.holder == r.rid else []}
                for r in sorted(model.robots_in(sector), key=lambda r: r.rid) for v in [r.view]
            ],
            "modules": [
                {"mid": m.mid, "label": m.label, "level": int(round(m.level)), "charge_left": m.state["charge_left"]}
                for m in model.modules_in(sector)
            ],
            "storms": self._storms_in_sight(),
            "closed_roads": sorted(n for n in model.graph.neighbors(sector) if model.road_closed(sector, n)),
        }

    def _storms_in_sight(self) -> list[dict[str, Any]]:
        """Las tormentas sobre el sector del robot y sus vecinos, o sobre los extremos de su camino: una tormenta es
        grande y se ve desde el sector de al lado. Se ve que está, no cuánto le queda.
        """
        model = self._require_model()
        player = model.player
        places = set(player.road) if player.road else {player.sector, *model.graph.neighbors(player.sector)}
        return [{"sid": t.sid, "label": t.label, "sector": t.sector}
                for t in sorted(model.storms.values(), key=lambda t: t.sid) if t.sector in places]

    def _observe(self, feedback: str) -> str:
        self._perception = self.perceive()
        return render_observation(self._perception, self.objective, feedback)

    def _infos(self, feedback: str, valid: bool, ticks: int) -> dict[str, Any]:
        model = self._require_model()
        return {
            "admissible_commands": [] if self.done else self.admissible_commands(),
            "command_notes": {} if self.done else self.command_notes(),
            "objective": self.objective,
            "manual": None if self.manual is None else {k: self.manual[k] for k in ("text", "show", "consult")},
            "perception": self._perception,
            "feedback": feedback,
            "valid": valid,
            "ticks": ticks,
            "tick": model.tick,
            "status": self.status,
        }

    # ------------------------------------------------------------------ log del estado verdadero

    def _open_log(self) -> None:
        self.close()
        if self.truth_log_path is not None:
            self.truth_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.truth_log_path.open("w", encoding="utf-8")

    def _log(self, record: dict[str, Any]) -> None:
        if self._log_file is not None:
            self._log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._log_file.flush()

    def _record_tick(self) -> None:
        model = self._require_model()
        record = {**model.snapshot(), "decision": self.decision, "action": self._current_action}
        if self.delivers:
            record["item"] = {"name": self.item, "holder": self.holder}
        self.truth.append(record)
        self._log(record)

    def _require_model(self) -> ColonyModel:
        if self.model is None:
            raise RuntimeError("Llama a reset() antes de usar el entorno.")
        return self.model
