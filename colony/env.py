"""`ColonyEnv`: la colonia como entorno de texto con API tipo gym.

    env = ColonyEnv("intercept", 2)                     # un nivel de Colonia Ares (worlds/ares/intercept_L2.yaml)
    env = ColonyEnv(world="worlds/mi_colonia.yaml")     # o cualquier mundo escrito en un archivo
    obs, infos = env.reset(seed=7)
    obs, reward, done, infos = env.step("go to road to workshop")

Cada acción cuesta ticks y el mundo avanza mientras tanto. El robot no conoce el mapa: lo descubre al percibir las
salidas de cada sector. Se mueve un pasillo a la vez (decisión del usuario, 2-dic):
- Desde un sector, `go to road to X` lo sube al camino hacia un sector vecino X (ENTER_TICKS horas).
- Desde el camino, `go to X` o `go to <de donde vino>` lo baja en ese extremo: el resto del pasillo (1 h, o 2 h si
  el pasillo cruza una esclusa). El total por pasillo es su costo (2 h, o 3 h con esclusa).
- `wait <hours>` espera las horas que se le indiquen (1 a MAX_WAIT) y se corta si llega un robot a su sector.

`infos["perception"]` es lo que dice la observación, en forma estructurada; solo lo leen las memorias que se cargan
solas (`reads_perception`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx

from colony.config import ares_levels, ares_world, build_world, load_world
from colony.manual import build_manual
from colony.manual import settings as manual_settings
from colony.missions import PART, RECHARGE_TICKS, Mission, get_mission
from colony.text import render_observation
from colony.world import ColonyModel, WorldSpec, format_clock

MAX_WAIT = 24
WAIT_COMMAND = "wait <hours>"  # El único comando de espera de la lista: el agente escribe las horas ("wait 5")
ENTER_TICKS = 1  # Subir al camino; bajar en un extremo cuesta el resto del pasillo
GIVE_TICKS = 1

_GO_ROAD = re.compile(r"^go to (?:the )?road to (?:the )?(.+)$")
_GO = re.compile(r"^go to (?:the )?(.+)$")
_WAIT = re.compile(r"^wait (\d+)(?: ?h| hours?)?$")
_RECHARGE = re.compile(r"^recharge (?:the )?(.+)$")
_GIVE = re.compile(r"^give (?:the )?(?:spare )?part to (\w+)$")
_NOTE = re.compile(r"\s*\([^()]*\)$")  # La nota de la lista, "go to road to antenna (1 h, ...)", no es parte del comando


class ColonyEnv:
    def __init__(self, mission: str = "intercept", level: int = 2, seed: int = 0, horizon: int | None = None,
                 truth_log: str | Path | None = None, world: str | Path | None = None) -> None:
        """Con `world` (un archivo de `worlds/`), la misión y el nivel salen del archivo; sin él, se juega el nivel
        `level` de la misión `mission` en Colonia Ares.
        """
        self.world_path = Path(world) if world else None
        self.mission_id = mission
        self.level = int(level)
        self.seed = int(seed)
        if self.world_path is not None:
            config = load_world(self.world_path)
            self.mission_id, self.level = config["mission"]["type"], int(config.get("level", 0))
        self.horizon_override = horizon
        self.truth_log_path = Path(truth_log) if truth_log else None
        self._log_file = None
        self.mission: Mission = get_mission(self.mission_id)
        self.spec: WorldSpec | None = None
        self.model: ColonyModel | None = None
        self.flags: dict[str, Any] = {}
        self.status: str | None = None
        self.decision = 0
        self.truth: list[dict[str, Any]] = []
        self._current_action: str | None = None
        # Mapa descubierto: sectores visitados y pasillos vistos con su costo (las salidas de cada sector visitado)
        self.visited: set[str] = set()
        self.known_edges: dict[frozenset[str], int] = {}

    # ------------------------------------------------------------------ API tipo gym

    def reset(self, seed: int | None = None, mission: str | None = None,
              level: int | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        if mission is not None or level is not None:
            self.world_path = None  # Otra misión o nivel: de Colonia Ares
        if mission is not None:
            self.mission_id = mission
        if level is not None:
            self.level = int(level)
        config = load_world(self._world_file())
        self.mission_id, self.level = config["mission"]["type"], int(config.get("level", self.level))
        self.mission = get_mission(self.mission_id)
        self.spec = build_world(config, self.seed)
        manual = manual_settings(config)
        self.manual: dict[str, Any] | None = None if manual is None else {
            **manual, "text": build_manual(self.spec, manual["contents"])}
        self.model = ColonyModel(self.spec, seed=self.seed)
        self.horizon = int(self.horizon_override or self.spec.horizon)
        self.objective = self.mission.objective(self.spec, self.horizon)
        self.flags = {}
        self.status = None
        self.decision = 0
        self.truth = []
        self._current_action = None
        self.visited = set()
        self.known_edges = {}
        self._discover(self.model.player.sector)
        self._open_log()
        self._log({"event": "reset", "mission": self.mission_id, "level": self.level, "seed": self.seed,
                   "horizon": self.horizon, "rules": self.spec.rules_dict()})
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
        if self.status == "won":
            feedback += " MISSION ACCOMPLISHED."
        elif self.status == "lost":
            feedback += " MISSION FAILED."
        reward = 1.0 if self.status == "won" else 0.0
        return self._observe(feedback), reward, self.done, self._infos(feedback, valid=valid, ticks=ticks)

    @property
    def done(self) -> bool:
        return self.status is not None

    @property
    def won(self) -> bool:
        return self.status == "won"

    @property
    def lost(self) -> bool:
        return self.status == "lost"

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _world_file(self) -> Path:
        if self.world_path is not None:
            return self.world_path
        get_mission(self.mission_id)
        path = ares_world(self.mission_id, self.level)
        if not path.exists():
            raise ValueError(f"La misión '{self.mission_id}' no tiene nivel {self.level} "
                             f"(niveles: {', '.join(map(str, ares_levels(self.mission_id)))}).")
        return path

    @property
    def item(self) -> str:
        """Lo que hay que entregar en intercept."""
        return self.spec.mission.get("item", PART) if self.spec else PART

    @property
    def target(self) -> str | None:
        """El robot que hay que interceptar (None si la misión no es intercept)."""
        return self.spec.mission.get("target") if self.spec else None

    def oracle_rules(self) -> dict[str, Any]:
        """Las reglas verdaderas del mundo (copias), sin su estado: lo que recibe la sim con reglas oráculo. `focus`
        son las entidades que nombra el objetivo de la misión (las demás no aparecen en su resumen hasta verlas).
        """
        assert self.spec is not None
        rules = self.spec.rules()
        rules["known_map"] = bool(self.manual and "map" in self.manual["contents"])  # El manual trae el mapa
        rules["focus"] = {
            "robots": [self.target] if "give" in self.mission.actions else [],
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
        """El mapa que conoce el robot (pasillos vistos, peso = horas). Lo usan las políticas fijas y la viz."""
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
        """Nota de cada comando que la tiene (horas, esclusa y si el destino está sin explorar)."""
        return {command: note for command, note in self._command_list() if note}

    def _command_list(self) -> list[tuple[str, str]]:
        model = self._require_model()
        player = model.player
        commands: list[tuple[str, str]] = []

        def unexplored(sector: str) -> str:
            return "" if sector in self.visited else ", unexplored"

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
            commands += [(f"recharge {m.mid}", "") for m in model.modules_in(player.sector)]
        if "give" in self.mission.actions and self.item in player.carrying:
            commands += [(f"give part to {r.rid}", "") for r in model.robots_in(player.sector)]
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
            waited, arrived = self._advance(hours, interrupt_on_arrival=True)
            if arrived:
                names = ", ".join(model.robots[rid].label for rid in arrived)
                return f"You waited {waited} h; the wait was interrupted because {names} arrived.", True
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

        if (match := _GIVE.match(command)) and "give" in self.mission.actions:
            robot = model.robots.get(match.group(1).upper())
            if robot is None or robot.sector != player.sector or self.item not in player.carrying:
                return self._invalid(command)
            if robot.rid != self.target:
                self._advance(GIVE_TICKS)
                return f"{robot.label} does not need the {self.item} ({GIVE_TICKS} h).", True
            player.carrying.remove(self.item)
            self.flags["delivered"] = True
            self.status = "won"
            self._advance(GIVE_TICKS)
            return f"You gave the {self.item} to {robot.label} ({GIVE_TICKS} h).", True

        return self._invalid(command)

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

    def _advance(self, ticks: int, interrupt_on_arrival: bool = False) -> tuple[int, list[str]]:
        """Avanza el mundo hasta `ticks` ticks. Se corta si la misión termina o, con `interrupt_on_arrival`, si llega
        un robot al sector del jugador.
        """
        model = self._require_model()
        sector = model.player.sector
        for elapsed in range(1, ticks + 1):
            before = {r.rid for r in model.robots_in(sector)}
            model.step()
            self._record_tick()
            if self.status is None:
                self.status = self.mission.status(model, self.horizon, self.flags)
            if self.status is not None:
                return elapsed, []
            if interrupt_on_arrival:
                arrived = sorted({r.rid for r in model.robots_in(sector)} - before)
                if arrived:
                    return elapsed, arrived
        return ticks, []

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
                    "storms": self._storms_in_sight({start, end}), "closed_roads": []}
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
                {"rid": r.rid, "label": r.label, "kind": r.kind, "activity": v.activity, "ticks_left": v.ticks_left}
                for r in sorted(model.robots_in(sector), key=lambda r: r.rid) for v in [r.view]
            ],
            "modules": [
                {"mid": m.mid, "label": m.label, "level": int(round(m.level)), "charge_left": m.state["charge_left"]}
                for m in model.modules_in(sector)
            ],
            "storms": self._storms_in_sight({sector, *model.graph.neighbors(sector)}),
            "closed_roads": sorted(n for n in model.graph.neighbors(sector) if model.road_closed(sector, n)),
        }

    def _storms_in_sight(self, places: set[str]) -> list[dict[str, Any]]:
        """Las tormentas sobre `places` (el sector del robot y sus vecinos, o los extremos de su camino): una tormenta
        es grande y se ve desde el sector de al lado.
        """
        model = self._require_model()
        return [
            {"sid": t.sid, "label": t.label, "sector": v.sector, "activity": v.activity, "ticks_left": v.ticks_left}
            for t in sorted(model.storms.values(), key=lambda t: t.sid) for v in [t.view] if v.sector in places
        ]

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
            "won": self.won,
            "lost": self.lost,
            "score": int(self.won),
            "max_score": 1,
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
        self.truth.append(record)
        self._log(record)

    def _require_model(self) -> ColonyModel:
        if self.model is None:
            raise RuntimeError("Llama a reset() antes de usar el entorno.")
        return self.model
