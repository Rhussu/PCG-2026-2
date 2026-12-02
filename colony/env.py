"""`ColonyEnv`: la colonia como entorno de texto con API tipo gym.

    obs, infos = env.reset(seed=7, mission="intercept", level=2)
    obs, reward, done, infos = env.step("go to workshop")

Cada acción cuesta ticks y el mundo avanza mientras tanto. El robot solo percibe su sector al terminar la acción
(en tránsito no ve nada). `infos["perception"]` es lo mismo que dice la observación, en forma estructurada: solo
lo lee la simulación con reglas oráculo.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from colony.missions import PART, RECHARGE_TICKS, Mission, get_mission
from colony.text import render_observation
from colony.world import ColonyModel, WorldSpec, format_clock

WAIT_OPTIONS = (1, 2, 3, 4, 6, 8, 12)  # Las que aparecen en la lista; 'wait N' acepta cualquier N entre 1 y 24
MAX_WAIT = 24
GIVE_TICKS = 1

_GO = re.compile(r"^go to (.+)$")
_WAIT = re.compile(r"^wait (\d+)(?: ?h| hours?)?$")
_RECHARGE = re.compile(r"^recharge (.+)$")
_GIVE = re.compile(r"^give (?:the )?(?:spare )?part to (\w+)$")


class ColonyEnv:
    def __init__(self, mission: str = "intercept", level: int = 2, seed: int = 0, horizon: int | None = None,
                 truth_log: str | Path | None = None) -> None:
        self.mission_id = mission
        self.level = int(level)
        self.seed = int(seed)
        self.horizon_override = horizon
        self.truth_log_path = Path(truth_log) if truth_log else None
        self._log_file = None
        self.mission: Mission = get_mission(mission)
        self.spec: WorldSpec | None = None
        self.model: ColonyModel | None = None
        self.flags: dict[str, Any] = {}
        self.status: str | None = None
        self.decision = 0
        self.truth: list[dict[str, Any]] = []
        self._current_action: str | None = None

    # ------------------------------------------------------------------ API tipo gym

    def reset(self, seed: int | None = None, mission: str | None = None,
              level: int | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        if mission is not None:
            self.mission_id = mission
        if level is not None:
            self.level = int(level)
        self.mission = get_mission(self.mission_id)
        if self.level not in self.mission.levels:
            raise ValueError(f"La misión '{self.mission_id}' no tiene nivel {self.level} "
                             f"(niveles: {', '.join(map(str, self.mission.levels))}).")
        self.spec = self.mission.build(self.seed, self.level)
        self.model = ColonyModel(self.spec, seed=self.seed)
        self.horizon = int(self.horizon_override or self.mission.horizon)
        self.objective = self.mission.objective(self.spec, self.horizon)
        self.flags = {}
        self.status = None
        self.decision = 0
        self.truth = []
        self._current_action = None
        self._open_log()
        self._log({"event": "reset", "mission": self.mission_id, "level": self.level, "seed": self.seed,
                   "horizon": self.horizon, "rules": self.spec.rules_dict()})
        self._record_tick()
        feedback = "The mission starts."
        return self._observe(feedback), self._infos(feedback, valid=True, ticks=0)

    def step(self, command: str) -> tuple[str, float, bool, dict[str, Any]]:
        if self.model is None:
            raise RuntimeError("Llama a reset() antes de step().")
        if self.done:
            raise RuntimeError("La partida ya terminó.")
        self.decision += 1
        command = " ".join((command or "").strip().lower().rstrip(".").split())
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

    def oracle_rules(self) -> dict[str, Any]:
        """Las reglas verdaderas del mundo (copias), sin su estado: lo que recibe la sim con reglas oráculo."""
        assert self.spec is not None
        return self.spec.rules()

    # ------------------------------------------------------------------ comandos

    def admissible_commands(self) -> list[str]:
        model = self._require_model()
        player = model.player
        commands = [f"go to {n}" for n in sorted(model.graph.neighbors(player.sector))]
        commands += [f"wait {n}" for n in WAIT_OPTIONS]
        if "recharge" in self.mission.actions:
            commands += [f"recharge {m.mid}" for m in model.modules_in(player.sector)]
        if "give" in self.mission.actions and PART in player.carrying:
            commands += [f"give part to {r.rid}" for r in model.robots_in(player.sector)]
        return commands

    def _execute(self, command: str) -> tuple[str, bool]:
        model = self._require_model()
        player = model.player
        if match := _GO.match(command):
            target = match.group(1)
            if target not in model.graph or not model.graph.has_edge(player.sector, target):
                return self._invalid(command)
            cost = int(model.graph.edges[player.sector, target]["cost"])
            player.transit_to = target
            self._advance(cost)
            model.move_player(target)
            return f"You went to the {target} ({cost} h).", True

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
            module = model.modules.get(match.group(1))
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
            if robot is None or robot.sector != player.sector or PART not in player.carrying:
                return self._invalid(command)
            if robot.rid != "M2":
                self._advance(GIVE_TICKS)
                return f"{robot.label} does not need the spare part ({GIVE_TICKS} h).", True
            player.carrying.remove(PART)
            self.flags["delivered"] = True
            self.status = "won"
            self._advance(GIVE_TICKS)
            return f"You gave the spare part to {robot.label} ({GIVE_TICKS} h).", True

        return self._invalid(command)

    @staticmethod
    def _invalid(command: str) -> tuple[str, bool]:
        return f"Nothing happens: '{command}' is not a valid command here (no time passed).", False

    def _advance(self, ticks: int, interrupt_on_arrival: bool = False) -> tuple[int, list[str]]:
        """Avanza el mundo hasta `ticks` ticks. Se corta si la misión termina o, al esperar, si llega un robot."""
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
        """Lo que el robot ve ahora: su sector, salidas, robots y módulos ahí, y lo que lleva."""
        model = self._require_model()
        player = model.player
        sector = player.sector
        return {
            "tick": model.tick,
            "clock": format_clock(model.spec.start_hour, model.tick),
            "daylight": model.daylight,
            "sector": sector,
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
            "carrying": list(player.carrying),
        }

    def _observe(self, feedback: str) -> str:
        self._perception = self.perceive()
        return render_observation(self._perception, self.objective, feedback)

    def _infos(self, feedback: str, valid: bool, ticks: int) -> dict[str, Any]:
        model = self._require_model()
        return {
            "admissible_commands": [] if self.done else self.admissible_commands(),
            "objective": self.objective,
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
