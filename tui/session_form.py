"""Pestaña Sesión: mundo (desafío, custom o archivo), agente y test. Exporta el esquema JSON de `main.py -c`."""
from __future__ import annotations

import os

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.suggester import SuggestFromList
from textual.widgets import Checkbox, Input, RadioButton, RadioSet, Select

from agente.factory import get_available_agents
from agente.prompts import COMMAND_MODES
from experiments.engine import (
    REPRESENTATION_MODES,
    new_session_id,
    normalize_test_configuration,
    save_test_configuration,
)
from experiments.launcher import LAUNCHES_DIR, launch_session
from experiments.validation import (
    LEVEL_RANGES,
    THEMES,
    quest_breadth_max,
    validate_test_config,
)
from tui.fields import CONFIGS_DIR, game_files
from tui.forms import ConfigForm, row, section

MODES = ("challenge", "custom", "file")
# Campos del mundo custom: (clave, etiqueta, valor por defecto); los mismos defaults que la GUI
CUSTOM_INTS = (
    ("nb_rooms", "Salas", 4),
    ("nb_objects", "Objetos", 4),
    ("quest_length", "Largo de la misión", 3),
    ("quest_breadth", "Amplitud (subquests)", 1),
    ("nb_parallel_quests", "Misiones paralelas", 1),
)
CUSTOM_FLAGS = (
    ("subquests", False),
    ("independent_chains", False),
    ("include_adj", False),
    ("blend_descriptions", False),
    ("blend_instructions", False),
    ("only_last_action", False),
    ("entity_numbering", False),
)


class SessionForm(ConfigForm):
    kind = "session"

    def compose_fields(self) -> ComposeResult:
        yield section("Mundo")
        with RadioSet(id="w-mode"):
            yield RadioButton("Desafío", value=True, id="mode-challenge")
            yield RadioButton("Custom", id="mode-custom")
            yield RadioButton("Archivo", id="mode-file")
        with Vertical(id="world-challenge"):
            challenges = [(c.removeprefix("tw-"), c) for c in LEVEL_RANGES]
            yield row("Desafío", Select(challenges, value="tw-treasure_hunter", allow_blank=False, id="w-challenge_type"))
            yield row("Nivel", Input("15", type="integer", id="w-level"))
            yield row("Seed", Input("40", type="integer", placeholder="vacía = aleatoria", id="w-seed"))
            yield Checkbox("only_last_action", True, id="w-only_last_action")
        with Vertical(id="world-custom"):
            for key, label, default in CUSTOM_INTS:
                yield row(label, Input(str(default), type="integer", id=f"c-{key}"))
            yield row("Tema", Select([(t, t) for t in THEMES], value="house", allow_blank=False, id="c-theme"))
            for key, default in CUSTOM_FLAGS:
                yield Checkbox(key, default, id=f"c-{key}")
            yield row("Seed", Input("42", type="integer", placeholder="vacía = aleatoria", id="c-seed"))
        with Vertical(id="world-file"):
            games = game_files()
            yield row("Archivo .z8", Input(games[0] if games else "", suggester=SuggestFromList(games), id="f-file_path"))

        yield section("Agente")
        agents = [(f"{a['id']} · {a['name']}", a["id"]) for a in get_available_agents()]
        yield row("Agente", Select(agents, value="classic_memory", allow_blank=False, id="a-agent_type"))
        with Vertical(id="agent-llm"):
            yield row("Modelo", Input(self.defaults.llm_model, id="a-llm_model"))
            modes = [(m, m) for m in COMMAND_MODES]
            yield row("Modo de comandos", Select(modes, value=self.defaults.command_mode, allow_blank=False, id="a-command_mode"))
            yield from self.compose_agent_params()

        yield section("Test")
        yield row("Partidas", Input("5", type="integer", id="t-num_iterations"))
        yield row("Pasos máx.", Input("50", type="integer", id="t-max_steps"))
        yield row("Sondeo cada", Input("10", type="integer", placeholder="0 = sin sondeos", id="t-probe_every"))
        variations = [("mismo mundo", "same_world"), ("seed distinta por partida", "distinct_seeds")]
        yield row("Variación", Select(variations, value="same_world", allow_blank=False, id="t-variation_mode"))
        yield row("Delay por paso (ms)", Input("0", type="integer", id="t-step_delay_ms"))
        reps = [(r, r) for r in REPRESENTATION_MODES]
        yield row("Representación", Select(reps, value="summary", allow_blank=False, id="t-representation"))

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self._suggest_models, thread=True, exclusive=True)

    def _suggest_models(self) -> None:
        from tui.fields import ollama_models

        models = ollama_models(self.defaults.llm_base_url)
        if models:
            self.app.call_from_thread(
                setattr, self.query_one("#a-llm_model", Input), "suggester", SuggestFromList(models, case_sensitive=False)
            )

    # ---- Reglas en vivo (las del panel de la GUI) ----

    def _mode(self) -> str:
        pressed = self.query_one("#w-mode", RadioSet).pressed_button
        return pressed.id.removeprefix("mode-") if pressed else "challenge"

    def apply_rules(self) -> None:
        mode = self._mode()
        for m in MODES:
            self._show(f"world-{m}", m == mode)
        agent = self._select("a-agent_type")
        self._show("agent-llm", agent != "random")
        self._show("row-classic_history_window", agent == "classic_memory")
        self._show("agent-rag", agent == "rag_memory")
        self._show("agent-abm", agent == "abm_memory")

        # Ramificar subquests requiere al menos 3 pasos; amplitud > 1 obliga subquests
        breadth = self.query_one("#c-quest_breadth", Input)
        try:
            breadth_max = quest_breadth_max(int(self._text("c-quest_length")))
        except ValueError:
            breadth_max = None
        breadth.disabled = breadth_max == 1
        if breadth_max == 1 and breadth.value != "1":
            breadth.value = "1"
        subquests = self.query_one("#c-subquests", Checkbox)
        forced = breadth.value.isdigit() and int(breadth.value) > 1
        subquests.disabled = forced
        if forced and not subquests.value:
            subquests.value = True
        # Si solo se describe la última acción no hay instrucciones que fusionar
        blend = self.query_one("#c-blend_instructions", Checkbox)
        blend.disabled = self._checked("c-only_last_action")
        if blend.disabled and blend.value:
            blend.value = False
        # Con un archivo no hay seed que variar
        variation = self.query_one("#t-variation_mode", Select)
        variation.disabled = mode == "file"
        if mode == "file" and variation.value != "same_world":
            variation.value = "same_world"

    # ---- Config ----

    def read_config(self) -> tuple[dict, list[str]]:
        errors: list[str] = []
        mode = self._mode()
        if mode == "challenge":
            world = {
                "challenge_type": self._select("w-challenge_type"),
                "level": self._int("w-level", errors),
                "seed": self._int("w-seed", errors, optional=True),
                "only_last_action": self._checked("w-only_last_action"),
            }
        elif mode == "custom":
            world = {key: self._int(f"c-{key}", errors) for key, _, _ in CUSTOM_INTS}
            world.update({key: self._checked(f"c-{key}") for key, _ in CUSTOM_FLAGS})
            world["theme"] = self._select("c-theme")
            world["seed"] = self._int("c-seed", errors, optional=True)
        else:
            world = {"file_path": self._text("f-file_path")}

        agent_type = self._select("a-agent_type")
        agent_config: dict = {}
        if agent_type != "random":
            agent_config = {
                "llm_model": self._text("a-llm_model"),
                "command_mode": self._select("a-command_mode"),
                **self.read_agent_params(errors),
            }
        cfg = {
            "version": "1.0",
            "mode": mode,
            "world_config": world,
            "test_config": {
                "num_iterations": self._int("t-num_iterations", errors),
                "variation_mode": self._select("t-variation_mode"),
                "step_delay_ms": self._int("t-step_delay_ms", errors),
                "probe_every": self._int("t-probe_every", errors),
                "representation": self._select("t-representation"),
            },
            "max_steps": self._int("t-max_steps", errors),
            "agent_type": agent_type,
            "agent_config": agent_config,
        }
        return cfg, errors

    def validate(self, cfg: dict) -> list[str]:
        return validate_test_config(cfg)

    def summary(self) -> str:
        cfg, _ = self.read_config()
        test = cfg["test_config"]
        return f"✓ Configuración válida: {test['num_iterations']} partida(s) de hasta {cfg['max_steps']} pasos."

    def load_config(self, data: dict) -> None:
        cfg = normalize_test_configuration(data)
        mode = cfg.get("mode", "custom")
        if mode not in MODES:
            raise ValueError(f"modo desconocido '{mode}'")
        self.query_one(f"#mode-{mode}", RadioButton).value = True
        world = cfg.get("world_config", {})
        prefix = {"challenge": "w", "custom": "c", "file": "f"}[mode]
        for key, value in world.items():
            if self.query(f"#{prefix}-{key}"):
                self._set(f"{prefix}-{key}", value)
        if mode in ("challenge", "custom") and "seed" in world:
            self._set(f"{prefix}-seed", world["seed"])

        self._set("a-agent_type", cfg["agent_type"])
        agent_config = cfg.get("agent_config", {})
        for key in ("llm_model", "command_mode"):
            if key in agent_config:
                self._set(f"a-{key}", agent_config[key])
        self.load_agent_params(agent_config)

        test = cfg.get("test_config", {})
        for key in ("num_iterations", "variation_mode", "step_delay_ms", "probe_every", "representation"):
            if key in test:
                self._set(f"t-{key}", test[key])
        if "max_steps" in cfg:
            self._set("t-max_steps", cfg["max_steps"])

    def default_export_path(self) -> str:
        cfg, _ = self.read_config()
        world = cfg["world_config"]
        world_name = world.get("challenge_type", cfg["mode"]).removeprefix("tw-")
        return os.path.join(CONFIGS_DIR, f"config_{world_name}_{cfg['agent_type']}.json")

    def launch(self, cfg: dict) -> dict:
        # Copia de la config tal como se lanzó, junto al log
        os.makedirs(LAUNCHES_DIR, exist_ok=True)
        config_path = save_test_configuration(cfg, os.path.join(LAUNCHES_DIR, f"config_{new_session_id()}.json"))
        label = f"{cfg['agent_type']} · {cfg['mode']}"
        return launch_session(config_path, label=label)
