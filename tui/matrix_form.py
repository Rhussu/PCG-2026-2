"""Pestaña Matriz: desafíos × niveles × seeds × modelos × agentes × modos. Exporta el JSON de `main.py matrix`
y lanza la matriz creando su carpeta y reanudándola en segundo plano.
"""
from __future__ import annotations

import os
from datetime import datetime

from textual.app import ComposeResult
from textual.widgets import Checkbox, Input, Label, Select, SelectionList

from agente.factory import get_available_agents
from agente.prompts import COMMAND_MODES
from experiments.engine import REPRESENTATION_MODES
from experiments.launcher import launch_matrix
from experiments.matrix import MatrixRunner, expand_runs, validate_matrix_config
from experiments.validation import LEVEL_RANGES
from tui.fields import CONFIGS_DIR, format_int_list, ollama_models, parse_int_list
from tui.forms import ConfigForm, row, section

DEFAULT_LEVELS = {"tw-treasure_hunter": "5, 15, 25", "tw-coin_collector": "5, 15, 25"}


def _short(challenge: str) -> str:
    return challenge.removeprefix("tw-")


class MatrixForm(ConfigForm):
    kind = "matrix"

    def compose_fields(self) -> ComposeResult:
        yield section("Mundos")
        for challenge in LEVEL_RANGES:
            name = _short(challenge)
            yield Checkbox(name, True, id=f"m-use-{name}")
            low, high = LEVEL_RANGES[challenge]
            yield row(f"Niveles ({low}–{high})", Input(DEFAULT_LEVELS.get(challenge, "1"), id=f"m-levels-{name}"))
        yield row("Seeds", Input("1-10", placeholder="p. ej. 1-10, 15", id="m-seeds"))
        yield Checkbox("only_last_action", True, id="m-only_last_action")

        yield section("Condiciones")
        yield Label("Modelos (espacio para marcar; vienen de Ollama)", classes="sublabel")
        yield SelectionList[str](id="m-models", classes="choices")
        yield row("Otros modelos", Input("", placeholder="separados por coma", id="m-extra_models"))
        agents = [(a["id"], a["id"], True) for a in get_available_agents()]
        yield Label("Agentes", classes="sublabel")
        yield SelectionList[str](*agents, id="m-agents", classes="choices")
        modes = [(m, m, m == "admissible") for m in COMMAND_MODES]
        yield Label("Modos de comandos", classes="sublabel")
        yield SelectionList[str](*modes, id="m-command_modes", classes="choices")
        yield row("Pasos máx.", Input("50", type="integer", id="m-max_steps"))
        yield row("Sondeo cada", Input("10", type="integer", placeholder="0 = sin sondeos", id="m-probe_every"))
        reps = [(r, r) for r in REPRESENTATION_MODES]
        yield row("Representación", Select(reps, value="summary", allow_blank=False, id="m-representation"))

        yield section("Parámetros del agente (comunes a todas las corridas)")
        yield from self.compose_agent_params()

    def on_mount(self) -> None:
        super().on_mount()
        self.run_worker(self._load_models, thread=True, exclusive=True)

    def _load_models(self) -> None:
        models = ollama_models(self.defaults.llm_base_url)
        # Los modelos de la matriz son los pcg-* (ver ollama/); los de embeddings no juegan
        llms = [m for m in models if "bge" not in m and "embed" not in m]
        self.app.call_from_thread(self._add_models, [m for m in llms if m.startswith("pcg-")] or llms, [])

    def _add_models(self, models: list[str], selected: list[str]) -> None:
        widget = self.query_one("#m-models", SelectionList)
        present = {widget.get_option_at_index(i).value for i in range(widget.option_count)}
        for model in models:
            if model not in present:
                widget.add_option((model, model, model in selected))
                present.add(model)
        for model in selected:
            widget.select(model)
        self.on_change()

    def apply_rules(self) -> None:
        for challenge in LEVEL_RANGES:
            name = _short(challenge)
            self.query_one(f"#m-levels-{name}", Input).disabled = not self._checked(f"m-use-{name}")

    def read_config(self) -> tuple[dict, list[str]]:
        errors: list[str] = []
        challenges: dict[str, list[int]] = {}
        for challenge in LEVEL_RANGES:
            name = _short(challenge)
            if self._checked(f"m-use-{name}"):
                try:
                    challenges[challenge] = parse_int_list(self._text(f"m-levels-{name}"))
                except ValueError:
                    errors.append(f"Niveles de '{name}': usa enteros o rangos (p. ej. 5, 15, 20-25).")
        try:
            seeds = parse_int_list(self._text("m-seeds"))
        except ValueError:
            errors.append("Seeds: usa enteros o rangos (p. ej. 1-10, 15).")
            seeds = []
        extra = [m.strip() for m in self._text("m-extra_models").split(",") if m.strip()]
        models = list(self.query_one("#m-models", SelectionList).selected)
        models += [m for m in extra if m not in models]
        matrix = {
            "challenges": challenges,
            "seeds": seeds,
            "models": models,
            "agents": list(self.query_one("#m-agents", SelectionList).selected),
            "command_modes": list(self.query_one("#m-command_modes", SelectionList).selected),
            "max_steps": self._int("m-max_steps", errors),
            "probe_every": self._int("m-probe_every", errors),
            "representation": self._select("m-representation"),
        }
        cfg = {
            "matrix": matrix,
            "world_config": {"only_last_action": self._checked("m-only_last_action")},
            "agent_config": self.read_agent_params(errors),
        }
        return cfg, errors

    def validate(self, cfg: dict) -> list[str]:
        try:
            validate_matrix_config(cfg)
        except ValueError as exc:
            return [line.removeprefix("- ") for line in str(exc).splitlines()[1:]] or [str(exc)]
        return []

    def summary(self) -> str:
        cfg, _ = self.read_config()
        runs = expand_runs(cfg)
        return f"✓ Configuración válida: {len(runs)} corridas de una partida."

    def load_config(self, data: dict) -> None:
        matrix = data.get("matrix")
        if not isinstance(matrix, dict):
            raise ValueError("no es una configuración de matriz (falta 'matrix')")
        challenges = matrix.get("challenges", {})
        for challenge in LEVEL_RANGES:
            name = _short(challenge)
            self._set(f"m-use-{name}", challenge in challenges)
            if challenge in challenges:
                self._set(f"m-levels-{name}", format_int_list(challenges[challenge]))
        self._set("m-seeds", format_int_list(matrix.get("seeds", [])))
        self._set("m-only_last_action", data.get("world_config", {}).get("only_last_action", False))
        self.query_one("#m-models", SelectionList).deselect_all()
        self._add_models(matrix.get("models", []), matrix.get("models", []))
        self._set("m-extra_models", "")
        for list_id, key in (("m-agents", "agents"), ("m-command_modes", "command_modes")):
            widget = self.query_one(f"#{list_id}", SelectionList)
            widget.deselect_all()
            for value in matrix.get(key, []):
                widget.select(value)
        for key in ("max_steps", "probe_every", "representation"):
            if key in matrix:
                self._set(f"m-{key}", matrix[key])
        self.load_agent_params(data.get("agent_config", {}))

    def default_export_path(self) -> str:
        return os.path.join(CONFIGS_DIR, f"matrix_{datetime.now():%Y%m%d_%H%M}.json")

    def launch(self, cfg: dict) -> dict:
        runner = MatrixRunner.create(cfg)
        return launch_matrix(runner.matrix_dir)
