"""Base común de los formularios de la TUI: filas etiquetadas, lectura tipada de los campos, parámetros del
agente compartidos por la sesión y la matriz, y revalidación en vivo ante cualquier cambio.
"""
from __future__ import annotations

import json
import os
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, Checkbox, Input, Label, Select, SelectionList, Static

from agente.config import AgentConfig
from experiments.engine import save_test_configuration
from tui.screens import ExportScreen, LoadScreen


def row(label: str, widget: Widget, row_id: str | None = None) -> Horizontal:
    return Horizontal(Label(label, classes="label"), widget, classes="row", id=row_id)


def section(title: str) -> Label:
    return Label(title, classes="section")


class ConfigForm(VerticalScroll):
    """Formulario que arma un JSON de configuración. Las subclases definen `kind`, `compose_fields`,
    `read_config` (retorna la config y los errores de lectura), `validate`, `load_config` y `launch`.
    """

    kind = "session"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.defaults = AgentConfig()
        # Mientras se carga un JSON no se revalida en cada campo
        self._loading = False

    def compose(self) -> ComposeResult:
        yield from self.compose_fields()
        yield Static("", id="errors", classes="errors")
        with Horizontal(classes="buttons"):
            yield Button("Cargar JSON", id="load")
            yield Button("Exportar JSON", id="export")
            yield Button("Lanzar ▶", variant="success", id="launch")

    def compose_fields(self) -> ComposeResult:
        raise NotImplementedError

    def on_mount(self) -> None:
        # Campos de una línea: el formulario completo cabe en una terminal por SSH
        for widget in self.query("Input, Select, Checkbox, RadioSet"):
            widget.compact = True
        self.on_change()

    # ---- Lectura y escritura de campos ----

    def _text(self, field_id: str) -> str:
        return self.query_one(f"#{field_id}", Input).value.strip()

    def _int(self, field_id: str, errors: list[str], optional: bool = False) -> int | None:
        text = self._text(field_id)
        if not text and optional:
            return None
        try:
            return int(text)
        except ValueError:
            errors.append(f"'{field_id.split('-', 1)[1]}' debe ser un entero.")
            return None

    def _float(self, field_id: str, errors: list[str]) -> float | None:
        try:
            return float(self._text(field_id))
        except ValueError:
            errors.append(f"'{field_id.split('-', 1)[1]}' debe ser un número.")
            return None

    def _checked(self, field_id: str) -> bool:
        return self.query_one(f"#{field_id}", Checkbox).value

    def _select(self, field_id: str) -> Any:
        return self.query_one(f"#{field_id}", Select).value

    def _set(self, field_id: str, value: Any) -> None:
        """Escribe un valor en el widget que corresponda (los None dejan el campo vacío)."""
        widget = self.query_one(f"#{field_id}")
        if isinstance(widget, Input):
            widget.value = "" if value is None else str(value)
        elif isinstance(widget, Checkbox):
            widget.value = bool(value)
        elif isinstance(widget, Select):
            if value is not None:
                widget.value = value

    def _show(self, widget_id: str, visible: bool) -> None:
        self.query_one(f"#{widget_id}").display = visible

    # ---- Parámetros del agente compartidos con la matriz ----

    def compose_agent_params(self) -> ComposeResult:
        d = self.defaults
        yield row("Temperatura", Input(str(d.temperature), type="number", id="a-temperature"))
        yield row("top_p", Input(str(d.top_p), type="number", id="a-top_p"))
        yield row("Tokens máx.", Input(str(d.max_tokens), type="integer", id="a-max_tokens"))
        yield row("URL del LLM", Input(d.llm_base_url, id="a-llm_base_url"))
        yield row("Ventana (clásico)", Input(str(d.classic_history_window), type="integer", id="a-classic_history_window"),
                  row_id="row-classic_history_window")
        with Vertical(id="agent-rag"):
            yield row("RAG top-k", Input(str(d.rag_top_k), type="integer", id="a-rag_top_k"))
            yield row("RAG turnos recientes", Input(str(d.rag_recent_window), type="integer", id="a-rag_recent_window"))
            yield row("Modelo de embeddings", Input(d.embedding_model, id="a-embedding_model"))
            yield row("URL de embeddings", Input(d.embedding_base_url, id="a-embedding_base_url"))
        with Vertical(id="agent-abm"):
            yield row("ABM turnos recientes", Input(str(d.abm_recent_window), type="integer", id="a-abm_recent_window"))
            yield row("ABM rondas por turno", Input(str(d.abm_max_tool_rounds), type="integer", id="a-abm_max_tool_rounds"))

    def read_agent_params(self, errors: list[str]) -> dict:
        return {
            "llm_base_url": self._text("a-llm_base_url"),
            "embedding_base_url": self._text("a-embedding_base_url"),
            "embedding_model": self._text("a-embedding_model"),
            "temperature": self._float("a-temperature", errors),
            "top_p": self._float("a-top_p", errors),
            "max_tokens": self._int("a-max_tokens", errors),
            "classic_history_window": self._int("a-classic_history_window", errors),
            "rag_top_k": self._int("a-rag_top_k", errors),
            "rag_recent_window": self._int("a-rag_recent_window", errors),
            "abm_recent_window": self._int("a-abm_recent_window", errors),
            "abm_max_tool_rounds": self._int("a-abm_max_tool_rounds", errors),
        }

    def load_agent_params(self, agent_config: dict) -> None:
        for key in ("llm_base_url", "embedding_base_url", "embedding_model", "temperature", "top_p", "max_tokens",
                    "classic_history_window", "rag_top_k", "rag_recent_window", "abm_recent_window",
                    "abm_max_tool_rounds"):
            if key in agent_config:
                self._set(f"a-{key}", agent_config[key])

    # ---- Revalidación ----

    def on_input_changed(self) -> None:
        self.on_change()

    def on_checkbox_changed(self) -> None:
        self.on_change()

    def on_select_changed(self) -> None:
        self.on_change()

    def on_radio_set_changed(self) -> None:
        self.on_change()

    def on_selection_list_selected_changed(self, event: SelectionList.SelectedChanged) -> None:
        self.on_change()

    def apply_rules(self) -> None:
        """Reglas de interacción entre campos (visibilidad, campos bloqueados). Por defecto ninguna."""

    def on_change(self) -> None:
        if self._loading or not self.is_mounted:
            return
        self.apply_rules()
        errors = self.current_errors()
        status = self.query_one("#errors", Static)
        status.set_class(bool(errors), "has-errors")
        status.update("\n".join(f"⚠ {e}" for e in errors) if errors else self.summary())
        self.query_one("#launch", Button).disabled = bool(errors)

    def current_errors(self) -> list[str]:
        cfg, errors = self.read_config()
        return errors or self.validate(cfg)

    def summary(self) -> str:
        return "✓ Configuración válida"

    # ---- Acciones ----

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "load":
            self.app.push_screen(LoadScreen(self.kind), self._load_file)
        elif event.button.id == "export":
            self._export()
        elif event.button.id == "launch":
            self._launch()
        else:
            return
        event.stop()

    def _load_file(self, path: str | None) -> None:
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self._loading = True
            try:
                self.load_config(data)
            finally:
                self._loading = False
        except Exception as exc:
            self.app.notify(f"No se pudo cargar {path}: {exc}", severity="error")
            return
        # Las Select y RadioSet avisan sus cambios después: se revalida cuando ya se aplicaron
        self.call_after_refresh(self.on_change)
        self.app.notify(f"Cargado {path}")

    def _export(self) -> None:
        cfg, errors = self.read_config()
        errors = errors or self.validate(cfg)
        if errors:
            self.app.notify("Corrige los errores antes de exportar.", severity="error")
            return

        def save(path: str | None) -> None:
            if path:
                saved = save_test_configuration(cfg, path)
                self.app.notify(f"Guardado en {os.path.relpath(saved)}")

        self.app.push_screen(ExportScreen(self.default_export_path()), save)

    def _launch(self) -> None:
        cfg, errors = self.read_config()
        errors = errors or self.validate(cfg)
        if errors:
            self.app.notify("Corrige los errores antes de lanzar.", severity="error")
            return
        try:
            entry = self.launch(cfg)
        except Exception as exc:
            self.app.notify(f"No se pudo lanzar: {exc}", severity="error")
            return
        self.app.notify(f"Lanzado con PID {entry['pid']}: {os.path.relpath(entry['target'])}")
        self.app.show_runs()

    # ---- Para las subclases ----

    def read_config(self) -> tuple[dict, list[str]]:
        raise NotImplementedError

    def validate(self, cfg: dict) -> list[str]:
        raise NotImplementedError

    def load_config(self, data: dict) -> None:
        raise NotImplementedError

    def default_export_path(self) -> str:
        raise NotImplementedError

    def launch(self, cfg: dict) -> dict:
        raise NotImplementedError

