"""Diálogos modales de la TUI: cargar un JSON de configuración y exportarlo a un archivo."""
from __future__ import annotations

import os

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList

from tui.fields import config_files


class LoadScreen(ModalScreen[str | None]):
    """Elige un JSON de test_configs/ o escribe otra ruta. Retorna la ruta o None."""

    BINDINGS = [("escape", "dismiss(None)", "Cancelar")]

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.files = config_files(kind)

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Cargar configuración", classes="dialog-title")
            yield OptionList(*self.files, id="load-files")
            yield Input(placeholder="o escribe otra ruta y presiona Enter", id="load-path")
            with Horizontal(classes="buttons"):
                yield Button("Cargar", variant="primary", id="load-ok")
                yield Button("Cancelar", id="load-cancel")
            yield Label("", id="load-error", classes="error")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self.files[event.option_index])

    def on_input_submitted(self) -> None:
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "load-ok":
            self._submit()
        else:
            self.dismiss(None)

    def _submit(self) -> None:
        path = self.query_one("#load-path", Input).value.strip()
        if not path:
            highlighted = self.query_one("#load-files", OptionList).highlighted
            if highlighted is not None:
                self.dismiss(self.files[highlighted])
            return
        if not os.path.isfile(path):
            self.query_one("#load-error", Label).update(f"No existe: {path}")
            return
        self.dismiss(path)


class ExportScreen(ModalScreen[str | None]):
    """Pide la ruta donde guardar el JSON; si ya existe, hay que confirmar con un segundo Guardar."""

    BINDINGS = [("escape", "dismiss(None)", "Cancelar")]

    def __init__(self, default_path: str) -> None:
        super().__init__()
        self.default_path = default_path
        self._confirmed_path: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Exportar configuración", classes="dialog-title")
            yield Input(self.default_path, id="export-path")
            with Horizontal(classes="buttons"):
                yield Button("Guardar", variant="primary", id="export-ok")
                yield Button("Cancelar", id="export-cancel")
            yield Label("", id="export-error", classes="error")

    def on_input_submitted(self) -> None:
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "export-ok":
            self._submit()
        else:
            self.dismiss(None)

    def _submit(self) -> None:
        path = self.query_one("#export-path", Input).value.strip()
        if not path.endswith(".json"):
            self.query_one("#export-error", Label).update("La ruta debe terminar en .json")
            return
        if os.path.exists(path) and self._confirmed_path != path:
            self._confirmed_path = path
            self.query_one("#export-error", Label).update("Ya existe: presiona Guardar otra vez para sobrescribirlo.")
            return
        self.dismiss(path)
