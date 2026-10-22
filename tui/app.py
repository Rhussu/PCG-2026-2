"""Aplicación Textual con tres pestañas: Sesión, Matriz y Corridas. Funciona por SSH sin X11."""
from __future__ import annotations

from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, TabbedContent, TabPane

from tui.matrix_form import MatrixForm
from tui.runs_view import RunsView
from tui.session_form import SessionForm


class PCGApp(App):
    TITLE = "PCG · TextWorld"
    SUB_TITLE = "Configurar, lanzar y seguir experimentos"
    CSS_PATH = "app.tcss"
    BINDINGS = [
        ("f1", "show_tab('sesion')", "Sesión"),
        ("f2", "show_tab('matriz')", "Matriz"),
        ("f3", "show_tab('corridas')", "Corridas"),
        ("ctrl+q", "quit", "Salir"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="sesion"):
            with TabPane("Sesión", id="sesion"):
                yield SessionForm(id="session-form")
            with TabPane("Matriz", id="matriz"):
                yield MatrixForm(id="matrix-form")
            with TabPane("Corridas", id="corridas"):
                yield RunsView(id="runs-view")
        yield Footer()

    def action_show_tab(self, tab: str) -> None:
        self.query_one(TabbedContent).active = tab

    def show_runs(self) -> None:
        self.query_one(RunsView).refresh_runs()
        self.action_show_tab("corridas")


def run() -> int:
    PCGApp().run()
    return 0
