"""Pestaña Corridas: sesiones y matrices de test_results/ con su avance, la cola del log de las lanzadas en
segundo plano y acciones para detener, reanudar o generar el reporte HTML.
"""
from __future__ import annotations

import os

from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Label, Log

from experiments import launcher

REFRESH_SECONDS = 2.0
STATUS_STYLE = {
    "completado": "green",
    "en_curso": "cyan",
    "iniciando": "cyan",
    "cancelado": "yellow",
    "incompleta": "yellow",
    "interrumpido": "red",
    "error": "red",
}


def _progress(row: dict) -> str:
    total = row["total"]
    return f"{row['done']}/{total}" if total else str(row["done"])


def _process(row: dict) -> str:
    if row["alive"] is None:
        return "—"
    return "[cyan]vivo[/]" if row["alive"] else "terminado"


class RunsView(Vertical):
    def compose(self) -> ComposeResult:
        table = DataTable(id="runs-table", cursor_type="row", zebra_stripes=True)
        table.add_columns("Tipo", "Id", "Estado", "Avance", "Victorias", "Proceso", "Inicio", "Detalle")
        yield table
        yield Label("", id="runs-selected")
        with Horizontal(classes="buttons"):
            yield Button("Detener", variant="error", id="runs-stop")
            yield Button("Reanudar matriz", id="runs-resume")
            yield Button("Reporte HTML", variant="primary", id="runs-report")
            yield Button("Refrescar", id="runs-refresh")
        yield Log(id="runs-log", highlight=False)

    def on_mount(self) -> None:
        self.rows: dict[str, dict] = {}
        self._log_text = ""
        self.refresh_runs()
        self.set_interval(REFRESH_SECONDS, self.refresh_runs)

    def selected(self) -> dict | None:
        table = self.query_one("#runs-table", DataTable)
        if not table.row_count:
            return None
        key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        return self.rows.get(key)

    def refresh_runs(self) -> None:
        table = self.query_one("#runs-table", DataTable)
        previous = self.selected()
        old_keys = list(self.rows)
        self.rows = {row["path"]: row for row in launcher.list_runs()}
        cells = {path: self._cells(row) for path, row in self.rows.items()}
        if list(cells) == old_keys:
            # Mismas filas: se actualizan solo las celdas, sin perder el scroll ni el cursor
            for path, values in cells.items():
                for column, value in zip(table.columns, values):
                    if table.get_cell(path, column) != value:
                        table.update_cell(path, column, value)
        else:
            table.clear()
            for path, values in cells.items():
                table.add_row(*values, key=path)
            if previous and previous["path"] in self.rows:
                table.move_cursor(row=table.get_row_index(previous["path"]))
        self._update_selected()

    @staticmethod
    def _cells(row: dict) -> tuple[str, ...]:
        style = STATUS_STYLE.get(row["status"], "")
        return (
            "matriz" if row["kind"] == "matrix" else "sesión",
            row["name"],
            f"[{style}]{row['status']}[/]" if style else row["status"],
            _progress(row),
            "" if row["wins"] is None else str(row["wins"]),
            _process(row),
            row["started"][:16].replace("T", " "),
            row["detail"],
        )

    def on_data_table_row_highlighted(self) -> None:
        self._update_selected()

    def _update_selected(self) -> None:
        row = self.selected()
        log = self.query_one("#runs-log", Log)
        if row is None:
            self.query_one("#runs-selected", Label).update("No hay corridas en test_results/.")
            self._set_buttons(None)
            return
        self.query_one("#runs-selected", Label).update(os.path.relpath(row["path"]))
        self._set_buttons(row)
        entry = row["launch"]
        text = launcher.tail(entry["log"], 200) if entry else "(sin log: esta corrida no se lanzó desde la TUI ni con -b)"
        if text != self._log_text:
            self._log_text = text
            log.clear()
            log.write(text)

    def _set_buttons(self, row: dict | None) -> None:
        alive = bool(row and row["alive"])
        self.query_one("#runs-stop", Button).disabled = not alive
        resumable = bool(row and row["kind"] == "matrix" and not alive and row["status"] != "completado")
        self.query_one("#runs-resume", Button).disabled = not resumable
        has_results = bool(row and os.path.exists(row["path"]) and row["status"] != "iniciando")
        self.query_one("#runs-report", Button).disabled = not has_results

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        row = self.selected()
        if event.button.id == "runs-refresh" or row is None:
            self.refresh_runs()
        elif event.button.id == "runs-stop":
            if launcher.stop(row["launch"]):
                self.app.notify("Señal enviada: guarda lo jugado y termina como 'cancelado'.")
        elif event.button.id == "runs-resume":
            entry = launcher.launch_matrix(row["path"])
            self.app.notify(f"Matriz reanudada con PID {entry['pid']}.")
            self.refresh_runs()
        elif event.button.id == "runs-report":
            self.app.notify("Generando el reporte…")
            self._write_report(row)

    @work(thread=True, exclusive=True)
    def _write_report(self, row: dict) -> None:
        try:
            if row["kind"] == "matrix":
                from reports.matrix_page import write_matrix_report

                index = write_matrix_report(row["path"])
            else:
                from reports.session_page import write_session_report

                index = write_session_report(row["path"])
        except Exception as exc:
            self.app.call_from_thread(self.app.notify, f"No se pudo generar el reporte: {exc}", severity="error")
            return
        report_dir = os.path.relpath(os.path.dirname(index))
        message = (f"Reporte en {os.path.relpath(index)}\n"
                   f"Para verlo: python -m http.server 8000 -d {report_dir} y ssh -L 8000:localhost:8000")
        self.app.call_from_thread(self.app.notify, message, timeout=20)
