"""Reporte HTML de una matriz: índice con los dos radares (mapa y modelo) que el usuario elige qué comparar, las
tablas con media e IC 95% y la lista de partidas, más una página por partida en `runs/`.
"""
from __future__ import annotations

import json
import os
from html import escape

from experiments.matrix import MANIFEST_NAME
from experiments.stats import compute_stats, game_metrics
from reports.html import fmt, page, pct, tile
from reports.comparison import COMPARISON_CSS, comparison_section
from reports.radar import axes_spec, metric_ranges, radar_values
from reports.run_page import render_iteration_page

REPORT_DIR = "report"

AGENT_LABELS = {"random": "Random", "classic_memory": "Clásico", "rag_memory": "RAG", "abm_memory": "ABM"}
MODE_LABELS = {"admissible": "lista", "free_guided": "libre guiado"}
# Color por agente (la comparación central), trazo por modo y marcador por modelo: así el color sigue a la
# memoria aunque cambie la selección. Random es la referencia y va en gris.
AGENT_COLORS = {"random": "var(--muted)", "classic_memory": "var(--s1)", "rag_memory": "var(--s2)",
                "abm_memory": "var(--s3)"}
EXTRA_COLORS = ["var(--s4)", "var(--s5)", "var(--s7)", "var(--s8)"]
MARKERS = ["circle", "square", "triangle", "diamond", "triangle-down", "cross"]


def scope_label(challenge: str, level: int) -> str:
    return f"{challenge.removeprefix('tw-')} L{level}"


def series_name(model: str | None, agent: str, mode: str) -> str:
    return f"{AGENT_LABELS.get(agent, agent)} · {MODE_LABELS.get(mode, mode)} · {model or 'sin LLM'}"


def radar_data(stats: dict, max_steps: int | None, agent_order: list[str]) -> dict:
    """Series, alcances y filtros que el JS de `reports/comparison.py` usa para los radares de la matriz."""
    ranges = metric_ranges(stats["cells"] + stats["aggregates"])
    models = sorted({g["model"] for g in stats["aggregates"] if g["model"] is not None})
    agents = [a for a in agent_order if any(g["agent"] == a for g in stats["aggregates"])]
    modes = sorted({g["command_mode"] for g in stats["aggregates"]})
    extra = iter(EXTRA_COLORS)
    colors = {a: AGENT_COLORS.get(a) or next(extra, "var(--s6)") for a in agents}
    markers = {m: MARKERS[i % len(MARKERS)] for i, m in enumerate(models)}
    series = []
    for scope_key, groups in (("all", stats["aggregates"]), ("cell", stats["cells"])):
        for g in groups:
            model, agent, mode = g["model"], g["agent"], g["command_mode"]
            series.append({
                "name": series_name(model, agent, mode),
                "scope": "all" if scope_key == "all" else scope_label(g["challenge"], g["level"]),
                # Random no tiene modelo: entra siempre como referencia si su agente está marcado
                "tags": {"model": model, "agent": agent, "mode": mode},
                "color": colors[agent], "dash": mode == "free_guided", "marker": markers.get(model, "circle"),
                "thin": False, "n_games": g["n_games"], "radar": radar_values(g, ranges, max_steps),
            })
    cells = sorted({s["scope"] for s in series if s["scope"] != "all"})
    return {
        "axes": axes_spec(),
        "series": series,
        "scopes": [{"value": "all", "label": "Agregado (todos los desafíos y niveles)"}]
                  + [{"value": c, "label": c} for c in cells],
        # Por defecto: el primer modelo, todos los agentes y el modo con lista
        "filters": [
            {"name": "model", "legend": "Modelos",
             "options": [{"value": m, "label": m, "checked": i == 0} for i, m in enumerate(models)]},
            {"name": "agent", "legend": "Agentes",
             "options": [{"value": a, "label": AGENT_LABELS.get(a, a), "checked": True} for a in agents]},
            {"name": "mode", "legend": "Modo de comandos",
             "options": [{"value": m, "label": MODE_LABELS.get(m, m), "checked": m == "admissible" or len(modes) == 1}
                         for m in modes]},
        ],
    }


COMPARISON_NOTE = ("Color = agente, trazo punteado = modo libre guiado, marcador = modelo. Los costos van del más barato "
                   "(borde) al más caro (centro) de toda la matriz.")


def runs_table(rows: list[dict]) -> str:
    header = ("<tr><th>Modelo</th><th>Agente</th><th>Modo</th><th>Desafío</th><th>Seed</th><th>Estado</th>"
              '<th>Resultado</th><th class="num">Pasos</th><th class="num">Sondeos</th><th class="num">Salas</th>'
              "<th></th></tr>")
    body = []
    for r in rows:
        run, m = r["run"], r.get("metrics")
        if m:
            result = "Victoria" if m["won"] else ("Derrota" if m["lost"] else "Límite")
            cells = (f'<td>{result}</td><td class="num">{fmt(m["steps"])}</td>'
                     f'<td class="num">{pct(m["probe_mean"])}</td><td class="num">{pct(m["rooms_ratio"])}</td>'
                     f'<td><a href="runs/{escape(run["run_id"])}.html">ver partida</a></td>')
        else:
            cells = f'<td colspan="5" class="meta">{escape(run.get("error") or "")}</td>'
        body.append(
            f'<tr><td>{escape(run["model"] or "—")}</td><td>{escape(AGENT_LABELS.get(run["agent"], run["agent"]))}</td>'
            f'<td>{escape(MODE_LABELS.get(run["command_mode"], run["command_mode"]))}</td>'
            f'<td>{escape(scope_label(run["challenge"], run["level"]))}</td><td>{run["seed"]}</td>'
            f'<td>{escape(run["status"])}</td>{cells}</tr>'
        )
    return f'<div class="card scroll"><table>{header}{"".join(body)}</table></div>'


def write_matrix_report(matrix_dir: str) -> str:
    """Escribe `<matrix_dir>/report/index.html` y una página por partida completada; retorna la ruta del índice."""
    with open(os.path.join(matrix_dir, MANIFEST_NAME), encoding="utf-8") as f:
        manifest = json.load(f)
    config = manifest["config"]["matrix"]
    out_dir = os.path.join(matrix_dir, REPORT_DIR)
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)

    rows = []
    for run in manifest["runs"]:
        row: dict = {"run": run}
        if run["status"] == "completado":
            with open(os.path.join(matrix_dir, f"{run['run_id']}.json"), encoding="utf-8") as f:
                session = json.load(f)
            row["metrics"] = game_metrics(session)
            with open(os.path.join(out_dir, "runs", f"{run['run_id']}.html"), "w", encoding="utf-8") as f:
                f.write(render_iteration_page(session, 0, back_href="../index.html"))
        rows.append(row)

    stats = compute_stats(matrix_dir)
    data = radar_data(stats, config.get("max_steps"), list(config["agents"]))
    status = ", ".join(f"{k}: {v}" for k, v in sorted(stats["runs_by_status"].items()))
    challenges = "; ".join(f"{c.removeprefix('tw-')} {levels}" for c, levels in config["challenges"].items())
    tiles = "".join([
        tile("Partidas usadas", f"{stats['runs_used']} / {stats['runs_total']}",
             "matriz completa" if stats["complete"] else "matriz incompleta"),
        tile("Modelos", str(len(config.get("models", [])))),
        tile("Agentes", ", ".join(AGENT_LABELS.get(a, a) for a in config["agents"])),
        tile("Modos", ", ".join(MODE_LABELS.get(m, m) for m in config["command_modes"])),
        tile("Pasos máximos", str(config["max_steps"]), f"sondeo cada {config.get('probe_every', '?')} pasos"),
    ])
    body = (
        f"<h1>Matriz {escape(manifest['matrix_id'])}</h1>"
        f'<p class="meta">Desafíos: {escape(challenges)} · seeds {escape(str(config["seeds"]))} · '
        f'estado de las corridas: {escape(status)}</p>'
        f'<div class="tiles">{tiles}</div>'
        f"<h2>Comparación</h2>{comparison_section(data, COMPARISON_NOTE)}"
        f"<h2>Partidas</h2>{runs_table(rows)}"
    )
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page(f"Matriz {manifest['matrix_id']}", body, COMPARISON_CSS))
    return path
