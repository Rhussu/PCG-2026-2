"""Reporte HTML de una sesión suelta (`test_session_*.json`): resumen y configuración, radares con la media de la
sesión y cada partida, métricas con media e IC 95%, y la lista de partidas, más una página por partida.
"""
from __future__ import annotations

import json
import os
from html import escape

from experiments.engine import format_session_timestamp
from experiments.stats import METRICS, describe, game_metrics
from reports.comparison import COMPARISON_CSS, comparison_section
from reports.html import fmt, kv_list, metric_label, page, pct, tile
from reports.matrix_page import AGENT_LABELS, MODE_LABELS
from reports.radar import axes_spec, metric_ranges, radar_values
from reports.run_page import format_metric, render_iteration_page, run_info

COMPARISON_NOTE = ("Azul = media de las partidas completas de la sesión; gris = cada partida. Los costos van del más "
                   "barato (borde) al más caro (centro) entre las partidas de la sesión.")


def session_report_dir(session_path: str, session: dict) -> str:
    """Carpeta del reporte junto al JSON: `report_<session_id>/`."""
    session_id = session.get("session_id") or os.path.splitext(os.path.basename(session_path))[0].removeprefix(
        "test_session_")
    return os.path.join(os.path.dirname(os.path.abspath(session_path)), f"report_{session_id}")


def iteration_label(it: dict, index: int) -> str:
    return f"Partida {it.get('iteration', index + 1)}"


def session_stats(games: list[dict]) -> dict:
    """Media, desviación e IC 95% por bootstrap de cada métrica sobre las partidas (formato de `stats.py`)."""
    stats = {}
    for metric in METRICS:
        values = [g[metric] for g in games if g[metric] is not None]
        if values:
            stats[metric] = describe(values)
    return stats


def radar_data(session: dict, metrics: list[dict | None], mean_stats: dict, max_steps: int | None) -> dict:
    """Series de la sesión: la media (resaltada) y cada partida completa como línea de contexto en gris."""
    games = [(i, it, m) for i, (it, m) in enumerate(zip(session["iterations"], metrics)) if m is not None]
    per_game = [{"metrics": {k: {"mean": v, "ci_low": None, "ci_high": None, "n": 1}
                             for k, v in m.items() if v is not None}} for _, _, m in games]
    mean_group = {"metrics": mean_stats}
    ranges = metric_ranges([mean_group] + per_game)
    series = [{"name": "Media de la sesión", "scope": "all", "tags": {"game": "mean"}, "color": "var(--s1)",
               "dash": False, "marker": "circle", "thin": False, "n_games": len(games),
               "radar": radar_values(mean_group, ranges, max_steps)}]
    for (i, it, _), group in zip(games, per_game):
        series.append({"name": iteration_label(it, i), "scope": "all", "tags": {"game": str(i)},
                       "color": "var(--muted)", "dash": False, "marker": "circle", "thin": True, "n_games": 1,
                       "radar": radar_values(group, ranges, max_steps)})
    return {
        "axes": axes_spec(),
        "series": series,
        "scopes": [{"value": "all", "label": "Sesión"}],
        "filters": [{"name": "game", "legend": "Series",
                     "options": [{"value": "mean", "label": "Media", "checked": True}]
                     + [{"value": str(i), "label": iteration_label(it, i), "checked": True} for i, it, _ in games]}],
    }


def stats_table(stats: dict) -> str:
    rows = []
    for metric in METRICS:
        s = stats.get(metric)
        if s is None:
            rows.append(f'<tr><td>{escape(metric_label(metric))}</td><td class="num">0</td>'
                        '<td class="num">—</td><td class="num">—</td><td class="num">—</td></tr>')
            continue
        ci = "—" if s["ci_low"] is None else f"{format_metric(metric, s['ci_low'])} – {format_metric(metric, s['ci_high'])}"
        std = "—" if s["std"] is None else format_metric(metric, s["std"])
        rows.append(f'<tr><td>{escape(metric_label(metric))}</td><td class="num">{s["n"]}</td>'
                    f'<td class="num">{escape(format_metric(metric, s["mean"]))}</td><td class="num">{escape(std)}</td>'
                    f'<td class="num">{escape(ci)}</td></tr>')
    header = ('<tr><th>Métrica</th><th class="num">n</th><th class="num">Media</th><th class="num">Desv. est.</th>'
              '<th class="num">IC 95%</th></tr>')
    return f'<div class="card scroll"><table>{header}{"".join(rows)}</table></div>'


def games_table(session: dict, metrics: list[dict | None]) -> str:
    header = ('<tr><th>Partida</th><th>Seed</th><th>Estado</th><th class="num">Pasos</th><th class="num">Salas</th>'
              '<th class="num">Sondeos</th><th class="num">Tokens de prompt</th><th class="num">Latencia (s)</th>'
              '<th class="num">Duración (s)</th><th></th></tr>')
    rows = []
    for i, (it, m) in enumerate(zip(session["iterations"], metrics)):
        latency = m["decision_latency_ms"] / 1000 if m and m["decision_latency_ms"] is not None else None
        rows.append(
            f'<tr><td>{escape(iteration_label(it, i))}</td><td>{it.get("game_seed", "—")}</td>'
            f'<td>{escape(str(it.get("status", "?")))}{"" if it.get("complete", True) else " (incompleta)"}</td>'
            f'<td class="num">{it["steps"]} / {it["max_steps"]}</td>'
            f'<td class="num">{it["rooms_discovered"]} / {it.get("total_rooms", "?")}</td>'
            f'<td class="num">{pct(m["probe_mean"]) if m else "—"}</td>'
            f'<td class="num">{fmt(m["prompt_tokens"]) if m and m["prompt_tokens_per_decision"] is not None else "—"}</td>'
            f'<td class="num">{fmt(latency, 1)}</td><td class="num">{fmt(it.get("duration"), 0)}</td>'
            f'<td><a href="it{i + 1}.html">ver partida</a></td></tr>'
        )
    return f'<div class="card scroll"><table>{header}{"".join(rows)}</table></div>'


def config_section(session: dict) -> str:
    blocks = [("Mundo", session.get("world_config") or {}), ("Test", session.get("test_config") or {}),
              ("Agente (configuración efectiva)", session.get("agent_effective_config") or session.get("agent_config") or {})]
    return '<div class="grid">' + "".join(
        f'<div class="card"><h3>{escape(title)}</h3>{kv_list(values)}</div>' for title, values in blocks
    ) + "</div>"


def write_session_report(session_path: str) -> str:
    """Escribe `report_<session_id>/index.html` y `it<k>.html` junto al JSON; retorna la ruta del índice."""
    with open(session_path, encoding="utf-8") as f:
        session = json.load(f)
    iterations = session.get("iterations") or []
    if any("metrics" not in it for it in iterations):
        raise ValueError(f"{session_path} tiene el formato antiguo (anterior a la Fase 3, sin métricas por partida); "
                         "no se puede reportar.")
    out_dir = session_report_dir(session_path, session)
    os.makedirs(out_dir, exist_ok=True)

    # Las métricas de partidas incompletas no entran en la estadística (igual que en el resumen de la sesión)
    metrics = [game_metrics({"iterations": [it]}) if it.get("complete", True) else None for it in iterations]
    complete = [m for m in metrics if m is not None]
    stats = session_stats(complete)
    max_steps = session.get("test_config", {}).get("max_steps") or (iterations[0]["max_steps"] if iterations else None)

    for i in range(len(iterations)):
        with open(os.path.join(out_dir, f"it{i + 1}.html"), "w", encoding="utf-8") as f:
            f.write(render_iteration_page(session, i, back_href="index.html"))

    info = run_info(session)
    session_id = session.get("session_id", os.path.basename(out_dir).removeprefix("report_"))
    world = (info["challenge"] or "?").removeprefix("tw-") + (f" L{info['level']}" if info["level"] is not None else "")
    won = stats.get("won")
    steps = stats.get("steps")
    tiles = "".join([
        tile("Agente", AGENT_LABELS.get(info["agent_type"], info["agent"] or "?"), info["agent"] or ""),
        tile("Modelo", info["model"] or "sin LLM"),
        tile("Modo de comandos", MODE_LABELS.get(info["command_mode"], info["command_mode"] or "—")),
        tile("Mundo", world, f"seed base {session.get('base_seed', '—')} · "
                             f"{(session.get('test_config') or {}).get('variation_mode', '?')}"),
        tile("Partidas completas", f"{len(complete)} / {len(iterations)}"),
        tile("Victorias", pct(won["mean"]) if won else "—"),
        tile("Pasos promedio", fmt(steps["mean"], 1) if steps else "—"),
        tile("Duración total", f"{fmt(sum(it.get('duration') or 0 for it in iterations), 0)} s"),
    ])
    comparison = '<p class="meta">Sin partidas completas.</p>'
    if complete:
        comparison = comparison_section(radar_data(session, metrics, stats, max_steps), COMPARISON_NOTE)
    body = (
        f"<h1>Sesión {escape(session_id)}</h1>"
        f'<p class="meta">{escape(format_session_timestamp(session.get("timestamp", "")))} · '
        f'estado: {escape(str(session.get("status", "?")))}</p>'
        f'<div class="tiles">{tiles}</div>'
        f"<h2>Configuración</h2>{config_section(session)}"
        f"<h2>Perfil</h2>{comparison}"
        f"<h2>Métricas de la sesión</h2>{stats_table(stats)}"
        f"<h2>Partidas</h2>{games_table(session, metrics)}"
    )
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page(f"Sesión {session_id}", body, COMPARISON_CSS))
    return path
