"""Página HTML de una partida: resumen, mapa con el recorrido, gráficos por paso, métricas, transcript con las
trazas y los sondeos en el paso donde ocurrieron.
"""
from __future__ import annotations

from collections import defaultdict
from html import escape

from experiments.metrics import LOOP_VISITS_THRESHOLD, is_rejection
from experiments.stats import METRICS, game_metrics
from reports.html import badge, fmt, kv_list, metric_label, page, pct, tile
from reports.svg import bar_chart, line_chart, map_svg

# Métricas que son fracciones (se muestran como porcentaje)
FRACTION_METRICS = {
    "won", "lost", "score_norm", "rooms_ratio", "probe_mean", "probe_final", "probe_where_is", "probe_direction",
    "probe_inventory", "loop_flag", "repeated_action_rate", "outside_admissible_rate", "env_rejection_rate",
    "tool_call_rate", "exact_match_rate", "truncated_rate", "probe_tool_call_rate",
}

PROBE_TYPE_LABELS = {"where_is": "Dónde está", "direction": "Dirección", "inventory": "Inventario"}

# Campos de la traza en el orden en que se muestran
TRACE_FIELDS = (
    "tool_called", "tool_args", "proposed_command", "command", "parse_status", "finish_reason", "prompt_tokens",
    "completion_tokens", "tokens_estimated", "reasoning_chars", "llm_latency_ms", "decision_latency_ms", "content",
)


def run_info(session: dict) -> dict:
    """Qué se jugó: agente, modelo, modo de comandos y mundo (de la metadata de la matriz si existe)."""
    run = (session.get("metadata") or {}).get("run") or {}
    effective = session.get("agent_effective_config") or session.get("agent_config") or {}
    world = session.get("world_config") or {}
    return {
        "agent": session.get("agent_name") or session.get("agent_type"),
        "agent_type": session.get("agent_type"),
        "model": run.get("model") or (effective.get("llm_model") if session.get("agent_type") != "random" else None),
        "command_mode": run.get("command_mode") or effective.get("command_mode"),
        "challenge": run.get("challenge") or world.get("challenge_type") or session.get("mode"),
        "level": run.get("level") or world.get("level"),
        "run_id": run.get("run_id"),
    }


def format_metric(key: str, value: float | None) -> str:
    return pct(value) if key in FRACTION_METRICS else fmt(value)


def _decision_traces(it: dict) -> list[dict]:
    return [e["trace"] for e in it.get("transcript", []) if e.get("role") == "user" and e.get("trace")]


def step_charts(it: dict) -> str:
    """Gráficos por paso desde las trazas (agentes LLM) y sondeos por corte."""
    traces = _decision_traces(it)
    cards = []
    if traces:
        cards.append(("Tokens de prompt por paso",
                      line_chart([("prompt", [(t["step"], t.get("prompt_tokens")) for t in traces])])))
        cards.append(("Tokens de salida por paso",
                      line_chart([("salida", [(t["step"], t.get("completion_tokens")) for t in traces])])))
        cards.append(("Latencia por decisión (s)",
                      line_chart([("latencia", [(t["step"], (t.get("decision_latency_ms") or 0) / 1000) for t in traces])],
                                 y_format=lambda v: fmt(v, 1))))
        cards.append(("Razonamiento por paso (caracteres)",
                      line_chart([("razonamiento", [(t["step"], t.get("reasoning_chars")) for t in traces])])))
    probes = it.get("probes") or []
    if probes:
        by_step: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for p in probes:
            by_step[p["step"]][p["type"]].append(p["score"])
            by_step[p["step"]]["_all"].append(p["score"])
        steps = sorted(by_step)
        series = [("Media", [(s, sum(by_step[s]["_all"]) / len(by_step[s]["_all"])) for s in steps])]
        for kind, label in PROBE_TYPE_LABELS.items():
            pts = [(s, sum(v) / len(v) if (v := by_step[s].get(kind)) else None) for s in steps]
            if any(y is not None for _, y in pts):
                series.append((label, pts))
        cards.append(("Sondeos por corte (puntaje)", line_chart(series, y_max=1, y_format=lambda v: pct(v))))
    if not cards:
        return '<p class="meta">Sin trazas: este agente no usa un LLM.</p>'
    return '<div class="grid">' + "".join(f'<div class="card"><h3>{escape(t)}</h3>{c}</div>' for t, c in cards) + "</div>"


def map_section(it: dict) -> str:
    loops = it["metrics"]["loops"]
    visits = loops["room_visits"]
    threshold = loops.get("loop_threshold", LOOP_VISITS_THRESHOLD)
    items = sorted(visits.items(), key=lambda kv: (-kv[1], kv[0]))
    repeated = loops.get("most_repeated_action")
    note = ""
    if repeated:
        note = (f'<p class="meta">Acción más repetida: <b>{escape(repeated["action"])}</b> en '
                f'{escape(repeated["room"])} ({repeated["count"]} veces).</p>')
    return (
        '<div class="grid">'
        f'<div class="card"><h3>Mapa final y recorrido</h3><div class="scroll">'
        f'{map_svg(it.get("map_snapshot") or {}, it.get("room_trajectory") or [], visits, threshold)}</div>'
        '<p class="meta">Azul: recorrido del agente (más grueso = más cruces). Punteado: sala no visitada. '
        'Cuadrado: puerta (relleno = cerrada). Punto verde: sala inicial; borde grueso: sala final.</p></div>'
        f'<div class="card"><h3>Visitas por sala</h3>{bar_chart(items, {r for r, v in visits.items() if v >= threshold})}'
        f'<p class="meta">En rojo, las salas con bucle (≥ {threshold} visitas).</p>{note}</div>'
        "</div>"
    )


def metrics_table(metrics: dict) -> str:
    rows = "".join(
        f'<tr><td>{escape(metric_label(k))}</td><td class="num">{escape(format_metric(k, metrics.get(k)))}</td></tr>'
        for k in METRICS
    )
    return f'<div class="card scroll"><table><tr><th>Métrica</th><th class="num">Valor</th></tr>{rows}</table></div>'


def action_badges(entry: dict, result: str | None) -> str:
    trace = entry.get("trace") or {}
    badges = []
    if not entry.get("in_admissible", True):
        badges.append(badge("fuera de la lista", "critical"))
    if result is not None and is_rejection(result):
        badges.append(badge("rechazada por el entorno", "serious"))
    if trace and not trace.get("tool_called"):
        badges.append(badge("sin tool call", "warning"))
    if trace.get("parse_status") == "fuzzy":
        badges.append(badge("calce aproximado", "warning"))
    elif trace.get("parse_status") == "unmatched":
        badges.append(badge("sin calce", "serious"))
    if trace.get("finish_reason") == "length":
        badges.append(badge("respuesta cortada", "critical"))
    return "".join(badges)


def probe_block(step: int, probes: list[dict]) -> str:
    mean = sum(p["score"] for p in probes) / len(probes)
    items = []
    for p in probes:
        cls = "ok" if p["score"] >= 1 else "bad"
        no_tool = "" if (p.get("trace") or {}).get("tool_called", True) else badge("sin tool call", "warning")
        items.append(
            f'<li>{escape(PROBE_TYPE_LABELS.get(p["type"], p["type"]))}: {escape(p["question"])}<br>'
            f'esperado <b>{escape(str(p["expected"]))}</b> · respondió <b class="{cls}">{escape(str(p["answer"]))}</b> '
            f'· puntaje {fmt(p["score"])}{no_tool}</li>'
        )
    return (f'<div class="probe" id="sondeo-{step}"><b>Sondeo tras el paso {step}</b> · {len(probes)} pregunta(s) · '
            f'media {pct(mean)}<ul>{"".join(items)}</ul></div>')


def transcript_section(it: dict) -> str:
    transcript = it.get("transcript") or []
    trajectory = it.get("room_trajectory") or []
    probes_by_step: dict[int, list[dict]] = defaultdict(list)
    for p in it.get("probes") or []:
        probes_by_step[p["step"]].append(p)
    parts = []
    step = 0
    for i, entry in enumerate(transcript):
        if entry["role"] != "user":
            parts.append(f'<pre class="obs">{escape(entry["text"])}</pre>')
            if step in probes_by_step:
                parts.append(probe_block(step, probes_by_step.pop(step)))
            continue
        trace = entry.get("trace") or {}
        step = trace.get("step", step + 1)
        result = transcript[i + 1]["text"] if i + 1 < len(transcript) else None
        room = trajectory[step - 1] if step - 1 < len(trajectory) else None
        where = f'<span class="where">en {escape(room)}</span>' if room else ""
        proposed = trace.get("proposed_command")
        proposed_html = ""
        if proposed and proposed != entry["text"]:
            proposed_html = f'<div class="meta">El modelo propuso: <code>{escape(str(proposed))}</code></div>'
        details = ""
        if trace:
            details = f'<details><summary>Traza</summary>{kv_list({k: trace[k] for k in TRACE_FIELDS if k in trace})}</details>'
        parts.append(f'<div class="action" id="paso-{step}"><b>Paso {step}</b> · <span class="cmd">{escape(entry["text"])}</span>'
                     f'{where}{action_badges(entry, result)}{proposed_html}{details}</div>')
    # Sondeos que quedaron sin observación posterior (no debería pasar, pero no se pierden)
    for s in sorted(probes_by_step):
        parts.append(probe_block(s, probes_by_step[s]))
    return f'<div class="turns">{"".join(parts)}</div>'


def render_iteration_page(session: dict, index: int = 0, back_href: str | None = None) -> str:
    """HTML de la partida `index` de una sesión. `back_href` enlaza al índice del reporte."""
    it = session["iterations"][index]
    info = run_info(session)
    metrics = game_metrics({"iterations": [it]})
    agent = it.get("agent_metrics") or {}
    probe_summary = it.get("probe_summary")

    title = f"Partida {it.get('iteration', index + 1)} · {info['agent']}"
    meta = [info["model"] or "sin LLM", info["command_mode"], info["challenge"],
            f"nivel {info['level']}" if info["level"] is not None else None, f"seed {it.get('game_seed')}"]
    back = f'<p><a href="{escape(back_href)}">← Volver al índice</a></p>' if back_href else ""
    decisions = agent.get("api_calls", 0)
    tiles = "".join([
        tile("Resultado", it.get("status", "?"), "completa" if it.get("complete") else "incompleta"),
        tile("Pasos", f"{it['steps']} / {it['max_steps']}"),
        tile("Salas descubiertas", f"{it['rooms_discovered']} / {it.get('total_rooms', '?')}"),
        tile("Sondeos", pct(probe_summary["mean_score"]) if probe_summary else "—",
             f"{probe_summary['count']} preguntas" if probe_summary else "no aplica"),
        tile("Tokens de prompt", fmt(agent.get("prompt_tokens")) if decisions else "—",
             f"{fmt(metrics['prompt_tokens_per_decision'], 0)} por decisión" if decisions else ""),
        tile("Latencia por decisión", f"{fmt((metrics['decision_latency_ms'] or 0) / 1000, 1)} s" if decisions else "—"),
        tile("Duración", f"{fmt(it.get('duration'), 0)} s"),
    ])
    body = (
        f"{back}<h1>{escape(title)}</h1>"
        f'<p class="meta">{escape(" · ".join(str(m) for m in meta if m))}'
        f'{" · " + escape(info["run_id"]) if info["run_id"] else ""}</p>'
        f'<div class="tiles">{tiles}</div>'
        f"<h2>Mapa</h2>{map_section(it)}"
        f"<h2>Por paso</h2>{step_charts(it)}"
        f"<h2>Métricas</h2>{metrics_table(metrics)}"
        f"<h2>Transcript</h2>{transcript_section(it)}"
    )
    return page(title, body)
