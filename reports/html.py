"""Piezas comunes de los reportes: esqueleto de página con estilos (claro y oscuro), formato de números y
nombres en español de las métricas.
"""
from __future__ import annotations

from html import escape

# Paleta de referencia de la skill dataviz (categórica en orden fijo, validada para daltonismo en ambos modos)
CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --wash: rgba(11,11,11,0.04);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --good: #0ca30c; --warning: #fab219; --serious: #ec835a; --critical: #d03b3b; --good-text: #006300;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
    --good-text: #0ca30c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
  --good-text: #0ca30c;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 12px; }
h3 { font-size: 14px; margin: 0 0 8px; color: var(--ink-2); font-weight: 600; }
a { color: var(--s1); }
.meta { color: var(--ink-2); margin: 0 0 16px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 440px), 1fr)); }
.tiles { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.tile .label { color: var(--ink-2); font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; overflow-wrap: anywhere; }
.tile .sub { color: var(--muted); font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; font-size: 12px; }
td.num, th.num { text-align: right; }
.scroll { overflow-x: auto; }
svg { display: block; width: 100%; height: auto; }
svg text { fill: var(--ink-2); font: 11px system-ui, -apple-system, "Segoe UI", sans-serif; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin: 0 0 6px; color: var(--ink-2); font-size: 12px; }
.legend .key { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
.badge { display: inline-block; font-size: 11px; padding: 0 6px; border-radius: 9px; border: 1px solid var(--border);
  color: var(--ink-2); margin-left: 6px; white-space: nowrap; }
.badge::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 4px;
  background: var(--muted); }
.badge.critical::before { background: var(--critical); }
.badge.serious::before { background: var(--serious); }
.badge.warning::before { background: var(--warning); }
.badge.good::before { background: var(--good); }
.turn { margin: 0 0 10px; }
.obs { white-space: pre-wrap; overflow-x: auto; margin: 0; padding: 10px 12px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 8px; font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; }
.action { margin: 8px 0 8px 32px; padding: 8px 12px; border-radius: 8px; background: var(--wash);
  border: 1px solid var(--border); }
.action .cmd { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
.action .where { color: var(--muted); font-size: 12px; margin-left: 6px; }
details { margin-top: 6px; }
summary { cursor: pointer; color: var(--ink-2); font-size: 12px; }
dl.kv { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; margin: 6px 0 0; font-size: 12px; }
dl.kv dt { color: var(--muted); }
dl.kv dd { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; word-break: break-word; }
.probe { margin: 8px 0 12px 32px; padding: 8px 12px; border-radius: 8px; border: 1px dashed var(--axis); }
.ok { color: var(--good-text); }
.bad { color: var(--critical); }
"""


def page(title: str, body: str, extra_css: str = "") -> str:
    """Documento HTML completo y autocontenido (sin recursos externos)."""
    return (
        "<!doctype html>\n<html lang=\"es\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{escape(title)}</title>\n<style>{CSS}{extra_css}</style>\n</head>\n<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n"
    )


def fmt(value: float | int | None, digits: int = 2) -> str:
    """Número para mostrar: compacto desde 10.000 (12,9K), coma decimal y '—' si no aplica."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "sí" if value else "no"
    if abs(value) >= 10_000:
        text = f"{value / 1000:.1f}K"
    elif float(value).is_integer():
        text = f"{int(value):,}"
    else:
        text = f"{value:,.{digits}f}"
    # Formato español: punto de miles y coma decimal
    return text.translate(str.maketrans({",": ".", ".": ","}))


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f} %"


def tile(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{escape(sub)}</div>' if sub else ""
    return f'<div class="card tile"><div class="label">{escape(label)}</div><div class="value">{escape(value)}</div>{sub_html}</div>'


def badge(text: str, level: str = "") -> str:
    return f'<span class="badge {level}">{escape(text)}</span>'


def kv_list(items: dict) -> str:
    """Lista clave → valor. Las claves de API se ocultan: el reporte se comparte."""
    def shown(key: str, value) -> str:
        if "api_key" in str(key) and value not in (None, "", "EMPTY"):
            return "***"
        return str(value)

    rows = "".join(f"<dt>{escape(str(k))}</dt><dd>{escape(shown(k, v))}</dd>" for k, v in items.items())
    return f'<dl class="kv">{rows}</dl>'


# Nombres en español de las métricas de experiments/stats.py (los que faltan se muestran con su clave)
METRIC_LABELS = {
    "won": "Victoria",
    "lost": "Derrota",
    "steps": "Pasos",
    "steps_won": "Pasos (solo victorias)",
    "score_norm": "Puntaje normalizado",
    "rooms_discovered": "Salas descubiertas",
    "rooms_ratio": "Fracción de salas descubiertas",
    "probe_mean": "Sondeos: media",
    "probe_final": "Sondeos: corte final",
    "probe_where_is": "Sondeos: dónde está",
    "probe_direction": "Sondeos: dirección",
    "probe_inventory": "Sondeos: inventario",
    "loop_flag": "Bucle (≥10 visitas)",
    "max_room_visits": "Visitas máximas a una sala",
    "repeated_actions": "Acciones repetidas en la misma sala",
    "repeated_action_rate": "Tasa de acciones repetidas",
    "outside_admissible_rate": "Tasa fuera de la lista",
    "env_rejection_rate": "Tasa de rechazos del entorno",
    "prompt_tokens": "Tokens de prompt",
    "completion_tokens": "Tokens de salida",
    "probe_tokens": "Tokens de sondeo",
    "embedding_tokens": "Tokens de embeddings",
    "prompt_tokens_per_decision": "Tokens de prompt por decisión",
    "completion_tokens_per_decision": "Tokens de salida por decisión",
    "probe_tokens_per_question": "Tokens por pregunta de sondeo",
    "embedding_tokens_per_decision": "Tokens de embeddings por decisión",
    "decision_latency_ms": "Latencia por decisión (ms)",
    "tool_call_rate": "Decisiones con tool call",
    "exact_match_rate": "Comandos con calce exacto",
    "truncated_rate": "Respuestas cortadas",
    "reasoning_chars_per_decision": "Razonamiento por decisión (caracteres)",
    "probe_tool_call_rate": "Sondeos con tool call",
    "abm_rounds_per_decision": "ABM: rondas por decisión",
    "abm_writes_per_decision": "ABM: escrituras por decisión",
    "abm_rejected_write_rate": "ABM: escrituras rechazadas",
    "abm_queries_per_decision": "ABM: consultas por decisión",
    "abm_budget_exhausted_rate": "ABM: decisiones con el tope agotado",
}


def metric_label(key: str) -> str:
    return METRIC_LABELS.get(key, key)
