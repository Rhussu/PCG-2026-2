"""Gráficos SVG generados en Python (sin JS): líneas por paso, barras horizontales y el mapa de una partida.
Los colores son variables CSS de `reports/html.py`, así que siguen el modo claro u oscuro de la página. Cada marca
lleva un <title> como tooltip nativo del navegador.
"""
from __future__ import annotations

import math
from collections import Counter
from html import escape

from reports.html import fmt

SERIES_COLORS = [f"var(--s{i})" for i in range(1, 9)]


def nice_ticks(max_value: float, count: int = 4) -> list[float]:
    """Marcas redondas del eje y desde 0 hasta cubrir `max_value` (1, 2, 2,5 o 5 × 10^n)."""
    if max_value <= 0:
        return [0.0, 1.0]
    raw = max_value / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    return [i * step for i in range(int(math.ceil(max_value / step - 1e-9)) + 1)]


def legend(names: list[str]) -> str:
    """Leyenda HTML (solo con dos o más series: una sola la nombra el título)."""
    if len(names) < 2:
        return ""
    items = "".join(
        f'<span><span class="key" style="background:{SERIES_COLORS[i % 8]}"></span>{escape(n)}</span>'
        for i, n in enumerate(names)
    )
    return f'<div class="legend">{items}</div>'


def line_chart(
    series: list[tuple[str, list[tuple[float, float | None]]]],
    y_max: float | None = None,
    y_format=fmt,
    x_label: str = "paso",
    width: int = 480,
    height: int = 200,
) -> str:
    """Una o más series (nombre, [(x, y)]) sobre un eje y común que parte en 0. Un y None corta la línea."""
    points = [(x, y) for _, pts in series for x, y in pts if y is not None]
    if not points:
        return '<p class="meta">Sin datos.</p>'
    left, right, top, bottom = 44, 12, 10, 28
    xs = [x for x, _ in points]
    x_min, x_max = min(xs), max(xs)
    ticks = nice_ticks(y_max if y_max is not None else max(y for _, y in points))
    top_value = ticks[-1]

    def sx(x: float) -> float:
        span = (x_max - x_min) or 1
        return left + (x - x_min) / span * (width - left - right)

    def sy(y: float) -> float:
        return top + (1 - y / top_value) * (height - top - bottom)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for t in ticks:
        y = sy(t)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{escape(y_format(t))}</text>')
    # Marcas del eje x en valores redondos (10, 20, …) dentro del rango, más el primer valor
    x_ticks = [x_min] + [t for t in nice_ticks(x_max, 6) if x_min < t <= x_max and sx(t) - sx(x_min) > 24]
    for t in x_ticks:
        parts.append(f'<text x="{sx(t):.1f}" y="{height - 10}" text-anchor="middle">{fmt(t)}</text>')
    for i, (name, pts) in enumerate(series):
        color = SERIES_COLORS[i % 8]
        segment: list[str] = []
        segments = []
        for x, y in pts:
            if y is None:
                if segment:
                    segments.append(segment)
                segment = []
            else:
                segment.append(f"{sx(x):.1f},{sy(y):.1f}")
        if segment:
            segments.append(segment)
        for seg in segments:
            if len(seg) > 1:
                parts.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" stroke-width="2" '
                             'stroke-linejoin="round" stroke-linecap="round"/>')
        # Marcadores (con anillo del color de la superficie) solo si hay pocos puntos; si no, sobrecargan
        dense = len(pts) > 30
        for x, y in pts:
            if y is None:
                continue
            r = 2.5 if dense else 4
            opacity = ' fill-opacity="0"' if dense else ""
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r + (3 if dense else 0)}" fill="{color}"{opacity} '
                         f'stroke="var(--surface)" stroke-width="{0 if dense else 2}">'
                         f'<title>{escape(name)} · {x_label} {fmt(x)}: {escape(y_format(y))}</title></circle>')
    parts.append("</svg>")
    return legend([name for name, _ in series]) + "".join(parts)


def bar_chart(items: list[tuple[str, float]], highlight: set[str] | None = None, width: int = 520) -> str:
    """Barras horizontales (etiqueta, valor) con el valor en la punta; las de `highlight` van en color crítico."""
    if not items:
        return '<p class="meta">Sin datos.</p>'
    highlight = highlight or set()
    label_w, bar_h, gap = 120, 16, 8
    height = len(items) * (bar_h + gap) + gap
    top_value = max(v for _, v in items) or 1
    usable = width - label_w - 48
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for i, (label, value) in enumerate(items):
        y = gap + i * (bar_h + gap)
        w = max(value / top_value * usable, 2)
        color = "var(--critical)" if label in highlight else "var(--s1)"
        shown = label if len(label) <= 18 else label[:17] + "…"
        parts.append(f'<text x="{label_w - 8}" y="{y + 12}" text-anchor="end">{escape(shown)}</text>')
        # Extremo redondeado de 4px y base recta: un rect redondeado más un rect que tapa la esquina de la base
        parts.append(f'<g><title>{escape(label)}: {fmt(value)}</title>'
                     f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" fill="{color}"/>'
                     f'<rect x="{label_w}" y="{y}" width="{min(w, 4):.1f}" height="{bar_h}" fill="{color}"/></g>')
        parts.append(f'<text x="{label_w + w + 6:.1f}" y="{y + 12}">{fmt(value)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def crossings(trajectory: list[str]) -> Counter:
    """Veces que el agente cruzó cada conexión (par de salas sin orden), según la sala de cada paso."""
    counts: Counter = Counter()
    for a, b in zip(trajectory, trajectory[1:]):
        if a and b and a != b:
            counts[frozenset((a, b))] += 1
    return counts


def map_svg(snapshot: dict, trajectory: list[str], room_visits: dict[str, int], loop_threshold: int = 10) -> str:
    """Mapa final de la partida (desde los facts: solo inspección) con el recorrido del agente encima.
    Salas no visitadas en línea punteada, conexiones con puerta marcadas, grosor del recorrido según los cruces,
    sala inicial con anillo, sala final rellena y salas con bucle (≥ umbral de visitas) en color crítico.
    """
    grid = snapshot.get("grid_coords") or {}
    if not grid:
        return '<p class="meta">Sin mapa.</p>'
    cell_w, cell_h, box_w, box_h, pad = 150, 90, 124, 46, 20
    min_x = min(c[0] for c in grid.values())
    min_y = min(c[1] for c in grid.values())
    width = (max(c[0] for c in grid.values()) - min_x) * cell_w + box_w + 2 * pad
    height = (max(c[1] for c in grid.values()) - min_y) * cell_h + box_h + 2 * pad

    def center(room: str) -> tuple[float, float]:
        gx, gy = grid[room]
        return pad + (gx - min_x) * cell_w + box_w / 2, pad + (gy - min_y) * cell_h + box_h / 2

    visited = set(snapshot.get("visited_rooms", []))
    start = trajectory[0] if trajectory else None
    end = trajectory[-1] if trajectory else None
    counts = crossings(trajectory)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" style="max-width:{width}px">']
    # Conexiones del mundo
    for conn in snapshot.get("connections", []):
        if conn["r1"] not in grid or conn["r2"] not in grid:
            continue
        (x1, y1), (x2, y2) = center(conn["r1"]), center(conn["r2"])
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="var(--axis)" stroke-width="2"/>')
        if conn.get("is_door"):
            state = conn.get("door_state") or "?"
            fill = "var(--surface)" if state == "open" else "var(--ink-2)"
            parts.append(f'<g><title>Puerta {escape(str(conn.get("door_name")))} ({escape(state)})</title>'
                         f'<rect x="{(x1 + x2) / 2 - 5:.1f}" y="{(y1 + y2) / 2 - 5:.1f}" width="10" height="10" rx="2" '
                         f'fill="{fill}" stroke="var(--ink-2)" stroke-width="1.5"/></g>')
    # Recorrido del agente
    for pair, n in counts.items():
        a, b = sorted(pair)
        if a not in grid or b not in grid:
            continue
        (x1, y1), (x2, y2) = center(a), center(b)
        parts.append(f'<g><title>{escape(a)} ↔ {escape(b)}: {n} cruce(s)</title>'
                     f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="var(--s1)" '
                     f'stroke-opacity="0.75" stroke-linecap="round" stroke-width="{min(2 + 1.5 * n, 14):.1f}"/></g>')
    # Salas
    for room in sorted(grid):
        cx, cy = center(room)
        x, y = cx - box_w / 2, cy - box_h / 2
        visits = room_visits.get(room, 0)
        is_loop = visits >= loop_threshold
        stroke = "var(--critical)" if is_loop else ("var(--ink-2)" if room in visited else "var(--axis)")
        dash = "" if room in visited else ' stroke-dasharray="4 3"'
        notes = []
        if room == start:
            notes.append("inicio")
        if room == end:
            notes.append("final")
        if is_loop:
            notes.append("bucle")
        title = f"{room}: {visits} visita(s)" + (f" · {', '.join(notes)}" if notes else "")
        name = room if len(room) <= 17 else room[:16] + "…"
        parts.append(f'<g><title>{escape(title)}</title>'
                     f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="6" fill="var(--surface)"/>'
                     # La sala final lleva un velo encima del fondo opaco (el recorrido no se transparenta)
                     f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="6" '
                     f'fill="{"var(--wash)" if room == end else "none"}" '
                     f'stroke="{stroke}" stroke-width="{2.5 if room == end or is_loop else 1.5}"{dash}/>'
                     f'<text x="{cx:.1f}" y="{cy - 3:.1f}" text-anchor="middle" style="fill:var(--ink);font-weight:600">'
                     f'{escape(name)}</text>'
                     f'<text x="{cx:.1f}" y="{cy + 12:.1f}" text-anchor="middle">'
                     f'{escape(" · ".join([f"{visits} vis."] + notes) if room in visited else "no visitada")}</text></g>')
        if room == start:
            parts.append(f'<circle cx="{x + 8:.1f}" cy="{y + 8:.1f}" r="4" fill="var(--s3)" stroke="var(--surface)" '
                         'stroke-width="2"><title>Sala inicial</title></circle>')
    parts.append("</svg>")
    return "".join(parts)
