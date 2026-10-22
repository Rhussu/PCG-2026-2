"""Sección de comparación con los dos radares (mapa y modelo) y sus tablas, dibujada por un JS propio desde datos
embebidos. Python decide las series, su estilo y los filtros; el JS solo filtra y dibuja, así lo comparten el
índice de la matriz y el de una sesión.

Cada serie: `name`, `scope`, `tags` ({filtro: valor}; un valor None pasa cualquier filtro, ej. random sin modelo),
`color`, `dash`, `marker`, `thin` (línea de contexto, sin relleno), `n_games` y `radar` (de `radar_values`).
"""
from __future__ import annotations

import json
from html import escape

COMPARISON_CSS = """
.filters { display: flex; flex-wrap: wrap; gap: 8px 24px; align-items: flex-start; margin-bottom: 12px; }
.filters fieldset { border: 0; padding: 0; margin: 0; }
.filters legend { color: var(--ink-2); font-size: 12px; font-weight: 600; padding: 0; margin-bottom: 2px; }
.filters label { margin-right: 12px; white-space: nowrap; }
select { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 6px; max-width: 100%; }
svg.radar text { font-size: 13px; }
.radar-box { max-width: 760px; margin: 0 auto 12px; }
.ci { color: var(--muted); font-size: 11px; white-space: nowrap; }
td a { white-space: nowrap; }
"""

RADAR_JS = r"""
(() => {
  const D = JSON.parse(document.getElementById('radar-data').textContent);
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs = {}, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const nf = new Intl.NumberFormat('es', {maximumFractionDigits: 1});
  const fmt = (v, fraction) => v === null || v === undefined ? '—' : fraction ? Math.round(v * 100) + ' %' : nf.format(v);

  function markerPath(kind, x, y, r) {
    switch (kind) {
      case 'square': return `M${x - r},${y - r}h${2 * r}v${2 * r}h${-2 * r}z`;
      case 'triangle': return `M${x},${y - r * 1.2}L${x + r * 1.1},${y + r * 0.8}L${x - r * 1.1},${y + r * 0.8}z`;
      case 'triangle-down': return `M${x},${y + r * 1.2}L${x + r * 1.1},${y - r * 0.8}L${x - r * 1.1},${y - r * 0.8}z`;
      case 'diamond': return `M${x},${y - r * 1.3}L${x + r * 1.3},${y}L${x},${y + r * 1.3}L${x - r * 1.3},${y}z`;
      case 'cross': return `M${x - r},${y - r}L${x + r},${y + r}M${x + r},${y - r}L${x - r},${y + r}`;
      default: return `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
    }
  }

  const checked = (name) => [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((i) => i.value);

  function selection() {
    const scope = $('scope').value;
    const marked = Object.fromEntries(D.filters.map((f) => [f.name, checked(f.name)]));
    return D.series.filter((s) => s.scope === scope && D.filters.every((f) => {
      const tag = s.tags[f.name];
      return tag === null || tag === undefined || marked[f.name].includes(String(tag));
    }));
  }

  function lineStyle(s) {
    const style = {fill: 'none', stroke: s.color, 'stroke-width': s.thin ? 1.5 : 2, 'stroke-linejoin': 'round',
      'stroke-linecap': 'round'};
    if (s.thin) style['stroke-opacity'] = 0.7;
    if (s.dash) style['stroke-dasharray'] = '6 4';
    return style;
  }

  function drawRadar(radar, series) {
    const axes = D.axes[radar], n = axes.length;
    const W = 720, H = 470, cx = W / 2, cy = H / 2 + 6, R = 165;
    const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'radar'});
    const pos = (i, v) => {
      const a = -Math.PI / 2 + 2 * Math.PI * i / n;
      return [cx + Math.cos(a) * R * v, cy + Math.sin(a) * R * v];
    };
    for (const ring of [0.25, 0.5, 0.75, 1]) {
      svg.append(el('polygon', {points: axes.map((_, i) => pos(i, ring).join(',')).join(' '),
        fill: 'none', stroke: 'var(--grid)'}));
    }
    svg.append(el('text', {x: cx + 4, y: cy - R * 0.5 - 2}, '50 %'));
    axes.forEach((ax, i) => {
      const [x, y] = pos(i, 1), [lx, ly] = pos(i, 1.1);
      svg.append(el('line', {x1: cx, y1: cy, x2: x, y2: y, stroke: 'var(--grid)'}));
      const c = Math.cos(-Math.PI / 2 + 2 * Math.PI * i / n);
      const t = el('text', {x: lx, y: ly + 4, 'text-anchor': c > 0.3 ? 'start' : c < -0.3 ? 'end' : 'middle'}, ax.label);
      t.append(el('title', {}, ax.long));
      svg.append(t);
    });
    // Las líneas de contexto van debajo de las series principales
    for (const s of [...series].sort((a, b) => (b.thin ? 1 : 0) - (a.thin ? 1 : 0))) {
      const all = axes.map((ax, i) => [ax, i, s.radar[radar][ax.metric]]);
      const pts = all.filter(([, , v]) => v.value !== null);
      if (!pts.length) continue;
      const line = lineStyle(s);
      if (pts.length === n) {
        const fill = s.thin ? {} : {fill: s.color, 'fill-opacity': 0.08};
        svg.append(el('polygon', {...line, ...fill, points: pts.map(([, i, v]) => pos(i, v.value).join(',')).join(' ')}));
      } else {
        // Un eje sin valor (no aplica) corta el contorno: solo se unen ejes vecinos con valor, sin relleno
        for (let i = 0; i < n; i++) {
          const a = all[i][2], b = all[(i + 1) % n][2];
          if (a.value === null || b.value === null || n < 3) continue;
          svg.append(el('line', {...line, x1: pos(i, a.value)[0], y1: pos(i, a.value)[1],
            x2: pos((i + 1) % n, b.value)[0], y2: pos((i + 1) % n, b.value)[1]}));
        }
      }
      for (const [ax, i, v] of pts) {
        const [x, y] = pos(i, v.value);
        const kind = s.marker || 'circle';
        const m = el('path', {d: markerPath(kind, x, y, s.thin ? 3 : 4), fill: s.color,
          stroke: kind === 'cross' ? s.color : 'var(--surface)', 'stroke-width': s.thin ? 1 : 2});
        m.append(el('title', {}, `${s.name}\n${ax.long}: ${fmt(v.mean, ax.fraction)} (eje ${Math.round(v.value * 100)} %)`));
        svg.append(m);
      }
    }
    return svg;
  }

  function legendKey(s) {
    const svg = el('svg', {viewBox: '0 0 30 12', width: 30, height: 12, style: 'display:inline;width:30px;vertical-align:middle'});
    svg.append(el('line', {...lineStyle(s), x1: 1, y1: 6, x2: 29, y2: 6}));
    const kind = s.marker || 'circle';
    svg.append(el('path', {d: markerPath(kind, 15, 6, 3.5), fill: s.color,
      stroke: kind === 'cross' ? s.color : 'var(--surface)', 'stroke-width': 1.5}));
    return svg;
  }

  function drawTable(radar, series) {
    const axes = D.axes[radar];
    const table = document.createElement('table');
    const head = table.insertRow();
    head.innerHTML = '<th>Eje (valor real)</th>';
    for (const s of series) {
      const th = document.createElement('th');
      th.className = 'num';
      th.append(legendKey(s), ' ' + s.name);
      head.append(th);
    }
    for (const ax of axes) {
      const row = table.insertRow();
      row.insertCell().textContent = ax.long;
      for (const s of series) {
        const v = s.radar[radar][ax.metric];
        const cell = row.insertCell();
        cell.className = 'num';
        cell.textContent = fmt(v.mean, ax.fraction);
        if (v.ci_low !== null) {
          const ci = document.createElement('div');
          ci.className = 'ci';
          ci.textContent = `[${fmt(v.ci_low, ax.fraction)} – ${fmt(v.ci_high, ax.fraction)}]`;
          cell.append(ci);
        }
      }
    }
    const nRow = table.insertRow();
    nRow.insertCell().textContent = 'Partidas';
    for (const s of series) {
      const c = nRow.insertCell();
      c.className = 'num';
      c.textContent = s.n_games;
    }
    return table;
  }

  function render() {
    const series = selection();
    const legend = $('radar-legend');
    legend.replaceChildren();
    for (const s of series) {
      const item = document.createElement('span');
      item.append(legendKey(s), ` ${s.name} (n=${s.n_games})`);
      legend.append(item);
    }
    $('radar-empty').hidden = series.length > 0;
    for (const radar of ['map', 'model']) {
      $(`radar-${radar}`).replaceChildren(drawRadar(radar, series));
      $(`table-${radar}`).replaceChildren(series.length ? drawTable(radar, series) : '');
    }
  }

  const scope = $('scope');
  for (const s of D.scopes) scope.append(new Option(s.label, s.value));
  scope.addEventListener('change', render);
  $('f-scope').hidden = D.scopes.length < 2;
  for (const f of D.filters) {
    const fieldset = document.createElement('fieldset');
    const legendEl = document.createElement('legend');
    legendEl.textContent = f.legend;
    fieldset.append(legendEl);
    for (const o of f.options) {
      const label = document.createElement('label');
      const input = document.createElement('input');
      Object.assign(input, {type: 'checkbox', name: f.name, value: String(o.value), checked: o.checked});
      input.addEventListener('change', render);
      label.append(input, ' ' + o.label);
      fieldset.append(label);
    }
    $('filters').append(fieldset);
  }
  render();
})();
"""


def comparison_section(data: dict, note: str) -> str:
    """Filtros, leyenda, los dos radares con su tabla debajo y el script. `note` explica la codificación."""
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (
        '<div class="card"><div class="filters" id="filters">'
        '<fieldset id="f-scope"><legend>Alcance</legend><select id="scope"></select></fieldset></div>'
        '<div class="legend" id="radar-legend"></div>'
        '<p class="meta" id="radar-empty" hidden>No hay series con esa selección.</p>'
        f'<p class="meta">{escape(note)} Ejes en 0–1, más afuera = mejor. Un eje que no aplica (ej. embeddings fuera del '
        'RAG o sondeos del random) queda sin punto y corta el contorno. Pasa el cursor por un vértice para ver el valor '
        'real.</p></div>'
        # Cada radar con su tabla debajo (uno por fila: a media pantalla las etiquetas quedan ilegibles)
        '<h3 style="margin-top:16px">Rendimiento en el mapa</h3>'
        '<div class="card"><div class="radar-box" id="radar-map"></div><div class="scroll" id="table-map"></div></div>'
        '<h3 style="margin-top:16px">El modelo en sí</h3>'
        '<div class="card"><div class="radar-box" id="radar-model"></div><div class="scroll" id="table-model"></div></div>'
        f'<script type="application/json" id="radar-data">{payload}</script>'
        f"<script>{RADAR_JS}</script>"
    )
