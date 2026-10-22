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


def radar_data(stats: dict, max_steps: int | None, agent_order: list[str]) -> dict:
    """Datos que el JS del índice usa para dibujar los radares y sus tablas."""
    ranges = metric_ranges(stats["cells"] + stats["aggregates"])
    series = []
    for scope_key, groups in (("all", stats["aggregates"]), ("cell", stats["cells"])):
        for g in groups:
            scope = "all" if scope_key == "all" else scope_label(g["challenge"], g["level"])
            series.append({"scope": scope, "model": g["model"], "agent": g["agent"], "mode": g["command_mode"],
                           "n_games": g["n_games"], "radar": radar_values(g, ranges, max_steps)})
    models = sorted({s["model"] for s in series if s["model"] is not None})
    agents = [a for a in agent_order if any(s["agent"] == a for s in series)]
    extra = iter(EXTRA_COLORS)
    return {
        "axes": axes_spec(),
        "series": series,
        "scopes": ["all"] + sorted({s["scope"] for s in series if s["scope"] != "all"}),
        "models": models,
        "agents": agents,
        "modes": sorted({s["mode"] for s in series}),
        "agent_labels": {a: AGENT_LABELS.get(a, a) for a in agents},
        "mode_labels": MODE_LABELS,
        "agent_colors": {a: AGENT_COLORS.get(a) or next(extra, "var(--s6)") for a in agents},
        "model_markers": {m: MARKERS[i % len(MARKERS)] for i, m in enumerate(models)},
    }


# Dibuja los radares y las tablas desde #radar-data; sin librerías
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
  const seriesName = (s) => `${D.agent_labels[s.agent]} · ${D.mode_labels[s.mode] || s.mode}` +
    (s.model ? ` · ${s.model}` : ' · sin LLM');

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

  function checked(name) {
    return [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((i) => i.value);
  }

  function selection() {
    const scope = $('scope').value, models = checked('model'), agents = checked('agent'), modes = checked('mode');
    // Random no tiene modelo: entra siempre como referencia si su agente está marcado
    return D.series.filter((s) => s.scope === scope && agents.includes(s.agent) && modes.includes(s.mode) &&
      (s.model === null || models.includes(s.model)));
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
    for (const s of series) {
      const color = D.agent_colors[s.agent];
      const dash = s.mode === 'free_guided' ? '6 4' : null;
      const all = axes.map((ax, i) => [ax, i, s.radar[radar][ax.metric]]);
      const pts = all.filter(([, , v]) => v.value !== null);
      if (!pts.length) continue;
      const line = {fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'};
      if (dash) line['stroke-dasharray'] = dash;
      if (pts.length === n) {
        svg.append(el('polygon', {...line, points: pts.map(([, i, v]) => pos(i, v.value).join(',')).join(' '),
          fill: color, 'fill-opacity': 0.08}));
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
        const kind = s.model ? D.model_markers[s.model] : 'circle';
        const m = el('path', {d: markerPath(kind, x, y, 4), fill: color, stroke: kind === 'cross' ? color : 'var(--surface)',
          'stroke-width': 2});
        m.append(el('title', {}, `${seriesName(s)}\n${ax.long}: ${fmt(v.mean, ax.fraction)} (eje ${Math.round(v.value * 100)} %)`));
        svg.append(m);
      }
    }
    return svg;
  }

  function legendKey(s) {
    const svg = el('svg', {viewBox: '0 0 30 12', width: 30, height: 12, style: 'display:inline;width:30px;vertical-align:middle'});
    const color = D.agent_colors[s.agent];
    const line = el('line', {x1: 1, y1: 6, x2: 29, y2: 6, stroke: color, 'stroke-width': 2});
    if (s.mode === 'free_guided') line.setAttribute('stroke-dasharray', '5 3');
    svg.append(line);
    const kind = s.model ? D.model_markers[s.model] : 'circle';
    svg.append(el('path', {d: markerPath(kind, 15, 6, 3.5), fill: color, stroke: kind === 'cross' ? color : 'var(--surface)', 'stroke-width': 1.5}));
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
      th.append(legendKey(s), ' ' + seriesName(s));
      head.append(th);
    }
    for (const ax of axes) {
      const row = table.insertRow();
      const name = row.insertCell();
      name.textContent = ax.long;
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
      item.append(legendKey(s), ' ' + seriesName(s) + ` (n=${s.n_games})`);
      legend.append(item);
    }
    $('radar-empty').hidden = series.length > 0;
    for (const radar of ['map', 'model']) {
      $(`radar-${radar}`).replaceChildren(drawRadar(radar, series));
      $(`table-${radar}`).replaceChildren(series.length ? drawTable(radar, series) : '');
    }
  }

  function checkboxes(container, name, values, labels, isChecked) {
    for (const v of values) {
      const label = document.createElement('label');
      const input = document.createElement('input');
      Object.assign(input, {type: 'checkbox', name, value: v, checked: isChecked(v)});
      input.addEventListener('change', render);
      label.append(input, ' ' + (labels[v] || v));
      $(container).append(label);
    }
  }

  const scope = $('scope');
  for (const s of D.scopes) scope.append(new Option(s === 'all' ? 'Agregado (todos los desafíos y niveles)' : s, s));
  scope.addEventListener('change', render);
  // Por defecto: el primer modelo, todos los agentes y el modo con lista
  checkboxes('f-model', 'model', D.models, {}, (m) => m === D.models[0]);
  checkboxes('f-agent', 'agent', D.agents, D.agent_labels, () => true);
  checkboxes('f-mode', 'mode', D.modes, D.mode_labels, (m) => m === 'admissible' || D.modes.length === 1);
  render();
})();
"""

EXTRA_CSS = """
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


def comparison_section(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (
        '<div class="card"><div class="filters">'
        '<fieldset><legend>Alcance</legend><select id="scope"></select></fieldset>'
        '<fieldset id="f-model"><legend>Modelos</legend></fieldset>'
        '<fieldset id="f-agent"><legend>Agentes</legend></fieldset>'
        '<fieldset id="f-mode"><legend>Modo de comandos</legend></fieldset></div>'
        '<div class="legend" id="radar-legend"></div>'
        '<p class="meta" id="radar-empty" hidden>No hay series con esa selección.</p>'
        '<p class="meta">Color = agente, trazo punteado = modo libre guiado, marcador = modelo. Ejes en 0–1, más afuera '
        '= mejor; los costos van del más barato (borde) al más caro (centro) de toda la matriz. Un eje que no aplica (ej. embeddings fuera '
        'del RAG o sondeos del random) queda sin punto y corta el contorno. Pasa el cursor por un vértice para ver '
        'el valor real.</p></div>'
        # Cada radar con su tabla debajo (uno por fila: a media pantalla las etiquetas quedan ilegibles)
        '<h3 style="margin-top:16px">Rendimiento en el mapa</h3>'
        '<div class="card"><div class="radar-box" id="radar-map"></div><div class="scroll" id="table-map"></div></div>'
        '<h3 style="margin-top:16px">El modelo en sí</h3>'
        '<div class="card"><div class="radar-box" id="radar-model"></div><div class="scroll" id="table-model"></div></div>'
        f'<script type="application/json" id="radar-data">{payload}</script>'
        f"<script>{RADAR_JS}</script>"
    )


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
        tile("Modelos", str(len(config["models"]))),
        tile("Agentes", ", ".join(AGENT_LABELS.get(a, a) for a in config["agents"])),
        tile("Modos", ", ".join(MODE_LABELS.get(m, m) for m in config["command_modes"])),
        tile("Pasos máximos", str(config["max_steps"]), f"sondeo cada {config.get('probe_every', '?')} pasos"),
    ])
    body = (
        f"<h1>Matriz {escape(manifest['matrix_id'])}</h1>"
        f'<p class="meta">Desafíos: {escape(challenges)} · seeds {escape(str(config["seeds"]))} · '
        f'estado de las corridas: {escape(status)}</p>'
        f'<div class="tiles">{tiles}</div>'
        f"<h2>Comparación</h2>{comparison_section(data)}"
        f"<h2>Partidas</h2>{runs_table(rows)}"
    )
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page(f"Matriz {manifest['matrix_id']}", body, EXTRA_CSS))
    return path
