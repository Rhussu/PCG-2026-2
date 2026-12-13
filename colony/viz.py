"""Visualización de la Colonia Ares con SolaraViz: la demo del entorno.

    solara run colony/viz.py                                    # en vivo: Colonia Ares (Level 1K), el robot lo manejas tú
    COLONY_WORLD=worlds/mi_colonia.yaml solara run colony/viz.py  # en vivo, un mundo escrito en un archivo
    COLONY_RUN=test_results/colony_<id> solara run colony/viz.py  # replay de una partida grabada

Arriba, junto al botón de tema, se cambia entre la vista en vivo y la de replay; cada una tiene su partida y sus
parámetros (la partida en vivo sigue donde estaba al volver). COLONY_RUN abre directo en el replay.

Por SSH: `ssh -L 8765:localhost:8765 <usuario>@magi.inf.udec.cl` y abrir http://localhost:8765.

Paneles:
- Mapa (`colony.viz_map`): la colonia verdadera con ilustraciones; tu robot marcado "TÚ"; lo que el robot aún no
  descubrió o no ha visto, atenuado y con "?". En el replay de un agente con memoria-simulación, dónde creía su memoria
  que estaba cada robot (punteado).
- Tu robot: dónde estás, qué ves y qué llevas. En modo manual, los comandos (un pasillo a la vez) y la espera (horas +
  Esperar). "Lo que lee el agente": el mensaje del turno tal como lo recibe el LLM.
- Reloj y bitácora: hora, horas que quedan, una franja de tiempo con un tramo por acción y la lista de acciones.
- Reservas: el nivel de cada reserva en el tiempo.
La vista en vivo es para que la juegue una persona (sin bots ni play/step): en la barra lateral se elige misión, nivel,
mundo y semilla, y se empieza una partida nueva. La vista de replay reproduce partidas grabadas de los agentes.
"""
from __future__ import annotations

import json
import os
import re
import sys
from html import escape
from pathlib import Path
from typing import Any

# `solara run colony/viz.py` solo agrega colony/ al path: la raíz del proyecto hace falta para importar agente y colony
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import mesa  # noqa: E402
import mesa.visualization.solara_viz as _mesa_solara_viz  # noqa: E402
import solara  # noqa: E402
import solara.lab  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from mesa.visualization import SolaraViz  # noqa: E402
from mesa.visualization.utils import force_update, update_counter  # noqa: E402

from agente.prompts import build_turn_message  # noqa: E402
from colony.env import MAX_WAIT, ColonyEnv  # noqa: E402
from colony.config import ARES_WORLD, WorldConfigError, level_name, load_world, world_levels  # noqa: E402
from colony.outcome import describe_outcome  # noqa: E402
from colony.viz_map import (  # noqa: E402
    ACTION_COLORS, Knowledge, LiveKnowledge, action_kind, knowledge_from, render_live_map, render_map, render_timeline)
from colony.viz_map import Layout as MapLayout  # noqa: E402  (no `Layout`: Solara lo tomaría como diseño de página)

_mesa_initial_layout = _mesa_solara_viz.make_initial_grid_layout

MODULE_COLORS = ["#2e86c1", "#28b463", "#d68910", "#c0392b", "#8e44ad"]
KIND_NAMES = {"move": "moverse", "recharge": "recargar", "wait": "esperar", "take": "recoger", "give": "entregar",
              "invalid": "inválida"}


def load_run(run_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """(evento de reset con las reglas, un frame por tick, session.json o None)."""
    run_dir = Path(run_dir)
    lines = [json.loads(line) for line in (run_dir / "truth.jsonl").read_text(encoding="utf-8").splitlines() if line]
    header = next(line for line in lines if line.get("event") == "reset")
    frames = [line for line in lines if "event" not in line]
    session_path = run_dir / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8")) if session_path.exists() else None
    return header, frames, session


def decisions_from_session(session: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Cada decisión del agente: tick, acción, resultado, horas que tomó, si fue válida y (si hay) lo que creía su
    memoria.
    """
    if not session:
        return []
    transcript = session.get("transcript", [])
    decisions = []
    for i, entry in enumerate(transcript):
        if entry.get("role") != "user":
            continue
        result = transcript[i + 1] if i + 1 < len(transcript) else {}
        text = result.get("text", "")
        feedback = next((l[len("LAST ACTION: "):] for l in text.splitlines() if l.startswith("LAST ACTION: ")), "")
        decisions.append({"tick": entry.get("tick", 0), "action": entry["text"], "feedback": feedback,
                          "ticks": result.get("ticks"), "valid": result.get("valid"),
                          "estimate": entry.get("estimate")})
    return decisions


class ColonyViz(mesa.Model):
    """Modelo que mira la colonia: reproduce una partida grabada (un paso de la viz es un tick) o deja jugar una en
    vivo a una persona (cada botón es una acción).
    """

    def __init__(self, source: str = "live", run_dir: str = "", level: str = "", seed: int = 0, world: str = "",
                 rng=None) -> None:
        super().__init__(rng=rng)
        # Con qué se creó: la barra lateral los muestra al volver a esta vista
        self.args = {"run_dir": run_dir, "level": str(level or ""), "world": world, "seed": seed}
        self.map_known = False
        self.source = source if source in ("live", "replay") else "live"
        self.error: str | None = None
        self.index = 0
        self.decisions: list[dict[str, Any]] = []
        self.observations: list[tuple[int, str]] = []
        self.turn_message: str | None = None
        self.live_know = LiveKnowledge()  # En vivo: lo que sabe el robot (lo que percibe el agente en cada decisión)
        self.observed: dict[str, list[tuple[int, float]]] = {}  # En vivo: cada vez que vio cada reserva (hora, nivel)
        self.env: ColonyEnv | None = None
        self.result: dict[str, Any] | None = None
        if self.source == "replay":
            try:
                header, self.frames, session = load_run(run_dir)
            except (OSError, StopIteration, json.JSONDecodeError) as exc:
                self.error = (f"No se pudo leer la partida en '{run_dir}': {exc}" if run_dir.strip() else
                              "Escribe la carpeta de una partida (test_results/colony_<id>) en la barra lateral y "
                              "aprieta RESET. Mientras, se muestra una partida en vivo.")
                self.source = "live"
            else:
                try:
                    self._load_replay(header, session)
                    return
                except ValueError as exc:  # Un log viejo, sin el mapa
                    self.error = f"{exc} Mientras, se muestra una partida en vivo."
                    self.source = "live"
        self._start_live(str(level), int(seed), world.strip())

    def _load_replay(self, header: dict[str, Any], session: dict[str, Any] | None) -> None:
        rules = header["rules"]
        self.title = f"{level_name(header.get('level'))} ({header['mission']}) · semilla {header['seed']} · replay"
        self.layout = MapLayout.from_rules(rules)
        self.map_known = bool(header.get("map_known", False))  # Las partidas viejas descubrían el mapa
        self.agent_name = (session or {}).get("agent", {}).get("agent_type", "?")
        self.objective = (session or {}).get("environment", {}).get("objective", "")
        self.horizon = header["horizon"]
        self.decisions = decisions_from_session(session)
        self.observations = [(e.get("tick", 0), e["text"]) for e in (session or {}).get("transcript", [])
                             if e.get("role") == "agent"]
        self.result = (session or {}).get("result")
        self.costs = {frozenset(key.split("|")): int(cost) for key, cost in rules["costs"].items()}
        self.airlocks = {frozenset(edge) for edge in rules["airlocks"]}
        self.labels = {"robots": {rid: (r["label"], r["kind"]) for rid, r in rules["robots"].items()},
                       "modules": {mid: m["label"] for mid, m in rules["modules"].items()}}
        self.start_hour = self.frames[0]["hour"]

    def _start_live(self, level: str, seed: int, world: str = "") -> None:
        try:
            self.env = ColonyEnv(level or None, seed, world=world or None)
            obs, infos = self.env.reset()
        except (ValueError, OSError) as exc:
            self.error = f"{exc} Se abre Colonia Ares, Level 1K."
            world = ""
            self.env = ColonyEnv("1K", seed)
            obs, infos = self.env.reset()
        model = self.env.model
        self.args.update(level=self.env.level or "", world=world)  # El nivel y el mundo que se abrieron de verdad
        self.map_known = self.env.map_known
        self.frames = self.env.truth
        name = f"{self.env.spec.name} · " if world and self.env.spec.name else ""
        title = f": {self.env.level_title}" if self.env.level_title else ""
        self.title = f"{name}{self.env.level_name}{title} · semilla {seed}"
        self.layout = MapLayout.from_spec(self.env.spec)
        self.agent_name = "tú (manual)"
        self.objective = self.env.objective
        self.horizon = self.env.horizon
        self.costs = {frozenset(edge): int(model.graph.edges[edge]["cost"]) for edge in model.graph.edges}
        self.airlocks = {frozenset(edge) for edge in model.graph.edges if model.graph.edges[edge]["airlock"]}
        self.labels = {"robots": {r.rid: (r.label, r.kind) for r in model.robots.values()},
                       "modules": {m.mid: m.label for m in model.modules.values()}}
        self.start_hour = self.env.spec.start_hour
        self._remember(obs, infos)

    def _remember(self, observation: str, infos: dict[str, Any]) -> None:
        self.observations.append((self.env.model.tick, observation))
        perception = infos["perception"]
        self.live_know.ingest(perception)
        for module in perception["modules"]:
            self.observed.setdefault(module["mid"], []).append((perception["tick"], float(module["level"])))
        commands = {"admissible_commands": infos["admissible_commands"], "command_notes": infos["command_notes"]}
        manual = infos.get("manual") or {}
        self.turn_message = build_turn_message("", observation, "admissible", commands, infos["objective"],
                                               manual.get("text") if manual.get("show") == "every_turn" else None)
        if self.env.done:
            self.result = {"status": self.env.status, "steps": len(self.decisions), **self.env.outcome()}

    @property
    def frame(self) -> dict[str, Any]:
        """El frame que se muestra. En vivo, el último es el estado actual: el log registra el último tick de un
        movimiento antes de que el jugador quede en su lugar.
        """
        if self.env is not None and self.index == len(self.frames) - 1:
            return {**self.frames[-1], **self.env.model.snapshot()}
        return self.frames[self.index]

    @property
    def tick(self) -> int:
        return self.frame["tick"]

    def clock(self, tick: int) -> str:
        absolute = self.start_hour + tick
        return f"sol {1 + absolute // 24} · {absolute % 24:02d}:00"

    def layout_neighbors(self, sector: str) -> set[str]:
        """Los sectores vecinos (los que se ven desde `sector`)."""
        return {b if a == sector else a for a, b in self.layout.corridors if sector in (a, b)}

    def knowledge(self) -> Knowledge:
        return knowledge_from(self.frames, self.layout, self.index, self.map_known)

    def past_decisions(self) -> list[dict[str, Any]]:
        return [d for d in self.decisions if d["tick"] <= self.tick]

    def current_decision(self) -> dict[str, Any] | None:
        """La última decisión tomada hasta el tick que se está mostrando."""
        past = self.past_decisions()
        return past[-1] if past else None

    def segments(self) -> list[tuple[int, int, str]]:
        """(inicio, fin, tipo) de cada acción hasta el tick que se muestra, para la franja de tiempo."""
        past = self.past_decisions()
        segments = []
        for i, d in enumerate(past):
            end = d["tick"] + d["ticks"] if d.get("ticks") is not None else (
                past[i + 1]["tick"] if i + 1 < len(past) else self.tick)
            segments.append((d["tick"], min(end, self.tick), action_kind(d["action"], d.get("valid"))))
        return segments

    def observation_now(self) -> str:
        past = [text for tick, text in self.observations if tick <= self.tick]
        return past[-1] if past else ""

    def act(self, command: str) -> None:
        """Ejecuta un comando en vivo."""
        if self.env is None or self.env.done:
            return
        tick = self.env.model.tick
        obs, _, _, infos = self.env.step(command)
        self.decisions.append({"tick": tick, "action": command, "feedback": infos["feedback"], "ticks": infos["ticks"],
                               "valid": infos["valid"], "estimate": None})
        self._remember(obs, infos)
        self.index = len(self.frames) - 1
        self.running = not self.env.done

    def step(self) -> None:
        """Avanza un tick del replay (en vivo la partida solo avanza con las acciones de quien juega)."""
        if self.source == "replay":
            if self.index < len(self.frames) - 1:
                self.index += 1
            self.running = self.index < len(self.frames) - 1


# ---------------------------------------------------------------------- textos de los paneles

def _where(model: ColonyViz) -> str:
    player = model.frame["player"]
    if player.get("sector"):
        return f"en el **{player['sector']}**"
    if player.get("road"):
        start, end = player["road"]
        return f"en el camino entre el **{start}** y el **{end}** (viniste del {start})"

    def name(place) -> str:
        return f"camino {place[0]}–{place[1]}" if isinstance(place, list) else str(place)

    return f"moviéndote: de {name(player.get('transit_from'))} a {name(player.get('transit_to'))}"


def _seen_here(model: ColonyViz) -> str:
    frame = model.frame
    sector = frame["player"].get("sector")
    if not sector:
        return "nada (en camino no se percibe nada más)"
    labels = model.labels
    items = [f"{labels['modules'].get(mid, mid)} al {m['level']:.0f} %"
             + (f" (cargando: llena en {m['charge_left']} h)" if m.get("charge_left") is not None else "")
             for mid, m in frame["modules"].items() if m["sector"] == sector]
    holder = (frame.get("item") or {}).get("holder")
    items += [f"{labels['robots'].get(rid, (rid, ''))[0]} ("
              + (f"descansa de noche, {r['resting']} h para el amanecer" if r.get("resting") else r["activity"])
              + (f", lleva la {frame['item']['name']}" if rid == holder else "") + ")"
              for rid, r in frame["robots"].items() if r["sector"] == sector]
    near = {sector, *model.layout_neighbors(sector)}
    items += [f"🌪️ tormenta sobre {'tu sector' if t['sector'] == sector else 'el ' + t['sector']} "
              f"({t['ticks_left']} h más)" for t in (frame.get("storms") or {}).values() if t.get("sector") in near]
    return " · ".join(items) or "ningún módulo ni robot"


def robot_status(model: ColonyViz) -> str:
    known = model.knowledge()
    carrying = model.frame["player"].get("carrying") or []
    lines = [
        "#### Tu robot",
        "Eres el **robot amarillo marcado TÚ**: un robot de mantenimiento que solo percibe el lugar donde está.",
        "",
        f"- 📍 **Dónde:** {_where(model)}.",
        f"- 👀 **Ves aquí:** {_seen_here(model)}.",
        f"- 🎒 **Llevas:** {', '.join(carrying) if carrying else 'nada'}.",
        f"- 🗺️ **Conoce** {len(known.sectors)} de {len(model.layout.sectors)} sectores ({len(known.visited)} explorados)"
        + (f" y vio {len(known.modules)} de {len(model.frame['modules'])} reservas." if model.frame["modules"] else "."),
    ]
    if model.result and (model.source == "live" or model.index == len(model.frames) - 1):
        # Partidas viejas (con ganar o perder) no traen estas métricas: se muestra solo cómo terminó
        outcome = describe_outcome(model.result, model.labels["modules"]) or str(model.result.get("status"))
        lines.append(f"\n**Resultado:** {outcome} ({model.result.get('steps')} decisiones).")
    return "\n".join(lines)


def logbook_html(model: ColonyViz, limit: int = 12) -> str:
    rows = []
    for d in reversed(model.past_decisions()[-limit:]):
        kind = action_kind(d["action"], d.get("valid"))
        hours = d.get("ticks")
        span = (f"{model.clock(d['tick'])} → {model.clock(d['tick'] + hours)[-5:]} · {hours} h" if hours is not None
                else model.clock(d["tick"]))
        rows.append(f'<div style="border-left:4px solid {ACTION_COLORS[kind]};padding:2px 8px;margin:4px 0">'
                    f'<b>{escape(span)}</b> · <code>{escape(d["action"])}</code><br>'
                    f'<span style="opacity:.75">{escape(d["feedback"])}</span></div>')
    return '<div style="font-size:13px;line-height:1.35">' + ("".join(rows) or "<i>Aún no hay acciones.</i>") + "</div>"


def kinds_legend_html() -> str:
    chips = "".join(f'<span style="display:inline-block;margin-right:10px"><span style="display:inline-block;'
                    f'width:10px;height:10px;border-radius:2px;background:{ACTION_COLORS[k]};margin-right:4px"></span>'
                    f'{name}</span>' for k, name in KIND_NAMES.items())
    return f'<div style="font-size:12px;opacity:.8">{chips}</div>'


# ---------------------------------------------------------------------- componentes

@solara.component
def ColonyMap(model: ColonyViz):
    update_counter.get()
    decision = model.current_decision()
    estimate = (decision or {}).get("estimate") if decision and decision["tick"] == model.tick else None
    svg = render_map(model.frame, model.knowledge(), model.layout, model.costs, model.airlocks, model.labels, estimate,
                     model.title)
    solara.HTML(tag="div", unsafe_innerHTML=svg, style={"width": "100%"})


_EXACT = {"text-transform": "none"}  # Los botones muestran el comando tal como lo escribe el agente


@solara.component
def RobotPanel(model: ColonyViz):
    update_counter.get()
    hours, set_hours = solara.use_state(4)
    if model.error:
        solara.Warning(model.error)
    solara.Markdown(robot_status(model))
    env = model.env
    if model.source == "live" and env is not None and not env.done:
        commands, notes = env.admissible_commands(), env.command_notes()

        def run(command: str) -> None:
            model.act(command)
            force_update()

        solara.Markdown("**Moverse** (un pasillo a la vez; pasa el mouse para ver las horas)")
        with solara.Row(style={"flex-wrap": "wrap", "gap": "6px"}):
            for command in [c for c in commands if c.startswith("go to")]:
                with solara.Tooltip(notes.get(command, "")):
                    solara.Button(command, on_click=lambda c=command: run(c), small=True, outlined=True,
                                  color="primary", style=_EXACT)
        actions = [c for c in commands if c.startswith(("recharge", "take", "give"))]
        if actions:
            solara.Markdown("**Acciones aquí**")
            with solara.Row(style={"flex-wrap": "wrap", "gap": "6px"}):
                for command in actions:
                    solara.Button(command, on_click=lambda c=command: run(c), small=True, color="success",
                                  style=_EXACT)
        solara.Markdown(f"**Esperar** (de 1 a {MAX_WAIT} h; se corta si llega un robot)")
        with solara.Row(style={"align-items": "center", "gap": "8px"}):
            solara.InputInt("Horas", value=hours, on_value=lambda v: set_hours(v or 1), dense=True,
                            style={"max-width": "110px"})
            solara.Button("Esperar", on_click=lambda: run(f"wait {hours}"), small=True)
    text = model.turn_message if model.source == "live" else model.observation_now()
    summary = ("Lo que lee el agente en este turno" if model.source == "live"
               else "Lo que leyó el agente (su última observación)")
    with solara.Details(summary=summary):
        solara.Preformatted(text or "")
    with solara.Details(summary="La misión (como la lee el agente)"):
        solara.Markdown(model.objective)


@solara.component
def ClockPanel(model: ColonyViz):
    update_counter.get()
    frame = model.frame
    daylight = frame.get("daylight")
    light = "" if daylight is None else (" · ☀️ día" if daylight else " · 🌙 noche")
    left = max(0, model.horizon - frame["tick"])
    solara.Markdown(f"#### 🕒 Sol {frame['sol']}, {frame['hour']:02d}:00{light}\n"
                    f"Hora **{frame['tick']}** de **{model.horizon}** · quedan **{left} h** · "
                    f"{len(model.past_decisions())} decisiones")
    solara.HTML(tag="div", unsafe_innerHTML=render_timeline(model.segments(), frame["tick"], model.horizon))
    solara.HTML(tag="div", unsafe_innerHTML=kinds_legend_html())
    solara.Markdown("**Bitácora** (lo más reciente arriba)")
    solara.HTML(tag="div", unsafe_innerHTML=logbook_html(model))


def draw_levels(model: ColonyViz) -> Figure:
    fig = Figure(figsize=(7.4, 2.5), dpi=100)
    ax = fig.subplots()
    frames = model.frames[: model.index + 1]
    ticks = [f["tick"] for f in frames]
    known = model.knowledge()
    ax.axhspan(0, 20, color="#e74c3c", alpha=0.08)
    # Lo que creía la memoria en cada decisión (punteado): muestra cuánto se desactualiza lo que no está mirando
    believed = [d for d in model.decisions if d.get("estimate") and d["tick"] <= model.tick]
    for i, mid in enumerate(model.frame["modules"]):
        seen = mid in known.modules
        label = model.labels["modules"].get(mid, mid) + ("" if seen else " (no vista)")
        line, = ax.plot(ticks, [f["modules"][mid]["level"] for f in frames], label=label,
                        color=MODULE_COLORS[i % len(MODULE_COLORS)], alpha=1.0 if seen else 0.35,
                        lw=2 if seen else 1.2)
        points = [(d["tick"], d["estimate"]["modules"][mid]) for d in believed if mid in d["estimate"]["modules"]]
        if points:
            ax.plot(*zip(*points), ls=":", marker=".", color=line.get_color(), alpha=0.8)
    ax.axvline(model.tick, color="#566573", ls="--", lw=1)
    ax.text(model.tick, 103, " ahora", fontsize=8, color="#566573", va="bottom")
    ax.set_xlim(0, max(model.horizon, 1))
    ax.set_ylim(0, 112)
    ax.set_xlabel("horas desde el inicio")
    ax.set_ylabel("reserva (%)")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


@solara.component
def LevelsPlot(model: ColonyViz):
    update_counter.get()
    if not model.frame["modules"]:
        solara.Markdown("*Esta misión no tiene reservas.*")
        return
    solara.FigureMatplotlib(draw_levels(model), format="png")


# ---------------------------------------------------------------------- vista en vivo (estética nueva, 10-dic)
# Para jugar a mano sabiendo lo mismo que el agente: el mapa con niebla de guerra y lo último visto, tarjetas blancas
# con chips y botones en español (el comando exacto que recibe el LLM va en el tooltip). El replay no cambia.

LIVE_CSS = """
.v-application .v-app-bar.v-toolbar { background: #ffffff !important; color: #26313d !important;
  box-shadow: 0 1px 0 #e6e1d8 !important; }
.v-application .v-app-bar .v-toolbar__title, .v-application .v-app-bar .v-btn:not(.v-btn--active) .v-icon {
  color: #26313d !important; }
.live-page { background: #f7f5f1; padding: 6px 12px 24px; min-height: 100%; }
.v-navigation-drawer .v-btn { background-color: #26313d !important; color: #ffffff !important; }
.live-card { background: #ffffff; color: #26313d; border: 1px solid #e6e1d8; border-radius: 14px;
  padding: 14px 18px 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(60, 45, 25, .06); }
.live-card h3 { font-size: 16px; font-weight: 700; margin: 0 0 6px; color: #26313d; }
.live-card .live-sub { font-size: 13px; color: #6b7682; margin: 0 0 8px; line-height: 1.4; }
.live-chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; margin: 3px 6px 3px 0;
  border: 1px solid #e1e5ea; border-radius: 8px; background: #fafbfc; font-size: 12.5px; color: #3a4552; }
.live-card .v-btn { text-transform: none !important; letter-spacing: 0 !important; border-radius: 8px !important;
  font-weight: 500 !important; }
.live-card .live-move.v-btn { color: #26313d !important; border-color: #d7dde3 !important; background: #fff;
  height: auto !important; min-height: 30px; padding-top: 4px !important; padding-bottom: 4px !important; }
.live-card .live-move.v-btn .v-btn__content { white-space: normal; text-align: left; }
.live-card .live-act.v-btn { background: #1f9d6b !important; color: #fff !important; }
.live-card details summary { font-weight: 600; cursor: pointer; }
"""

ITEM_NAMES = {"spare part": "repuesto"}


def command_label(command: str, note: str = "") -> str:
    """El texto en español de un botón (el comando exacto va en el tooltip). Toma las horas de la nota del comando."""
    hours = re.findall(r"(\d+) h", note)
    extra = " ?" if "unexplored" in note else ""  # La esclusa se ve en el mapa y en el tooltip
    if command.startswith("go to road to "):
        place = command.removeprefix("go to road to ")
        span = f" ({hours[0]} + {hours[1]} h)" if len(hours) >= 2 else ""
        return f"Camino a {place}{extra}{span}"
    if command.startswith("go to "):
        place = command.removeprefix("go to ")
        return f"Bajar en {place}{extra}" + (f" ({hours[0]} h)" if hours else "")
    if command.startswith("recharge "):
        return f"Recargar {command.removeprefix('recharge ')}"
    if match := re.match(r"take (.+) from (\S+)", command):
        return f"Recoger {ITEM_NAMES.get(match[1], match[1])} de {match[2]}"
    if match := re.match(r"give (.+) to (\S+)", command):
        return f"Entregar {ITEM_NAMES.get(match[1], match[1])} a {match[2]}"
    return command


def _chip(icon: str, text: str) -> str:
    return f'<span class="live-chip"><span>{icon}</span>{escape(text)}</span>'


def live_chips(model: ColonyViz) -> str:
    """Los chips del estado del robot: dónde está, lo que ve, lo que lleva y cuánto ha explorado."""
    know = model.live_know
    player = model.frame["player"]
    if player.get("sector"):
        where = player["sector"]
    elif player.get("road"):
        where = f"camino {player['road'][0]}–{player['road'][1]}"
    else:
        where = "en movimiento"
    carrying = [ITEM_NAMES.get(c, c) for c in player.get("carrying") or []]
    here = [m for mid, (t, _, m) in know.modules.items() if t == know.now and know.here]
    chips = [_chip("📍", f"Ubicación: {where}")]
    chips += [_chip("👀", f"{m.get('label', '')}: {m['level']:.0f} %") for m in here]
    chips += [_chip("🤖", f"{r.get('label', rid)}: {r.get('activity', '')}")
              for rid, (t, _, r) in know.robots.items() if t == know.now and know.here]
    chips.append(_chip("🎒", f"Carga: {', '.join(carrying) if carrying else 'vacío'}"))
    chips.append(_chip("🗺️", f"Sectores: {len(know.visited)} explorados · {len(know.sectors)} conocidos"))
    if model.env is not None and model.env.model.modules:
        chips.append(_chip("🔋", f"Reservas vistas: {len(know.modules)}"))
    return "".join(chips)


@solara.component
def LiveMap(model: ColonyViz):
    update_counter.get()
    env = model.env
    subtitle = f"{env.level_name} · semilla {env.seed}" if env is not None else ""
    left = max(0, model.horizon - model.frame["tick"])
    svg = render_live_map(model.frame, model.live_know, model.layout, subtitle, left)
    solara.HTML(tag="div", unsafe_innerHTML=svg, style={"width": "100%"})


def draw_observed(model: ColonyViz) -> Figure:
    """Lo que sabe de las reservas: cada vez que vio cada una (puntos) y, desde la última, una línea punteada plana
    (lo último visto, tal cual): entre dos visitas no sabe qué pasó.
    """
    fig = Figure(figsize=(7.4, 2.3), dpi=100)
    ax = fig.subplots()
    now = model.live_know.now
    for i, (mid, points) in enumerate(sorted(model.observed.items())):
        color = MODULE_COLORS[i % len(MODULE_COLORS)]
        ticks, levels = zip(*points)
        label = model.labels["modules"].get(mid, mid)
        ax.plot(ticks, levels, "o", color=color, ms=5, label=label)
        ax.plot([ticks[-1], now], [levels[-1], levels[-1]], ls=":", color=color, lw=1.4)
    ax.axvline(now, color="#8a949f", ls="--", lw=1)
    ax.set_xlim(0, max(model.horizon, 1))
    ax.set_ylim(0, 105)
    ax.set_xlabel("hora de la partida", fontsize=9, color="#4a5562")
    ax.set_ylabel("nivel visto (%)", fontsize=9, color="#4a5562")
    ax.tick_params(labelsize=8, colors="#4a5562")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9d0d7")
    ax.grid(alpha=0.25)
    if model.observed:
        ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    return fig


@solara.component
def LiveLevels(model: ColonyViz):
    update_counter.get()
    if model.env is None or not model.env.model.modules:
        return
    with solara.Column(classes=["live-card"], gap="2px"):
        solara.HTML(tag="h3", unsafe_innerHTML="Lo que sabe de las reservas")
        solara.HTML(tag="p", classes=["live-sub"], unsafe_innerHTML=(
            "Cada punto es una vez que vio la reserva; la línea punteada es lo último visto. Entre dos visitas no sabe "
            "qué pasó: eso es lo que tiene que proyectar la memoria."))
        if model.observed:
            solara.FigureMatplotlib(draw_observed(model), format="png")
        else:
            solara.HTML(tag="p", classes=["live-sub"], unsafe_innerHTML="<i>Aún no ha visto ninguna reserva.</i>")


@solara.component
def LivePanel(model: ColonyViz):
    update_counter.get()
    hours, set_hours = solara.use_state(4)
    env = model.env
    if model.error:
        solara.Warning(model.error)
    with solara.Column(classes=["live-card"], gap="2px"):
        solara.HTML(tag="h3", unsafe_innerHTML="Estado del robot")
        solara.HTML(tag="p", classes=["live-sub"], unsafe_innerHTML=(
            "Eres el robot amarillo marcado <b>TÚ</b>: un robot de mantenimiento que solo percibe el lugar donde "
            "está. El mapa muestra solo lo que ha descubierto."))
        solara.HTML(tag="div", unsafe_innerHTML=live_chips(model))
        if model.result:
            outcome = describe_outcome(model.result, model.labels["modules"]) or str(model.result.get("status"))
            solara.Success(f"Terminó: {outcome} ({model.result.get('steps')} decisiones).")
    if env is None or env.done:
        return
    commands, notes = env.admissible_commands(), env.command_notes()

    def run(command: str) -> None:
        model.act(command)
        force_update()

    with solara.Column(classes=["live-card"], gap="6px"):
        solara.HTML(tag="h3", unsafe_innerHTML="Movimiento")
        solara.HTML(tag="p", classes=["live-sub"], unsafe_innerHTML=(
            "Un pasillo a la vez: primero al camino, después se baja en un extremo. \"?\": aún no lo explora; pasa el "
            "mouse para ver el comando que recibe el agente."))
        with solara.Row(style={"flex-wrap": "wrap", "gap": "8px"}):
            for command in [c for c in commands if c.startswith("go to")]:
                note = notes.get(command, "")
                with solara.Tooltip(f"{command}  ({note})" if note else command):
                    solara.Button(command_label(command, note), icon_name="mdi-arrow-right", outlined=True,
                                  small=True, classes=["live-move"], on_click=lambda c=command: run(c))
        actions = [c for c in commands if c.startswith(("recharge", "take", "give"))]
        if actions:
            solara.HTML(tag="h3", unsafe_innerHTML="Acciones aquí", style={"margin-top": "8px"})
            with solara.Row(style={"flex-wrap": "wrap", "gap": "8px"}):
                for command in actions:
                    icon = "mdi-lightning-bolt" if command.startswith("recharge") else "mdi-hand-extended"
                    with solara.Tooltip(command):
                        solara.Button(command_label(command), icon_name=icon, small=True, classes=["live-act"],
                                      on_click=lambda c=command: run(c))
        solara.HTML(tag="h3", unsafe_innerHTML="Esperar", style={"margin-top": "8px"})
        solara.HTML(tag="p", classes=["live-sub"],
                    unsafe_innerHTML=f"De 1 a {MAX_WAIT} h; se corta si llega un robot.")
        with solara.Row(style={"align-items": "center", "gap": "10px"}):
            solara.InputInt("Horas", value=hours, on_value=lambda v: set_hours(v or 1), dense=True,
                            style={"max-width": "110px"})
            with solara.Tooltip(f"wait {hours}"):
                solara.Button("Esperar", icon_name="mdi-timer-sand", outlined=True, small=True,
                              classes=["live-move"], on_click=lambda: run(f"wait {hours}"))
    with solara.Column(classes=["live-card"], gap="2px"):
        with solara.Details(summary="Lectura del agente (turno actual)"):
            solara.Preformatted(model.turn_message or "")
        with solara.Details(summary="La misión (como la lee el agente)"):
            solara.Markdown(model.objective)


@solara.component
def LiveClock(model: ColonyViz):
    update_counter.get()
    frame = model.frame
    daylight = frame.get("daylight")
    light = "" if daylight is None else (" · Día" if daylight else " · Noche")
    icon = "☀️" if daylight is not False else "🌙"
    left = max(0, model.horizon - frame["tick"])
    with solara.Column(classes=["live-card"], gap="4px"):
        solara.HTML(tag="h3", unsafe_innerHTML="Progreso del sol")
        solara.HTML(tag="div", unsafe_innerHTML=(
            f'<div style="font-size:17px;font-weight:700;margin:2px 0">{icon} Sol {frame["sol"]}, '
            f'{frame["hour"]:02d}:00{light}</div><div class="live-sub">Hora {frame["tick"]} de {model.horizon} · '
            f'quedan {left} h · {len(model.past_decisions())} decisiones</div>'))
        solara.HTML(tag="div", unsafe_innerHTML=render_timeline(model.segments(), frame["tick"], model.horizon))
        solara.HTML(tag="div", unsafe_innerHTML=kinds_legend_html())
        with solara.Details(summary="Bitácora (lo más reciente arriba)"):
            solara.HTML(tag="div", unsafe_innerHTML=logbook_html(model))


# Distribución inicial de la grilla de SolaraViz (12 columnas): mapa y reservas a la izquierda; tu robot y el reloj a
# la derecha. La de Mesa pone cada componente en media pantalla y bajo, y el mapa queda cortado.
LAYOUT = [
    {"i": 0, "x": 0, "y": 0, "w": 8, "h": 18, "moved": False},
    {"i": 1, "x": 8, "y": 0, "w": 4, "h": 16, "moved": False},
    {"i": 2, "x": 8, "y": 16, "w": 4, "h": 16, "moved": False},
    {"i": 3, "x": 0, "y": 18, "w": 8, "h": 9, "moved": False},
]
_mesa_solara_viz.make_initial_grid_layout = lambda n: LAYOUT[:n] if n <= len(LAYOUT) else _mesa_initial_layout(n)


REPLAY_PARAMS = {
    "source": "replay",
    "run_dir": {"type": "InputText", "value": os.getenv("COLONY_RUN", ""), "label": "Carpeta de la partida"},
}
VIEWS = {"live": "En vivo", "replay": "Replay"}
COMPONENTS = [(ColonyMap, 0), (RobotPanel, 0), (ClockPanel, 0), (LevelsPlot, 0)]


def current_params(params: dict[str, Any], model: ColonyViz) -> dict[str, Any]:
    """Los parámetros de una vista con los valores de su partida actual (no los iniciales)."""
    return {name: {**spec, "value": model.args.get(name, spec["value"])} if isinstance(spec, dict) else spec
            for name, spec in params.items()}


def _title(model: ColonyViz) -> str:
    return model.env.spec.name if model.env is not None and model.env.spec.name else "Colonia Ares"


# Un modelo por vista: al cambiar de vista y volver, la partida sigue donde estaba
view = solara.reactive("replay" if os.getenv("COLONY_RUN") else "live")
models = {"live": solara.reactive(ColonyViz(world=os.getenv("COLONY_WORLD", ""))),
          "replay": solara.reactive(ColonyViz(source="replay", run_dir=os.getenv("COLONY_RUN", "")))}


def level_choices(world: str) -> list[str]:
    """Los niveles del mundo (los de Colonia Ares si el archivo no se puede leer; vacío si es de un solo nivel)."""
    try:
        return world_levels(world.strip() or ARES_WORLD)
    except (WorldConfigError, OSError):
        return world_levels(ARES_WORLD)


def level_title(world: str, level: str) -> str:
    try:
        return load_world(world.strip() or ARES_WORLD, level)["level_title"]
    except (WorldConfigError, OSError):
        return ""


@solara.component
def NewGameForm():
    """Partida nueva en vivo: mundo, nivel (que trae la misión) y semilla (parte con los de la partida actual)."""
    current = models["live"].value.args
    world, set_world = solara.use_state(current["world"])
    level, set_level = solara.use_state(current["level"])
    seed, set_seed = solara.use_state(int(current["seed"]))
    levels = level_choices(world)
    if levels and level not in levels:
        level = levels[0]

    def start() -> None:
        models["live"].set(ColonyViz(level=level if levels else "", seed=seed, world=world))

    with solara.Card("Partida nueva"):
        solara.InputText("Archivo de mundo (vacío = Colonia Ares)", value=world, on_value=set_world)
        if levels:
            solara.Select("Nivel", value=level, values=levels, on_value=set_level)
            if title := level_title(world, level):
                solara.Markdown(f"*{level_name(level)}: {title}*")
        solara.SliderInt("Semilla", value=seed, min=0, max=99, on_value=set_seed)
        solara.Button("Empezar partida", on_click=start, color="primary", block=True)


@solara.component
def LiveView():
    """Para jugar a mano: sin los controles de simulación de SolaraViz (play, step, intervalos). El mapa y el gráfico
    a la izquierda; el robot, los comandos y el reloj a la derecha.
    """
    model = models["live"].value
    solara.Style(LIVE_CSS)
    with solara.AppBar():
        solara.AppBarTitle(f"{_title(model)} · En vivo")
        solara.lab.ThemeToggle()
    with solara.Sidebar():
        NewGameForm()
    with solara.Div(classes=["live-page"]):
        with solara.Columns([8, 4], gutters_dense=True):
            with solara.Column(gap="0px"):
                with solara.Column(classes=["live-card"], style={"padding": "10px"}):
                    LiveMap(model)
                LiveLevels(model)
            with solara.Column(gap="0px"):
                LivePanel(model)
                LiveClock(model)


@solara.component
def ReplayView():
    model = models["replay"]
    SolaraViz(model, components=COMPONENTS, model_params=current_params(REPLAY_PARAMS, model.value),
              name=f"{_title(model.value)} · Replay", play_interval=400)


@solara.component
def Layout(children=[]):  # noqa: B006  (firma que espera Solara)
    """El diseño de la página, montado de nuevo en cada vista (`key`). Solara lleva la barra lateral a este diseño y
    ahí compara los controles por posición: sin la `key`, los controles de una vista quedarían vivos en la otra
    (RESET en el replay creaba una partida en vivo).
    """
    solara.AppLayout(children=children).key(view.value)


@solara.component
def Page():
    with solara.AppBar():
        # Los botones llevan la etiqueta (ToggleButtonsSingle arma un botón por valor)
        by_label = {label: key for key, label in VIEWS.items()}
        solara.ToggleButtonsSingle(value=VIEWS[view.value], values=list(by_label), dense=True,
                                   on_value=lambda label: view.set(by_label[label]), style={"margin-left": "12px"})
    LiveView() if view.value == "live" else ReplayView()


page = Page
