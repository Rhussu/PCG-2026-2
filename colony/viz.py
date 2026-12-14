"""Visualización de la Colonia Ares (Solara): la demo del entorno.

    solara run colony/viz.py                                    # en vivo: Colonia Ares (Level 1K), el robot lo manejas tú
    COLONY_WORLD=worlds/mi_colonia.yaml solara run colony/viz.py  # en vivo, un mundo escrito en un archivo
    COLONY_RUN=test_results/colony_<id> solara run colony/viz.py  # replay de una partida grabada

Dos vistas con el mismo diseño (se cambian arriba, y cada una conserva su partida):
- **En vivo**: la juega una persona sabiendo lo mismo que el agente. El mapa muestra solo lo que el robot descubrió y lo
  último que vio; los botones están en español y el comando exacto va en el tooltip. En la barra lateral se elige nivel,
  semilla, cantidad de sectores y mundo.
- **Replay**: una partida grabada de un agente, hora a hora. El mapa muestra la colonia verdadera (con lo que el robot no
  ha visto, atenuado) o solo lo que sabía el agente. En la barra lateral se elige la partida.

Las dos comparten el mapa (`colony.viz_map`), el estado del robot, el reloj con la bitácora y el gráfico de reservas.

Por SSH: `ssh -L 8765:localhost:8765 <usuario>@magi.inf.udec.cl` y abrir http://localhost:8765.
"""
from __future__ import annotations

import asyncio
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

import solara  # noqa: E402
import solara.lab  # noqa: E402

from agente.prompts import build_turn_message  # noqa: E402
from colony.config import ARES_WORLD, WorldConfigError, level_name, load_world, world_levels  # noqa: E402
from colony.env import MAX_WAIT, ColonyEnv  # noqa: E402
from colony.generator import MAX_SECTORS  # noqa: E402
from colony.outcome import describe_outcome  # noqa: E402
from colony.viz_map import (  # noqa: E402
    ACTION_COLORS, Knowledge, action_kind, knowledge_from, render_levels, render_map, render_timeline, settled)
from colony.viz_map import Layout as MapLayout  # noqa: E402  (no `Layout`: Solara lo tomaría como diseño de página)

RESULTS_DIR = Path(_ROOT) / "test_results"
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


def saved_games(root: Path = RESULTS_DIR, limit: int = 200) -> list[str]:
    """Las carpetas con una partida grabada (sueltas o dentro de un lote), de la más nueva a la más vieja, relativas a
    la raíz del proyecto si están en ella.
    """
    logs = [*root.glob("*/truth.jsonl"), *root.glob("*/*/truth.jsonl"), *root.glob("*/*/*/truth.jsonl")]
    logs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return [os.path.relpath(path.parent, _ROOT) if path.is_relative_to(_ROOT) else str(path.parent)
            for path in logs[:limit]]


class ColonyViz:
    """La partida que se muestra: una grabada (se recorre hora a hora con `index`) o una en vivo (cada botón es una
    acción).
    """

    def __init__(self, source: str = "live", run_dir: str = "", level: str = "", seed: int = 0, world: str = "",
                 sectors: int | None = None) -> None:
        # Con qué se creó: la barra lateral los muestra al volver a esta vista
        self.args = {"run_dir": run_dir, "level": str(level or ""), "world": world, "seed": seed, "sectors": sectors}
        self.map_known = False
        self.source = source if source in ("live", "replay") else "live"
        self.error: str | None = None
        self.index = 0
        self.decisions: list[dict[str, Any]] = []
        self.observations: list[tuple[int, str]] = []
        self.turn_message: str | None = None
        self.live_know = Knowledge()  # En vivo: lo que sabe el robot (lo que percibe el agente en cada decisión)
        self._known: tuple[int, Knowledge] | None = None
        self.env: ColonyEnv | None = None
        self.result: dict[str, Any] | None = None
        self.frames: list[dict[str, Any]] = []
        if self.source == "replay":
            self._load_replay(run_dir.strip())
        else:
            self._start_live(str(level), int(seed), world.strip(), sectors)

    @property
    def ready(self) -> bool:
        """Si hay una partida que mostrar (un replay sin partida elegida no la tiene)."""
        return bool(self.frames)

    def _load_replay(self, run_dir: str) -> None:
        if not run_dir:
            return
        path = Path(run_dir) if Path(run_dir).is_absolute() else Path(_ROOT) / run_dir
        try:
            header, frames, session = load_run(path)
            self.layout = MapLayout.from_rules(header["rules"])
        except (OSError, StopIteration, json.JSONDecodeError) as exc:
            self.error = f"No se pudo leer la partida en '{run_dir}': {exc}"
            return
        except ValueError as exc:  # Un log viejo, sin el mapa
            self.error = str(exc)
            return
        self.frames = frames
        self.map_known = bool(header.get("map_known", False))  # Las partidas viejas descubrían el mapa
        self.agent_name = (session or {}).get("agent", {}).get("agent_type", "agente")
        self.objective = (session or {}).get("environment", {}).get("objective", "")
        self.horizon = header["horizon"]
        self.name = header["rules"].get("name") or "Colonia Ares"
        self.subtitle = f"{level_name(header.get('level'))} · semilla {header['seed']} · {self.agent_name}"
        self.decisions = decisions_from_session(session)
        self.observations = [(e.get("tick", 0), e["text"]) for e in (session or {}).get("transcript", [])
                             if e.get("role") == "agent"]
        self.result = (session or {}).get("result")
        self.start_hour = self.frames[0]["hour"]

    def _start_live(self, level: str, seed: int, world: str, sectors: int | None) -> None:
        try:
            self.env = ColonyEnv(level or None, seed, world=world or None,
                                 generate={"sectors": int(sectors)} if sectors else None)
            obs, infos = self.env.reset()
        except (ValueError, OSError) as exc:
            self.error = f"{exc} Se abre Colonia Ares, Level 1K."
            world, self.args["sectors"] = "", None
            self.env = ColonyEnv("1K", seed)
            obs, infos = self.env.reset()
        self.args.update(level=self.env.level or "", world=world)  # El nivel y el mundo que se abrieron de verdad
        self.map_known = self.env.map_known
        self.frames = self.env.truth
        self.name = self.env.spec.name or "Colonia"
        self.subtitle = f"{self.env.level_name} · semilla {seed}"
        self.layout = MapLayout.from_spec(self.env.spec)
        if self.map_known:
            self.live_know.edges = {frozenset(edge) for edge in self.layout.corridors}
        self.agent_name = "tú (manual)"
        self.objective = self.env.objective
        self.horizon = self.env.horizon
        self.start_hour = self.env.spec.start_hour
        self._remember(obs, infos)

    def _remember(self, observation: str, infos: dict[str, Any]) -> None:
        self.observations.append((self.env.model.tick, observation))
        self.live_know.ingest(infos["perception"])
        commands = {"admissible_commands": infos["admissible_commands"], "command_notes": infos["command_notes"]}
        manual = infos.get("manual") or {}
        self.turn_message = build_turn_message("", observation, "admissible", commands, infos["objective"],
                                               manual.get("text") if manual.get("show") == "every_turn" else None)
        if self.env.done:
            self.result = {"status": self.env.status, "steps": len(self.decisions), **self.env.outcome()}

    @property
    def frame(self) -> dict[str, Any]:
        """El frame que se muestra, con el jugador donde quedó: el log registra el último tick de un movimiento antes de
        que llegue. En vivo, el último es el estado actual.
        """
        if self.env is not None and self.index == len(self.frames) - 1:
            return {**self.frames[-1], **self.env.model.snapshot()}
        return {**self.frames[self.index], "player": settled(self.frames, self.index)}

    @property
    def tick(self) -> int:
        return self.frame["tick"]

    @property
    def last(self) -> int:
        return len(self.frames) - 1

    @property
    def finished(self) -> bool:
        """Si se está mostrando el final de la partida (y hay un resultado que contar)."""
        return bool(self.result) and (self.source == "live" or self.index == self.last)

    def clock(self, tick: int) -> str:
        absolute = self.start_hour + tick
        return f"sol {1 + absolute // 24} · {absolute % 24:02d}:00"

    def knowledge(self) -> Knowledge:
        """Lo que sabe el robot en el momento que se muestra."""
        if self.source == "live":
            return self.live_know
        if self._known is None or self._known[0] != self.index:  # Lo piden varias tarjetas en cada dibujo
            self._known = (self.index, knowledge_from(self.frames, self.layout, self.index, self.map_known))
        return self._known[1]

    def past_decisions(self) -> list[dict[str, Any]]:
        """Las decisiones tomadas hasta el momento que se muestra."""
        if self.source == "live":
            return self.decisions
        return self.decisions[: self._decision_number()]

    def _decision_number(self) -> int:
        """Cuántas decisiones se habían tomado. El log trae el número en cada hora; las que no gastan tiempo (inválidas)
        no dejan ninguna, así que cuentan desde la hora en que se tomaron.
        """
        untimed = sum(1 for d in self.decisions if d["tick"] <= self.tick and not d.get("ticks"))
        timed = sum(1 for d in self.decisions if d.get("ticks") and d["tick"] < self.tick)
        return min(len(self.decisions), timed + untimed)

    def current_decision(self) -> dict[str, Any] | None:
        """La última decisión tomada hasta el momento que se muestra."""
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

    def estimate_now(self) -> dict[str, Any] | None:
        """Lo que creía la memoria del agente al decidir en esta hora (None si esta hora no decidió o no se guardó)."""
        return next((d["estimate"] for d in self.decisions if d["tick"] == self.tick and d.get("estimate")), None)

    def act(self, command: str) -> None:
        """Ejecuta un comando en vivo."""
        if self.env is None or self.env.done:
            return
        tick = self.env.model.tick
        obs, _, _, infos = self.env.step(command)
        self.decisions.append({"tick": tick, "action": command, "feedback": infos["feedback"], "ticks": infos["ticks"],
                               "valid": infos["valid"], "estimate": None})
        self._remember(obs, infos)
        self.index = self.last

    def seek(self, index: int) -> None:
        self.index = max(0, min(int(index), self.last))

    def jump(self, direction: int) -> None:
        """Al inicio de la decisión siguiente (1) o de la anterior (-1) del replay."""
        starts = sorted({d["tick"] for d in self.decisions} | {self.frames[0]["tick"], self.frames[-1]["tick"]})
        ticks = [t for t in starts if (t > self.tick if direction > 0 else t < self.tick)]
        if ticks:
            target = ticks[0] if direction > 0 else ticks[-1]
            self.seek(next(i for i, f in enumerate(self.frames) if f["tick"] >= target))


# ---------------------------------------------------------------------- textos de los paneles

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
    return f'<span class="colony-chip"><span>{icon}</span>{escape(text)}</span>'


def status_chips(model: ColonyViz) -> str:
    """Los chips del estado del robot: dónde está, lo que ve, lo que lleva y cuánto ha explorado."""
    know, player, layout = model.knowledge(), model.frame["player"], model.layout

    def place(where) -> str:
        return f"camino {where[0]}–{where[1]}" if isinstance(where, list) else str(where)
    if player.get("sector"):
        where = player["sector"]
    elif player.get("road"):
        where = place(player["road"])
    else:
        where = f"de {place(player.get('transit_from'))} a {place(player.get('transit_to'))}"
    carrying = [ITEM_NAMES.get(c, c) for c in player.get("carrying") or []]
    chips = [_chip("📍", f"Ubicación: {where}")]
    chips += [_chip("👀", f"{layout.reserves[mid][0]}: {m['level']:.0f} %"
                    + (f" (llena en {m['charge_left']} h)" if m.get("charge_left") is not None else ""))
              for mid, (t, _, m) in know.modules.items() if t == know.now and know.here]
    chips += [_chip("🤖", f"{layout.robots[rid][0]}: "
                    + (f"descansa ({r['resting']} h para el amanecer)" if r.get("resting") else r.get("activity", "")))
              for rid, (t, _, r) in know.robots.items() if t == know.now and know.here]
    chips += [_chip("🌪️", f"Tormenta sobre {sector}: caminos cerrados") for t, sector in know.storms.values() if t == know.now]
    chips.append(_chip("🎒", f"Carga: {', '.join(carrying) if carrying else 'vacío'}"))
    chips.append(_chip("🗺️", f"Sectores: {len(know.visited)} explorados · {len(know.sectors)} conocidos"
                       + (f" de {len(layout.sectors)}" if model.source == "replay" else "")))
    if layout.reserves:
        chips.append(_chip("🔋", f"Reservas vistas: {len(know.modules)}"
                           + (f" de {len(layout.reserves)}" if model.source == "replay" else "")))
    return "".join(chips)


def outcome_text(model: ColonyViz) -> str:
    # Partidas viejas (con ganar o perder) no traen estas métricas: se muestra solo cómo terminó
    labels = {mid: label for mid, (label, _) in model.layout.reserves.items()}
    outcome = describe_outcome(model.result, labels) or str(model.result.get("status"))
    return f"Terminó: {outcome} ({model.result.get('steps')} decisiones)."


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


# ---------------------------------------------------------------------- estilo

STYLE = """
.v-application .v-app-bar.v-toolbar { background: #ffffff !important; color: #26313d !important;
  box-shadow: 0 1px 0 #e6e1d8 !important; }
.v-application .v-app-bar .v-toolbar__title, .v-application .v-app-bar .v-icon { color: #26313d !important; }
.v-application.v-theme--dark .v-app-bar.v-toolbar { background: #1e242b !important; color: #e8ecf0 !important;
  box-shadow: 0 1px 0 #323a43 !important; }
.v-application.v-theme--dark .v-app-bar .v-toolbar__title, .v-application.v-theme--dark .v-app-bar .v-icon {
  color: #e8ecf0 !important; }
.v-application.v-theme--dark .solara-markdown, .v-application.v-theme--dark .solara-markdown * { color: #e8ecf0 !important; }
.v-application .v-btn.bg-primary { background-color: #14794f !important; color: #ffffff !important; }
.colony-page .row, .colony-page .col, .colony-page .v-sheet:not(.v-alert):not(.colony-card) { background: transparent !important; }
.colony-page .colony-card { background: var(--card) !important; }
.colony-card .colony-icon.v-btn { min-width: 38px !important; padding: 0 8px !important; }
.colony-page { --page: #f7f5f1; --card: #ffffff; --line: #e6e1d8; --ink: #26313d; --soft: #5f6b77; --chip: #fafbfc;
  --chip-line: #e1e5ea; background: var(--page); padding: 6px 12px 24px; min-height: 100vh; }
.v-theme--dark .colony-page { --page: #14181d; --card: #1e242b; --line: #323a43; --ink: #e8ecf0; --soft: #a5b0bb;
  --chip: #272e36; --chip-line: #3a434d; }
.colony-card { background: var(--card); color: var(--ink); border: 1px solid var(--line); border-radius: 14px;
  padding: 14px 18px 16px; margin: 0 0 14px !important; box-shadow: 0 1px 3px rgba(60, 45, 25, .06); }
.colony-card h3 { font-size: 16px; font-weight: 700; margin: 0 0 6px; color: var(--ink); }
.colony-card .colony-sub { font-size: 13px; color: var(--soft); margin: 0 0 8px; line-height: 1.4; }
.colony-chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; margin: 3px 6px 3px 0;
  border: 1px solid var(--chip-line); border-radius: 8px; background: var(--chip); font-size: 12.5px; color: var(--ink); }
.colony-card .v-btn { text-transform: none !important; letter-spacing: 0 !important; border-radius: 8px !important;
  font-weight: 500 !important; }
.colony-card .colony-move.v-btn { color: var(--ink) !important; border-color: var(--chip-line) !important;
  background: var(--chip) !important; height: auto !important; min-height: 30px; padding-top: 4px !important;
  padding-bottom: 4px !important; }
.colony-card .colony-move.v-btn .v-btn__content { white-space: normal; text-align: left; }
.colony-card .colony-act.v-btn, .colony-card .colony-act.v-btn .v-icon { background: #14794f !important;
  color: #ffffff !important; }
.colony-card details summary { font-weight: 600; cursor: pointer; }
.colony-card .v-expansion-panel { background: transparent !important; color: var(--ink) !important; }
.colony-card code { background: var(--chip); color: var(--ink); }
"""


# ---------------------------------------------------------------------- componentes comunes a las dos vistas

version = solara.reactive(0)  # La partida es un objeto que cambia por dentro: esto avisa que hay que volver a dibujar


def refresh() -> None:
    version.value += 1


def _card(title: str, sub: str = "") -> None:
    solara.HTML(tag="h3", unsafe_innerHTML=title)
    if sub:
        solara.HTML(tag="p", classes=["colony-sub"], unsafe_innerHTML=sub)


@solara.component
def MapCard(model: ColonyViz, truth: bool = False):
    version.get()
    svg = render_map(model.frame, model.knowledge(), model.layout, truth, model.estimate_now() if truth else None,
                     model.subtitle, max(0, model.horizon - model.tick))
    with solara.Column(classes=["colony-card"], style={"padding": "10px"}):
        solara.HTML(tag="div", unsafe_innerHTML=svg, style={"width": "100%"})


@solara.component
def StatusCard(model: ColonyViz):
    version.get()
    if model.error:
        solara.Warning(model.error)
    who = ("Eres el robot amarillo marcado <b>TÚ</b>: un robot de mantenimiento que solo percibe el lugar donde está. El "
           "mapa muestra solo lo que ha descubierto." if model.source == "live" else
           f"El robot amarillo lo maneja <b>{escape(model.agent_name)}</b>: solo percibe el lugar donde está.")
    with solara.Column(classes=["colony-card"], gap="2px"):
        _card("Estado del robot", who)
        solara.HTML(tag="div", unsafe_innerHTML=status_chips(model))
        if model.finished:
            solara.Success(outcome_text(model))


@solara.component
def ClockCard(model: ColonyViz):
    version.get()
    frame = model.frame
    daylight = frame.get("daylight")
    icon, light = ("🕒", "") if daylight is None else ("☀️", " · Día") if daylight else ("🌙", " · Noche")
    left = max(0, model.horizon - frame["tick"])
    with solara.Column(classes=["colony-card"], gap="4px"):
        _card("Tiempo")
        solara.HTML(tag="div", unsafe_innerHTML=(
            f'<div style="font-size:17px;font-weight:700;margin:2px 0">{icon} Sol {frame["sol"]}, '
            f'{frame["hour"]:02d}:00{light}</div><div class="colony-sub">Hora {frame["tick"]} de {model.horizon} · '
            f'quedan {left} h · {len(model.past_decisions())} decisiones</div>'))
        solara.HTML(tag="div", unsafe_innerHTML=render_timeline(model.segments(), frame["tick"], model.horizon))
        solara.HTML(tag="div", unsafe_innerHTML=kinds_legend_html())
        with solara.Details(summary="Bitácora (lo más reciente arriba)"):
            solara.HTML(tag="div", unsafe_innerHTML=logbook_html(model))


@solara.component
def ReadingCard(model: ColonyViz):
    """Lo que lee el agente: el mensaje del turno (en vivo) o su última observación (replay), y la misión."""
    version.get()
    live = model.source == "live"
    with solara.Column(classes=["colony-card"], gap="2px"):
        with solara.Details(summary="Lo que lee el agente en este turno" if live else "Lo último que leyó el agente"):
            solara.Preformatted((model.turn_message if live else model.observation_now()) or "")
        with solara.Details(summary="La misión (como la lee el agente)"):
            solara.Markdown(model.objective)


def levels_svg(model: ColonyViz, truth: bool) -> str:
    """El nivel de cada reserva en el tiempo. Lo que sabe el robot: un punto por vez que la vio, unidos por
    una línea y, desde el último, una punteada plana. Con `truth`: el nivel verdadero y, si el agente proyecta, lo que creía en cada decisión.
    """
    layout = model.layout
    if not truth:
        return render_levels(layout, model.tick, model.horizon, {}, model.knowledge().history, flat=True)
    frames = model.frames[: model.index + 1]
    lines = {mid: [(f["tick"], f["modules"][mid]["level"]) for f in frames] for mid in layout.reserves}
    believed: dict[str, list[tuple[int, float]]] = {}
    for d in model.past_decisions():
        for mid, level in ((d.get("estimate") or {}).get("modules") or {}).items():
            believed.setdefault(mid, []).append((d["tick"], level))
    return render_levels(layout, model.tick, model.horizon, lines, believed)


@solara.component
def LevelsCard(model: ColonyViz, truth: bool = False):
    version.get()
    if not model.layout.reserves:
        return
    with solara.Column(classes=["colony-card"], gap="2px"):
        if truth:
            _card("Las reservas", "La línea es el nivel verdadero. Los puntos, si los hay, son lo que creía la memoria del "
                  "agente en cada decisión: cuanto más lejos de la línea, más desactualizada estaba.")
        else:
            _card("Lo que sabe de las reservas", "Cada punto es una vez que vio la reserva y la línea los une; la punteada es "
                  "lo último visto. Entre dos visitas no sabe qué pasó: eso es lo que tiene que proyectar la memoria.")
        if truth or model.knowledge().history:
            solara.HTML(tag="div", unsafe_innerHTML=levels_svg(model, truth))
        else:
            solara.HTML(tag="p", classes=["colony-sub"], unsafe_innerHTML="<i>Aún no ha visto ninguna reserva.</i>")


# ---------------------------------------------------------------------- en vivo

@solara.component
def CommandsCard(model: ColonyViz):
    version.get()
    hours, set_hours = solara.use_state(4)
    env = model.env
    if env is None or env.done:
        return
    commands, notes = env.admissible_commands(), env.command_notes()

    def run(command: str) -> None:
        model.act(command)
        refresh()

    with solara.Column(classes=["colony-card"], gap="6px"):
        _card("Movimiento", "Un pasillo a la vez: primero al camino, después se baja en un extremo. \"?\": aún no lo "
              "explora. Pasa el mouse para ver el comando que recibe el agente.")
        with solara.Row(style={"flex-wrap": "wrap", "gap": "8px", "background": "transparent"}):
            for command in [c for c in commands if c.startswith("go to")]:
                note = notes.get(command, "")
                # La `key` cambia en cada decisión: si no, el cartel del botón apretado quedaría encima de los nuevos
                with solara.Tooltip(f"{command}  ({note})" if note else command).key(f"{len(model.decisions)} {command}"):
                    solara.Button(command_label(command, note), icon_name="mdi-arrow-right", outlined=True,
                                  small=True, classes=["colony-move"], on_click=lambda c=command: run(c))
        if closed := env.perceive()["closed_roads"]:
            solara.HTML(tag="p", classes=["colony-sub"], unsafe_innerHTML=(
                f"🌪️ Cerrado por la tormenta: {escape(', '.join(closed))}."))
        actions = [c for c in commands if c.startswith(("recharge", "take", "give"))]
        if actions:
            solara.HTML(tag="h3", unsafe_innerHTML="Acciones aquí", style={"margin-top": "8px"})
            with solara.Row(style={"flex-wrap": "wrap", "gap": "8px", "background": "transparent"}):
                for command in actions:
                    icon = "mdi-flash" if command.startswith("recharge") else "mdi-swap-horizontal"
                    with solara.Tooltip(command).key(f"{len(model.decisions)} {command}"):
                        solara.Button(command_label(command), icon_name=icon, small=True, classes=["colony-act"],
                                      on_click=lambda c=command: run(c))
        solara.HTML(tag="h3", unsafe_innerHTML="Esperar", style={"margin-top": "8px"})
        solara.HTML(tag="p", classes=["colony-sub"], unsafe_innerHTML=(
            f"De 1 a {MAX_WAIT} h; se corta si llega un robot o cambia una tormenta a la vista."))
        with solara.Row(style={"align-items": "center", "gap": "10px", "background": "transparent"}):
            solara.InputInt("Horas", value=hours, on_value=lambda v: set_hours(v or 1), dense=True,
                            style={"max-width": "110px"})
            with solara.Tooltip(f"wait {hours}"):
                solara.Button("Esperar", icon_name="mdi-timer-sand", outlined=True, small=True,
                              classes=["colony-move"], on_click=lambda: run(f"wait {hours}"))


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


def default_sectors(world: str, level: str) -> int | None:
    """Cuántos sectores genera el mundo (None si el mundo está escrito a mano: su tamaño no se elige)."""
    try:
        return (load_world(world.strip() or ARES_WORLD, level or None).get("generate") or {}).get("sectors")
    except (WorldConfigError, OSError):
        return None


@solara.component
def NewGameForm():
    """Partida nueva en vivo: nivel (que trae la misión), semilla, tamaño del mapa y mundo."""
    current = models["live"].value.args
    world, set_world = solara.use_state(current["world"])
    level, set_level = solara.use_state(current["level"])
    seed, set_seed = solara.use_state(int(current["seed"]))
    sectors, set_sectors = solara.use_state(current["sectors"])
    levels = level_choices(world)
    if levels and level not in levels:
        level = levels[0]
    usual = default_sectors(world, level)

    def start() -> None:
        size = None if usual is None or sectors in (None, usual) else sectors
        models["live"].set(ColonyViz(level=level if levels else "", seed=seed, world=world, sectors=size))

    with solara.Card("Partida nueva"):
        if levels:
            solara.Select("Nivel", value=level, values=levels, on_value=set_level)
            if title := level_title(world, level):
                solara.Markdown(f"*{level_name(level)}: {title}*")
        solara.InputInt("Semilla (cada una es otro mundo)", value=seed, on_value=lambda v: set_seed(max(0, v or 0)))
        if usual is not None:
            solara.SliderInt(f"Sectores: {sectors or usual}", value=sectors or usual, min=5, max=MAX_SECTORS, on_value=set_sectors)
        solara.InputText("Archivo de mundo (vacío = Colonia Ares)", value=world, on_value=set_world)
        solara.Button("Empezar partida", on_click=start, color="primary", block=True)


@solara.component
def LiveView():
    """Para jugar a mano: el mapa y las reservas a la izquierda; el robot, los comandos y el reloj a la derecha."""
    model = models["live"].value
    with solara.Sidebar():
        NewGameForm()
    with solara.Columns([8, 4], gutters_dense=True):
        with solara.Column(gap="0px", style={"background": "transparent"}):
            MapCard(model)
            LevelsCard(model)
        with solara.Column(gap="0px", style={"background": "transparent"}):
            StatusCard(model)
            CommandsCard(model)
            ClockCard(model)
            ReadingCard(model)


# ---------------------------------------------------------------------- replay

SPEEDS = {"lento": 1.2, "normal": 0.6, "rápido": 0.2}  # Segundos por hora de la partida


@solara.component
def PlayerCard(model: ColonyViz):
    """Los controles del replay y la decisión que se está viendo."""
    version.get()
    playing, set_playing = solara.use_state(False)
    speed, set_speed = solara.use_state("normal")

    async def play() -> None:
        while playing and model.index < model.last:
            await asyncio.sleep(SPEEDS[speed])
            model.seek(model.index + 1)
            refresh()
        if playing:
            set_playing(False)
    solara.lab.use_task(play, dependencies=[playing, speed, id(model)])

    def go(action) -> None:
        set_playing(False)
        action()
        refresh()

    def toggle() -> None:
        if not playing and model.index >= model.last:
            model.seek(0)
        set_playing(not playing)
        refresh()

    with solara.Column(classes=["colony-card"], gap="6px"):
        _card("Reproducción", "Las flechas van a la decisión anterior o siguiente; la barra, a cualquier hora.")
        with solara.Row(style={"align-items": "center", "gap": "6px", "background": "transparent", "flex-wrap": "wrap"}):
            for icon, tip, action in (("mdi-skip-backward", "Al inicio", lambda: model.seek(0)),
                                      ("mdi-skip-previous", "Decisión anterior", lambda: model.jump(-1))):
                with solara.Tooltip(tip):
                    solara.Button(icon_name=icon, small=True, outlined=True, classes=["colony-move", "colony-icon"],
                                  on_click=lambda a=action: go(a))
            solara.Button("Pausar" if playing else "Reproducir", icon_name="mdi-pause" if playing else "mdi-play",
                          small=True, classes=["colony-act"], on_click=toggle)
            for icon, tip, action in (("mdi-skip-next", "Decisión siguiente", lambda: model.jump(1)),
                                      ("mdi-skip-forward", "Al final", lambda: model.seek(model.last))):
                with solara.Tooltip(tip):
                    solara.Button(icon_name=icon, small=True, outlined=True, classes=["colony-move", "colony-icon"],
                                  on_click=lambda a=action: go(a))
        solara.SliderInt(f"Hora {model.tick} de {model.frames[-1]['tick']}", value=model.index, min=0, max=model.last,
                         on_value=lambda v: go(lambda: model.seek(v)) if v != model.index else None)
        solara.ToggleButtonsSingle(value=speed, values=list(SPEEDS), dense=True, on_value=set_speed)
        decision = model.current_decision()
        if decision:
            solara.HTML(tag="h3", unsafe_innerHTML="Última decisión", style={"margin-top": "8px"})
            color = ACTION_COLORS[action_kind(decision["action"], decision.get("valid"))]
            solara.HTML(tag="div", unsafe_innerHTML=(
                f'<div style="border-left:4px solid {color};padding:2px 10px;font-size:13.5px;line-height:1.45">'
                f'<b>{escape(model.clock(decision["tick"]))}</b> · <code>{escape(decision["action"])}</code><br>'
                f'{escape(decision["feedback"])}</div>'))


@solara.component
def OpenGameForm():
    """Qué partida grabada se muestra: una de `test_results/` o cualquier carpeta."""
    current = models["replay"].value.args["run_dir"]
    games = solara.use_memo(saved_games, dependencies=[])
    folder, set_folder = solara.use_state(current)

    def show(run_dir: str) -> None:
        set_folder(run_dir)
        models["replay"].set(ColonyViz(source="replay", run_dir=run_dir))

    with solara.Card("Partida grabada"):
        if games:
            solara.Select("En test_results (la más nueva arriba)", value=current if current in games else None,
                          values=games, on_value=lambda v: show(v) if v else None)
        else:
            solara.Markdown("*No hay partidas grabadas en `test_results/`.*")
        solara.InputText("U otra carpeta", value=folder, on_value=set_folder)
        solara.Button("Abrir carpeta", on_click=lambda: show(folder), color="primary", block=True)


WATCH = {"La verdad": True, "Lo que sabía el agente": False}


@solara.component
def ReplayView():
    model = models["replay"].value
    watch, set_watch = solara.use_state("La verdad")
    with solara.Sidebar():
        OpenGameForm()
    if not model.ready:
        with solara.Column(classes=["colony-card"]):
            _card("Elige una partida", "En la barra lateral están las partidas grabadas en <code>test_results/</code>. Para "
                  "grabar una: <code>python main.py colony -l 4 -s 7 -a random</code>.")
            if model.error:
                solara.Warning(model.error)
        return
    truth = WATCH[watch]
    with solara.Columns([8, 4], gutters_dense=True):
        with solara.Column(gap="0px", style={"background": "transparent"}):
            with solara.Row(style={"margin-bottom": "8px", "background": "transparent"}):
                solara.ToggleButtonsSingle(value=watch, values=list(WATCH), dense=True, on_value=set_watch)
            MapCard(model, truth)
            LevelsCard(model, truth)
        with solara.Column(gap="0px", style={"background": "transparent"}):
            PlayerCard(model).key(f"player-{id(model)}")
            StatusCard(model)
            ClockCard(model)
            ReadingCard(model)


# ---------------------------------------------------------------------- la página

VIEWS = {"live": "En vivo", "replay": "Replay"}
view = solara.reactive("replay" if os.getenv("COLONY_RUN") else "live")
# Una partida por vista: al cambiar de vista y volver, sigue donde estaba
models = {"live": solara.reactive(ColonyViz(world=os.getenv("COLONY_WORLD", ""))),
          "replay": solara.reactive(ColonyViz(source="replay", run_dir=os.getenv("COLONY_RUN", "")))}


@solara.component
def Layout(children=[]):  # noqa: B006  (firma que espera Solara)
    """El diseño de la página, montado de nuevo en cada vista (`key`). Solara lleva la barra lateral a este diseño y
    ahí compara los controles por posición: sin la `key`, los controles de una vista quedarían vivos en la otra.
    """
    solara.AppLayout(children=children).key(view.value)


@solara.component
def Page():
    model = models[view.value].value
    solara.Style(STYLE)
    with solara.AppBar():
        solara.AppBarTitle(f"{model.name if model.ready else 'Colonia Ares'} · {VIEWS[view.value]}")
        # Los botones llevan la etiqueta (ToggleButtonsSingle arma un botón por valor)
        by_label = {label: key for key, label in VIEWS.items()}
        solara.ToggleButtonsSingle(value=VIEWS[view.value], values=list(by_label), dense=True,
                                   on_value=lambda label: view.set(by_label[label]), style={"margin-left": "12px"})
        solara.lab.ThemeToggle()
    with solara.Div(classes=["colony-page"]):
        LiveView() if view.value == "live" else ReplayView()


page = Page
