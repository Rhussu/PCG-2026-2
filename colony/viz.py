"""Visualización de la Colonia Ares con SolaraViz.

    solara run colony/viz.py                                    # en vivo (la colonia corre sola o a mano)
    COLONY_RUN=test_results/colony_<id> solara run colony/viz.py  # replay de una partida grabada

Por SSH: `ssh -L 8765:localhost:8765 <usuario>@magi.inf.udec.cl` y abrir http://localhost:8765.

- Replay: avanza tick a tick por `truth.jsonl` y muestra lo que hizo el agente (session.json). Si el agente tenía
  memoria-simulación, dibuja con contorno punteado dónde creía que estaba cada robot.
- En vivo: `idle` espera de a una hora, `random` elige acciones al azar y `manual` muestra botones con los comandos.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import mesa
import solara
from matplotlib.figure import Figure
import mesa.visualization.solara_viz as _mesa_solara_viz
from mesa.visualization import SolaraViz
from mesa.visualization.utils import force_update, update_counter

from colony.env import ColonyEnv
from colony.missions import MISSIONS
from colony.world import CORRIDORS, SECTORS

_mesa_initial_layout = _mesa_solara_viz.make_initial_grid_layout

ROBOT_COLORS = {"M1": "#c0392b", "M2": "#e67e22", "D1": "#2980b9", "E1": "#8e44ad"}
OFFSETS = [(-0.28, -0.3), (0.28, -0.3), (-0.28, 0.32), (0.28, 0.32)]
POLICIES = ("idle", "random", "manual")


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
    """Cada decisión del agente: tick, acción, resultado y (si hay) lo que creía su memoria."""
    if not session:
        return []
    transcript = session.get("transcript", [])
    decisions = []
    for i, entry in enumerate(transcript):
        if entry.get("role") != "user":
            continue
        result = transcript[i + 1]["text"] if i + 1 < len(transcript) else ""
        feedback = next((l[len("LAST ACTION: "):] for l in result.splitlines() if l.startswith("LAST ACTION: ")), "")
        decisions.append({"tick": entry.get("tick", 0), "action": entry["text"], "feedback": feedback,
                          "estimate": entry.get("estimate")})
    return decisions


class ColonyViz(mesa.Model):
    """Modelo que mira la colonia: reproduce una partida grabada o juega una en vivo. Un paso de la viz es un tick
    en el replay y una acción en vivo.
    """

    def __init__(self, source: str = "live", run_dir: str = "", mission: str = "intercept", level: str = "2",
                 seed: int = 0, policy: str = "idle", rng=None) -> None:
        super().__init__(rng=rng)
        self.source = source if source in ("live", "replay") else "live"
        self.error: str | None = None
        self.index = 0
        self.decisions: list[dict[str, Any]] = []
        self.env: ColonyEnv | None = None
        self.policy = policy if policy in POLICIES else "idle"
        self._rng = random.Random(seed)
        if self.source == "replay":
            try:
                header, self.frames, session = load_run(run_dir)
            except (OSError, StopIteration, json.JSONDecodeError) as exc:
                self.error = f"No se pudo leer la partida en '{run_dir}': {exc}"
                self.source = "live"
            else:
                self.title = f"{header['mission']} · L{header['level']} · seed {header['seed']}"
                self.agent_name = (session or {}).get("agent", {}).get("agent_type", "?")
                self.objective = (session or {}).get("environment", {}).get("objective", "")
                self.horizon = header["horizon"]
                self.decisions = decisions_from_session(session)
                self.result = (session or {}).get("result")
                return
        self.env = ColonyEnv(mission, int(level), int(seed))
        self.env.reset()
        self.frames = self.env.truth
        self.title = f"{mission} · L{level} · seed {seed}"
        self.agent_name = self.policy
        self.objective = self.env.objective
        self.horizon = self.env.horizon
        self.result = None

    @property
    def frame(self) -> dict[str, Any]:
        return self.frames[self.index]

    @property
    def tick(self) -> int:
        return self.frame["tick"]

    def current_decision(self) -> dict[str, Any] | None:
        """La última decisión tomada hasta el tick que se está mostrando."""
        past = [d for d in self.decisions if d["tick"] <= self.tick]
        return past[-1] if past else None

    def act(self, command: str) -> None:
        """Ejecuta un comando en vivo y muestra el resultado."""
        if self.env is None or self.env.done:
            return
        tick = self.env.model.tick
        _, _, _, infos = self.env.step(command)
        self.decisions.append({"tick": tick, "action": command, "feedback": infos["feedback"], "estimate": None})
        self.index = len(self.frames) - 1
        self.running = not self.env.done

    def step(self) -> None:
        if self.source == "replay":
            if self.index < len(self.frames) - 1:
                self.index += 1
            self.running = self.index < len(self.frames) - 1
            return
        if self.env is None or self.env.done or self.policy == "manual":
            return
        if self.policy == "idle":
            self.act("wait 1")
        else:
            self.act(self._rng.choice(self.env.admissible_commands()))


# ---------------------------------------------------------------------- dibujo

def _sector_style(name: str) -> tuple[str, str]:
    return ("s", "#d6eaf8") if SECTORS[name].pressurized else ("o", "#fbe5d6")


def draw_colony(model: ColonyViz) -> Figure:
    frame = model.frame
    daylight = frame.get("daylight")
    fig = Figure(figsize=(7.4, 5.4), dpi=100)
    fig.patch.set_facecolor("#fdfaf3" if daylight in (True, None) else "#d5dbe8")
    ax = fig.subplots()
    pos = {name: s.pos for name, s in SECTORS.items()}

    for a, b in CORRIDORS:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        airlock = SECTORS[a].pressurized != SECTORS[b].pressurized
        ax.plot([xa, xb], [ya, yb], color="#9aa0a6", lw=2, ls="--" if airlock else "-", zorder=1)

    for name, (x, y) in pos.items():
        marker, color = _sector_style(name)
        ax.scatter([x], [y], s=2600, marker=marker, color=color, edgecolors="#5d6d7e", linewidths=1.2, zorder=2)
        ax.text(x, y + 0.02, name, ha="center", va="center", fontsize=8, zorder=5, weight="bold")

    for mid, module in frame["modules"].items():
        x, y = pos[module["sector"]]
        level = module["level"]
        color = "#27ae60" if level >= 50 else "#f39c12" if level >= 20 else "#c0392b"
        ax.barh(y - 0.5, 0.8 * level / 100, left=x - 0.4, height=0.1, color=color, zorder=3)
        ax.barh(y - 0.5, 0.8, left=x - 0.4, height=0.1, fill=False, edgecolor="#5d6d7e", zorder=3)
        label = f"{level:.0f}%" + (" ⚡" if module["charge_left"] is not None else "")
        ax.text(x + 0.45, y - 0.5, label, va="center", fontsize=7, zorder=5)

    slots: dict[str, int] = {}

    def slot(sector: str) -> tuple[float, float]:
        i = slots.get(sector, 0)
        slots[sector] = i + 1
        dx, dy = OFFSETS[i % len(OFFSETS)]
        x, y = pos[sector]
        return x + dx, y + dy

    decision = model.current_decision()
    estimate = (decision or {}).get("estimate")
    # Con memoria-simulación: los robots que la memoria aún no conoce van atenuados
    known = set(estimate["robots"]) if estimate else set(frame["robots"])
    for rid, robot in frame["robots"].items():
        x, y = slot(robot["sector"])
        alpha = 1.0 if rid in known else 0.3
        ax.scatter([x], [y], s=170, color=ROBOT_COLORS.get(rid, "#555"), edgecolors="black", alpha=alpha, zorder=6)
        ax.text(x, y, rid, ha="center", va="center", fontsize=6, color="white" if alpha == 1.0 else "#555",
                weight="bold", zorder=7)

    if estimate and decision["tick"] == model.tick:
        # En el tick de la decisión: dónde creía la memoria que estaba cada robot, si no coincide con la verdad
        for rid, believed in estimate["robots"].items():
            if believed["sector"] == frame["robots"][rid]["sector"]:
                continue
            x, y = slot(believed["sector"])
            ax.scatter([x], [y], s=170, facecolors="none", edgecolors=ROBOT_COLORS.get(rid, "#555"),
                       linestyles="--", linewidths=1.6, zorder=6)
            ax.text(x, y, f"{rid}?", ha="center", va="center", fontsize=6, zorder=7)

    player = frame["player"]
    if player["sector"] is not None:
        px, py = pos[player["sector"]]
        px, py = px, py + 0.42
    else:
        (xa, ya), (xb, yb) = pos[player["transit_from"]], pos[player["transit_to"]]
        px, py = (xa + xb) / 2, (ya + yb) / 2
    ax.scatter([px], [py], s=420, marker="*", color="#f1c40f", edgecolors="black", zorder=8)

    light = "" if daylight is None else (" · día" if daylight else " · noche")
    ax.set_title(f"{model.title} · sol {frame['sol']}, {frame['hour']:02d}:00 · tick {frame['tick']}/{model.horizon}"
                 f"{light}", fontsize=10)
    ax.set_xlim(-3.0, 3.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def draw_levels(model: ColonyViz) -> Figure:
    fig = Figure(figsize=(5.2, 2.3), dpi=100)
    ax = fig.subplots()
    frames = model.frames[: model.index + 1]
    ticks = [f["tick"] for f in frames]
    for mid in model.frame["modules"]:
        ax.plot(ticks, [f["modules"][mid]["level"] for f in frames], label=mid)
    ax.set_xlim(0, max(model.horizon, 1))
    ax.set_ylim(0, 105)
    ax.set_xlabel("tick (h)")
    ax.set_ylabel("reserva %")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


@solara.component
def ColonyMap(model: ColonyViz):
    update_counter.get()
    solara.FigureMatplotlib(draw_colony(model), format="png")


@solara.component
def LevelsPlot(model: ColonyViz):
    update_counter.get()
    solara.FigureMatplotlib(draw_levels(model), format="png")


@solara.component
def AgentPanel(model: ColonyViz):
    update_counter.get()
    if model.error:
        solara.Error(model.error)
    lines = [f"**Agente:** {model.agent_name}", f"**Misión:** {model.objective}"]
    if model.result:
        lines.append(f"**Resultado:** {model.result.get('status')} en {model.result.get('steps')} decisiones")
    past = [d for d in model.decisions if d["tick"] <= model.tick][-8:]
    if past:
        lines.append("**Últimas decisiones:**")
        lines += [f"- t{d['tick']}: `{d['action']}` → {d['feedback']}" for d in reversed(past)]
    solara.Markdown("\n\n".join(lines))
    if model.source == "live" and model.policy == "manual" and model.env is not None and not model.env.done:
        with solara.Row(style={"flex-wrap": "wrap"}):
            for command in model.env.admissible_commands():
                def run(command=command):
                    model.act(command)
                    force_update()
                solara.Button(command, on_click=run, small=True)


# Distribución inicial de la grilla de SolaraViz (12 columnas): mapa a la izquierda; agente y reservas a la
# derecha. La de Mesa pone cada componente en media pantalla y bajo, y el mapa queda cortado.
LAYOUT = [
    {"i": 0, "x": 0, "y": 0, "w": 7, "h": 19, "moved": False},
    {"i": 1, "x": 7, "y": 0, "w": 5, "h": 11, "moved": False},
    {"i": 2, "x": 7, "y": 11, "w": 5, "h": 8, "moved": False},
]
_mesa_solara_viz.make_initial_grid_layout = lambda n: LAYOUT[:n] if n <= len(LAYOUT) else _mesa_initial_layout(n)


MODEL_PARAMS = {
    "source": {"type": "Select", "value": "replay" if os.getenv("COLONY_RUN") else "live",
               "values": ["live", "replay"], "label": "Modo"},
    "run_dir": {"type": "InputText", "value": os.getenv("COLONY_RUN", ""), "label": "Carpeta de la partida (replay)"},
    "mission": {"type": "Select", "value": "intercept", "values": sorted(MISSIONS), "label": "Misión (en vivo)"},
    "level": {"type": "Select", "value": "2", "values": ["0", "1", "2"], "label": "Nivel (en vivo)"},
    "seed": {"type": "SliderInt", "value": 0, "min": 0, "max": 99, "step": 1, "label": "Semilla (en vivo)"},
    "policy": {"type": "Select", "value": "idle", "values": list(POLICIES), "label": "Robot (en vivo)"},
}


def make_page():
    initial = ColonyViz(
        source=MODEL_PARAMS["source"]["value"],
        run_dir=MODEL_PARAMS["run_dir"]["value"],
    )
    return SolaraViz(
        initial,
        components=[(ColonyMap, 0), (AgentPanel, 0), (LevelsPlot, 0)],
        model_params=MODEL_PARAMS,
        name="Colonia Ares",
        play_interval=400,
    )


page = make_page()
