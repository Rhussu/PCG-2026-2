"""Dibujo de la colonia en SVG para la visualización (sin dependencias de Solara: se prueba solo).

Cada sector es una ilustración (domo, invernadero, hangar, paneles...), cada robot un robotito con su placa de serie y
el jugador un robot amarillo marcado "TÚ". Lo que el robot todavía no descubrió (sectores y pasillos) o no ha visto
(reservas y robots) se dibuja atenuado y con "?": el público ve la colonia verdadera y, a la vez, lo que sabe el robot.

`knowledge_from(frames)` reconstruye ese conocimiento a partir de los frames de `truth.jsonl` (sirve igual en vivo y en
el replay): un sector se descubre al estar en él, junto con sus salidas; una reserva o un robot se ven al estar en su
sector.

Todo lo que depende del mundo (sectores, pasillos, posiciones, íconos y colores) viene en un `Layout`, armado desde el
`WorldSpec` (en vivo) o desde las reglas del log (replay). El lienzo crece con la cantidad de sectores, para que un
mapa de 20 quede tan despejado como uno de 9.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from typing import Any

from colony.world import Sector, WorldSpec

WIDTH, HEIGHT = 920, 928  # El lienzo de un mundo de hasta BASE_SECTORS sectores (ver `Layout.width`)
BASE_SECTORS = 9
# Márgenes del lienzo: los sectores se reparten en lo que queda. Arriba va el reloj y abajo la leyenda: en un mundo
# generado cualquier rincón puede tener un sector.
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 110, 90, 168, 226
ROBOT_PALETTE = ["#c0392b", "#e67e22", "#2980b9", "#8e44ad", "#16a085", "#7f8c8d"]  # Robots sin `color` propio
ROBOT_SLOTS = [(-60, -8), (60, -8), (-60, 28), (60, 28)]
PLAYER_OFFSET = (0, -66)  # Sobre el sector: a los lados van los robots
DEFAULT_CHARGE_HOURS = 3
ACTION_COLORS = {"move": "#5d8aa8", "recharge": "#27ae60", "wait": "#aab7b8", "take": "#c39bd3", "give": "#8e44ad",
                 "invalid": "#e74c3c", "other": "#7f8c8d"}


@dataclass
class Layout:
    """Lo que hace falta para dibujar un mundo: sectores (posición, tipo, descripción e ícono), pasillos, dónde va la
    etiqueta de horas de cada pasillo, y el color de cada robot, el ícono de cada reserva y lo que tarda su carga.
    """

    sectors: dict[str, Sector]
    corridors: list[tuple[str, str]]
    label_at: dict[frozenset[str], float] = field(default_factory=dict)
    robot_colors: dict[str, str] = field(default_factory=dict)
    reserve_icons: dict[str, str] = field(default_factory=dict)
    charge_hours: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xs = [s.pos[0] for s in self.sectors.values()] or [0.0]
        ys = [s.pos[1] for s in self.sectors.values()] or [0.0]
        self._x0, self._x1, self._y0, self._y1 = min(xs), max(xs), min(ys), max(ys)
        scale = max(1.0, math.sqrt(len(self.sectors) / BASE_SECTORS))
        self.width, self.height = round(WIDTH * scale), round(HEIGHT * scale)

    def xy(self, sector: str) -> tuple[float, float]:
        """Posición del sector en el SVG: las coordenadas del archivo, estiradas al rectángulo del mapa."""
        x, y = self.sectors[sector].pos
        dx, dy = self._x1 - self._x0, self._y1 - self._y0
        left, right = MARGIN_LEFT, self.width - MARGIN_RIGHT
        top, bottom = MARGIN_TOP, self.height - MARGIN_BOTTOM
        px = (left + right) / 2 if dx == 0 else left + (x - self._x0) / dx * (right - left)
        py = (top + bottom) / 2 if dy == 0 else top + (self._y1 - y) / dy * (bottom - top)
        return px, py

    def robot_color(self, rid: str) -> str:
        if rid in self.robot_colors:
            return self.robot_colors[rid]
        return ROBOT_PALETTE[sum(map(ord, rid)) % len(ROBOT_PALETTE)]

    @classmethod
    def from_spec(cls, spec: WorldSpec) -> Layout:
        graph = spec.graph
        return cls(
            sectors=dict(spec.sectors),
            corridors=list(graph.graph.get("corridors") or graph.edges),
            label_at={frozenset((a, b)): graph.edges[a, b]["label_at"] for a, b in graph.edges
                      if "label_at" in graph.edges[a, b]},
            robot_colors=dict(spec.robot_colors),
            reserve_icons=dict(spec.reserve_icons),
            charge_hours={m.mid: m.supply.charge.duration for m in spec.modules if m.supply.charge is not None},
        )

    @classmethod
    def from_rules(cls, rules: dict[str, Any]) -> Layout:
        """Desde las reglas del log de una partida (`rules_dict`)."""
        if "sectors" not in rules:
            raise ValueError("Esta partida es de antes de los mundos en archivo (9-dic) y su log no trae el mapa: no se "
                             "puede dibujar.")
        sectors = {name: Sector(name, bool(info["pressurized"]), tuple(info["pos"]), info["description"],
                                info.get("icon", "")) for name, info in rules["sectors"].items()}
        charge = {mid: m["charge"]["duration"] for mid, m in rules.get("modules", {}).items()
                  if m.get("charge")}
        return cls(sectors=sectors, corridors=[(a, b) for a, b, *_ in rules["corridors"]],
                   label_at={frozenset((a, b)): float(rest[0]) for a, b, *rest in rules["corridors"]
                             if rest and float(rest[0]) != 0.5},
                   robot_colors=rules.get("robot_colors", {}), reserve_icons=rules.get("reserve_icons", {}),
                   charge_hours=charge)


def xy(sector: str, layout: Layout) -> tuple[float, float]:
    """Posición del sector en el SVG."""
    return layout.xy(sector)


def place_point(place: str | list[str] | None, layout: Layout) -> tuple[float, float] | None:
    """Un lugar del jugador: un sector (su centro) o un camino [a, b] (su punto medio)."""
    if place is None:
        return None
    if isinstance(place, str):
        return xy(place, layout)
    (xa, ya), (xb, yb) = xy(place[0], layout), xy(place[1], layout)
    return (xa + xb) / 2, (ya + yb) / 2


def player_point(player: dict[str, Any], layout: Layout) -> tuple[float, float]:
    """Dónde dibujar al jugador: junto a su sector, en el medio de su camino o entre los dos lugares si se mueve.
    Acepta el formato viejo del log (tránsito entre dos sectores, sin `road`).
    """
    if player.get("sector"):
        x, y = xy(player["sector"], layout)
        return x + PLAYER_OFFSET[0], y + PLAYER_OFFSET[1]
    if player.get("road"):
        return place_point(player["road"], layout)
    a, b = place_point(player.get("transit_from"), layout), place_point(player.get("transit_to"), layout)
    if a is None or b is None:
        return a or b or (layout.width / 2, layout.height / 2)
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def action_kind(action: str, valid: bool | None = True) -> str:
    if valid is False:
        return "invalid"
    for prefix, kind in (("go to", "move"), ("recharge", "recharge"), ("wait", "wait"), ("take", "take"),
                         ("give", "give")):
        if action.startswith(prefix):
            return kind
    return "other"


# ---------------------------------------------------------------------- lo que sabe el robot

@dataclass
class Knowledge:
    visited: set[str] = field(default_factory=set)
    sectors: set[str] = field(default_factory=set)  # Visitados y vistos como salida
    edges: set[frozenset[str]] = field(default_factory=set)
    modules: set[str] = field(default_factory=set)
    robots: set[str] = field(default_factory=set)


def sector_at(frames: list[dict[str, Any]], i: int) -> str | None:
    """El sector donde está el jugador en el frame `i`: el suyo si está quieto, o el de llegada en el último tick de
    una llegada (el log registra cada tick durante el movimiento, antes de que el jugador quede en su lugar).
    """
    player = frames[i]["player"]
    if player.get("sector"):
        return player["sector"]
    target = player.get("transit_to")
    if isinstance(target, str):
        following = frames[i + 1]["player"] if i + 1 < len(frames) else None
        if following is None or following.get("transit_to") != target:
            return target
    return None


def knowledge_from(frames: list[dict[str, Any]], layout: Layout, upto: int | None = None,
                   map_known: bool = False) -> Knowledge:
    """Lo que sabe el robot hasta el frame `upto` (por defecto, el último). Con `map_known` (el manual trae el mapa)
    conoce todos los sectores y pasillos desde el inicio; lo que no vio es el estado (reservas y robots).
    """
    known = Knowledge()
    last = len(frames) - 1 if upto is None else upto
    for i in range(last + 1):
        frame = frames[i]
        sector = sector_at(frames, i)
        if not sector:
            continue
        known.visited.add(sector)
        known.modules |= {mid for mid, m in frame["modules"].items() if m["sector"] == sector}
        known.robots |= {rid for rid, r in frame["robots"].items() if r["sector"] == sector}
    corridors = layout.corridors
    known.edges = {frozenset(edge) for edge in corridors if map_known or set(edge) & known.visited}
    known.sectors = set(known.visited).union(*known.edges) if known.edges else set(known.visited)
    return known


# ---------------------------------------------------------------------- ilustraciones (centradas en 0,0)

_STROKE = 'stroke="#4d5d6c" stroke-width="2"'

SECTOR_ICONS: dict[str, str] = {
    "habitat": f"""
        <path d="M-27 12 A27 27 0 0 1 27 12 Z" fill="#f4f7fa" {_STROKE}/>
        <rect x="-31" y="12" width="62" height="8" rx="2" fill="#9aa7b2"/>
        <circle cx="-13" cy="2" r="4" fill="#85c1e9" {_STROKE}/><circle cx="0" cy="-5" r="4" fill="#85c1e9" {_STROKE}/>
        <circle cx="13" cy="2" r="4" fill="#85c1e9" {_STROKE}/>
        <rect x="-5" y="3" width="10" height="9" rx="1" fill="#5d6d7e"/>""",
    "greenhouse": f"""
        <path d="M-29 14 A29 29 0 0 1 29 14 Z" fill="#d4f1dc" {_STROKE}/>
        <path d="M-15 14 V-10 M0 14 V-15 M15 14 V-10 M-26 1 H26" stroke="#4d8f63" stroke-width="1.2" opacity=".7"/>
        <ellipse cx="-17" cy="7" rx="3" ry="7" fill="#27ae60" transform="rotate(-25 -17 7)"/>
        <ellipse cx="-9" cy="6" rx="3" ry="8" fill="#1e8449" transform="rotate(15 -9 6)"/>
        <ellipse cx="6" cy="5" rx="3" ry="9" fill="#27ae60" transform="rotate(-10 6 5)"/>
        <ellipse cx="16" cy="7" rx="3" ry="7" fill="#1e8449" transform="rotate(25 16 7)"/>
        <rect x="-33" y="14" width="66" height="6" rx="2" fill="#9aa7b2"/>""",
    "workshop": f"""
        <path d="M-28 19 V-2 Q0 -22 28 -2 V19 Z" fill="#e8edf1" {_STROKE}/>
        <rect x="-10" y="5" width="20" height="14" fill="#7d8b97"/>
        <path d="M-10 9 H10 M-10 13 H10" stroke="#5d6d7e" stroke-width="1"/>
        <circle cx="16" cy="-17" r="9" fill="none" stroke="#e67e22" stroke-width="5" stroke-dasharray="3.5 3.2"/>
        <circle cx="16" cy="-17" r="6.5" fill="#e67e22"/><circle cx="16" cy="-17" r="2.5" fill="#fdf2e9"/>""",
    "charging station": """
        <rect x="-29" y="6" width="58" height="13" rx="4" fill="#5d6d7e"/>
        <rect x="-22" y="9" width="14" height="7" rx="2" fill="#aeb6bf"/><rect x="8" y="9" width="14" height="7" rx="2"
            fill="#aeb6bf"/>
        <path d="M5 -27 L-11 -1 L-1 -1 L-7 17 L13 -9 L3 -9 L10 -27 Z" fill="#f4d03f" stroke="#9a7d0a"
            stroke-width="1.5"/>""",
    "solar plant": "".join(
        f'<g transform="translate({dx} {dy})"><line x1="0" y1="2" x2="0" y2="11" stroke="#566573" stroke-width="2"/>'
        f'<path d="M-9 4 L-4 -10 L10 -10 L5 4 Z" fill="#2e4a7d" stroke="#1b2f52" stroke-width="1.2"/>'
        f'<path d="M-6.5 -3 H7.5 M0.5 -10 L-1.5 4" stroke="#8fb5e3" stroke-width=".8"/></g>'
        for dy in (-12, 8) for dx in (-19, 0, 19)),
    "antenna": f"""
        <path d="M0 -2 L-11 21 M0 -2 L11 21 M-6 11 H6" fill="none" {_STROKE} stroke-width="2.5"/>
        <ellipse cx="-3" cy="-10" rx="19" ry="8" transform="rotate(-30 -3 -10)" fill="#ecf0f1" {_STROKE}/>
        <line x1="-3" y1="-10" x2="9" y2="-25" stroke="#4d5d6c" stroke-width="1.5"/>
        <circle cx="9" cy="-25" r="2.5" fill="#e74c3c"/>
        <path d="M16 -30 a8 8 0 0 1 6 9 M21 -36 a14 14 0 0 1 9 15" fill="none" stroke="#e74c3c" stroke-width="1.6"/>""",
    "landing pad": """
        <circle r="25" fill="#7f8c8d" stroke="#f4d03f" stroke-width="3.5"/>
        <circle r="18" fill="none" stroke="#bdc3c7" stroke-width="1" stroke-dasharray="3 3"/>
        <text y="10" text-anchor="middle" font-size="27" font-weight="800" fill="#fdfefe">H</text>""",
    "crater": """
        <ellipse rx="31" ry="19" fill="#c98a5e"/>
        <ellipse rx="23" ry="13" cy="2" fill="#8e5a3c"/>
        <ellipse rx="13" ry="6.5" cy="4" fill="#6e4430"/>
        <path d="M-28 -6 Q0 -22 28 -6" fill="none" stroke="#e0b089" stroke-width="2"/>""",
    "ice mine": """
        <path d="M-14 19 L0 -25 L14 19" fill="none" stroke="#4d5d6c" stroke-width="3"/>
        <path d="M-9 5 H9 M-5 -8 H5" stroke="#4d5d6c" stroke-width="2"/>
        <line x1="0" y1="-25" x2="0" y2="21" stroke="#34495e" stroke-width="2.5"/>
        <path d="M20 4 l6 8 l-6 8 l-6 -8 Z" fill="#aee3f5" stroke="#2e86c1" stroke-width="1.2"/>
        <path d="M-22 8 l5 6 l-5 6 l-5 -6 Z" fill="#d6f2fb" stroke="#2e86c1" stroke-width="1.2"/>""",
}

# Ícono genérico de un sector sin `icon` (o con uno que no existe): una cúpula con una antena
GENERIC_SECTOR_ICON = f"""
        <path d="M-24 14 A24 24 0 0 1 24 14 Z" fill="#eaeded" {_STROKE}/>
        <rect x="-28" y="14" width="56" height="6" rx="2" fill="#9aa7b2"/>
        <line x1="10" y1="-8" x2="16" y2="-22" stroke="#4d5d6c" stroke-width="2"/><circle cx="16" cy="-23" r="3"
        fill="#e67e22"/><rect x="-6" y="2" width="12" height="12" rx="1" fill="#5d6d7e"/>"""

# Íconos por familia del catálogo, para los sectores que no tienen una ilustración propia
SECTOR_ICONS |= {
    "life": f"""
        <path d="M-26 14 V2 A26 22 0 0 1 26 2 V14 Z" fill="#eaf7ee" {_STROKE}/>
        <path d="M0 12 C-2 2 -14 2 -14 -8 C-4 -8 0 -2 0 4 C0 -6 6 -12 15 -12 C15 -2 6 2 0 6" fill="#27ae60" {_STROKE}/>
        <rect x="-30" y="14" width="60" height="6" rx="2" fill="#9aa7b2"/>""",
    "industry": f"""
        <path d="M-28 14 V-6 L-14 2 V-6 L0 2 V-6 L14 2 V-20 H24 V14 Z" fill="#d5dbdb" {_STROKE}/>
        <rect x="-20" y="5" width="8" height="5" fill="#f5b041"/><rect x="-6" y="5" width="8" height="5" fill="#f5b041"/>
        <path d="M19 -23 q4 -5 0 -9" fill="none" stroke="#99a3a4" stroke-width="3" stroke-linecap="round"/>
        <rect x="-32" y="14" width="64" height="6" rx="2" fill="#9aa7b2"/>""",
    "energy": f"""
        <rect x="-18" y="-18" width="36" height="32" rx="7" fill="#d6eaf8" {_STROKE}/>
        <path d="M4 -14 L-8 1 H0 L-4 11 L9 -5 H1 Z" fill="#f1c40f" stroke="#7d6608" stroke-width="1.2"/>
        <path d="M-18 6 H-28 V14 M18 6 H28 V14" fill="none" stroke="#4d5d6c" stroke-width="3"/>
        <rect x="-32" y="14" width="64" height="6" rx="2" fill="#9aa7b2"/>""",
    "science": f"""
        <path d="M-20 14 V2 A20 20 0 0 1 20 2 V14 Z" fill="#e8daef" {_STROKE}/>
        <path d="M-2 -8 L16 -26 L23 -19 L6 -1 Z" fill="#5d6d7e" {_STROKE}/><circle cx="20" cy="-23" r="4" fill="#85c1e9"/>
        <rect x="-5" y="4" width="10" height="10" rx="1" fill="#5d6d7e"/>
        <rect x="-26" y="14" width="52" height="6" rx="2" fill="#9aa7b2"/>""",
    "terrain": f"""
        <path d="M-32 18 L-14 -14 L-4 2 L8 -22 L32 18 Z" fill="#cd8d63" {_STROKE}/>
        <path d="M8 -22 L14 -11 L8 -7 L2 -12 Z M-14 -14 L-9 -5 L-15 -3 L-19 -6 Z" fill="#f0d3bb"/>
        <ellipse cx="0" cy="18" rx="34" ry="4" fill="#b9774f"/>""",
}

# Glifo de cada reserva (junto a su medidor), según su `icon`
MODULE_GLYPHS: dict[str, str] = {
    "water": '<path d="M0 -7 C4 -1 5 2 5 4 A5 5 0 0 1 -5 4 C-5 2 -4 -1 0 -7 Z" fill="#3498db"/>',
    "oxygen": '<text y="4" text-anchor="middle" font-size="10" font-weight="700" fill="#2980b9">O₂</text>',
    "battery": ('<rect x="-7" y="-4" width="12" height="8" rx="1.5" fill="none" stroke="#566573" stroke-width="1.5"/>'
                '<rect x="5" y="-1.5" width="2" height="3" fill="#566573"/><rect x="-5.5" y="-2.5" width="6" height="5"'
                ' fill="#27ae60"/>'),
    "drill": ('<rect x="-7" y="-4" width="12" height="8" rx="1.5" fill="none" stroke="#566573" stroke-width="1.5"/>'
              '<rect x="5" y="-1.5" width="2" height="3" fill="#566573"/><path d="M-3 -3 L-5 1 L-1 1 L-3 4"'
              ' fill="none" stroke="#e67e22" stroke-width="1.5"/>'),
    "freezer": '<text y="4.5" text-anchor="middle" font-size="12" fill="#5dade2">❄</text>',
}


def _robot_body(rid: str, kind: str, color: str = "#7f8c8d") -> str:
    plate = (f'<rect x="-9" y="-8" width="15" height="9" rx="1.5" fill="#fdfefe" stroke="#2c3e50" stroke-width=".8"/>'
             f'<text x="-1.5" y="-1.2" text-anchor="middle" font-size="7.5" font-weight="700" '
             f'font-family="monospace" fill="#17202a">{rid}</text>')
    if "drone" in kind:
        return (f'<path d="M-6 -4 L-15 -11 M6 -4 L15 -11" stroke="#2c3e50" stroke-width="1.8"/>'
                f'<ellipse cx="-15" cy="-12" rx="8" ry="2" fill="#566573"/>'
                f'<ellipse cx="15" cy="-12" rx="8" ry="2" fill="#566573"/>'
                f'<rect x="-11" y="-9" width="22" height="13" rx="4" fill="{color}" stroke="#2c3e50" '
                f'stroke-width="1.2"/>'
                f'<path d="M-7 4 L-9 9 M7 4 L9 9" stroke="#2c3e50" stroke-width="1.5"/>'
                f'<g transform="translate(1 2)">{plate}</g>')
    mast = ('<line x1="-11" y1="-10" x2="-11" y2="-24" stroke="#2c3e50" stroke-width="1.8"/>'
            '<rect x="-15" y="-29" width="8" height="5" rx="1" fill="#2c3e50"/>'
            '<circle cx="-11" cy="-26.5" r="1.4" fill="#5dade2"/>') if "explorer" in kind else ""
    return (f'{mast}<rect x="-16" y="-10" width="32" height="14" rx="3" fill="{color}" stroke="#2c3e50" '
            f'stroke-width="1.2"/>'
            f'<rect x="6" y="-18" width="10" height="8" rx="2" fill="#d6eaf8" stroke="#2c3e50" stroke-width="1"/>'
            f'<circle cx="-10" cy="7" r="4.5" fill="#2c3e50"/><circle cx="0" cy="7" r="4.5" fill="#2c3e50"/>'
            f'<circle cx="10" cy="7" r="4.5" fill="#2c3e50"/>'
            f'<g transform="translate(-2 1)">{plate}</g>')


PLAYER_ICON = """
    <circle r="27" fill="#f7dc6f" fill-opacity=".35" stroke="#f1c40f" stroke-width="2" stroke-dasharray="4 3"/>
    <rect x="-14" y="10" width="28" height="7" rx="3.5" fill="#2c3e50"/>
    <path d="M-11 0 h-5 v7 M11 0 h5 v7" stroke="#7d6608" stroke-width="2.2" fill="none"/>
    <rect x="-11" y="-6" width="22" height="17" rx="3" fill="#f1c40f" stroke="#7d6608" stroke-width="1.5"/>
    <rect x="-8" y="-18" width="16" height="11" rx="3" fill="#f9e79f" stroke="#7d6608" stroke-width="1.5"/>
    <rect x="-5.5" y="-15" width="11" height="4.5" rx="2" fill="#1b4f72"/>
    <line x1="0" y1="-18" x2="0" y2="-24" stroke="#7d6608" stroke-width="1.5"/><circle cy="-25" r="2.2" fill="#e74c3c"/>
    <g transform="translate(25 -30)"><rect x="-14" y="-9" width="28" height="16" rx="8" fill="#c0392b"
        stroke="#fdfefe" stroke-width="1.5"/>
        <text y="3" text-anchor="middle" font-size="10.5" font-weight="800" fill="#fdfefe">TÚ</text></g>"""


def _question(x: float, y: float) -> str:
    return (f'<g transform="translate({x:.1f} {y:.1f})"><circle r="9" fill="#7f8c8d" stroke="#fdfefe" '
            f'stroke-width="1.5"/><text y="4" text-anchor="middle" font-size="12" font-weight="800" '
            f'fill="#fdfefe">?</text></g>')


def _label(text: str, y: float, size: int = 16, weight: int = 600, color: str = "#2c3e50") -> str:
    return (f'<text y="{y}" text-anchor="middle" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'stroke="#fdfefe" stroke-width="3.5" paint-order="stroke">{escape(text)}</text>')


CHARGE_PATTERN = (  # Franjas verdes que avanzan: la parte de la barra que se está cargando
    '<defs><pattern id="charging" width="8" height="10" patternUnits="userSpaceOnUse" patternTransform="skewX(-30)">'
    '<rect width="8" height="10" fill="#abebc6"/><rect width="4" height="10" fill="#2ecc71"/>'
    '<animateTransform attributeName="patternTransform" type="translate" from="0 0" to="8 0" dur="0.8s" '
    'repeatCount="indefinite" additive="sum"/></pattern></defs>')


def charge_progress(module: dict[str, Any], charge_hours: int = DEFAULT_CHARGE_HOURS) -> float | None:
    """Cuánto avanzó la carga de una reserva (0 a 1), o None si no está cargando. En el entorno la reserva queda llena
    de golpe cuando termina el timer; la barra muestra ese avance para que se vea que está cargando.
    """
    charge_left = module.get("charge_left")
    if charge_left is None:
        return None
    return max(0.0, min(1.0, 1 - charge_left / max(charge_hours, 1)))


def _gauge(mid: str, module: dict[str, Any], label: str, seen: bool, layout: Layout) -> str:
    level = max(0.0, min(float(module["level"]), 100.0))
    color = "#27ae60" if level >= 50 else "#f39c12" if level >= 20 else "#c0392b"
    progress = charge_progress(module, layout.charge_hours.get(mid, DEFAULT_CHARGE_HOURS))
    charging = progress is not None
    text = f"{level:.0f}%" + (" ⚡" if charging else "") + ("" if seen else " ?")
    tooltip = (f"{label}: {level:.0f}%" + (f", cargando (llena en {module['charge_left']} h)" if charging else "")
               + ("" if seen else " (el robot no la ha visto)"))
    filled = 64 * level / 100
    parts = [f'<g opacity="{1 if seen else 0.45}"><title>{escape(tooltip)}</title>',
             f'<g transform="translate(-44 0)">{MODULE_GLYPHS.get(layout.reserve_icons.get(mid, ""), "")}</g>',
             '<rect x="-34" y="-5" width="64" height="10" rx="3" fill="#fdfefe" stroke="#5d6d7e"/>']
    if not charging:
        parts.append(f'<rect x="-34" y="-5" width="{filled:.1f}" height="10" rx="3" fill="{color}"/>')
    else:
        # Toda la barra en franjas que avanzan (se nota aunque esté casi llena) y crece hacia el 100 % con la carga
        grown = filled + (64 - filled) * progress
        parts += [f'<rect x="-34" y="-5" width="{grown:.1f}" height="10" rx="3" fill="url(#charging)"/>',
                  '<rect x="-34" y="-5" width="64" height="10" rx="3" fill="none" stroke="#27ae60" stroke-width="2"/>']
    parts.append(f'<text x="35" y="5" font-size="13.5" font-weight="700" fill="#2c3e50" stroke="#fdfefe" '
                 f'stroke-width="3" paint-order="stroke">{escape(text)}</text></g>')
    return "".join(parts)


# Tormenta de polvo: una nube parda con remolinos, sobre el sector (centrada en 0,0)
STORM_ICON = """
    <g opacity=".82">
      <circle r="58" fill="#a0785a" opacity=".28"/>
      <ellipse cx="-20" cy="-8" rx="30" ry="22" fill="#8d6e52"/>
      <ellipse cx="16" cy="-14" rx="32" ry="24" fill="#9c7a5b"/>
      <ellipse cx="0" cy="8" rx="38" ry="20" fill="#7d5f45"/>
      <path d="M-30 4 q12 -14 26 -2 q12 10 24 -4 M-24 16 q10 -8 22 0 q10 6 22 -4" fill="none" stroke="#e8d5c0"
            stroke-width="2.4" stroke-linecap="round"/>
      <path d="M-6 22 l-6 12 h7 l-5 12" fill="none" stroke="#f4d03f" stroke-width="2.4" stroke-linejoin="round"/>
    </g>"""


def _closed_road(a: str, b: str, layout: Layout) -> str:
    """Un camino cerrado por una tormenta: rojo punteado encima del camino."""
    (xa, ya), (xb, yb) = layout.xy(a), layout.xy(b)
    return (f'<g><title>Camino {escape(a)}–{escape(b)} cerrado por la tormenta</title>'
            f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#c0392b" stroke-width="6" '
            f'stroke-dasharray="10 8" stroke-linecap="round" opacity=".85"/></g>')


def _road(a: str, b: str, cost: int | None, airlock: bool, known: bool, layout: Layout) -> str:
    (xa, ya), (xb, yb) = layout.xy(a), layout.xy(b)
    parts = [f'<g opacity="{1 if known else 0.28}">',
             f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#c4ab8f" stroke-width="13" '
             f'stroke-linecap="round"/>',
             f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" stroke="#fdfefe" stroke-width="1.6" '
             f'stroke-dasharray="7 7"/>']
    # Etiqueta del pasillo en su punto medio: sus horas y, si cruza una esclusa, la compuerta
    at = layout.label_at.get(frozenset((a, b)), 0.5)
    mx, my = xa + (xb - xa) * at, ya + (yb - ya) * at
    text = "" if cost is None else f"{cost} h"
    if airlock:
        parts.append(f'<g transform="translate({mx:.1f} {my:.1f})"><title>Pasillo con esclusa</title>'
                     f'<rect x="-25" y="-11" width="{52 if text else 26}" height="21" rx="10" fill="#fdfefe" '
                     f'stroke="#c4ab8f"/><rect x="-18" y="-6" width="12" height="11" rx="1.5" fill="#5d6d7e"/>'
                     f'<path d="M-16 -3 H-8 M-16 0 H-8 M-16 3 H-8" stroke="#d5dbdb" stroke-width="1"/>'
                     f'<text x="9" y="4.5" text-anchor="middle" font-size="12.5" font-weight="600" '
                     f'fill="#5d4e3c">{text}</text></g>')
    elif text:
        parts.append(f'<g transform="translate({mx:.1f} {my:.1f})"><rect x="-17" y="-10" width="34" height="20" rx="9" '
                     f'fill="#fdfefe" stroke="#c4ab8f"/><text y="4.5" text-anchor="middle" font-size="12.5" '
                     f'font-weight="600" fill="#5d4e3c">{text}</text></g>')
    parts.append("</g>")
    return "".join(parts)


def _robot(rid: str, robot: dict[str, Any], label: str, kind: str, x: float, y: float, seen: bool,
           color: str = "#7f8c8d") -> str:
    activity = robot.get("activity", "")
    moving = activity.startswith(("leaving for", "driving to")) and not robot.get("resting")
    lines = ('<path d="M-24 -6 h-7 M-25 0 h-10 M-24 6 h-7" stroke="#7f8c8d" stroke-width="1.6" '
             'stroke-linecap="round"/>') if moving else ""
    tooltip = f"{label} ({kind}): {activity}, {robot.get('ticks_left', '?')} h antes de seguir"
    if robot.get("resting"):
        tooltip = f"{label} ({kind}): descansa de noche ({robot['resting']} h para el amanecer); luego {activity}"
    if not seen:
        tooltip += " (el robot no lo ha visto)"
    badge = "" if seen else _question(16, -16)
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale(1.3)" opacity="{1 if seen else 0.4}">'
            f'<title>{escape(tooltip)}</title>{lines}{_robot_body(rid, kind, color)}{badge}</g>')


# ---------------------------------------------------------------------- el mapa completo

def render_map(frame: dict[str, Any], known: Knowledge, layout: Layout, costs: dict[frozenset[str], int] | None = None,
               airlocks: set[frozenset[str]] | None = None, labels: dict[str, dict[str, str]] | None = None,
               estimate: dict[str, Any] | None = None, title: str = "") -> str:
    """SVG de la colonia en un frame. `labels` trae el nombre y tipo de cada robot y el nombre de cada reserva;
    `estimate` (opcional), lo que creía la memoria del agente: sus robots fuera de lugar se dibujan punteados.
    `layout`: el dibujo del mundo.
    """
    costs = costs or {}
    airlocks = airlocks or set()
    labels = labels or {}
    night = frame.get("daylight") is False
    out = [f'<svg viewBox="0 0 {layout.width} {layout.height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" style="max-width:{layout.width}px;display:block">',
           CHARGE_PATTERN,
           f'<rect width="{layout.width}" height="{layout.height}" rx="14" fill="#f5e6d3"/>',
           '<ellipse cx="250" cy="300" rx="230" ry="60" fill="#efdcc5"/>'
           '<ellipse cx="700" cy="560" rx="200" ry="50" fill="#efdcc5"/>'
           '<ellipse cx="620" cy="190" rx="150" ry="36" fill="#efdcc5"/>']
    if night:
        out.append(f'<rect width="{layout.width}" height="{layout.height}" rx="14" fill="#1c2f6b" opacity=".36"/>')

    for a, b in layout.corridors:
        edge = frozenset((a, b))
        out.append(_road(a, b, costs.get(edge), edge in airlocks, edge in known.edges, layout))
    stormy = {t["sector"]: t for t in (frame.get("storms") or {}).values() if t.get("sector")}
    for a, b in layout.corridors:
        if a in stormy or b in stormy:
            out.append(_closed_road(a, b, layout))

    names = []  # Los nombres de los sectores van al final, encima de robots y jugador
    for name, sector in layout.sectors.items():
        x, y = layout.xy(name)
        discovered = name in known.sectors
        base = ('fill="#d9ecf7" stroke="#8fb3c9"' if sector.pressurized else 'fill="#f0d3bb" stroke="#c4a184"')
        explored = "" if name in known.visited else (" (visto como salida, sin explorar)" if discovered
                                                     else " (el robot no lo ha descubierto)")
        out.append(f'<g transform="translate({x:.1f} {y:.1f})" opacity="{1 if discovered else 0.35}">'
                   f'<title>{escape(name + ": " + sector.description + explored)}</title>'
                   f'<circle r="41" {base} stroke-width="2"/>{SECTOR_ICONS.get(sector.icon, GENERIC_SECTOR_ICON)}'
                   f'{"" if discovered else _question(31, -31)}</g>')
        names.append(f'<g transform="translate({x:.1f} {y:.1f})" opacity="{1 if discovered else 0.45}">'
                     f'{_label(name, 60)}</g>')

    for mid, module in frame["modules"].items():
        x, y = layout.xy(module["sector"])
        label = labels.get("modules", {}).get(mid, mid)
        gauge = _gauge(mid, module, label, mid in known.modules, layout)
        out.append(f'<g transform="translate({x:.1f} {y + 80:.1f})">{gauge}</g>')

    slots: dict[str, int] = {}

    def slot(sector: str) -> tuple[float, float]:
        i = slots.get(sector, 0)
        slots[sector] = i + 1
        dx, dy = ROBOT_SLOTS[i % len(ROBOT_SLOTS)]
        x, y = layout.xy(sector)
        return x + dx, y + dy

    robot_labels = labels.get("robots", {})
    for rid, robot in frame["robots"].items():
        label, kind = robot_labels.get(rid, (rid, ""))
        x, y = slot(robot["sector"])
        out.append(_robot(rid, robot, label, kind, x, y, rid in known.robots, layout.robot_color(rid)))

    if estimate:
        for rid, believed in estimate.get("robots", {}).items():
            if rid not in frame["robots"] or believed["sector"] == frame["robots"][rid]["sector"]:
                continue
            x, y = slot(believed["sector"])
            color = layout.robot_color(rid)
            out.append(f'<g transform="translate({x:.1f} {y:.1f})" opacity=".7"><title>La memoria cree que {rid} '
                       f'está aquí</title><rect x="-17" y="-12" width="34" height="22" rx="5" fill="none" '
                       f'stroke="{color}" stroke-width="2" stroke-dasharray="4 3"/>'
                       f'{_label(rid + "?", 4, size=10, weight=700, color=color)}</g>')

    px, py = player_point(frame["player"], layout)
    out.append(f'<g transform="translate({px:.1f} {py:.1f})"><title>TÚ: el robot de mantenimiento que manejas'
               f'</title>{PLAYER_ICON}</g>')
    for sector, storm in stormy.items():
        x, y = layout.xy(sector)
        out.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>Tormenta de polvo sobre {escape(sector)}: '
                   f'cierra sus caminos ({storm.get("ticks_left", "?")} h más)</title>{STORM_ICON}</g>')
    out += names

    sky = ('<circle cx="34" cy="34" r="13" fill="#f9e79f" stroke="#f1c40f" stroke-width="3"/>' if not night else
           '<path d="M40 22 A13 13 0 1 0 40 46 A10 10 0 1 1 40 22 Z" fill="#d6dbdf"/>')
    # Arriba al centro: a la izquierda, sobre el greenhouse, se dibuja al jugador cuando está ahí
    out.append(f'<g transform="translate(250 0)">{sky}<text x="58" y="32" font-size="19" font-weight="700" '
               f'fill="#2c3e50" stroke="#fdfefe" '
               f'stroke-width="3.5" paint-order="stroke">{"Noche" if night else "Día"} · sol {frame["sol"]}, '
               f'{frame["hour"]:02d}:00</text>'
               f'<text x="58" y="52" font-size="14" fill="#566573" stroke="#fdfefe" stroke-width="3" '
               f'paint-order="stroke">{escape(title)}</text></g>')
    out.append(_legend(layout, storms="storms" in frame and bool(frame["storms"])))
    out.append("</svg>")
    return "".join(out)


def _legend(layout: Layout, storms: bool = False) -> str:
    height = 86 + (25 if storms else 0)
    x0, y0 = layout.width - 268, layout.height - height - 12
    items = [
        '<circle cx="8" cy="0" r="7" fill="#d9ecf7" stroke="#8fb3c9" stroke-width="1.5"/>'
        '<text x="22" y="4" font-size="13" fill="#2c3e50">presurizado</text>',
        '<circle cx="8" cy="0" r="7" fill="#f0d3bb" stroke="#c4a184" stroke-width="1.5"/>'
        '<text x="22" y="4" font-size="13" fill="#2c3e50">exterior</text>',
        '<rect x="1" y="-7" width="14" height="14" rx="2" fill="#5d6d7e"/>'
        '<text x="22" y="4" font-size="13" fill="#2c3e50">esclusa</text>',
        f'<g transform="translate(8 0) scale(.8)">{_question(0, 0)}</g>'
        '<text x="22" y="4" font-size="13" fill="#2c3e50">aún no lo sabe el robot</text>',
    ]
    if storms:
        items.append('<line x1="0" y1="0" x2="16" y2="0" stroke="#c0392b" stroke-width="4" stroke-dasharray="5 3"/>'
                     '<text x="22" y="4" font-size="13" fill="#2c3e50">cerrado por tormenta</text>')
    rows = "".join(f'<g transform="translate({12 + i * 122} 19)">{item}</g>' for i, item in enumerate(items[:2]))
    rows += "".join(f'<g transform="translate(12 {44 + i * 25})">{item}</g>' for i, item in enumerate(items[2:]))
    return (f'<g transform="translate({x0} {y0})"><rect width="256" height="{height}" rx="10" fill="#fdfefe" '
            f'fill-opacity=".85" stroke="#d5c4b1"/>{rows}</g>')


def render_timeline(segments: list[tuple[int, int, str]], now: int, horizon: int) -> str:
    """Franja de tiempo de 0 a `horizon` horas: un segmento por acción (inicio, fin, tipo) y la hora actual."""
    w, left, right = 400, 12, 388
    span = right - left

    def x(tick: float) -> float:
        return left + span * min(max(tick, 0), horizon) / max(horizon, 1)

    out = [f'<svg viewBox="0 0 {w} 52" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="system-ui, sans-serif">',
           f'<rect width="{w}" height="52" rx="8" fill="#fdfefe"/>',
           f'<rect x="{left}" y="8" width="{span}" height="18" rx="4" fill="#e5e8e8"/>']
    for start, end, kind in segments:
        width = max(x(end) - x(start), 1.5)
        out.append(f'<rect x="{x(start):.1f}" y="8" width="{width:.1f}" height="18" fill="{ACTION_COLORS[kind]}" '
                   f'stroke="#fdfefe" stroke-width=".8"/>')
    for tick in range(0, horizon + 1, 12):
        out.append(f'<line x1="{x(tick):.1f}" y1="26" x2="{x(tick):.1f}" y2="31" stroke="#7f8c8d"/>'
                   f'<text x="{x(tick):.1f}" y="45" text-anchor="middle" font-size="12" fill="#566573">{tick} h</text>')
    out.append(f'<path d="M{x(now):.1f} 4 l-5 -4 h10 Z" fill="#c0392b"/>'
               f'<line x1="{x(now):.1f}" y1="4" x2="{x(now):.1f}" y2="30" stroke="#c0392b" stroke-width="2"/>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------- vista en vivo: lo que sabe el robot
# La vista en vivo es para que juegue una persona sabiendo lo mismo que el agente (decisión del usuario, 10-dic): niebla
# de guerra (solo lo descubierto), las reservas y robots con lo último que se vio y hace cuánto, y nada del estado
# verdadero que el robot no percibe. El replay sigue con `render_map` (la verdad, con lo no visto atenuado).

LIVE = {  # Paleta de la vista en vivo: papel claro, tarjetas blancas, caminos grises tipo asfalto
    "paper": "#f7f4ef", "grid": "#ebe5db", "card": "#ffffff", "border": "#e2dcd2", "text": "#26313d",
    "muted": "#7b8794", "road": "#9ea8b3", "road_edge": "#8a949f", "pressurized": "#eef5fb", "exterior": "#fbf1e7",
    "ring": "#d3dbe3", "ghost": "#f2efea", "ghost_ring": "#b5bec7",
}


LIVE_PLAYER_OFFSET = (46, -58)


@dataclass
class LiveKnowledge:
    """Lo que sabe el robot, armado con las percepciones que recibe el agente en cada decisión (no hora a hora):
    sectores visitados, pasillos vistos como salida (con sus horas y esclusas) y lo último visto de cada reserva, robot y
    tormenta, con la hora en que se vio.
    """

    now: int = 0
    here: str | None = None
    visited: set[str] = field(default_factory=set)
    edges: dict[frozenset[str], int] = field(default_factory=dict)
    airlocks: set[frozenset[str]] = field(default_factory=set)
    modules: dict[str, tuple[int, str, dict[str, Any]]] = field(default_factory=dict)  # mid -> (hora, sector, visto)
    robots: dict[str, tuple[int, str, dict[str, Any]]] = field(default_factory=dict)
    storms: dict[str, dict[str, Any]] = field(default_factory=dict)  # Las que se ven ahora
    closed: set[frozenset[str]] = field(default_factory=set)  # Caminos cerrados a la vista ahora

    def ingest(self, perception: dict[str, Any]) -> None:
        tick, sector = int(perception["tick"]), perception.get("sector")
        self.now, self.here = tick, sector
        if sector:
            self.visited.add(sector)
            for exit_ in perception.get("exits", []):
                edge = frozenset((sector, exit_["sector"]))
                self.edges[edge] = int(exit_["ticks"])
                if exit_.get("airlock"):
                    self.airlocks.add(edge)
        for module in perception.get("modules", []):
            self.modules[module["mid"]] = (tick, sector, dict(module))
        for robot in perception.get("robots", []):
            self.robots[robot["rid"]] = (tick, sector, dict(robot))
        self.storms = {s["sid"]: dict(s) for s in perception.get("storms", [])}
        self.closed = {frozenset((sector, n)) for n in perception.get("closed_roads", [])} if sector else set()

    @property
    def sectors(self) -> set[str]:
        """Los sectores que conoce: los visitados y los que vio como salida."""
        return set(self.visited).union(*self.edges) if self.edges else set(self.visited)

    def explored(self, edge: frozenset[str]) -> bool:
        """Un pasillo explorado: estuvo en sus dos extremos."""
        return edge <= self.visited


def _ago(hours: int) -> str:
    return "ahora" if hours <= 0 else f"hace {hours} h"


def _live_road(a: str, b: str, know: LiveKnowledge, layout: Layout) -> str:
    edge = frozenset((a, b))
    (xa, ya), (xb, yb) = layout.xy(a), layout.xy(b)
    line = f'x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}"'
    if know.explored(edge):
        parts = [f'<line {line} stroke="{LIVE["road_edge"]}" stroke-width="14" stroke-linecap="round"/>',
                 f'<line {line} stroke="{LIVE["road"]}" stroke-width="11" stroke-linecap="round"/>',
                 f'<line {line} stroke="#ffffff" stroke-width="1.6" stroke-dasharray="8 8"/>']
        tip = f"Pasillo {a}–{b}: explorado"
    else:
        parts = [f'<line {line} stroke="{LIVE["ghost_ring"]}" stroke-width="2.6" stroke-dasharray="7 6" '
                 f'stroke-linecap="round"/>']
        tip = f"Pasillo {a}–{b}: visto como salida, sin recorrer"
    if edge in know.closed:
        parts.append(f'<line {line} stroke="#c0392b" stroke-width="6" stroke-dasharray="10 8" stroke-linecap="round" '
                     f'opacity=".85"/>')
        tip += " (cerrado por la tormenta)"
    at = layout.label_at.get(edge, 0.5)
    mx, my = xa + (xb - xa) * at, ya + (yb - ya) * at
    text = f"{know.edges[edge]} h"
    airlock = edge in know.airlocks
    width = 52 if airlock else 36
    pill = (f'<rect x="{-width / 2}" y="-11" width="{width}" height="22" rx="11" fill="#ffffff" '
            f'stroke="{LIVE["ring"]}" filter="url(#soft)"/>')
    if airlock:
        pill += ('<rect x="-19" y="-6" width="12" height="12" rx="2" fill="#5d6d7e"/>'
                 '<path d="M-17 -3 H-9 M-17 0 H-9 M-17 3 H-9" stroke="#d5dbdb" stroke-width="1"/>'
                 f'<text x="8" y="4.5" text-anchor="middle" font-size="12.5" font-weight="600" '
                 f'fill="#4a5562">{text}</text>')
        tip += ", con esclusa"
    else:
        pill += f'<text y="4.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4a5562">{text}</text>'
    return (f'<g><title>{escape(tip)}</title>{"".join(parts)}'
            f'<g transform="translate({mx:.1f} {my:.1f})">{pill}</g></g>')


def _live_gauge(mid: str, seen: tuple[int, str, dict[str, Any]], now: int, layout: Layout) -> str:
    tick, _, module = seen
    level = max(0.0, min(float(module["level"]), 100.0))
    color = "#2fa86a" if level >= 50 else "#f0a020" if level >= 20 else "#d64541"
    progress = charge_progress(module, layout.charge_hours.get(mid, DEFAULT_CHARGE_HOURS))
    old = now - tick
    text = f"{level:.0f}%" + (" ⚡" if progress is not None else "")
    tooltip = (f"{module.get('label', mid)}: {level:.0f}% {'ahora' if old <= 0 else f'cuando la vio, {_ago(old)}'}"
               + (f", cargando (llena en {module['charge_left']} h)" if progress is not None else ""))
    filled = 64 * level / 100
    bar = (f'<rect x="-34" y="-5" width="64" height="10" rx="5" fill="#edf0f2"/>'
           + (f'<rect x="-34" y="-5" width="{filled + (64 - filled) * progress:.1f}" height="10" rx="5" '
              f'fill="url(#charging)"/>' if progress is not None else
              f'<rect x="-34" y="-5" width="{filled:.1f}" height="10" rx="5" fill="{color}"/>'))
    return (f'<g opacity="{1 if old <= 0 else 0.6}"><title>{escape(tooltip)}</title>'
            f'<g transform="translate(-46 0)">{MODULE_GLYPHS.get(layout.reserve_icons.get(mid, ""), "")}</g>{bar}'
            f'<text x="35" y="4.5" font-size="12.5" font-weight="700" fill="{LIVE["text"]}" stroke="#ffffff" '
            f'stroke-width="3" paint-order="stroke">{escape(text)}</text>'
            + ("" if old <= 0 else f'<text x="-2" y="20" text-anchor="middle" font-size="11" font-weight="600" '
               f'fill="{LIVE["muted"]}" stroke="#ffffff" stroke-width="3" paint-order="stroke">visto {_ago(old)}</text>')
            + '</g>')


def _live_robot(rid: str, seen: tuple[int, str, dict[str, Any]], now: int, x: float, y: float, color: str) -> str:
    tick, _, robot = seen
    old = now - tick
    activity = robot.get("activity", "")
    if robot.get("resting"):
        activity = f"descansa de noche ({robot['resting']} h para el amanecer)"
    tooltip = f"{robot.get('label', rid)} ({robot.get('kind', '')}): {activity}" + (
        "" if old <= 0 else f". Visto aquí {_ago(old)}; puede que ya no esté")
    badge = "" if old <= 0 else (
        f'<g transform="translate(0 -24)"><rect x="-17" y="-8" width="34" height="15" rx="7.5" fill="#ffffff" '
        f'stroke="{LIVE["ring"]}"/><text y="3.5" text-anchor="middle" font-size="9.5" font-weight="700" '
        f'fill="{LIVE["muted"]}">−{old} h</text></g>')
    return (f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(tooltip)}</title>'
            f'<g transform="scale(1.25)" opacity="{1 if old <= 0 else 0.42}">{_robot_body(rid, robot.get("kind", ""), color)}'
            f'</g>{badge}</g>')


def _live_header(frame: dict[str, Any], layout: Layout, subtitle: str, hours_left: int | None) -> str:
    """Arriba al centro, en el margen que queda sobre el mapa."""
    night = frame.get("daylight") is False
    sky = ('<circle r="10" fill="#fde68a" stroke="#f5b301" stroke-width="2.5"/>' if not night else
           '<circle r="10.5" fill="#6f83a0"/><circle cx="5.5" cy="-4" r="9" fill="#ffffff"/>')
    title = f"Sol {frame['sol']}, {frame['hour']:02d}:00 · {'Noche' if night else 'Día'}"
    width = 350 if hours_left is not None else 250
    chip = "" if hours_left is None else (
        f'<rect x="{width - 108}" y="11" width="96" height="26" rx="13" fill="#f4f6f8" stroke="{LIVE["ring"]}"/>'
        f'<text x="{width - 60}" y="29" text-anchor="middle" font-size="12.5" font-weight="600" '
        f'fill="#4a5562">quedan {hours_left} h</text>')
    return (f'<g transform="translate({layout.width / 2 - width / 2:.0f} 10)">'
            f'<rect width="{width}" height="48" rx="13" fill="#ffffff" stroke="{LIVE["border"]}" filter="url(#soft)"/>'
            f'<g transform="translate(26 24)">{sky}</g>'
            f'<text x="46" y="21" font-size="15.5" font-weight="700" fill="{LIVE["text"]}">{escape(title)}</text>'
            f'<text x="46" y="38" font-size="11.5" fill="{LIVE["muted"]}">{escape(subtitle)}</text>{chip}</g>')


def _live_legend(layout: Layout, storms: bool) -> str:
    items = [
        f'<circle cx="8" cy="0" r="7" fill="{LIVE["pressurized"]}" stroke="#9cb8cc" stroke-width="1.5"/>'
        '<text x="22" y="4" font-size="12.5">presurizado</text>',
        f'<circle cx="8" cy="0" r="7" fill="{LIVE["exterior"]}" stroke="#d1a985" stroke-width="1.5"/>'
        '<text x="22" y="4" font-size="12.5">exterior</text>',
        f'<line x1="0" y1="0" x2="16" y2="0" stroke="{LIVE["road"]}" stroke-width="7" stroke-linecap="round"/>'
        '<text x="22" y="4" font-size="12.5">explorado</text>',
        f'<line x1="0" y1="0" x2="16" y2="0" stroke="{LIVE["ghost_ring"]}" stroke-width="2.4" stroke-dasharray="4 3"/>'
        '<text x="22" y="4" font-size="12.5">sin explorar</text>',
        '<rect x="1" y="-7" width="14" height="14" rx="2" fill="#5d6d7e"/><text x="22" y="4" font-size="12.5">'
        'esclusa</text>',
        f'<rect x="-3" y="-7" width="22" height="14" rx="7" fill="#ffffff" stroke="{LIVE["ring"]}"/>'
        f'<text x="8" y="3" text-anchor="middle" font-size="8.5" font-weight="700" fill="{LIVE["muted"]}">−h</text>'
        '<text x="22" y="4" font-size="12.5">visto antes</text>',
    ]
    if storms:
        items.append('<line x1="0" y1="0" x2="16" y2="0" stroke="#c0392b" stroke-width="4" stroke-dasharray="5 3"/>'
                     '<text x="22" y="4" font-size="12.5">cerrado</text>')
    rows = (len(items) + 1) // 2
    cells = "".join(f'<g transform="translate({14 + (i % 2) * 118} {20 + (i // 2) * 24})" fill="{LIVE["text"]}">'
                    f'{item}</g>' for i, item in enumerate(items))
    height = 14 + rows * 24
    return (f'<g transform="translate({layout.width - 262} {layout.height - height - 14})"><rect width="248" height="{height}" '
            f'rx="12" fill="#ffffff" fill-opacity=".92" stroke="{LIVE["border"]}" filter="url(#soft)"/>{cells}</g>')


def render_live_map(frame: dict[str, Any], know: LiveKnowledge, layout: Layout, subtitle: str = "",
                    hours_left: int | None = None) -> str:
    """SVG de la vista en vivo: solo lo que sabe el robot. De `frame` (la verdad) se usan solo la hora, el día o la
    noche y dónde está el jugador, que el robot siempre sabe; lo demás sale de `know`.
    """
    night = frame.get("daylight") is False
    known = know.sectors
    out = [f'<svg viewBox="0 0 {layout.width} {layout.height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif" style="display:block">',
           CHARGE_PATTERN,
           '<defs><pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">'
           f'<path d="M28 0 H0 V28" fill="none" stroke="{LIVE["grid"]}" stroke-width="1"/></pattern>'
           '<filter id="soft" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="2" '
           'stdDeviation="3" flood-color="#5b4a33" flood-opacity=".12"/></filter>'
           '<filter id="gray"><feColorMatrix type="saturate" values="0"/></filter></defs>',
           f'<rect width="{layout.width}" height="{layout.height}" rx="16" fill="{LIVE["paper"]}"/>',
           f'<rect width="{layout.width}" height="{layout.height}" rx="16" fill="url(#grid)"/>',
           '<g fill="#efe3d2" opacity=".55"><ellipse cx="250" cy="300" rx="230" ry="60"/>'
           '<ellipse cx="700" cy="560" rx="200" ry="50"/><ellipse cx="620" cy="190" rx="150" ry="36"/></g>']
    if night:
        out.append(f'<rect width="{layout.width}" height="{layout.height}" rx="16" fill="#1c2f6b" opacity=".16"/>')

    for a, b in layout.corridors:
        if frozenset((a, b)) in know.edges:
            out.append(_live_road(a, b, know, layout))

    names = []
    for name in sorted(known):
        sector = layout.sectors[name]
        x, y = layout.xy(name)
        icon = SECTOR_ICONS.get(sector.icon, GENERIC_SECTOR_ICON)
        if name in know.visited:
            fill = LIVE["pressurized"] if sector.pressurized else LIVE["exterior"]
            out.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(name + ": " + sector.description)}'
                       f'</title><circle r="42" fill="{fill}" stroke="{LIVE["ring"]}" stroke-width="2" '
                       f'filter="url(#soft)"/>{icon}</g>')
            names.append(f'<g transform="translate({x:.1f} {y:.1f})">{_label(name, 62, 15, 650, LIVE["text"])}</g>')
        else:
            out.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(name)}: visto como salida, sin '
                       f'explorar</title><circle r="42" fill="{LIVE["ghost"]}" stroke="{LIVE["ghost_ring"]}" '
                       f'stroke-width="2" stroke-dasharray="6 5"/><g opacity=".22" filter="url(#gray)">{icon}</g>'
                       f'{_question(30, -30)}</g>')
            names.append(f'<g transform="translate({x:.1f} {y:.1f})">{_label(name, 62, 15, 600, LIVE["muted"])}</g>')

    for mid, seen in know.modules.items():
        x, y = layout.xy(seen[2].get("sector") or seen[1] or "")
        out.append(f'<g transform="translate({x:.1f} {y + 82:.1f})">{_live_gauge(mid, seen, know.now, layout)}</g>')

    slots: dict[str, int] = {}
    for rid, seen in sorted(know.robots.items()):
        sector = seen[1]
        if sector is None:
            continue
        i = slots.get(sector, 0)
        slots[sector] = i + 1
        dx, dy = ROBOT_SLOTS[i % len(ROBOT_SLOTS)]
        x, y = layout.xy(sector)
        out.append(_live_robot(rid, seen, know.now, x + dx, y + dy, layout.robot_color(rid)))

    px, py = player_point(frame["player"], layout)
    if frame["player"].get("sector"):  # Arriba a la derecha del sector: arriba al centro tapa la barra del vecino de arriba
        px, py = px - PLAYER_OFFSET[0] + LIVE_PLAYER_OFFSET[0], py - PLAYER_OFFSET[1] + LIVE_PLAYER_OFFSET[1]
    out.append(f'<g transform="translate({px:.1f} {py:.1f})"><title>TÚ: el robot de mantenimiento que manejas'
               f'</title>{PLAYER_ICON}</g>')
    for storm in know.storms.values():
        if storm.get("sector") in layout.sectors:
            x, y = layout.xy(storm["sector"])
            out.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(storm.get("label", "Tormenta"))} '
                       f'sobre {escape(storm["sector"])}: cierra sus caminos ({storm.get("ticks_left", "?")} h más)'
                       f'</title>{STORM_ICON}</g>')
    out += names
    out.append(_live_header(frame, layout, subtitle, hours_left))
    out.append(_live_legend(layout, storms=bool(know.storms or know.closed)))
    out.append("</svg>")
    return "".join(out)
