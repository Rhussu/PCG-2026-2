"""Dibujo de la colonia en SVG para la visualización (sin dependencias de Solara: se prueba solo).

Un solo mapa para las dos vistas: papel cuadriculado, cada sector una ilustración, cada robot un robotito con su placa y
el jugador un robot amarillo marcado "TÚ". `render_map` lo dibuja de dos maneras:
- **Lo que sabe el robot** (En vivo): niebla de guerra. Solo lo descubierto, y cada reserva, robot y tormenta con lo
  último que se vio y hace cuánto. Nada del estado verdadero que el robot no percibe.
- **La verdad** (`truth=True`, Replay): la colonia completa; lo que el robot no descubrió o no ha visto, atenuado y con
  "?". Con `estimate`, dónde creía su memoria que estaba cada robot (punteado).

`Knowledge` es lo que sabe el robot: se arma con las percepciones (en vivo) o con los frames de `truth.jsonl`
(`knowledge_from`, en el replay); en los dos casos, lo que vio al terminar cada acción.

Todo lo que depende del mundo (sectores, pasillos, posiciones, nombres, íconos y colores) viene en un `Layout`, armado desde
el `WorldSpec` (en vivo) o desde las reglas del log (replay). El lienzo crece con la cantidad de sectores, para que un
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
# Un color por reserva, siempre el mismo en la partida (orden validado para daltonismo)
RESERVE_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ROBOT_SLOTS = [(-60, -8), (60, -8), (-60, 28), (60, 28)]
PLAYER_OFFSET = (46, -58)  # Arriba a la derecha del sector: al centro taparía la barra del vecino de arriba
DEFAULT_CHARGE_HOURS = 3
# Dónde puede ir la etiqueta de un pasillo: (altura del pasillo, corrimiento al lado), de lo mejor a lo peor
LABEL_SPOTS = [(0.5 + side * step / 50, shift) for shift in (0, 12, -12, 22, -22, 34, -34) for step in range(13) for side in (1, -1)]
ACTION_COLORS = {"move": "#5d8aa8", "recharge": "#27ae60", "wait": "#aab7b8", "take": "#c39bd3", "give": "#8e44ad",
                 "invalid": "#e74c3c", "other": "#7f8c8d"}
INK = {  # Papel claro, tarjetas blancas, caminos grises tipo asfalto
    "paper": "#f7f4ef", "grid": "#ebe5db", "card": "#ffffff", "border": "#e2dcd2", "text": "#26313d",
    "muted": "#6b7682", "road": "#9ea8b3", "road_edge": "#8a949f", "pressurized": "#eef5fb", "exterior": "#fbf1e7",
    "ring": "#d3dbe3", "ghost": "#f2efea", "ghost_ring": "#b5bec7", "closed": "#c0392b",
}

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def _overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


@dataclass
class Layout:
    """Lo que hace falta para dibujar un mundo: sectores (posición, tipo, descripción e ícono), pasillos con sus horas y
    esclusas, y el nombre, color o ícono de cada robot y cada reserva.
    """

    sectors: dict[str, Sector]
    corridors: list[tuple[str, str]]
    costs: dict[frozenset[str], int] = field(default_factory=dict)
    airlocks: set[frozenset[str]] = field(default_factory=set)
    robots: dict[str, tuple[str, str]] = field(default_factory=dict)  # rid -> (nombre, tipo)
    reserves: dict[str, tuple[str, str]] = field(default_factory=dict)  # mid -> (nombre, sector)
    storms: dict[str, str] = field(default_factory=dict)  # sid -> nombre
    robot_colors: dict[str, str] = field(default_factory=dict)
    reserve_icons: dict[str, str] = field(default_factory=dict)
    charge_hours: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xs = [s.pos[0] for s in self.sectors.values()] or [0.0]
        ys = [s.pos[1] for s in self.sectors.values()] or [0.0]
        self._x0, self._x1, self._y0, self._y1 = min(xs), max(xs), min(ys), max(ys)
        scale = max(1.0, math.sqrt(len(self.sectors) / BASE_SECTORS))
        self.width, self.height = round(WIDTH * scale), round(HEIGHT * scale)
        self.labels = self._place_labels()

    def xy(self, sector: str) -> tuple[float, float]:
        """Posición del sector en el SVG: las coordenadas del archivo, estiradas al rectángulo del mapa."""
        x, y = self.sectors[sector].pos
        dx, dy = self._x1 - self._x0, self._y1 - self._y0
        left, right = MARGIN_LEFT, self.width - MARGIN_RIGHT
        top, bottom = MARGIN_TOP, self.height - MARGIN_BOTTOM
        px = (left + right) / 2 if dx == 0 else left + (x - self._x0) / dx * (right - left)
        py = (top + bottom) / 2 if dy == 0 else top + (self._y1 - y) / dy * (bottom - top)
        return px, py

    def neighbors(self, sector: str) -> set[str]:
        return {b if a == sector else a for a, b in self.corridors if sector in (a, b)}

    def boxes(self) -> list[Box]:
        """Lo que una etiqueta de pasillo no debe tapar: cada sector, su nombre y el medidor de su reserva."""
        with_reserve = {sector for _, sector in self.reserves.values()}
        found: list[Box] = []
        for name in self.sectors:
            x, y = self.xy(name)
            half = len(name) * 4.2 + 2
            found += [(x - 42, y - 42, x + 42, y + 42), (x - half, y + 47, x + half, y + 67)]
            if name in with_reserve:
                found.append((x - 56, y + 72, x + 82, y + 106))
        return found

    def _place_labels(self) -> dict[frozenset[str], tuple[float, float]]:
        """Dónde va la etiqueta de horas de cada pasillo: lo más al medio que se pueda sin tapar nada."""
        taken = self.boxes()
        places: dict[frozenset[str], tuple[float, float]] = {}
        for a, b in self.corridors:
            (xa, ya), (xb, yb) = self.xy(a), self.xy(b)
            half = 27 if frozenset((a, b)) in self.airlocks else 19
            length = math.hypot(xb - xa, yb - ya) or 1.0
            spots = [(xa + (xb - xa) * at - (yb - ya) / length * shift, ya + (yb - ya) * at + (xb - xa) / length * shift)
                     for at, shift in LABEL_SPOTS]

            def box(spot: tuple[float, float], half: int = half) -> Box:
                return spot[0] - half, spot[1] - 12, spot[0] + half, spot[1] + 12
            best = min(spots, key=lambda spot: sum(_overlap(box(spot), other) for other in taken))
            places[frozenset((a, b))] = best
            taken.append(box(best))
        return places

    def robot_color(self, rid: str) -> str:
        if rid in self.robot_colors:
            return self.robot_colors[rid]
        return ROBOT_PALETTE[sum(map(ord, rid)) % len(ROBOT_PALETTE)]

    def reserve_color(self, mid: str) -> str:
        """El color de la reserva en los gráficos: por su lugar en el mundo, no por cuándo se la descubrió."""
        order = list(self.reserves)
        return RESERVE_PALETTE[order.index(mid) % len(RESERVE_PALETTE)] if mid in order else INK["muted"]

    @classmethod
    def from_spec(cls, spec: WorldSpec) -> Layout:
        graph = spec.graph
        return cls(
            sectors=dict(spec.sectors),
            corridors=list(graph.graph.get("corridors") or graph.edges),
            costs={frozenset(e): int(graph.edges[e]["cost"]) for e in graph.edges},
            airlocks={frozenset(e) for e in graph.edges if graph.edges[e]["airlock"]},
            robots={r.rid: (r.label, r.kind) for r in spec.robots},
            reserves={m.mid: (m.label, m.sector) for m in spec.modules},
            storms={s.sid: s.label for s in spec.storms},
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
        modules = rules.get("modules", {})
        return cls(sectors=sectors, corridors=[(a, b) for a, b, *_ in rules["corridors"]],
                   costs={frozenset(key.split("|")): int(cost) for key, cost in rules["costs"].items()},
                   airlocks={frozenset(edge) for edge in rules["airlocks"]},
                   robots={rid: (r["label"], r["kind"]) for rid, r in rules.get("robots", {}).items()},
                   reserves={mid: (m["label"], m["sector"]) for mid, m in modules.items()},
                   storms={sid: t["label"] for sid, t in (rules.get("storms") or {}).items()},
                   robot_colors=rules.get("robot_colors", {}), reserve_icons=rules.get("reserve_icons", {}),
                   charge_hours={mid: m["charge"]["duration"] for mid, m in modules.items() if m.get("charge")})


def place_point(place: str | list[str] | None, layout: Layout) -> tuple[float, float] | None:
    """Un lugar del jugador: un sector (su centro) o un camino [a, b] (su punto medio)."""
    if place is None:
        return None
    if isinstance(place, str):
        return layout.xy(place)
    (xa, ya), (xb, yb) = layout.xy(place[0]), layout.xy(place[1])
    return (xa + xb) / 2, (ya + yb) / 2


def player_point(player: dict[str, Any], layout: Layout) -> tuple[float, float]:
    """Dónde dibujar al jugador: junto a su sector, en el medio de su camino o entre los dos lugares si se mueve.
    Acepta el formato viejo del log (tránsito entre dos sectores, sin `road`).
    """
    if player.get("sector"):
        x, y = layout.xy(player["sector"])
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
    """Lo que sabe el robot, armado con lo que percibe al terminar cada acción (no hora a hora): sectores visitados,
    pasillos vistos como salida y lo último visto de cada reserva, robot y tormenta, con la hora en que se vio.
    """

    now: int = 0
    here: str | None = None
    visited: set[str] = field(default_factory=set)
    edges: set[frozenset[str]] = field(default_factory=set)
    modules: dict[str, tuple[int, str, dict[str, Any]]] = field(default_factory=dict)  # mid -> (hora, sector, visto)
    robots: dict[str, tuple[int, str, dict[str, Any]]] = field(default_factory=dict)
    storms: dict[str, tuple[int, str]] = field(default_factory=dict)  # sid -> (hora, sector); se borra al ver que se fue
    history: dict[str, list[tuple[int, float]]] = field(default_factory=dict)  # mid -> cada vez que la vio (hora, nivel)

    def ingest(self, perception: dict[str, Any]) -> None:
        tick, sector, road = int(perception["tick"]), perception.get("sector"), perception.get("road")
        self.now, self.here = tick, sector
        in_sight = {road["from"], road["to"]} if road else {sector}
        if sector:
            self.visited.add(sector)
            exits = {exit_["sector"] for exit_ in perception.get("exits", [])}
            self.edges |= {frozenset((sector, name)) for name in exits}
            in_sight |= exits
        for module in perception.get("modules", []):
            self.modules[module["mid"]] = (tick, sector, dict(module))
            self.history.setdefault(module["mid"], []).append((tick, float(module["level"])))
        for robot in perception.get("robots", []):
            self.robots[robot["rid"]] = (tick, sector, dict(robot))
        self.storms = {sid: seen for sid, seen in self.storms.items() if seen[1] not in in_sight}
        self.storms |= {storm["sid"]: (tick, storm["sector"]) for storm in perception.get("storms", [])}

    @property
    def sectors(self) -> set[str]:
        """Los sectores que conoce: los visitados y los que vio como salida."""
        return set(self.visited).union(*self.edges) if self.edges else set(self.visited)

    def explored(self, edge: frozenset[str]) -> bool:
        """Un pasillo explorado: estuvo en sus dos extremos."""
        return edge <= self.visited


def settled(frames: list[dict[str, Any]], i: int) -> dict[str, Any]:
    """El jugador en el frame `i`, donde quedó: el log registra cada tick de un movimiento antes de que llegue, así que en
    el último ya está en su destino (un sector o un camino).
    """
    player = frames[i]["player"]
    target = player.get("transit_to")
    if target is None:
        return player
    following = frames[i + 1]["player"] if i + 1 < len(frames) else None
    if following is not None and following.get("transit_to") == target:
        return player
    return {**player, "sector": target if isinstance(target, str) else None,
            "road": target if isinstance(target, list) else None, "transit_from": None, "transit_to": None}


def _perceived(frames: list[dict[str, Any]], i: int, layout: Layout) -> dict[str, Any]:
    """Lo que percibió el robot en el frame `i`, reconstruido desde la verdad (mismo formato que `env.perceive`)."""
    frame, player = frames[i], settled(frames, i)
    sector, road = player.get("sector"), player.get("road")
    if sector:
        near = {sector, *layout.neighbors(sector)}
    else:
        near = set(road or ())
    return {
        "tick": frame["tick"], "sector": sector, "road": {"from": road[0], "to": road[1]} if road else None,
        "exits": [{"sector": n} for n in sorted(layout.neighbors(sector))] if sector else [],
        "modules": [{"mid": mid, **m} for mid, m in frame["modules"].items() if sector and m["sector"] == sector],
        "robots": [{"rid": rid, **r} for rid, r in frame["robots"].items() if sector and r["sector"] == sector],
        "storms": [{"sid": sid, "sector": t["sector"]} for sid, t in (frame.get("storms") or {}).items()
                   if t.get("sector") in near],
    }


def knowledge_from(frames: list[dict[str, Any]], layout: Layout, upto: int | None = None,
                   map_known: bool = False) -> Knowledge:
    """Lo que sabe el robot hasta el frame `upto` (por defecto, el último): percibe al terminar cada acción. Con
    `map_known` (el manual trae el mapa) conoce todos los pasillos desde el inicio.
    """
    known = Knowledge(edges={frozenset(e) for e in layout.corridors} if map_known else set())
    last = len(frames) - 1 if upto is None else upto
    for i in range(last + 1):
        after = frames[i + 1] if i + 1 < len(frames) else None
        acting = frames[i].get("decision")
        if after is None or acting is None or after.get("decision") != acting:
            known.ingest(_perceived(frames, i, layout))
    known.now = frames[last]["tick"]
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


# Tormenta de polvo: una nube parda con remolinos, sobre el sector (centrada en 0,0). Deja ver la ilustración de abajo
STORM_ICON = """
      <circle r="56" fill="#a0785a" opacity=".30"/>
      <g opacity=".62"><ellipse cx="-20" cy="-20" rx="30" ry="18" fill="#8d6e52"/>
      <ellipse cx="16" cy="-24" rx="32" ry="20" fill="#9c7a5b"/><ellipse cx="0" cy="26" rx="38" ry="14" fill="#7d5f45"/></g>
      <path d="M-34 -8 q14 -14 30 -2 q14 10 30 -4 M-30 12 q12 -10 28 0 q14 8 30 -6" fill="none" stroke="#6e5138"
            stroke-width="2.6" stroke-linecap="round"/>"""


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


def _ago(hours: int) -> str:
    return "ahora" if hours <= 0 else f"hace {hours} h"


def _badge(hours: int) -> str:
    """La etiqueta "−N h" sobre algo que se vio hace N horas."""
    return (f'<g transform="translate(0 -24)"><rect x="-17" y="-8" width="34" height="15" rx="7.5" fill="#ffffff" '
            f'stroke="{INK["ring"]}"/><text y="3.5" text-anchor="middle" font-size="9.5" font-weight="700" '
            f'fill="{INK["muted"]}">−{hours} h</text></g>')


def _road(a: str, b: str, layout: Layout, explored: bool, known: bool, closed: bool) -> str:
    """Un pasillo: asfalto si el robot recorrió sus dos extremos; punteado si solo lo vio como salida; atenuado si no lo
    conoce; y en rojo si lo cierra una tormenta.
    """
    edge = frozenset((a, b))
    (xa, ya), (xb, yb) = layout.xy(a), layout.xy(b)
    line = f'x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}"'
    if explored:
        parts = [f'<line {line} stroke="{INK["road_edge"]}" stroke-width="14" stroke-linecap="round"/>',
                 f'<line {line} stroke="{INK["road"]}" stroke-width="11" stroke-linecap="round"/>',
                 f'<line {line} stroke="#ffffff" stroke-width="1.6" stroke-dasharray="8 8"/>']
        tip = f"Pasillo {a}–{b}: explorado"
    else:
        parts = [f'<line {line} stroke="{INK["ghost_ring"]}" stroke-width="2.6" stroke-dasharray="7 6" '
                 f'stroke-linecap="round"/>']
        tip = f"Pasillo {a}–{b}: " + ("visto como salida, sin recorrer" if known else "el robot no lo ha descubierto")
    if closed:
        parts.append(f'<line {line} stroke="{INK["closed"]}" stroke-width="6" stroke-dasharray="10 8" '
                     f'stroke-linecap="round" opacity=".85"/>')
        tip += " (cerrado por la tormenta)"
    airlock = edge in layout.airlocks
    text = f"{layout.costs[edge]} h" if edge in layout.costs else ""
    width = 52 if airlock else 36
    pill = (f'<rect x="{-width / 2}" y="-11" width="{width}" height="22" rx="11" fill="#ffffff" '
            f'stroke="{INK["ring"]}" filter="url(#soft)"/>')
    if airlock:
        pill += ('<rect x="-19" y="-6" width="12" height="12" rx="2" fill="#5d6d7e"/>'
                 '<path d="M-17 -3 H-9 M-17 0 H-9 M-17 3 H-9" stroke="#d5dbdb" stroke-width="1"/>'
                 f'<text x="8" y="4.5" text-anchor="middle" font-size="12.5" font-weight="600" '
                 f'fill="#4a5562">{text}</text>')
        tip += ", con esclusa"
    elif text:
        pill += f'<text y="4.5" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4a5562">{text}</text>'
    x, y = layout.labels[edge]
    return (f'<g opacity="{1 if known else 0.65}"><title>{escape(tip)}</title>{"".join(parts)}'
            f'<g transform="translate({x:.1f} {y:.1f})">{pill}</g></g>')


def _sector(name: str, layout: Layout, visited: bool, known: bool, truth: bool) -> tuple[str, str]:
    """(dibujo, nombre): el nombre va aparte, encima de todo. Sin explorar, una silueta con "?"; en la verdad, el
    sector tal como es, atenuado.
    """
    sector = layout.sectors[name]
    x, y = layout.xy(name)
    icon = SECTOR_ICONS.get(sector.icon, GENERIC_SECTOR_ICON)
    at = f'transform="translate({x:.1f} {y:.1f})"'
    if visited:
        fill = INK["pressurized"] if sector.pressurized else INK["exterior"]
        return (f'<g {at}><title>{escape(f"{name}: {sector.description}")}</title><circle r="42" fill="{fill}" '
                f'stroke="{INK["ring"]}" stroke-width="2" filter="url(#soft)"/>{icon}</g>',
                f'<g {at}>{_label(name, 62, 15, 650, INK["text"])}</g>')
    tip = f"{name}: " + ("visto como salida, sin explorar" if known else "el robot no lo ha descubierto")
    fill = INK["ghost"] if not truth else INK["pressurized"] if sector.pressurized else INK["exterior"]
    style = 'opacity=".55"' if truth else 'opacity=".22" filter="url(#gray)"'
    return (f'<g {at}><title>{escape(tip)}</title><circle r="42" fill="{fill}" stroke="{INK["ghost_ring"]}" '
            f'stroke-width="2" stroke-dasharray="6 5"/><g {style}>{icon}</g>{_question(30, -30)}</g>',
            f'<g {at}>{_label(name, 62, 15, 600, INK["muted"])}</g>')


def _gauge(mid: str, module: dict[str, Any], layout: Layout, old: int = 0, seen: bool = True) -> str:
    """El medidor de una reserva. `old`: hace cuántas horas se vio ese nivel; `seen` False: la verdad, nunca vista."""
    level = max(0.0, min(float(module["level"]), 100.0))
    color = "#2fa86a" if level >= 50 else "#f0a020" if level >= 20 else "#d64541"
    progress = charge_progress(module, layout.charge_hours.get(mid, DEFAULT_CHARGE_HOURS))
    label = module.get("label") or layout.reserves.get(mid, (mid, ""))[0]
    text = f"{level:.0f}%" + (" ⚡" if progress is not None else "") + ("" if seen else " ?")
    tooltip = (f"{label}: {level:.0f}%" + ("" if old <= 0 else f" cuando la vio, {_ago(old)}")
               + (f", cargando (llena en {module['charge_left']} h)" if progress is not None else "")
               + ("" if seen else " (el robot no la ha visto)"))
    filled = 64 * level / 100
    bar = ('<rect x="-34" y="-5" width="64" height="10" rx="5" fill="#e4e8ec"/>'
           + (f'<rect x="-34" y="-5" width="{filled + (64 - filled) * progress:.1f}" height="10" rx="5" '
              f'fill="url(#charging)"/>' if progress is not None else
              f'<rect x="-34" y="-5" width="{filled:.1f}" height="10" rx="5" fill="{color}"/>'))
    return (f'<g opacity="{1 if old <= 0 and seen else 0.6}"><title>{escape(tooltip)}</title>'
            f'<g transform="translate(-46 0)">{MODULE_GLYPHS.get(layout.reserve_icons.get(mid, ""), "")}</g>{bar}'
            f'<text x="35" y="4.5" font-size="12.5" font-weight="700" fill="{INK["text"]}" stroke="#ffffff" '
            f'stroke-width="3" paint-order="stroke">{escape(text)}</text>'
            + ("" if old <= 0 else f'<text x="-2" y="20" text-anchor="middle" font-size="11" font-weight="600" '
               f'fill="{INK["muted"]}" stroke="#ffffff" stroke-width="3" paint-order="stroke">visto {_ago(old)}</text>')
            + '</g>')


def _robot(rid: str, robot: dict[str, Any], layout: Layout, x: float, y: float, old: int = 0, seen: bool = True) -> str:
    """Un robot, con hace cuánto se lo vio ahí (`old`) o, en la verdad, si el robot no lo ha visto nunca (`seen`)."""
    label, kind = layout.robots.get(rid, (robot.get("label", rid), robot.get("kind", "")))
    activity = robot.get("activity", "")
    if robot.get("resting"):
        activity = f"descansa de noche ({robot['resting']} h para el amanecer)"
    tooltip = f"{label} ({kind}): {activity}" + (
        "" if old <= 0 else f". Visto aquí {_ago(old)}; puede que ya no esté") + (
        "" if seen else " (el robot no lo ha visto)")
    badge = "" if old <= 0 else _badge(old)
    return (f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(tooltip)}</title>'
            f'<g transform="scale(1.25)" opacity="{1 if old <= 0 and seen else 0.42}">'
            f'{_robot_body(rid, kind, layout.robot_color(rid))}</g>{badge}{"" if seen else _question(18, -20)}</g>')


def _storm(sector: str, label: str, layout: Layout, old: int = 0, note: str = "") -> str:
    """Una tormenta sobre un sector. Va detrás de los robots y los nombres, y deja ver el sector."""
    x, y = layout.xy(sector)
    tip = f"{label} sobre {sector}" + (f", vista {_ago(old)}; puede que ya no esté" if old > 0 else
                                       ": cierra todos sus caminos") + note
    badge = f'<g transform="translate(0 -30)">{_badge(old)}</g>' if old > 0 else ""
    return (f'<g transform="translate({x:.1f} {y:.1f})"><title>{escape(tip)}</title>'
            f'<g opacity="{.35 if old > 0 else .8}">{STORM_ICON}</g>{badge}</g>')


# ---------------------------------------------------------------------- el mapa completo

def _header(frame: dict[str, Any], layout: Layout, subtitle: str, hours_left: int | None) -> str:
    """Arriba al centro, en el margen que queda sobre el mapa. Sin día ni noche en los niveles que no los tienen."""
    daylight = frame.get("daylight")
    if daylight is None:
        sky = (f'<circle r="10" fill="#ffffff" stroke="{INK["muted"]}" stroke-width="2"/><path d="M0 -6 V0 H4.5" '
               f'fill="none" stroke="{INK["muted"]}" stroke-width="2" stroke-linecap="round"/>')
    elif daylight:
        sky = '<circle r="10" fill="#fde68a" stroke="#f5b301" stroke-width="2.5"/>'
    else:
        sky = '<circle r="10.5" fill="#6f83a0"/><circle cx="5.5" cy="-4" r="9" fill="#ffffff"/>'
    title = f"Sol {frame['sol']}, {frame['hour']:02d}:00" + ("" if daylight is None else " · Día" if daylight else " · Noche")
    width = max(250, 62 + 6.2 * len(subtitle)) + (112 if hours_left is not None else 0)
    chip = "" if hours_left is None else (
        f'<rect x="{width - 112:.0f}" y="11" width="100" height="26" rx="13" fill="#f4f6f8" stroke="{INK["ring"]}"/>'
        f'<text x="{width - 62:.0f}" y="29" text-anchor="middle" font-size="12.5" font-weight="600" '
        f'fill="#4a5562">quedan {hours_left} h</text>')
    zoom = min(1.4, layout.width / WIDTH)  # En un mapa grande el dibujo se achica en la pantalla: el reloj crece
    return (f'<g transform="translate({layout.width / 2 - width * zoom / 2:.0f} 10) scale({zoom:.2f})">'
            f'<rect width="{width:.0f}" height="48" rx="13" fill="#ffffff" stroke="{INK["border"]}" filter="url(#soft)"/>'
            f'<g transform="translate(26 24)">{sky}</g>'
            f'<text x="46" y="21" font-size="15.5" font-weight="700" fill="{INK["text"]}">{escape(title)}</text>'
            f'<text x="46" y="38" font-size="11.5" fill="{INK["muted"]}">{escape(subtitle)}</text>{chip}</g>')


def _legend(layout: Layout, truth: bool, storms: bool, believed: bool) -> str:
    def item(mark: str, text: str) -> str:
        return f'{mark}<text x="26" y="4" font-size="12.5">{text}</text>'

    def line(color: str, width: float, dash: str = "") -> str:
        return (f'<line x1="0" y1="0" x2="18" y2="0" stroke="{color}" stroke-width="{width}" stroke-linecap="round"'
                + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    items = [
        item(f'<circle cx="9" r="7" fill="{INK["pressurized"]}" stroke="#9cb8cc" stroke-width="1.5"/>', "presurizado"),
        item(f'<circle cx="9" r="7" fill="{INK["exterior"]}" stroke="#d1a985" stroke-width="1.5"/>', "exterior"),
        item(line(INK["road"], 7), "explorado"),
        item(line(INK["ghost_ring"], 2.4, "4 5"), "sin explorar"),
        item('<rect x="2" y="-7" width="14" height="14" rx="2" fill="#5d6d7e"/>', "esclusa"),
        item(f'<g transform="translate(9 0) scale(.8)">{_question(0, 0)}</g>', "no lo ha visto") if truth else
        item(f'<rect x="-2" y="-7" width="22" height="14" rx="7" fill="#ffffff" stroke="{INK["ring"]}"/><text x="9" y="3" '
             f'text-anchor="middle" font-size="8.5" font-weight="700" fill="{INK["muted"]}">−h</text>', "visto antes"),
    ]
    if storms:
        items.append(item(line(INK["closed"], 4, "5 6"), "cerrado"))
    if believed:
        items.append(item(f'<rect x="0" y="-7" width="18" height="14" rx="4" fill="none" stroke="{INK["muted"]}" '
                          f'stroke-width="1.8" stroke-dasharray="4 3"/>', "lo que creía"))
    cells = "".join(f'<g transform="translate({14 + (i % 2) * 120} {20 + (i // 2) * 24})" fill="{INK["text"]}">{text}</g>'
                    for i, text in enumerate(items))
    height = 14 + (len(items) + 1) // 2 * 24
    zoom = min(1.2, layout.width / WIDTH)
    at = f"{layout.width - 252 * zoom - 14:.0f} {layout.height - height * zoom - 14:.0f}"
    return (f'<g transform="translate({at}) scale({zoom:.2f})"><rect width="252" '
            f'height="{height}" rx="12" fill="#ffffff" fill-opacity=".92" stroke="{INK["border"]}" '
            f'filter="url(#soft)"/>{cells}</g>')


def _background(layout: Layout, night: bool) -> list[str]:
    w, h = layout.width, layout.height
    dunes = "".join(f'<ellipse cx="{w * x:.0f}" cy="{h * y:.0f}" rx="{w * rx:.0f}" ry="{h * ry:.0f}"/>'
                    for x, y, rx, ry in ((.27, .32, .25, .065), (.76, .6, .22, .054), (.67, .2, .16, .039)))
    return [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif" style="display:block">',
            CHARGE_PATTERN,
            '<defs><pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">'
            f'<path d="M28 0 H0 V28" fill="none" stroke="{INK["grid"]}" stroke-width="1"/></pattern>'
            '<filter id="soft" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="2" '
            'stdDeviation="3" flood-color="#5b4a33" flood-opacity=".12"/></filter>'
            '<filter id="gray"><feColorMatrix type="saturate" values="0"/></filter></defs>',
            f'<rect width="{w}" height="{h}" rx="16" fill="{INK["paper"]}"/>',
            f'<rect width="{w}" height="{h}" rx="16" fill="url(#grid)"/><g fill="#efe3d2" opacity=".55">{dunes}</g>',
            f'<rect width="{w}" height="{h}" rx="16" fill="#1c2f6b" opacity=".16"/>' if night else ""]


def render_map(frame: dict[str, Any], know: Knowledge, layout: Layout, truth: bool = False,
               estimate: dict[str, Any] | None = None, subtitle: str = "", hours_left: int | None = None) -> str:
    """SVG de la colonia en un frame: lo que sabe el robot o, con `truth`, la colonia verdadera con lo que no sabe
    atenuado (ver arriba). Sin `truth`, de `frame` se usan solo la hora, la luz y dónde está el jugador, que el robot
    siempre sabe. `estimate`: lo que creía la memoria del agente, para dibujar sus robots fuera de lugar.
    """
    known = know.sectors
    if truth:
        storms = {sid: (0, t["sector"], f" (le quedan {t['ticks_left']} h)" if "ticks_left" in t else "")
                  for sid, t in (frame.get("storms") or {}).items() if t.get("sector")}
        modules = {mid: (0, m["sector"], m, mid in know.modules) for mid, m in frame["modules"].items()}
        robots = {rid: (0, r["sector"], r, rid in know.robots) for rid, r in frame["robots"].items()}
    else:
        storms = {sid: (know.now - tick, sector, "") for sid, (tick, sector) in know.storms.items()}
        modules = {mid: (know.now - tick, sector, m, True) for mid, (tick, sector, m) in know.modules.items()}
        robots = {rid: (know.now - tick, sector, r, True) for rid, (tick, sector, r) in know.robots.items()}
    stormy = {sector for old, sector, _ in storms.values() if old <= 0}

    out = _background(layout, frame.get("daylight") is False)
    for a, b in layout.corridors:
        edge = frozenset((a, b))
        if truth or edge in know.edges:
            out.append(_road(a, b, layout, know.explored(edge), edge in know.edges, bool(edge & stormy)))
    names = []
    for name in (layout.sectors if truth else sorted(known)):
        drawing, label = _sector(name, layout, name in know.visited, name in known, truth)
        out.append(drawing)
        names.append(label)
    out += [_storm(sector, layout.storms.get(sid, "Tormenta"), layout, old, note)
            for sid, (old, sector, note) in storms.items()]
    for mid, (old, sector, module, seen) in modules.items():
        x, y = layout.xy(sector)
        out.append(f'<g transform="translate({x:.1f} {y + 82:.1f})">{_gauge(mid, module, layout, old, seen)}</g>')

    slots: dict[str, int] = {}

    def slot(sector: str) -> tuple[float, float]:
        i = slots.get(sector, 0)
        slots[sector] = i + 1
        dx, dy = ROBOT_SLOTS[i % len(ROBOT_SLOTS)]
        x, y = layout.xy(sector)
        return x + dx, y + dy

    for rid, (old, sector, robot, seen) in sorted(robots.items()):
        out.append(_robot(rid, robot, layout, *slot(sector), old, seen))
    believed = {rid: b["sector"] for rid, b in (estimate or {}).get("robots", {}).items()
                if rid in frame["robots"] and b["sector"] != frame["robots"][rid]["sector"]} if truth else {}
    for rid, sector in believed.items():
        x, y = slot(sector)
        color = layout.robot_color(rid)
        out.append(f'<g transform="translate({x:.1f} {y:.1f})"><title>La memoria creía que {escape(rid)} estaba aquí'
                   f'</title><rect x="-19" y="-13" width="38" height="24" rx="6" fill="#ffffff" fill-opacity=".8" '
                   f'stroke="{color}" stroke-width="2" stroke-dasharray="4 3"/>'
                   f'{_label(rid + "?", 4, size=11, weight=700, color=INK["text"])}</g>')

    px, py = player_point(frame["player"], layout)
    out.append(f'<g transform="translate({px:.1f} {py:.1f})"><title>TÚ: el robot de mantenimiento'
               f'</title>{PLAYER_ICON}</g>')
    out += names
    out.append(_header(frame, layout, subtitle, hours_left))
    out.append(_legend(layout, truth, bool(storms), bool(believed)))
    out.append("</svg>")
    return "".join(out)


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
    for tick in range(0, horizon + 1, 12 if horizon <= 96 else 24):
        out.append(f'<line x1="{x(tick):.1f}" y1="26" x2="{x(tick):.1f}" y2="31" stroke="#7f8c8d"/>'
                   f'<text x="{x(tick):.1f}" y="45" text-anchor="middle" font-size="12" fill="#566573">{tick} h</text>')
    out.append(f'<path d="M{x(now):.1f} 4 l-5 -4 h10 Z" fill="#c0392b"/>'
               f'<line x1="{x(now):.1f}" y1="4" x2="{x(now):.1f}" y2="30" stroke="#c0392b" stroke-width="2"/>')
    out.append("</svg>")
    return "".join(out)


def render_levels(layout: Layout, now: int, horizon: int, lines: dict[str, list[tuple[int, float]]],
                  points: dict[str, list[tuple[int, float]]], flat: bool = False) -> str:
    """El nivel de cada reserva en el tiempo: `lines`, el nivel verdadero hora a hora; `points`, lo que vio el robot o lo
    que creía su memoria. Con `flat`, una línea une los puntos y desde el último sigue una punteada plana (lo último visto).
    """
    w, left, right, top, bottom = 760, 46, 560, 12, 190

    def x(tick: float) -> float:
        return left + (right - left) * min(tick, horizon) / max(horizon, 1)

    def y(level: float) -> float:
        return bottom - (bottom - top) * max(0.0, min(level, 100.0)) / 100
    out = [f'<svg viewBox="0 0 {w} 226" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, '
           f'sans-serif" font-size="11.5" fill="#4a5562" style="display:block"><rect width="{w}" height="226" rx="8" '
           'fill="#ffffff"/>']
    for level in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{left}" y1="{y(level):.1f}" x2="{right}" y2="{y(level):.1f}" stroke="#e4e8ec"/>'
                   f'<text x="{left - 8}" y="{y(level) + 4:.1f}" text-anchor="end">{level}</text>')
    for tick in range(0, horizon + 1, 12 if horizon <= 96 else 24):
        out.append(f'<text x="{x(tick):.1f}" y="{bottom + 17}" text-anchor="middle">{tick} h</text>')
    out.append(f'<text x="{(left + right) / 2:.0f}" y="{bottom + 33}" text-anchor="middle" fill="{INK["muted"]}">hora de la '
               f'partida (nivel en %)</text><line x1="{x(now):.1f}" y1="{top}" x2="{x(now):.1f}" y2="{bottom}" '
               'stroke="#8a949f" stroke-dasharray="5 4"/>')
    shown = [mid for mid in layout.reserves if lines.get(mid) or points.get(mid)]
    for i, mid in enumerate(shown):
        color, label, seen = layout.reserve_color(mid), layout.reserves[mid][0], points.get(mid, [])
        if lines.get(mid):
            path = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in lines[mid])
            out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round">'
                       f'<title>{escape(label)}: {lines[mid][-1][1]:.0f}% ahora</title></polyline>')
        if flat and len(seen) > 1:
            path = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in seen)
            out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        if flat and seen:
            out.append(f'<line x1="{x(seen[-1][0]):.1f}" y1="{y(seen[-1][1]):.1f}" x2="{x(now):.1f}" '
                       f'y2="{y(seen[-1][1]):.1f}" stroke="{color}" stroke-width="2" stroke-dasharray="2 4"/>')
        out += [f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="{4.5 if flat else 3.2}" fill="{color}" stroke="#ffffff" '
                f'stroke-width="1.2"><title>{escape(label)}: {v:.0f}% en la hora {t}</title></circle>' for t, v in seen]
        out.append(f'<g transform="translate({right + 18} {top + 10 + i * 20})"><rect y="-8" width="12" height="10" rx="3" '
                   f'fill="{color}"/><text x="18" y="1" fill="{INK["text"]}">{escape(label)}</text></g>')
    out.append("</svg>")
    return "".join(out)
