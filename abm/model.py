from __future__ import annotations

import re
from typing import Any

import networkx as nx

# Direcciones de TextWorld y su inversa (regla R1: las salidas son bidireccionales)
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
DIRECTIONS = tuple(OPPOSITE)

OBJECT_KINDS = ("item", "container", "supporter")
INVENTORY = "inventory"

_ARTICLES = {"a", "an", "the", "some"}
_PLAYER = "player"
_EXIT = "exit"
_CONTAINS = "contains"


class ABMError(Exception):
    """Una escritura que viola una regla. El mensaje explica el conflicto y cómo resolverlo; el modelo no cambió."""


def normalize_name(name: str) -> str:
    """Clave de una entidad: minúsculas, sin espacios sobrantes ni artículo inicial."""
    words = re.sub(r"\s+", " ", str(name)).strip().lower().split(" ")
    if len(words) > 1 and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(words)


class ABMModel:
    """Gemelo subjetivo: el mundo tal como el LLM declaró haberlo percibido, sobre un MultiDiGraph.

    No conoce TextWorld ni al LLM. Las escrituras validan antes de cambiar nada: si violan una regla levantan
    `ABMError` y el modelo queda igual; si no, retornan un texto corto. Las consultas nunca levantan: lo que el
    modelo no sabe se responde como texto.
    """

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.graph.add_node(_PLAYER, node_type=_PLAYER, room=None)
        self.goal: str | None = None

    # ---------- Nodos ----------

    @staticmethod
    def _room_id(name: str) -> str:
        return f"room:{normalize_name(name)}"

    @staticmethod
    def _object_id(name: str) -> str:
        return f"object:{normalize_name(name)}"

    def _has_room(self, name: str) -> bool:
        return self._room_id(name) in self.graph

    def _has_object(self, name: str) -> bool:
        return self._object_id(name) in self.graph

    def _label(self, node: str) -> str:
        return self.graph.nodes[node]["name"]

    def _add_room(self, name: str) -> str:
        node = self._room_id(name)
        if node not in self.graph:
            # `unexplored`: direcciones que el LLM vio como salida pero cuyo destino no conoce
            self.graph.add_node(node, node_type="room", name=" ".join(str(name).split()), unexplored=set())
        return node

    def _nodes_of_type(self, node_type: str) -> list[str]:
        return [n for n, data in self.graph.nodes(data=True) if data["node_type"] == node_type]

    # ---------- Validación de argumentos ----------

    @staticmethod
    def _require_name(name: str, what: str) -> None:
        if not normalize_name(name):
            raise ABMError(f"The {what} name is empty. Write its name as the game shows it.")

    @staticmethod
    def _require_direction(direction: str) -> str:
        value = str(direction).strip().lower()
        if value not in OPPOSITE:
            raise ABMError(f"Unknown direction '{direction}'. Use one of: {', '.join(DIRECTIONS)}.")
        return value

    def _require_room(self, name: str) -> str:
        self._require_name(name, "room")
        if not self._has_room(name):
            raise ABMError(f"Unknown room '{name}'. Rooms are created when you arrive with move_player.")
        return self._room_id(name)

    def _require_object(self, name: str) -> str:
        self._require_name(name, "object")
        if not self._has_object(name):
            raise ABMError(f"Unknown object '{name}'. Register it first with register_object.")
        return self._object_id(name)

    # ---------- Salidas ----------

    def _exit_target(self, room: str, direction: str) -> str | None:
        """Sala a la que lleva una salida conocida, o None si no se conoce su destino."""
        for _, target, key in self.graph.out_edges(room, keys=True):
            if key == direction:
                return target
        return None

    def _check_connection(self, room: str, direction: str, target: str) -> None:
        """R1: `room --direction--> target` no puede contradecir ninguna de las dos salidas ya conocidas."""
        if room == target:
            raise ABMError(f"A room cannot lead to itself: going {direction} from {self._label(room)}.")
        current = self._exit_target(room, direction)
        if current is not None and current != target:
            raise ABMError(
                f"{self._label(room)} already leads {direction} to {self._label(current)}, not to "
                f"{self._label(target)}. If that was a mistake, call remove_exit first."
            )
        back = OPPOSITE[direction]
        current = self._exit_target(target, back)
        if current is not None and current != room:
            raise ABMError(
                f"{self._label(target)} already leads {back} to {self._label(current)}, so {direction} of "
                f"{self._label(room)} cannot be {self._label(target)}. If that was a mistake, call remove_exit first."
            )

    def _connect(self, room: str, direction: str, target: str) -> None:
        for source, way, destination in ((room, direction, target), (target, OPPOSITE[direction], room)):
            self.graph.nodes[source]["unexplored"].discard(way)
            if self._exit_target(source, way) is None:
                self.graph.add_edge(source, destination, key=way, edge_type=_EXIT)

    def move_player(self, room: str, direction: str | None = None) -> str:
        """El jugador llegó a `room` yendo hacia `direction`. Sin dirección solo fija la posición inicial (R7)."""
        self._require_name(room, "room")
        current = self.graph.nodes[_PLAYER]["room"]
        target = self._room_id(room)

        if direction is None:
            if current is None:
                node = self._add_room(room)
                self.graph.nodes[_PLAYER]["room"] = node
                return f"You are in {self._label(node)}."
            if current == target:
                return f"You are in {self._label(current)}. Nothing changed."
            raise ABMError(
                f"You are in {self._label(current)}. To change rooms, say which direction you went: "
                f"move_player('{room}', direction)."
            )

        way = self._require_direction(direction)
        if current is None:
            raise ABMError("Your position is not known yet. First call move_player with the room and no direction.")
        if current == target:
            raise ABMError(f"You are already in {self._label(current)}. Nothing to update.")
        if target in self.graph:
            self._check_connection(current, way, target)
        else:
            # Una sala nueva solo puede chocar con la salida de origen
            known = self._exit_target(current, way)
            if known is not None:
                raise ABMError(
                    f"{self._label(current)} already leads {way} to {self._label(known)}, not to {room}. "
                    "If that was a mistake, call remove_exit first."
                )
        node = self._add_room(room)
        self._connect(current, way, node)
        self.graph.nodes[_PLAYER]["room"] = node
        return f"You are in {self._label(node)}, {way} of {self._label(current)}."

    def register_exit(self, room: str, direction: str, target: str | None = None) -> str:
        """Una salida vista en `room`, con su destino si se conoce."""
        node = self._require_room(room)
        way = self._require_direction(direction)
        if target is None or not normalize_name(target):
            known = self._exit_target(node, way)
            if known is not None:
                return f"{self._label(node)} already leads {way} to {self._label(known)}. Nothing changed."
            self.graph.nodes[node]["unexplored"].add(way)
            return f"{self._label(node)} has an unexplored exit {way}."

        destination = self._room_id(target)
        if destination in self.graph:
            self._check_connection(node, way, destination)
        else:
            known = self._exit_target(node, way)
            if known is not None:
                raise ABMError(
                    f"{self._label(node)} already leads {way} to {self._label(known)}, not to {target}. "
                    "If that was a mistake, call remove_exit first."
                )
        destination = self._add_room(target)
        self._connect(node, way, destination)
        return f"{self._label(node)} leads {way} to {self._label(destination)}."

    def remove_exit(self, room: str, direction: str) -> str:
        """Corrige un error: borra la salida y su inversa, o la marca de salida sin explorar."""
        node = self._require_room(room)
        way = self._require_direction(direction)
        target = self._exit_target(node, way)
        if target is not None:
            self.graph.remove_edge(node, target, key=way)
            if self._exit_target(target, OPPOSITE[way]) == node:
                self.graph.remove_edge(target, node, key=OPPOSITE[way])
            return f"Removed the exit {way} of {self._label(node)} and its way back from {self._label(target)}."
        if way in self.graph.nodes[node]["unexplored"]:
            self.graph.nodes[node]["unexplored"].discard(way)
            return f"Removed the unexplored exit {way} of {self._label(node)}."
        raise ABMError(f"{self._label(node)} has no exit {way} to remove.")

    # ---------- Objetos ----------

    def _location_of(self, node: str) -> str:
        for source, _, key in self.graph.in_edges(node, keys=True):
            if key == _CONTAINS:
                return source
        raise AssertionError(f"Objeto sin ubicación: {node}")  # R2: no debería ocurrir

    def _contents(self, node: str) -> list[str]:
        return [target for _, target, key in self.graph.out_edges(node, keys=True) if key == _CONTAINS]

    def _resolve_location(self, location: str) -> str:
        """Nodo de una ubicación: el inventario, una sala conocida o un contenedor o soporte conocido (R4)."""
        self._require_name(location, "location")
        if normalize_name(location) == INVENTORY:
            return _PLAYER
        if self._has_room(location):
            return self._room_id(location)
        if self._has_object(location):
            node = self._object_id(location)
            if self.graph.nodes[node]["kind"] == "item":
                raise ABMError(
                    f"{self._label(node)} is an item: nothing can be in or on it. Only a container or a "
                    "supporter can hold objects."
                )
            return node
        raise ABMError(
            f"Unknown location '{location}'. Use a known room, a registered container or supporter, "
            f"or '{INVENTORY}'."
        )

    def _describe_location(self, node: str) -> str:
        if node == _PLAYER:
            return "your inventory"
        if self.graph.nodes[node]["node_type"] == "room":
            return self._label(node)
        return f"{'on' if self.graph.nodes[node]['kind'] == 'supporter' else 'in'} {self._label(node)}"

    def _place(self, node: str, location: str) -> None:
        for source, _, key in list(self.graph.in_edges(node, keys=True)):
            if key == _CONTAINS:
                self.graph.remove_edge(source, node, key=_CONTAINS)
        self.graph.add_edge(location, node, key=_CONTAINS, edge_type=_CONTAINS)

    def register_object(self, name: str, location: str, kind: str = "item") -> str:
        """Un objeto visto. Si ya existe en otro lugar se rechaza (R2): cambiarlo de lugar es `move_object`."""
        self._require_name(name, "object")
        value = str(kind).strip().lower()
        if value not in OBJECT_KINDS:
            raise ABMError(f"Unknown kind '{kind}'. Use one of: {', '.join(OBJECT_KINDS)}.")
        if normalize_name(name) == INVENTORY:
            raise ABMError(f"'{INVENTORY}' is reserved: it is the place for what you carry.")

        node = self._object_id(name)
        place = self._resolve_location(location)
        if node not in self.graph:
            self.graph.add_node(node, node_type="object", name=" ".join(str(name).split()), kind=value)
            self._place(node, place)
            return f"{self._label(node)} ({value}) registered: {self._describe_location(place)}."

        current = self._location_of(node)
        if current != place:
            raise ABMError(
                f"{self._label(node)} is already registered: {self._describe_location(current)}. "
                "An object is in one place only; if it changed place, call move_object."
            )
        if self.graph.nodes[node]["kind"] != value:
            if value == "item" and self._contents(node):
                raise ABMError(f"{self._label(node)} holds objects, so it cannot be an item. Move them first.")
            self.graph.nodes[node]["kind"] = value
            return f"{self._label(node)} is now a {value}."
        return f"{self._label(node)} was already registered. Nothing changed."

    def move_object(self, name: str, location: str) -> str:
        """Un objeto conocido cambió de lugar. Al llevarlo al inventario viaja con el jugador (R3)."""
        node = self._require_object(name)
        place = self._resolve_location(location)
        if place == node or self._is_inside(place, node):
            raise ABMError(f"{self._label(node)} cannot be inside itself.")
        if self._location_of(node) == place:
            return f"{self._label(node)} was already there. Nothing changed."
        self._place(node, place)
        return f"{self._label(node)} moved: {self._describe_location(place)}."

    def _is_inside(self, node: str, container: str) -> bool:
        """¿`node` está dentro de `container`, directa o indirectamente?"""
        while self.graph.nodes[node]["node_type"] == "object":
            node = self._location_of(node)
            if node == container:
                return True
        return False

    def set_goal(self, text: str) -> str:
        goal = " ".join(str(text).split())
        if not goal:
            raise ABMError("The goal is empty. Write what you have to do to win.")
        self.goal = goal
        return "Goal saved."

    # ---------- Consultas ----------

    def where_is(self, name: str) -> str:
        """Dónde está un objeto, con su cadena de ubicaciones, o `unknown`."""
        if self._has_object(name):
            node = self._object_id(name)
            chain = [self._label(node)]
            while self.graph.nodes[node]["node_type"] == "object":
                node = self._location_of(node)
                chain.append(self._describe_location(node))
            if node == _PLAYER and self.graph.nodes[_PLAYER]["room"] is not None:
                chain.append(f"you are in {self._label(self.graph.nodes[_PLAYER]['room'])}")
            return " -> ".join(chain)
        if self._has_room(name):
            return f"{self._label(self._room_id(name))} is a room."
        return "unknown"

    def path_to(self, room: str) -> str:
        """La ruta más corta por salidas conocidas desde la sala actual."""
        if not self._has_room(room):
            return f"Unknown room '{room}'."
        current = self.graph.nodes[_PLAYER]["room"]
        if current is None:
            return "Your position is not known yet."
        target = self._room_id(room)
        if current == target:
            return f"You are already in {self._label(target)}."
        exits = nx.subgraph_view(self.graph, filter_edge=lambda _u, _v, key: key in OPPOSITE)
        try:
            path = nx.shortest_path(exits, current, target)
        except nx.NetworkXNoPath:
            return f"No known path from {self._label(current)} to {self._label(target)}."
        steps = []
        for source, destination in zip(path, path[1:]):
            way = next(d for d in DIRECTIONS if self._exit_target(source, d) == destination)
            steps.append(f"go {way}")
        return f"From {self._label(current)} to {self._label(target)}: " + ", ".join(steps)

    def _exits_text(self, room: str) -> str:
        parts = []
        for way in DIRECTIONS:
            target = self._exit_target(room, way)
            if target is not None:
                parts.append(f"{way} -> {self._label(target)}")
            elif way in self.graph.nodes[room]["unexplored"]:
                parts.append(f"{way} -> (unexplored)")
        return "; ".join(parts) or "(none known)"

    def _object_text(self, node: str) -> str:
        kind = self.graph.nodes[node]["kind"]
        text = self._label(node) if kind == "item" else f"{self._label(node)} ({kind})"
        contents = self._contents(node)
        if contents:
            inner = ", ".join(self._object_text(child) for child in contents)
            text += f" [{'on it' if kind == 'supporter' else 'inside'}: {inner}]"
        return text

    def _objects_text(self, node: str) -> str:
        return ", ".join(self._object_text(child) for child in self._contents(node)) or "(none known)"

    def describe_room(self, room: str) -> str:
        """Las salidas y los objetos de cualquier sala conocida."""
        if not self._has_room(room):
            return f"Unknown room '{room}'."
        node = self._room_id(room)
        return f"{self._label(node)}\n  Exits: {self._exits_text(node)}\n  Objects: {self._objects_text(node)}"

    def unexplored_exits(self) -> str:
        """Todas las salidas sin explorar, por sala."""
        parts = [
            f"{self._label(room)}: {way}"
            for room in self._nodes_of_type("room")
            for way in DIRECTIONS
            if way in self.graph.nodes[room]["unexplored"]
        ]
        return "; ".join(parts) or "No unexplored exits known."

    def summary(self) -> str:
        """Solo el fragmento relevante: objetivo, inventario, sala actual y las que están a una salida.
        Sin nada registrado retorna vacío (el prompt muestra la memoria como vacía).
        """
        current = self.graph.nodes[_PLAYER]["room"]
        carrying = self._contents(_PLAYER)
        if self.goal is None and current is None and not carrying and not self._nodes_of_type("object"):
            return ""

        lines = []
        if self.goal is not None:
            lines.append(f"Goal: {self.goal}")
        lines.append(f"Carrying: {self._objects_text(_PLAYER) if carrying else 'nothing'}")
        if current is None:
            lines.append("Current room: (not registered)")
            return "\n".join(lines)

        lines.append(f"Current room: {self._label(current)}")
        lines.append(f"  Exits: {self._exits_text(current)}")
        lines.append(f"  Objects: {self._objects_text(current)}")
        nearby = [(way, self._exit_target(current, way)) for way in DIRECTIONS]
        nearby = [(way, room) for way, room in nearby if room is not None]
        if nearby:
            lines.append("Nearby rooms:")
            for way, room in nearby:
                lines.append(
                    f"  {self._label(room)} ({way}): exits {self._exits_text(room)}; "
                    f"objects {self._objects_text(room)}"
                )
        return "\n".join(lines)

    # ---------- Representación ----------

    def stats(self) -> dict[str, int]:
        rooms = self._nodes_of_type("room")
        return {
            "rooms": len(rooms),
            "exits": sum(1 for *_, key in self.graph.edges(keys=True) if key in OPPOSITE),
            "unexplored_exits": sum(len(self.graph.nodes[room]["unexplored"]) for room in rooms),
            "objects": len(self._nodes_of_type("object")),
            "carried": len(self._contents(_PLAYER)),
        }

    def to_dict(self) -> dict[str, Any]:
        """Estado completo y serializable, para la representación del reporte."""
        current = self.graph.nodes[_PLAYER]["room"]
        return {
            "goal": self.goal,
            "player_room": self._label(current) if current else None,
            "rooms": [
                {
                    "name": self._label(room),
                    "exits": {
                        way: self._label(self._exit_target(room, way))
                        for way in DIRECTIONS
                        if self._exit_target(room, way) is not None
                    },
                    "unexplored": sorted(self.graph.nodes[room]["unexplored"]),
                }
                for room in self._nodes_of_type("room")
            ],
            "objects": [
                {
                    "name": self._label(node),
                    "kind": self.graph.nodes[node]["kind"],
                    "location": self._describe_location(self._location_of(node)),
                }
                for node in self._nodes_of_type("object")
            ],
        }
