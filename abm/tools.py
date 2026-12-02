from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from abm.model import ABMError, ABMModel


# Las funciones solo declaran el nombre, los argumentos y la descripción que ve el LLM (como `execute_action`);
# la ejecución real está en `call_tool`.

@tool
def move_player(room: str, direction: str | None = None) -> str:
    """Record that you arrived in a room: its name and the direction you went (north, south, east, west). New rooms are created and connected both ways."""
    return room


@tool
def set_exit(room: str, direction: str, target: str | None = None, remove: bool = False) -> str:
    """Record an exit you saw in a room, with the room it leads to if you know it; otherwise it stays as unexplored. With remove=true it deletes a wrong exit and its way back."""
    return room


@tool
def place_object(name: str, location: str, kind: str | None = None) -> str:
    """Record where an object is, whether you just saw it or it changed place. location is a known room, a registered container or supporter, or 'inventory' if you carry it. kind is item (default), container or supporter (table, shelf...)."""
    return name


@tool
def set_goal(text: str) -> str:
    """Save what you have to do to win. MEMORY will show it every turn."""
    return text


@tool
def lookup(name: str | None = None) -> str:
    """Look up your map. With an object: where it is. With a room: its exits and objects. Without a name: every unexplored exit. Answers 'unknown' if it is not in your map."""
    return name or ""


@tool
def path_to(room: str) -> str:
    """Look up the shortest known route from your current room to another room, as a list of directions."""
    return room


WRITE_TOOLS: list[BaseTool] = [move_player, set_exit, place_object, set_goal]
QUERY_TOOLS: list[BaseTool] = [lookup, path_to]

_WRITES = {t.name for t in WRITE_TOOLS}
_QUERIES = {t.name for t in QUERY_TOOLS}


def is_write(name: str) -> bool:
    return name in _WRITES


def call_tool(model: ABMModel, name: str, args: dict[str, Any]) -> tuple[str, str]:
    """Ejecuta una herramienta sobre el modelo. Retorna (estado, texto para el LLM); nunca levanta por culpa del LLM.
    Estado: `ok` o `rejected` en las escrituras, `query` en las consultas y `rejected` si faltan argumentos.
    """
    if name not in _WRITES and name not in _QUERIES:
        return "rejected", f"ERROR: Unknown tool '{name}'."
    # Los modelos suelen mandar "" o null en los argumentos opcionales que no usan
    clean = {key: value for key, value in args.items() if value not in (None, "")}
    try:
        result = getattr(model, name)(**clean)
    except ABMError as exc:
        return "rejected", f"ERROR: {exc}"
    except TypeError:
        schema = next(t for t in (*WRITE_TOOLS, *QUERY_TOOLS) if t.name == name)
        expected = ", ".join(schema.args) or "no arguments"
        return "rejected", f"ERROR: Wrong arguments for {name}. It takes: {expected}. Nothing was written."
    return ("ok", f"OK: {result}") if name in _WRITES else ("query", result)
