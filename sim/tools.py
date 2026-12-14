"""Consultas a la simulación interna (nombres y argumentos en inglés, como las demás herramientas)."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from sim.belief import SimBelief, SimError


@tool
def predict(entity: str, hours: int) -> str:
    """Ask the colony simulation where a robot will be, or what level a module reserve will have, in `hours` hours (for example: entity='Rover M2', hours=5; hours=0 means now)."""
    return ""  # Solo declara la consulta: la ejecuta SimOracleAgent


@tool
def next_visit(entity: str, sector: str) -> str:
    """Ask the colony simulation when a robot will next be in a sector and how long it will stay (for example: entity='Rover M2', sector='ice mine')."""
    return ""


QUERY_TOOLS: list[BaseTool] = [predict, next_visit]
_SCHEMAS = {t.name: t for t in QUERY_TOOLS}


def call_sim_tool(belief: SimBelief, name: str, args: dict[str, Any]) -> tuple[str, str]:
    """Ejecuta una consulta. Retorna (estado, texto para el LLM): `query` o `rejected`; nunca levanta por culpa
    del LLM.
    """
    if name not in _SCHEMAS:
        return "rejected", f"ERROR: Unknown tool '{name}'."
    clean = {key: value for key, value in args.items() if value not in (None, "")}
    try:
        return "query", getattr(belief, name)(**clean)
    except SimError as exc:
        return "rejected", f"ERROR: {exc}"
    except TypeError:
        expected = ", ".join(_SCHEMAS[name].args)
        return "rejected", f"ERROR: Wrong arguments for {name}. It takes: {expected}."
