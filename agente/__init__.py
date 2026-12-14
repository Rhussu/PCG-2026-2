"""Agentes que juegan en la colonia. El repositorio trae solo el aleatorio; para conectar otro, hereda de
`agente.base.BaseAgent` y pásalo a `colony.episode.ColonyEpisode`. Si además lo registras en `AGENTS`, lo pueden usar
`colony.cli.play_one` y los lotes.
"""
from __future__ import annotations

from collections.abc import Callable

from agente.base import BaseAgent
from agente.random_agent import RandomAgent

# nombre -> cómo se crea, a partir de la semilla de la partida
AGENTS: dict[str, Callable[[int], BaseAgent]] = {"random": RandomAgent}


def create_agent(name: str, seed: int) -> BaseAgent:
    if name not in AGENTS:
        raise ValueError(f"Agente desconocido: '{name}'. Agentes: {', '.join(AGENTS)}")
    return AGENTS[name](seed)
