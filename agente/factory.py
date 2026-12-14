from __future__ import annotations

from typing import Any

from agente.base import BaseAgent
from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.random_agent import RandomAgent
from agente.sim_memory_agent import SimOracleAgent, SimSnapshotAgent

AGENTS: dict[str, type[BaseAgent]] = {
    "random": RandomAgent,
    "classic_memory": ClassicMemoryAgent,
    "sim_oracle": SimOracleAgent,
    "sim_snapshot": SimSnapshotAgent,
}
ALIASES = {"aleatorio": "random", "baseline": "random", "classic": "classic_memory", "historial": "classic_memory",
           "oracle": "sim_oracle", "snapshot": "sim_snapshot"}


def create_agent(agent_type: str = "random", config: AgentConfig | dict[str, Any] | None = None) -> BaseAgent:
    """Crea un agente por su tipo (o un alias). Un tipo desconocido es un error: no debe convertirse silenciosamente en
    el baseline.
    """
    name = (agent_type or "random").lower().strip()
    name = ALIASES.get(name, name)
    if name not in AGENTS:
        raise ValueError(f"Tipo de agente desconocido: '{agent_type}'. Tipos válidos: {', '.join(AGENTS)}")
    return AGENTS[name](config if isinstance(config, AgentConfig) else AgentConfig.from_dict(config))
