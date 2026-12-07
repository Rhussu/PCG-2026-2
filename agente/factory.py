from __future__ import annotations

from typing import Any

from agente.abm_memory_agent import ABMMemoryAgent
from agente.base import BaseAgent
from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.rag_memory_agent import RAGMemoryAgent
from agente.random_agent import RandomAgent
from agente.sim_memory_agent import SimOracleAgent, SimSnapshotAgent

AVAILABLE_AGENTS = [
    {
        "id": "random",
        "name": "Agente Aleatorio (Baseline)",
        "badge": "CONTROL",
        "badge_color": "#abb2bf",
        "description": "Selección aleatoria uniforme entre comandos admisibles. Referencia base para benchmarks.",
        "icon": "🎲",
    },
    {
        "id": "classic_memory",
        "name": "Agente Historial Clásico (LangChain)",
        "badge": "HISTORIAL",
        "badge_color": "#61afef",
        "description": "Acumula observaciones y acciones secuenciales en una ventana deslizante de memoria conversacional.",
        "icon": "📜",
    },
    {
        "id": "rag_memory",
        "name": "Agente Memoria Avanzada (RAG LangChain)",
        "badge": "VECTORIAL RAG",
        "badge_color": "#c678dd",
        "description": "Almacén vectorial semántico que fragmenta e indexa recuerdos para recuperar hechos y mapas relevantes.",
        "icon": "🧠",
    },
    {
        "id": "abm_memory",
        "name": "Agente Memoria Espacial (ABM)",
        "badge": "ABM",
        "badge_color": "#98c379",
        "description": "Modelo espacial con reglas deterministas que el LLM escribe y consulta con herramientas.",
        "icon": "🗺️",
    },
]


# Agentes que solo juegan en la Colonia Ares (main.py colony); no aparecen en la TUI ni en la matriz de TextWorld
COLONY_AGENTS = [
    {
        "id": "sim_oracle",
        "name": "Agente Memoria-Simulación (reglas oráculo)",
        "badge": "SIM",
        "badge_color": "#e5c07b",
        "description": "Simulación interna con las reglas verdaderas de la colonia, alimentada con lo percibido.",
        "icon": "🛰️",
    },
    {
        "id": "sim_snapshot",
        "name": "Agente Memoria Instantánea (sin proyección)",
        "badge": "SNAP",
        "badge_color": "#56b6c2",
        "description": "Lo último percibido de cada robot y reserva, con su antigüedad; sin reglas ni proyección.",
        "icon": "📸",
    },
]


def get_available_agents() -> list[dict[str, Any]]:
    """Retorna la lista de agentes disponibles para ser seleccionados en la interfaz gráfica."""
    return list(AVAILABLE_AGENTS)


def create_agent(agent_type: str = "random", config: AgentConfig | dict[str, Any] | None = None) -> BaseAgent:
    """Fábrica para instanciar cualquier agente soportado en el sistema."""
    cfg: AgentConfig
    if isinstance(config, AgentConfig):
        cfg = config
    elif isinstance(config, dict):
        cfg = AgentConfig.from_dict(config)
    else:
        cfg = AgentConfig()

    agent_type_clean = (agent_type or "random").lower().strip()

    if agent_type_clean in {"classic_memory", "classic", "historial"}:
        return ClassicMemoryAgent(config=cfg)

    elif agent_type_clean in {"rag_memory", "rag", "avanzado"}:
        return RAGMemoryAgent(config=cfg)

    elif agent_type_clean in {"abm_memory", "abm"}:
        return ABMMemoryAgent(config=cfg)

    elif agent_type_clean in {"random", "aleatorio", "baseline"}:
        return RandomAgent(config=cfg)

    elif agent_type_clean in {"sim_oracle", "oracle"}:
        return SimOracleAgent(config=cfg)

    elif agent_type_clean in {"sim_snapshot", "snapshot"}:
        return SimSnapshotAgent(config=cfg)

    # Sin fallback: un tipo desconocido no debe convertirse silenciosamente en el baseline
    valid_ids = ", ".join(a["id"] for a in AVAILABLE_AGENTS + COLONY_AGENTS)
    raise ValueError(f"Tipo de agente desconocido: '{agent_type}'. Tipos válidos: {valid_ids}")
