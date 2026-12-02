from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

# Cargar automáticamente variables de entorno desde .env si existe
load_dotenv()


@dataclass
class AgentConfig:
    """Configuración global para agentes LLM y memoria, adaptado para servidor local 2x RTX 4090."""

    # Conexión LLM (Ollama / vLLM con OpenAI Compatible API en 2x RTX 4090)
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "EMPTY")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "qwen3:32b")
    )
    # Muestreo recomendado por Qwen con thinking (decodificación casi greedy provoca repeticiones);
    # top_k no se manda: queda el del modelo en Ollama (20 en qwen3)
    temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.6"))
    )
    top_p: float = field(
        default_factory=lambda: float(os.getenv("LLM_TOP_P", "0.95"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "8192"))
    )
    request_timeout: float = field(
        default_factory=lambda: float(os.getenv("LLM_REQUEST_TIMEOUT", "300.0"))
    )

    # Conexión Embeddings para RAG
    embedding_base_url: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434/v1")
    )
    embedding_api_key: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_API_KEY", "EMPTY")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "pcg-bge-m3")
    )

    # Modo de comandos: "admissible" (lista de comandos válidos) o "free_guided" (texto libre con verbos y plantillas)
    command_mode: str = field(
        default_factory=lambda: os.getenv("COMMAND_MODE", "admissible")
    )

    # Seed del agente (solo la usa el agente aleatorio); si es None se genera una y queda registrada
    agent_seed: int | None = field(
        default_factory=lambda: int(os.environ["AGENT_SEED"]) if os.getenv("AGENT_SEED") else None
    )

    # Memoria Clásica (Historial): número de turnos (pares observación-acción) a retener
    classic_history_window: int = field(
        default_factory=lambda: int(os.getenv("CLASSIC_HISTORY_WINDOW", "10"))
    )

    # Memoria RAG Avanzada: número de memorias contextuales a recuperar por decisión
    rag_top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_TOP_K", "4"))
    )
    # Memoria RAG: turnos recientes que se muestran siempre (además de los top-k recuperados, que no los repiten)
    rag_recent_window: int = field(
        default_factory=lambda: int(os.getenv("RAG_RECENT_WINDOW", "3"))
    )

    # Memoria ABM: turnos recientes que se muestran bajo el resumen (la misma ventana que el RAG)
    abm_recent_window: int = field(
        default_factory=lambda: int(os.getenv("ABM_RECENT_WINDOW", "3"))
    )
    # Memoria ABM: rondas de llamadas al LLM por turno; en la última solo se ofrece la herramienta final
    abm_max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("ABM_MAX_TOOL_ROUNDS", "4"))
    )

    # Entorno en que juega el agente: cambia solo la introducción del prompt ("textworld" o "colony")
    environment: str = field(
        default_factory=lambda: os.getenv("AGENT_ENVIRONMENT", "textworld")
    )
    # Memoria-simulación: turnos recientes bajo la estimación y rondas de consultas por turno
    sim_recent_window: int = field(
        default_factory=lambda: int(os.getenv("SIM_RECENT_WINDOW", "3"))
    )
    sim_max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("SIM_MAX_TOOL_ROUNDS", "3"))
    )

    def __post_init__(self) -> None:
        from agente.prompts import validate_command_mode, validate_environment

        validate_command_mode(self.command_mode)
        validate_environment(self.environment)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AgentConfig:
        if not data:
            return cls()
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_keys and v is not None}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_base_url": self.llm_base_url,
            "llm_api_key": self.llm_api_key if self.llm_api_key == "EMPTY" else "***",
            "llm_model": self.llm_model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "request_timeout": self.request_timeout,
            "command_mode": self.command_mode,
            "agent_seed": self.agent_seed,
            "classic_history_window": self.classic_history_window,
            "rag_top_k": self.rag_top_k,
            "rag_recent_window": self.rag_recent_window,
            "abm_recent_window": self.abm_recent_window,
            "abm_max_tool_rounds": self.abm_max_tool_rounds,
            "environment": self.environment,
            "sim_recent_window": self.sim_recent_window,
            "sim_max_tool_rounds": self.sim_max_tool_rounds,
            "embedding_base_url": self.embedding_base_url,
            "embedding_model": self.embedding_model,
        }


def get_installed_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 3.0) -> list[str]:
    """Consulta la API de Ollama (/api/tags) y retorna la lista ordenada de modelos descargados."""
    import json
    import urllib.request

    clean_url = (base_url or "http://localhost:11434").rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3]
    tags_url = f"{clean_url}/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"User-Agent": "PCG-Agent"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", []) if isinstance(m, dict) and "name" in m]
            return sorted(models)
    except Exception:
        return []

