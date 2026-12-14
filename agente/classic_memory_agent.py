from __future__ import annotations

from typing import Any

from agente.config import AgentConfig
from agente.llm_base import LLMAgentBase


class ClassicMemoryAgent(LLMAgentBase):
    """Agente con Memoria Clásica (Historial / Buffer de Contexto) utilizando LangChain.
    Mantiene un registro secuencial de las transiciones previas (observación, acción y resultado)
    y envía las últimas K en el contexto del prompt para que el LLM mantenga la continuidad de la partida.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Historial Clásico (LangChain)",
            agent_type="classic_memory",
            description="Historial secuencial de observaciones y acciones en ventana deslizante con LangChain.",
            config=config,
        )
        self.history: list[dict[str, str]] = []

    def reset_memory(self) -> None:
        """Reinicia la memoria episódica al comenzar una nueva partida."""
        self.history.clear()

    def observe(self, observation: str, action: str, result: str) -> None:
        self.history.append({"observation": observation, "action": action, "result": result})

    def _active_history(self) -> list[dict[str, str]]:
        window = self.config.classic_history_window
        return self.history[-window:] if window > 0 else []

    def build_memory_context(self, observation: str) -> str:
        active = self._active_history()
        if not active:
            return ""
        # El resultado de cada turno es la observación del siguiente, así que basta con observación + acción
        first_turn = len(self.history) - len(active) + 1
        lines = ["Previous turns (oldest first):"]
        for offset, turn in enumerate(active):
            lines.append(f"[Turn {first_turn + offset}] Observation: {turn['observation']}")
            lines.append(f"[Turn {first_turn + offset}] Action: {turn['action']}")
        return "\n".join(lines)

    def get_representation(self) -> dict[str, Any]:
        total_bytes = sum(
            len((t["observation"] + t["action"]).encode("utf-8", errors="ignore")) for t in self.history
        )
        return {
            "type": "classic_memory",
            "agent_type": "classic_memory",
            "name": self.name,
            "turns": list(self.history),
            "stats": {
                "stored_items_count": len(self.history),
                "memory_size_bytes": total_bytes,
                "turns_remembered": len(self.history),
                "status": "active" if self.history else "empty",
            },
        }
