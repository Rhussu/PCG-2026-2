from __future__ import annotations

import random
from typing import Any

from agente.base import PLACEHOLDER, BaseAgent
from agente.config import AgentConfig


RANDOM_NUMBER_MAX = 12


class RandomAgent(BaseAgent):
    """Agente de referencia (Baseline) que elige acciones de forma aleatoria uniforme
    entre los comandos admisibles. Sirve como control para comparar el rendimiento de LLMs.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Aleatorio (Baseline)",
            agent_type="random",
            description="Elige comandos al azar entre las opciones admisibles. Control de referencia.",
        )
        self.config = config or AgentConfig()
        if self.config.command_mode != "admissible":
            raise ValueError("El agente aleatorio solo funciona en modo 'admissible' (necesita la lista de comandos).")
        # La seed se fija una vez por sesión: reset() no la reinicia, así cada partida es distinta pero reproducible
        self.seed: int = self.config.agent_seed if self.config.agent_seed is not None else random.randrange(2**32)
        self._rng = random.Random(self.seed)
        self.decisions_count: int = 0

    def answer(self, observation: str, infos: dict[str, Any]) -> str:
        valid_commands = infos.get("admissible_commands")
        if not valid_commands:
            raise ValueError("El agente aleatorio necesita admissible_commands en los infos del entorno (EnvInfos).")
        self.current_step += 1
        self.decisions_count += 1
        # Una plantilla ("wait <hours>") se completa con un número al azar entre 1 y RANDOM_NUMBER_MAX
        return PLACEHOLDER.sub(lambda _: str(self._rng.randint(1, RANDOM_NUMBER_MAX)), self._rng.choice(valid_commands))

    def reset(self) -> None:
        self.current_step = 0
        self.decisions_count = 0

    def get_metrics(self) -> dict[str, Any]:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
            "avg_inference_latency_ms": 0.0,
            "api_calls": 0,
            "estimated_cost_usd": 0.0,
            "seed": self.seed,
            "status": "ready",
            "is_mock": False,
        }

    def get_representation(self) -> dict[str, Any]:
        """El agente aleatorio no almacena información, estado de mundo ni historial."""
        return {
            "type": "none",
            "agent_type": "random",
            "name": self.name,
            "title": "Sin Memoria / Representación Trivial",
            "description": "El Agente Aleatorio opera como control estocástico sin memoria (Markoviano). Elige acciones al azar de forma uniforme sobre los comandos admisibles sin registrar observaciones, acciones ni construir grafos ni espacios vectoriales.",
            "data": None,
            "stats": {
                "stored_items_count": 0,
                "memory_size_bytes": 0,
                "turns_remembered": 0,
                "status": "trivial",
            },
        }
