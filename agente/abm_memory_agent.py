from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from abm.model import ABMModel
from abm.tools import QUERY_TOOLS, WRITE_TOOLS, call_tool, is_write
from agente.config import AgentConfig
from agente.llm_base import answer_question, execute_action
from agente.prompts import ABM_DECISION_BLOCK, ABM_PROBE_BLOCK, build_abm_prompt
from agente.tool_loop import ToolLoopAgent


class ABMMemoryAgent(ToolLoopAgent):
    """Agente cuya memoria es un modelo espacial que el LLM escribe y consulta con herramientas.
    Solo contiene lo que el LLM escribió: no lee los facts ni aplica por su cuenta el efecto de las acciones.
    Diseño en documents/diseno_abm.md.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Memoria Espacial (ABM)",
            agent_type="abm_memory",
            description="Modelo espacial con reglas deterministas que el LLM escribe y consulta con herramientas.",
            config=config,
        )
        self.model = ABMModel()
        self.history: list[dict[str, Any]] = []
        # Uso de la memoria, para distinguir "el ABM no sirve" de "el LLM no lo usó"
        self.abm_rounds: int = 0
        self.abm_writes: int = 0
        self.abm_rejected_writes: int = 0
        self.abm_queries: int = 0
        self.abm_budget_exhausted: int = 0
        self.abm_ignored_calls: int = 0
        self.abm_probe_rounds: int = 0
        self.abm_probe_queries: int = 0

    def reset_memory(self) -> None:
        self.model = ABMModel()
        self.history.clear()

    def observe(self, observation: str, action: str, result: str) -> None:
        # Solo alimenta la ventana de turnos recientes: el modelo cambia únicamente por las escrituras del LLM
        self.history.append({"turn": len(self.history) + 1, "observation": observation, "action": action})

    def _recent_turns(self) -> list[dict[str, Any]]:
        window = self.config.abm_recent_window
        return self.history[-window:] if window > 0 else []

    def build_memory_context(self, observation: str) -> str:
        sections = []
        summary = self.model.summary()
        if summary:
            sections.append(summary)
        recent = self._recent_turns()
        if recent:
            # Mismo formato que la ventana del RAG
            lines = ["Recent turns (oldest first):"]
            for turn in recent:
                lines.append(f"[Turn {turn['turn']}] Observation: {turn['observation']}")
                lines.append(f"[Turn {turn['turn']}] Action: {turn['action']}")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def system_prompt(self) -> str:
        return build_abm_prompt(super().system_prompt(), ABM_DECISION_BLOCK, self.config.abm_max_tool_rounds)

    def probe_system_prompt(self) -> str:
        return build_abm_prompt(super().probe_system_prompt(), ABM_PROBE_BLOCK, self.config.abm_max_tool_rounds)

    def tools(self) -> list[BaseTool]:
        return [execute_action, *WRITE_TOOLS, *QUERY_TOOLS]

    def probe_tools(self) -> list[BaseTool]:
        # Sin herramientas de escritura: un sondeo nunca cambia la memoria
        return [answer_question, *QUERY_TOOLS]

    @property
    def max_tool_rounds(self) -> int:
        return self.config.abm_max_tool_rounds

    def call_memory_tool(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        return call_tool(self.model, name, args)

    def count_rounds(self, rounds: int, exhausted: bool, probing: bool) -> None:
        if probing:
            self.abm_probe_rounds += rounds
        else:
            self.abm_rounds += rounds
            self.abm_budget_exhausted += int(exhausted)

    def count_call(self, name: str, status: str, probing: bool) -> None:
        if status == "ignored":
            self.abm_ignored_calls += 1
        elif probing:
            self.abm_probe_queries += 1
        elif is_write(name):
            self.abm_writes += 1
            self.abm_rejected_writes += int(status == "rejected")
        else:
            self.abm_queries += 1

    def extra_metrics(self) -> dict[str, Any]:
        return {
            "abm_rounds": self.abm_rounds,
            "abm_writes": self.abm_writes,
            "abm_rejected_writes": self.abm_rejected_writes,
            "abm_queries": self.abm_queries,
            "abm_budget_exhausted": self.abm_budget_exhausted,
            "abm_ignored_calls": self.abm_ignored_calls,
            "abm_probe_rounds": self.abm_probe_rounds,
            "abm_probe_queries": self.abm_probe_queries,
        }

    def get_representation(self) -> dict[str, Any]:
        """Estado completo del modelo y la memoria que vería el LLM ahora."""
        recent = self._recent_turns()
        return {
            "type": "abm_memory",
            "agent_type": "abm_memory",
            "name": self.name,
            "state": self.model.to_dict(),
            "summary": self.model.summary(),
            "recent_turns": [turn["turn"] for turn in recent],
            "stats": {**self.model.stats(), "goal_set": self.model.goal is not None, "turns": len(self.history)},
        }
