from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from abm.model import ABMModel
from abm.tools import QUERY_TOOLS, WRITE_TOOLS, call_tool, is_write
from agente.config import AgentConfig
from agente.llm_base import LLMAgentBase, answer_question, execute_action
from agente.prompts import ABM_DECISION_BLOCK, ABM_PROBE_BLOCK, build_abm_prompt


class ABMMemoryAgent(LLMAgentBase):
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

    def _converse(
        self, messages: list[BaseMessage], tools: list[BaseTool], final_tool: BaseTool
    ) -> tuple[AIMessage, dict[str, Any], dict[str, Any]]:
        """Bucle de rondas: el LLM llama herramientas, ve sus resultados y termina con `final_tool`. En la última
        ronda solo se le ofrece `final_tool`. Una respuesta sin llamadas también cierra el bucle (sin reintentos:
        ese texto va tal cual, igual que en los demás agentes).
        """
        probing = final_tool.name != execute_action.name
        conversation = list(messages)
        usage_total: dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0, "tokens_estimated": False}
        calls: list[dict[str, Any]] = []
        reasoning: list[str] = []
        max_rounds = max(1, self.config.abm_max_tool_rounds)

        for round_number in range(1, max_rounds + 1):
            last_round = round_number == max_rounds
            offered = [final_tool] if last_round else tools
            response, usage = self._invoke(conversation, offered)
            usage_total["prompt_tokens"] += usage["prompt_tokens"]
            usage_total["completion_tokens"] += usage["completion_tokens"]
            usage_total["tokens_estimated"] = usage_total["tokens_estimated"] or usage["tokens_estimated"]

            content = str(response.content)
            thought = response.additional_kwargs.get("reasoning") or self.extract_reasoning(content)
            if thought:
                reasoning.append(thought)

            # El razonamiento no vuelve al modelo: solo gastaría contexto
            visible = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            conversation.append(AIMessage(content=visible, tool_calls=response.tool_calls))

            finished = self._run_calls(response, offered, final_tool, round_number, probing, conversation, calls)
            if finished or not response.tool_calls or last_round:
                break

        exhausted = round_number == max_rounds and max_rounds > 1
        if probing:
            self.abm_probe_rounds += round_number
        else:
            self.abm_rounds += round_number
            self.abm_budget_exhausted += int(exhausted)

        extra: dict[str, Any] = {"rounds": round_number, "budget_exhausted": exhausted, "abm_calls": calls}
        if reasoning:
            extra["reasoning"] = "\n\n".join(reasoning)
        return response, usage_total, extra

    def _run_calls(
        self,
        response: AIMessage,
        offered: list[BaseTool],
        final_tool: BaseTool,
        round_number: int,
        probing: bool,
        conversation: list[BaseMessage],
        calls: list[dict[str, Any]],
    ) -> bool:
        """Ejecuta en orden las llamadas de una respuesta. Retorna True si incluía `final_tool`: lo escrito antes se
        aplica y lo que venga después se descarta y queda en la traza.
        """
        offered_names = {t.name for t in offered}
        finished = False
        for call in response.tool_calls:
            name = call["name"]
            record: dict[str, Any] = {"round": round_number, "tool": name, "args": dict(call["args"])}
            if name == final_tool.name:
                if not finished:
                    finished = True
                    continue
                status, result = "ignored", "Ignored: the turn had already ended."
            elif finished:
                status, result = "ignored", "Ignored: the turn had already ended."
            elif name not in offered_names:
                status, result = "ignored", f"ERROR: The tool '{name}' is not available now. Nothing was written."
            else:
                status, result = call_tool(self.model, name, dict(call["args"]))

            record.update(status=status, result=result)
            calls.append(record)
            self._count_call(name, status, probing)
            if not finished:
                conversation.append(ToolMessage(content=result, tool_call_id=call["id"] or name))
        return finished

    def _count_call(self, name: str, status: str, probing: bool) -> None:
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
