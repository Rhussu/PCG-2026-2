from __future__ import annotations

import re
from abc import abstractmethod
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from agente.llm_base import LLMAgentBase, execute_action, read_manual


class ToolLoopAgent(LLMAgentBase):
    """Base de las memorias que el LLM usa con herramientas (el ABM espacial y la memoria-simulación).
    Cada decisión o sondeo es un bucle de rondas: el LLM llama herramientas, ve sus resultados y termina con la
    herramienta final. Las subclases definen el tope de rondas, cómo se ejecuta cada herramienta y qué contar.
    """

    @property
    @abstractmethod
    def max_tool_rounds(self) -> int:
        """Rondas de llamadas al LLM por decisión; en la última solo se ofrece la herramienta final."""

    @abstractmethod
    def call_memory_tool(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Ejecuta una herramienta de la memoria. Retorna (estado, texto para el LLM); nunca levanta por culpa
        del LLM.
        """

    def count_call(self, name: str, status: str, probing: bool) -> None:
        """Contabiliza una llamada (estado `ignored` si llegó tarde o no estaba ofrecida)."""

    def count_rounds(self, rounds: int, exhausted: bool, probing: bool) -> None:
        """Contabiliza las rondas de una decisión o un sondeo."""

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
        max_rounds = max(1, self.max_tool_rounds)
        if any(t.name == read_manual.name for t in tools):
            max_rounds = max(2, max_rounds)  # Releer el manual siempre deja una ronda para actuar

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
        self.count_rounds(round_number, exhausted, probing)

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
            elif name == read_manual.name:
                self.count_manual_read(probing)
                status, result = "query", self.manual_text()
            else:
                status, result = self.call_memory_tool(name, dict(call["args"]))

            record.update(status=status, result=result)
            calls.append(record)
            if name != read_manual.name:  # Las lecturas del manual se cuentan aparte (manual_reads)
                self.count_call(name, status, probing)
            if not finished:
                conversation.append(ToolMessage(content=result, tool_call_id=call["id"] or name))
        return finished
