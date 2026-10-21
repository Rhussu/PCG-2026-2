from __future__ import annotations

import re
import time
from abc import abstractmethod
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from agente.base import BaseAgent
from agente.config import AgentConfig
from agente.prompts import build_system_prompt, build_turn_message


@tool
def execute_action(command: str) -> str:
    """Execute exactly one text command in the game (for example: 'go north' or 'take brass key')."""
    # El entorno ejecuta el comando: la herramienta solo sirve para que el LLM lo declare
    return command


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI que conserva el razonamiento que algunos servidores envían en un campo aparte
    (Ollama lo pone en `reasoning` para modelos como gemma4; langchain-openai lo descarta).
    """

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        response_dict = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, response_dict.get("choices") or []):
            message = choice.get("message") or {}
            reasoning = message.get("reasoning") or message.get("reasoning_content")
            if reasoning:
                generation.message.additional_kwargs["reasoning"] = reasoning
        return result


class LLMAgentBase(BaseAgent):
    """Base común de los agentes LLM: cliente, invocación, conteo de tokens, latencia y métricas.
    Todos usan el mismo prompt base y la herramienta `execute_action`; las subclases solo definen
    cómo construyen el contexto de memoria y qué guardan de cada transición.
    """

    def __init__(self, name: str, agent_type: str, description: str, config: AgentConfig | None = None) -> None:
        super().__init__(name=name, agent_type=agent_type, description=description)
        self.config = config or AgentConfig()

        # Métricas acumuladas de la sesión
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.estimated_token_calls: int = 0
        self.total_latency_ms: float = 0.0
        self.api_calls_count: int = 0

        # Transición pendiente: se completa cuando llega la observación resultante
        self._pending: tuple[str, str] | None = None

        self._llm = ReasoningChatOpenAI(
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            timeout=self.config.request_timeout,
            max_retries=1,
        )

    @abstractmethod
    def build_memory_context(self, observation: str) -> str:
        """Retorna el bloque de texto con la memoria relevante para decidir ante esta observación."""

    @abstractmethod
    def observe(self, observation: str, action: str, result: str) -> None:
        """Registra en la memoria una transición observación → acción → resultado."""

    @abstractmethod
    def reset_memory(self) -> None:
        """Vacía la memoria propia del agente al comenzar una nueva partida."""

    def reset(self) -> None:
        self.current_step = 0
        self._pending = None
        self.last_trace = None
        self.reset_memory()

    def answer(self, observation: str, infos: dict[str, Any]) -> str:
        mode = self.config.command_mode
        required = ["admissible_commands"] if mode == "admissible" else ["verbs", "command_templates"]
        missing = [key for key in required if not infos.get(key)]
        if missing:
            raise ValueError(
                f"El modo '{mode}' necesita {', '.join(missing)} en los infos del entorno (EnvInfos)."
            )

        if self._pending is not None:
            prev_obs, prev_action = self._pending
            self.observe(prev_obs, prev_action, observation)
            self._pending = None

        self.current_step += 1
        self.last_trace = None
        t_start = time.time()

        memory_context = self.build_memory_context(observation)
        messages: list[BaseMessage] = [
            SystemMessage(content=build_system_prompt(mode)),
            HumanMessage(content=build_turn_message(memory_context, observation, mode, infos)),
        ]

        t_llm = time.time()
        response, usage = self._invoke(messages)
        llm_latency_ms = (time.time() - t_llm) * 1000.0

        tool_args = self._find_action_call(response)
        proposed = self.extract_command(response)
        if mode == "admissible":
            chosen_action, parse_status = self.match_command(proposed, infos["admissible_commands"])
        else:
            # Texto libre: el comando va tal cual al entorno (solo se quitan comillas, prefijos y punto final)
            chosen_action, parse_status = self._strip_command_text(proposed), "free"

        decision_latency_ms = (time.time() - t_start) * 1000.0
        self.total_latency_ms += decision_latency_ms

        content = str(response.content)
        self.last_trace = {
            "step": self.current_step,
            "tool_called": tool_args is not None,
            "tool_args": tool_args,
            "reasoning": response.additional_kwargs.get("reasoning") or self.extract_reasoning(content),
            "content": re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip(),
            "proposed_command": proposed,
            "command": chosen_action,
            "parse_status": parse_status,
            **usage,
            "finish_reason": response.response_metadata.get("finish_reason"),
            "llm_latency_ms": round(llm_latency_ms, 1),
            "decision_latency_ms": round(decision_latency_ms, 1),
        }

        self._pending = (observation, chosen_action)
        return chosen_action

    def tools(self) -> list[BaseTool]:
        """Herramientas que se le ofrecen al LLM; el ABM agregará las suyas."""
        return [execute_action]

    @staticmethod
    def _find_action_call(response: AIMessage) -> dict[str, Any] | None:
        """Retorna los argumentos de la primera llamada a `execute_action`, o None si no la hubo."""
        for call in response.tool_calls:
            if call["name"] == execute_action.name:
                return dict(call["args"])
        return None

    @staticmethod
    def extract_command(response: AIMessage) -> str:
        """Retorna el comando de la primera llamada a `execute_action`; si no hay, el texto de la respuesta."""
        args = LLMAgentBase._find_action_call(response)
        if args is not None:
            return str(args.get("command", ""))
        return re.sub(r"<think>.*?</think>", "", str(response.content), flags=re.DOTALL).strip()

    def _invoke(self, messages: list[BaseMessage]) -> tuple[AIMessage, dict[str, Any]]:
        """Invoca el LLM con las herramientas y acumula los tokens. Ante cualquier fallo levanta error (sin fallbacks).
        Retorna la respuesta y el uso de tokens de esta llamada.
        """
        try:
            self.api_calls_count += 1
            response = self._llm.bind_tools(self.tools()).invoke(messages)
        except Exception as exc:
            raise RuntimeError(
                f"Error crítico en el modelo LLM '{self.config.llm_model}' ({self.config.llm_base_url}): {exc}"
            ) from exc

        usage = response.usage_metadata or {}
        prompt_tokens = usage.get("input_tokens") or 0
        completion_tokens = usage.get("output_tokens") or 0
        estimated = not prompt_tokens and not completion_tokens
        if estimated:
            # El servidor no informó uso: estimación aproximada de 4 caracteres por token
            prompt_tokens = sum(len(str(m.content)) for m in messages) // 4
            completion_tokens = (len(str(response.content)) + len(str(response.tool_calls))) // 4
            self.estimated_token_calls += 1

        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        return response, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_estimated": estimated,
        }

    def extra_metrics(self) -> dict[str, Any]:
        """Métricas propias de la subclase que se agregan a get_metrics()."""
        return {}

    def get_metrics(self) -> dict[str, Any]:
        avg_latency = round(self.total_latency_ms / max(1, self.api_calls_count or self.current_step), 1)
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "estimated_token_calls": self.estimated_token_calls,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "avg_inference_latency_ms": avg_latency,
            "api_calls": self.api_calls_count,
            "estimated_cost_usd": 0.0,  # Inferencia local en 2x 4090
            **self.extra_metrics(),
            "status": "online",
            "is_mock": False,
        }
