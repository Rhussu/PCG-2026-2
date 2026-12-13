from __future__ import annotations

import re
import time
from abc import abstractmethod
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from agente.base import BaseAgent
from agente.config import AgentConfig
from agente.prompts import build_probe_message, build_probe_system_prompt, build_system_prompt, build_turn_message


@tool
def execute_action(command: str) -> str:
    """Execute exactly one text command in the game (for example: 'go north' or 'take brass key')."""
    # El entorno ejecuta el comando: la herramienta solo sirve para que el LLM lo declare
    return command


@tool
def answer_question(answer: str) -> str:
    """Answer the question about the game with a short answer (for example: 'kitchen' or 'brass key, apple')."""
    # Solo sirve para que el LLM declare su respuesta a un sondeo de memoria
    return answer


@tool
def read_manual() -> str:
    """Read the colony manual again: the colony's rules (map, robot routines, reserves, storms). It does not use colony time."""
    return ""  # El agente responde con el texto del manual que le entregó el entorno


MANUAL_NOTE = ("\nA COLONY MANUAL with the rules of this colony was handed to you on arrival. You can reread it at any "
               "time with the `read_manual` tool; it does not use colony time, and then you still act with "
               "`execute_action`.")


class LLMCallError(RuntimeError):
    """Falló la llamada al LLM (servidor caído, timeout, modelo inexistente...)."""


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

    supports_probes = True

    def __init__(self, name: str, agent_type: str, description: str, config: AgentConfig | None = None) -> None:
        super().__init__(name=name, agent_type=agent_type, description=description)
        self.config = config or AgentConfig()

        # Métricas acumuladas de la sesión
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.estimated_token_calls: int = 0
        self.total_latency_ms: float = 0.0
        self.api_calls_count: int = 0
        # Sondeos de memoria: se cuentan aparte para no mezclarlos con el costo de jugar
        self.probe_prompt_tokens: int = 0
        self.probe_completion_tokens: int = 0
        self.probe_latency_ms: float = 0.0
        self.probe_calls: int = 0
        self.last_probe_trace: dict[str, Any] | None = None
        # Manual de la colonia (si el mundo lo trae): lo entrega el entorno en los infos de cada turno
        self._manual: dict[str, Any] | None = None
        self.manual_reads: int = 0
        self.probe_manual_reads: int = 0

        # Transición pendiente: se completa cuando llega la observación resultante
        self._pending: tuple[str, str] | None = None

        self.config.require_api_key()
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

    def probe_memory_context(self, question: str) -> str:
        """Contexto de memoria para responder un sondeo. No debe escribir en la memoria; por defecto es el mismo
        de las decisiones (las subclases cuyo build_memory_context escribe lo sobrescriben).
        """
        return self.build_memory_context(question)

    def reset(self) -> None:
        self.current_step = 0
        self._pending = None
        self.last_trace = None
        self.last_probe_trace = None
        self.reset_memory()

    def _flush_pending(self, observation: str) -> None:
        """Registra la transición pendiente ahora que llegó su observación resultante."""
        if self._pending is not None:
            prev_obs, prev_action = self._pending
            self.observe(prev_obs, prev_action, observation)
            self._pending = None

    def answer(self, observation: str, infos: dict[str, Any]) -> str:
        mode = self.config.command_mode
        required = ["admissible_commands"] if mode == "admissible" else ["verbs", "command_templates"]
        missing = [key for key in required if not infos.get(key)]
        if missing:
            raise ValueError(
                f"El modo '{mode}' necesita {', '.join(missing)} en los infos del entorno (EnvInfos)."
            )

        self._flush_pending(observation)
        if "manual" in infos:
            self._manual = infos["manual"]

        self.current_step += 1
        self.last_trace = None
        t_start = time.time()

        memory_context = self.build_memory_context(observation)
        messages: list[BaseMessage] = [
            SystemMessage(content=self.system_prompt() + self._manual_note()),
            HumanMessage(content=build_turn_message(memory_context, observation, mode, infos, self._mission(infos),
                                                    self._manual_every_turn())),
        ]

        t_llm = time.time()
        # api_calls cuenta decisiones: las métricas "por decisión" incluyen todas las rondas de esa decisión
        self.api_calls_count += 1
        response, usage, extra_trace = self._converse(messages, self.tools() + self._manual_tools(), execute_action)
        llm_latency_ms = (time.time() - t_llm) * 1000.0
        self.total_prompt_tokens += usage["prompt_tokens"]
        self.total_completion_tokens += usage["completion_tokens"]
        self.estimated_token_calls += int(usage["tokens_estimated"])

        tool_args = self._find_action_call(response)
        proposed = self.extract_command(response)
        if mode == "admissible":
            chosen_action, parse_status = self.match_command(
                proposed, infos["admissible_commands"], strict=self.config.environment == "colony")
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
            **extra_trace,
        }

        self._pending = (observation, chosen_action)
        return chosen_action

    def answer_probe(self, question: str, observation: str) -> str:
        """Responde un sondeo con la herramienta `answer_question`. Primero cierra la transición pendiente
        (igual que el siguiente `answer`); el sondeo no escribe en la memoria y sus tokens se cuentan aparte.
        """
        self._flush_pending(observation)
        t_start = time.time()
        messages: list[BaseMessage] = [
            SystemMessage(content=self.probe_system_prompt() + self._manual_note()),
            HumanMessage(content=build_probe_message(self.probe_memory_context(question), observation, question,
                                                     self._manual_every_turn())),
        ]
        self.probe_calls += 1
        response, usage, extra_trace = self._converse(messages, self.probe_tools() + self._manual_tools(),
                                                      answer_question)
        latency_ms = (time.time() - t_start) * 1000.0
        self.probe_prompt_tokens += usage["prompt_tokens"]
        self.probe_completion_tokens += usage["completion_tokens"]
        self.probe_latency_ms += latency_ms

        args = self._find_tool_call(response, answer_question.name)
        content = str(response.content)
        text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        answer = str(args.get("answer", "")) if args is not None else text
        self.last_probe_trace = {
            "tool_called": args is not None,
            "reasoning": response.additional_kwargs.get("reasoning") or self.extract_reasoning(content),
            "content": text,
            **usage,
            "finish_reason": response.response_metadata.get("finish_reason"),
            "latency_ms": round(latency_ms, 1),
            **extra_trace,
        }
        return answer

    # ------------------------------------------------------------------ manual de la colonia

    def _manual_tools(self) -> list[BaseTool]:
        """`read_manual`, si el mundo trae un manual que se puede releer (igual para todos los agentes)."""
        return [read_manual] if self._manual and self._manual.get("consult") else []

    def _manual_note(self) -> str:
        return MANUAL_NOTE if self._manual_tools() else ""

    def _manual_every_turn(self) -> str | None:
        return self._manual["text"] if self._manual and self._manual.get("show") == "every_turn" else None

    def manual_text(self) -> str:
        return self._manual["text"] if self._manual else "There is no manual in this colony."

    def count_manual_read(self, probing: bool) -> None:
        if probing:
            self.probe_manual_reads += 1
        else:
            self.manual_reads += 1

    def _mission(self, infos: dict[str, Any]) -> str | None:
        """En la colonia la misión va una vez por turno (fuera de las observaciones, que la memoria guarda); en
        TextWorld no se repite: recordarla es parte de lo que se mide.
        """
        return infos.get("objective") if self.config.environment == "colony" else None

    def system_prompt(self) -> str:
        """Prompt de sistema de las decisiones; es común a todos los agentes salvo lo que describe su memoria."""
        return build_system_prompt(self.config.command_mode, self.config.environment)

    def probe_system_prompt(self) -> str:
        """Prompt de sistema de los sondeos."""
        return build_probe_system_prompt(self.config.environment)

    def _converse(
        self, messages: list[BaseMessage], tools: list[BaseTool], final_tool: BaseTool
    ) -> tuple[AIMessage, dict[str, Any], dict[str, Any]]:
        """Obtiene la respuesta final del LLM a una decisión o sondeo; `final_tool` es la herramienta que la cierra.
        Retorna esa respuesta, el uso de tokens y claves extra para la traza. Por defecto hace una sola llamada;
        una memoria que el LLM consulta con herramientas lo sobrescribe con un bucle.
        """
        response, usage = self._invoke(messages, tools)
        if not any(call["name"] == read_manual.name for call in response.tool_calls) \
                or self._find_tool_call(response, final_tool.name) is not None:
            return response, usage, {}
        # Pidió releer el manual: se lo entrega y vuelve a preguntar, ahora solo con la herramienta final
        probing = final_tool.name != execute_action.name
        visible = re.sub(r"<think>.*?</think>", "", str(response.content), flags=re.DOTALL).strip()
        conversation = [*messages, AIMessage(content=visible, tool_calls=response.tool_calls)]
        for call in response.tool_calls:
            if call["name"] == read_manual.name:
                self.count_manual_read(probing)
                result = self.manual_text()
            else:
                result = f"ERROR: The tool '{call['name']}' is not available now."
            conversation.append(ToolMessage(content=result, tool_call_id=call["id"] or call["name"]))
        final, more = self._invoke(conversation, [final_tool])
        total = {"prompt_tokens": usage["prompt_tokens"] + more["prompt_tokens"],
                 "completion_tokens": usage["completion_tokens"] + more["completion_tokens"],
                 "tokens_estimated": usage["tokens_estimated"] or more["tokens_estimated"]}
        extra: dict[str, Any] = {"rounds": 2, "manual_read": True}
        # El razonamiento de las dos rondas, en orden (la traza solo guarda cuánto pensó)
        thoughts = [r.additional_kwargs.get("reasoning") or self.extract_reasoning(str(r.content)) for r in (response, final)]
        if any(thoughts):
            extra["reasoning"] = "\n\n".join(t for t in thoughts if t)
        return final, total, extra

    def tools(self) -> list[BaseTool]:
        """Herramientas que se le ofrecen al LLM; el ABM agregará las suyas."""
        return [execute_action]

    def probe_tools(self) -> list[BaseTool]:
        """Herramientas de los sondeos; el ABM agregará sus consultas al mapa."""
        return [answer_question]

    @staticmethod
    def _find_tool_call(response: AIMessage, name: str) -> dict[str, Any] | None:
        """Retorna los argumentos de la primera llamada a la herramienta `name`, o None si no la hubo."""
        for call in response.tool_calls:
            if call["name"] == name:
                return dict(call["args"])
        return None

    @staticmethod
    def _find_action_call(response: AIMessage) -> dict[str, Any] | None:
        """Retorna los argumentos de la primera llamada a `execute_action`, o None si no la hubo."""
        return LLMAgentBase._find_tool_call(response, execute_action.name)

    @staticmethod
    def extract_command(response: AIMessage) -> str:
        """Retorna el comando de la primera llamada a `execute_action`; si no hay, el texto de la respuesta."""
        args = LLMAgentBase._find_action_call(response)
        if args is not None:
            return str(args.get("command", ""))
        return re.sub(r"<think>.*?</think>", "", str(response.content), flags=re.DOTALL).strip()

    def _invoke(self, messages: list[BaseMessage], tools: list[BaseTool]) -> tuple[AIMessage, dict[str, Any]]:
        """Invoca el LLM con esas herramientas. Ante cualquier fallo levanta error (sin fallbacks).
        Retorna la respuesta y el uso de tokens de esta llamada; quien llama decide dónde acumularlo.
        """
        try:
            response = self._llm.bind_tools(tools).invoke(messages)
        except Exception as exc:
            raise LLMCallError(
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

        return response, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_estimated": estimated,
        }

    def extra_metrics(self) -> dict[str, Any]:
        """Métricas propias de la subclase que se agregan a get_metrics()."""
        return {}

    def estimated_cost_usd(self) -> float:
        """Costo estimado con el precio del perfil (0 sin precio, como en Ollama). Incluye los sondeos."""
        price = self.config.price_usd_per_mtok
        if not price:
            return 0.0
        prompt = self.total_prompt_tokens + self.probe_prompt_tokens
        completion = self.total_completion_tokens + self.probe_completion_tokens
        return round((prompt * price.get("input", 0.0) + completion * price.get("output", 0.0)) / 1e6, 6)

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
            "probe_prompt_tokens": self.probe_prompt_tokens,
            "probe_completion_tokens": self.probe_completion_tokens,
            "probe_latency_ms": round(self.probe_latency_ms, 1),
            "probe_calls": self.probe_calls,
            "manual_reads": self.manual_reads,
            "probe_manual_reads": self.probe_manual_reads,
            "estimated_cost_usd": self.estimated_cost_usd(),
            **self.extra_metrics(),
            "status": "online",
            "is_mock": False,
        }
