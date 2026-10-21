from __future__ import annotations

import random
import time
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agente.base import BaseAgent
from agente.config import AgentConfig


SYSTEM_PROMPT = """You are an autonomous agent playing an interactive text adventure game in TextWorld.
Your goal is to explore the environment, complete quests, and win the game.

RULES:
1. You must choose EXACTLY ONE action from the provided list of 'VALID COMMANDS'.
2. Respond ONLY with the chosen command text, without explanations, reasoning, quotes, or trailing periods.
"""


class ClassicMemoryAgent(BaseAgent):
    """Agente con Memoria Clásica (Historial Conversacional / Buffer de Contexto) utilizando LangChain.
    Mantiene un registro secuencial de los turnos previos (observaciones y acciones tomadas)
    y lo envía en el contexto del prompt para que el LLM mantenga la continuidad de la partida.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Historial Clásico (LangChain)",
            agent_type="classic_memory",
            description="Historial secuencial de observaciones y acciones en ventana deslizante con LangChain.",
        )
        self.config = config or AgentConfig()
        self.history: list[BaseMessage] = []

        # Métricas acumuladas de la sesión
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.api_calls_count: int = 0

        self._llm: ChatOpenAI | None = None
        self._init_llm()

    def _init_llm(self) -> None:
        try:
            self._llm = ChatOpenAI(
                base_url=self.config.llm_base_url,
                api_key=self.config.llm_api_key,
                model=self.config.llm_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.request_timeout,
                max_retries=1,
            )
        except Exception:
            self._llm = None

    def reset(self) -> None:
        """Reinicia la memoria episódica al comenzar una nueva partida."""
        self.history.clear()
        self.current_step = 0

    def answer(self, observation: str, valid_commands: list[str]) -> str:
        self.current_step += 1
        t_start = time.time()

        if not valid_commands:
            return "look"

        # Construir opciones de comandos admisibles para el prompt
        commands_list_str = "\n".join(f"- {cmd}" for cmd in valid_commands)
        user_message_content = (
            f"CURRENT OBSERVATION:\n{observation}\n\n"
            f"VALID COMMANDS (you must choose exactly one of these):\n{commands_list_str}\n\n"
            f"What is your next action?"
        )

        # Truncar historial a la ventana configurada (cada turno son 2 mensajes: Human + AI)
        window = self.config.classic_history_window * 2
        active_history = self.history[-window:] if window > 0 else []

        messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            *active_history,
            HumanMessage(content=user_message_content),
        ]

        raw_action = ""
        prompt_tokens = 0
        completion_tokens = 0

        try:
            if self._llm is None:
                self._init_llm()

            if self._llm is None:
                raise RuntimeError(
                    f"No se pudo inicializar el cliente LLM para el modelo '{self.config.llm_model}' en {self.config.llm_base_url}"
                )

            self.api_calls_count += 1
            response = self._llm.invoke(messages)
            raw_action = str(response.content)

            # Extraer conteo de tokens si el servidor vLLM / OpenAI compatible los envía
            meta = getattr(response, "response_metadata", {}) or {}
            usage = meta.get("token_usage") or getattr(response, "usage_metadata", None) or {}
            if isinstance(usage, dict):
                prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            else:
                # Estimación aproximada basada en caracteres si el proveedor no envía uso
                prompt_tokens = sum(len(m.content) for m in messages) // 4
                completion_tokens = len(raw_action) // 4

        except Exception as exc:
            # Sin fallbacks: ante cualquier caída del modelo se levanta error para terminar el test inmediatamente
            raise RuntimeError(
                f"Error crítico en el modelo LLM '{self.config.llm_model}' ({self.config.llm_base_url}): {exc}"
            ) from exc

        elapsed_ms = (time.time() - t_start) * 1000.0
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_latency_ms += elapsed_ms

        chosen_action = self.clean_and_match_command(raw_action, valid_commands)

        # Actualizar historial episódico en memoria (en inglés para el modelo)
        self.history.append(HumanMessage(content=f"Observation: {observation}"))
        self.history.append(AIMessage(content=chosen_action))

        return chosen_action

    def get_metrics(self) -> dict[str, Any]:
        total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        avg_latency = (
            round(self.total_latency_ms / max(1, self.api_calls_count or self.current_step), 1)
        )
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": total_tokens,
            "avg_inference_latency_ms": avg_latency,
            "api_calls": self.api_calls_count,
            "estimated_cost_usd": 0.0,  # Inferencia local en 2x 4090
            "status": "online",
            "is_mock": False,
        }

    def get_representation(self) -> dict[str, Any]:
        """Retorna la representación de la memoria en texto plano formateada como Markdown."""
        window_size = self.config.classic_history_window
        window_messages = window_size * 2
        active_history = self.history[-window_messages:] if window_messages > 0 else []

        total_msgs = len(self.history)
        total_turns = total_msgs // 2
        active_start_idx = max(0, total_msgs - window_messages)

        # Construir documento Markdown estructurado con todo lo almacenado en texto plano
        md_lines: list[str] = [
            "# 📜 Memoria Conversacional Clásica",
            "",
            f"- **Agente:** `{self.name}`",
            f"- **Ventana de Contexto Configurada:** `{window_size}` turnos ({window_messages} mensajes máx.)",
            f"- **Mensajes Almacenados:** `{total_msgs}` ({total_turns} turnos completos)",
            f"- **Mensajes Activos en Contexto LLM:** `{len(active_history)}`",
            f"- **Tokens Acumulados (Inferencia):** ~{self.total_prompt_tokens + self.total_completion_tokens}",
            "",
            "---",
            "",
            "### 📋 Prompt del Sistema (Instrucción Base)",
            "```text",
            SYSTEM_PROMPT.strip(),
            "```",
            "",
            "---",
            "",
            "### 🗃️ Registro Episódico en Texto Plano",
            "",
        ]

        raw_plain_text_lines: list[str] = [
            f"=== SYSTEM PROMPT ===",
            SYSTEM_PROMPT.strip(),
            "",
            f"=== BUFFER HISTORIAL ({total_turns} turnos, ventana={window_size}) ===",
        ]

        turns_data: list[dict[str, Any]] = []
        if not self.history:
            md_lines.append("*(El buffer de memoria se encuentra actualmente vacío. Inicia una partida o ejecuta una acción para comenzar a registrar turnos).*")
            raw_plain_text_lines.append("(Buffer vacío)")
        else:
            for i in range(0, total_msgs, 2):
                turn_idx = (i // 2) + 1
                is_active = i >= active_start_idx
                tag = "🟢 ACTIVO EN CONTEXTO" if is_active else "⚪ HISTÓRICO ARCHIVADO"

                obs_content = self.history[i].content if i < total_msgs else ""
                act_content = self.history[i + 1].content if (i + 1) < total_msgs else "*(pendiente)*"

                turns_data.append({
                    "turn": turn_idx,
                    "is_active": is_active,
                    "observation": obs_content.strip(),
                    "action": act_content.strip(),
                })

                md_lines.append(f"#### Turno {turn_idx} — `{tag}`")
                md_lines.append("**Observación del entorno:**")
                md_lines.append("```text")
                md_lines.append(obs_content.strip())
                md_lines.append("```")
                md_lines.append(f"**Acción ejecutada:** `{act_content.strip()}`")
                md_lines.append("")

                raw_plain_text_lines.append(f"--- Turno {turn_idx} [{tag}] ---")
                raw_plain_text_lines.append(f"USER: {obs_content.strip()}")
                raw_plain_text_lines.append(f"AI: {act_content.strip()}")
                raw_plain_text_lines.append("")

        markdown_text = "\n".join(md_lines)
        plain_text = "\n".join(raw_plain_text_lines)

        total_bytes = sum(len(m.content.encode("utf-8", errors="ignore")) for m in self.history)

        return {
            "type": "classic_memory",
            "agent_type": "classic_memory",
            "name": self.name,
            "filename": "historial_conversacion.txt",
            "title": "Buffer de Contexto en Texto Plano",
            "description": "Historial episódico secuencial de observaciones y decisiones que conforma la ventana de contexto enviada al modelo de lenguaje.",
            "markdown": markdown_text,
            "plain_text": plain_text,
            "turns": turns_data,
            "total_messages": total_msgs,
            "total_turns": total_turns,
            "window_turns": window_size,
            "active_messages_count": len(active_history),
            "stats": {
                "stored_items_count": total_msgs,
                "memory_size_bytes": total_bytes,
                "turns_remembered": total_turns,
                "status": "active" if total_msgs > 0 else "empty",
            },
        }
