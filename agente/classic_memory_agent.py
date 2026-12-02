from __future__ import annotations

from typing import Any

from agente.config import AgentConfig
from agente.llm_base import LLMAgentBase
from agente.prompts import build_system_prompt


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
        """Retorna la representación de la memoria en texto plano formateada como Markdown."""
        window_size = self.config.classic_history_window
        active_history = self._active_history()
        system_prompt = build_system_prompt(self.config.command_mode, self.config.environment).strip()

        total_turns = len(self.history)
        active_start_idx = total_turns - len(active_history)

        # Construir documento Markdown estructurado con todo lo almacenado en texto plano
        md_lines: list[str] = [
            "# 📜 Memoria Conversacional Clásica",
            "",
            f"- **Agente:** `{self.name}`",
            f"- **Ventana de Contexto Configurada:** `{window_size}` turnos",
            f"- **Turnos Almacenados:** `{total_turns}`",
            f"- **Turnos Activos en Contexto LLM:** `{len(active_history)}`",
            f"- **Tokens Acumulados (Inferencia):** ~{self.total_prompt_tokens + self.total_completion_tokens}",
            "",
            "---",
            "",
            "### 📋 Prompt del Sistema (Instrucción Base)",
            "```text",
            system_prompt,
            "```",
            "",
            "---",
            "",
            "### 🗃️ Registro Episódico en Texto Plano",
            "",
        ]

        raw_plain_text_lines: list[str] = [
            "=== SYSTEM PROMPT ===",
            system_prompt,
            "",
            f"=== BUFFER HISTORIAL ({total_turns} turnos, ventana={window_size}) ===",
        ]

        turns_data: list[dict[str, Any]] = []
        if not self.history:
            md_lines.append("*(El buffer de memoria se encuentra actualmente vacío. Inicia una partida o ejecuta una acción para comenzar a registrar turnos).*")
            raw_plain_text_lines.append("(Buffer vacío)")
        else:
            for i, turn in enumerate(self.history):
                turn_idx = i + 1
                is_active = i >= active_start_idx
                tag = "🟢 ACTIVO EN CONTEXTO" if is_active else "⚪ HISTÓRICO ARCHIVADO"

                obs_content = turn["observation"].strip()
                act_content = turn["action"].strip()

                turns_data.append({
                    "turn": turn_idx,
                    "is_active": is_active,
                    "observation": obs_content,
                    "action": act_content,
                    "result": turn["result"].strip(),
                })

                md_lines.append(f"#### Turno {turn_idx} — `{tag}`")
                md_lines.append("**Observación del entorno:**")
                md_lines.append("```text")
                md_lines.append(obs_content)
                md_lines.append("```")
                md_lines.append(f"**Acción ejecutada:** `{act_content}`")
                md_lines.append("")

                raw_plain_text_lines.append(f"--- Turno {turn_idx} [{tag}] ---")
                raw_plain_text_lines.append(f"OBSERVATION: {obs_content}")
                raw_plain_text_lines.append(f"ACTION: {act_content}")
                raw_plain_text_lines.append("")

        markdown_text = "\n".join(md_lines)
        plain_text = "\n".join(raw_plain_text_lines)

        total_bytes = sum(
            len((t["observation"] + t["action"]).encode("utf-8", errors="ignore")) for t in self.history
        )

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
            "total_messages": total_turns * 2,
            "total_turns": total_turns,
            "window_turns": window_size,
            "active_messages_count": len(active_history) * 2,
            "stats": {
                "stored_items_count": total_turns,
                "memory_size_bytes": total_bytes,
                "turns_remembered": total_turns,
                "status": "active" if total_turns > 0 else "empty",
            },
        }
