from __future__ import annotations

import difflib
import re
from abc import ABC, abstractmethod
from typing import Any

# Marcador de una plantilla en la lista de comandos ("wait <hours>"): el agente escribe el número ("wait 5")
PLACEHOLDER = re.compile(r"<[a-z_]+>")
_HOURS_SUFFIX = r"(?: ?h| hours?)?"


def fill_template(text: str, valid_commands: list[str]) -> str | None:
    """Si `text` es una plantilla de `valid_commands` con números en sus marcadores ("wait 5 h" para "wait <hours>"),
    retorna el comando con esos números ("wait 5"); si no, None.
    """
    text = " ".join((text or "").lower().split())
    for command in valid_commands:
        parts = PLACEHOLDER.split(command.lower())
        if len(parts) < 2:
            continue
        match = re.fullmatch(r"(\d+)".join(map(re.escape, parts)) + _HOURS_SUFFIX, text)
        if match:
            numbers = [*match.groups(), ""]
            return "".join(part + number for part, number in zip(parts, numbers))
    return None


class BaseAgent(ABC):
    """Clase base abstracta para todos los agentes decisores en TextWorld."""

    # Si el agente responde sondeos de memoria (answer_probe); el agente aleatorio no
    supports_probes: bool = False

    def __init__(self, name: str, agent_type: str, description: str) -> None:
        self.name = name
        self.agent_type = agent_type
        self.description = description
        self.current_step: int = 0
        # Traza de la última decisión (salida del modelo, parseo, tokens, latencia); None si no aplica
        self.last_trace: dict[str, Any] | None = None

    @abstractmethod
    def answer(self, observation: str, infos: dict[str, Any]) -> str:
        """Dado el texto de observación y los infos del entorno (admissible_commands, verbs,
        command_templates...), retorna el comando a ejecutar.
        """
        pass

    def answer_probe(self, question: str, observation: str) -> str:
        """Responde un sondeo de memoria sobre el juego sin escribir en la memoria. `observation` es la
        observación actual (cierra la transición pendiente, igual que haría el siguiente `answer`).
        """
        raise NotImplementedError(f"El agente '{self.agent_type}' no responde sondeos.")

    @abstractmethod
    def reset(self) -> None:
        """Reinicia la memoria o estado interno del agente al comenzar una nueva partida."""
        pass

    @abstractmethod
    def get_metrics(self) -> dict[str, Any]:
        """Retorna las métricas computacionales acumuladas (tokens, latencias, llamadas API)."""
        pass

    @abstractmethod
    def get_representation(self) -> dict[str, Any]:
        """Retorna la estructura y estado de la información almacenada en memoria/representación interna del agente."""
        pass

    def get_representation_summary(self) -> dict[str, Any]:
        """Resumen liviano de la representación (tipo, nombre y estadísticas) para el JSON de cada partida."""
        full = self.get_representation()
        return {key: full[key] for key in ("type", "agent_type", "name", "stats") if key in full}

    def get_info(self) -> dict[str, Any]:
        """Retorna metadatos identificativos del agente."""
        return {
            "name": self.name,
            "agent_type": self.agent_type,
            "description": self.description,
        }

    @staticmethod
    def extract_reasoning(raw_text: str) -> str | None:
        """Extrae la traza de razonamiento <think>...</think> si el modelo la incluye (ej. Qwen3 / DeepSeek-R1)."""
        if not raw_text:
            return None
        match = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @staticmethod
    def _strip_command_text(text: str) -> str:
        """Quita prefijos tipo 'Action:', comillas y el punto final de una línea candidata."""
        text = re.sub(
            r"^(action|command|comando|i choose|i will|execute|run)\s*:\s*",
            "",
            text.strip().strip("'\"`").strip(),
            flags=re.IGNORECASE,
        ).strip().strip("'\"`").strip()
        if text.endswith("."):
            text = text[:-1].strip()
        # Nota de la lista copiada con el comando ("go to antenna (7 h, unexplored)"): no es parte del comando
        return re.sub(r"\s*\([^()]*\)$", "", text)

    @staticmethod
    def _plain_form(text: str) -> str:
        """El comando sin artículos ni espacios de más, para comparar solo lo que pide."""
        return " ".join(word for word in text.lower().split() if word != "the")

    @staticmethod
    def match_command(raw_text: str, valid_commands: list[str], strict: bool = False) -> tuple[str, str]:
        """Mapea la salida del LLM a un comando válido y retorna (comando, parse_status).
        parse_status: 'exact' si el texto completo es el comando, 'fuzzy' si hubo que extraerlo o
        aproximarlo, 'unmatched' si no calza con ninguno (se retorna el texto limpio tal cual, sin fallback).
        Elimina bloques <think>...</think> de modelos de razonamiento (qwen3, deepseek-r1).
        Con `strict` (la colonia) solo perdona la forma (mayúsculas, comillas, "the", la nota de la lista, "wait 5
        hours"): nunca cambia el destino ni el objeto que pidió el LLM. Lo que no calza va tal cual al entorno.
        """
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
        if not cleaned:
            # Si el modelo no cerró la etiqueta o sólo emitió think, remover la etiqueta de apertura
            cleaned = re.sub(r"</?think>", "", raw_text or "", flags=re.IGNORECASE).strip()

        lines = [BaseAgent._strip_command_text(line) for line in cleaned.split("\n") if line.strip()]
        lines = [line for line in lines if line]
        if not lines:
            return "", "unmatched"

        valid_lower_map = {cmd.lower(): cmd for cmd in valid_commands}

        # 1. El texto completo es el comando (ignorando mayúsculas, comillas, prefijo y punto final), o una
        #    plantilla de la lista con su número ("wait 5" para "wait <hours>")
        if len(lines) == 1 and lines[0].lower() in valid_lower_map:
            return valid_lower_map[lines[0].lower()], "exact"
        if len(lines) == 1 and (filled := fill_template(lines[0], valid_commands)):
            return filled, "exact"

        # 2. El comando está en alguna línea (por si el LLM emitió un saludo o cabecera antes)
        for line in lines:
            if line.lower() in valid_lower_map:
                return valid_lower_map[line.lower()], "fuzzy"
            if filled := fill_template(line, valid_commands):
                return filled, "fuzzy"

        if strict:
            by_form = {BaseAgent._plain_form(cmd): cmd for cmd in valid_commands}
            for line in lines:
                if (form := BaseAgent._plain_form(line)) in by_form and not PLACEHOLDER.search(form):
                    return by_form[form], "fuzzy"
            return lines[0], "unmatched"

        candidate = lines[0]
        candidate_lower = candidate.lower()

        # 3. Coincidencia por contención (ej. "take the brass key" frente a "take brass key")
        for cmd in valid_commands:
            cmd_lower = cmd.lower()
            if cmd_lower in candidate_lower or candidate_lower in cmd_lower:
                return cmd, "fuzzy"

        # 4. Coincidencia difusa (difflib)
        matches = difflib.get_close_matches(candidate_lower, list(valid_lower_map), n=1, cutoff=0.6)
        if matches:
            return valid_lower_map[matches[0]], "fuzzy"

        # 5. Sin coincidencia: el texto va tal cual al entorno y cuenta como acción inválida
        return candidate, "unmatched"
