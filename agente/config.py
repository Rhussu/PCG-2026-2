from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

# Cargar automáticamente variables de entorno desde .env si existe
load_dotenv()


# Variables de conexión que ya no se usan: la conexión sale del perfil (llm_profiles.json)
_LEGACY_CONNECTION_ENV = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
_warned_legacy = False

# Parámetros del request: (variable de entorno, conversión, valor por defecto). Precedencia: valor explícito >
# perfil > variable de entorno > defecto. Muestreo recomendado por Qwen con thinking (decodificación casi greedy
# provoca repeticiones); top_k no se manda: queda el del modelo en Ollama (20 en qwen3).
_REQUEST_PARAMS: dict[str, tuple[str, type, Any]] = {
    "temperature": ("LLM_TEMPERATURE", float, 0.6),
    "top_p": ("LLM_TOP_P", float, 0.95),
    "max_tokens": ("LLM_MAX_TOKENS", int, 8192),
    "request_timeout": ("LLM_REQUEST_TIMEOUT", float, 300.0),
}


def _warn_legacy_env() -> None:
    global _warned_legacy
    legacy = [name for name in _LEGACY_CONNECTION_ENV if os.getenv(name)]
    if legacy and not _warned_legacy:
        _warned_legacy = True
        print(f"[aviso] Se ignoran {', '.join(legacy)} del entorno: la conexión sale del perfil de LLM "
              "(LLM_PROFILE o --llm; ver llm_profiles.json).", file=sys.stderr)


@dataclass
class AgentConfig:
    """Configuración de los agentes. La conexión al LLM sale de un perfil de `llm_profiles.json` (una API
    compatible con OpenAI); un valor explícito (de una config o de la CLI) tiene prioridad sobre el perfil.
    """

    # Perfil de LLM; None = LLM_PROFILE del entorno o el por defecto del archivo
    llm_profile: str | None = field(default_factory=lambda: os.getenv("LLM_PROFILE") or None)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    request_timeout: float | None = None

    # Seed del agente (solo la usa el agente aleatorio); si es None se genera una y queda registrada
    agent_seed: int | None = field(
        default_factory=lambda: int(os.environ["AGENT_SEED"]) if os.getenv("AGENT_SEED") else None
    )

    # Memoria Clásica (Historial): número de turnos (pares observación-acción) a retener
    classic_history_window: int = field(
        default_factory=lambda: int(os.getenv("CLASSIC_HISTORY_WINDOW", "10"))
    )

    # Memoria-simulación: turnos recientes bajo la estimación y rondas de consultas por turno
    sim_recent_window: int = field(
        default_factory=lambda: int(os.getenv("SIM_RECENT_WINDOW", "3"))
    )
    sim_max_tool_rounds: int = field(
        default_factory=lambda: int(os.getenv("SIM_MAX_TOOL_ROUNDS", "3"))
    )

    # Los completa el perfil: la variable de .env con la clave si falta, y el precio para estimar el costo
    missing_api_key_env: str | None = None
    price_usd_per_mtok: dict[str, float] | None = None

    def __post_init__(self) -> None:
        from agente.llm_profiles import get_profile

        _warn_legacy_env()

        profile = get_profile(self.llm_profile)
        self.llm_profile = profile.name
        self.llm_base_url = self.llm_base_url or profile.base_url
        self.llm_model = self.llm_model or profile.model
        if not self.llm_api_key:
            key = profile.api_key()
            self.llm_api_key = key or ""
            self.missing_api_key_env = None if key else profile.api_key_env
        else:
            self.missing_api_key_env = None
        self.price_usd_per_mtok = self.price_usd_per_mtok or profile.price_usd_per_mtok

        for name, (env, cast, default) in _REQUEST_PARAMS.items():
            if getattr(self, name) is not None:
                continue
            if name in profile.params:
                value = profile.params[name]  # None = no mandarlo
            else:
                value = os.getenv(env) or default
            setattr(self, name, None if value is None else cast(value))

    def require_api_key(self) -> None:
        """Error claro si el perfil necesita una clave que no está en el entorno."""
        if self.missing_api_key_env:
            raise ValueError(f"El perfil de LLM '{self.llm_profile}' necesita la clave en la variable "
                             f"{self.missing_api_key_env} (defínela en .env).")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AgentConfig:
        if not data:
            return cls()
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        valid_keys -= {"missing_api_key_env", "price_usd_per_mtok"}  # Los completa el perfil
        filtered = {k: v for k, v in data.items() if k in valid_keys and v is not None}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_profile": self.llm_profile,
            "llm_base_url": self.llm_base_url,
            "llm_api_key": self.llm_api_key if self.llm_api_key == "EMPTY" else "***",
            "llm_model": self.llm_model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "request_timeout": self.request_timeout,
            "agent_seed": self.agent_seed,
            "classic_history_window": self.classic_history_window,
            "sim_recent_window": self.sim_recent_window,
            "sim_max_tool_rounds": self.sim_max_tool_rounds,
            "price_usd_per_mtok": self.price_usd_per_mtok,
        }
