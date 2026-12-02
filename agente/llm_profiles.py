"""Perfiles de LLM: cada uno es una API compatible con OpenAI (URL, modelo, clave y parámetros que acepta).

Cambiar de API es elegir otro perfil (`--llm <perfil>`, `LLM_PROFILE` en .env o `llm_profile` en una config);
agregar una API es agregar un perfil a `llm_profiles.json`. Las claves viven en .env, nunca en el JSON.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROFILES_PATH = Path(__file__).resolve().parent.parent / "llm_profiles.json"
NO_KEY = "EMPTY"  # Ollama y vLLM aceptan cualquier clave


class ProfileError(ValueError):
    """Perfil inexistente o mal definido, o una clave que falta en .env."""


@dataclass(frozen=True)
class LLMProfile:
    name: str
    base_url: str
    model: str
    description: str = ""
    api_key_env: str | None = None
    embedding_base_url: str | None = None
    embedding_model: str | None = None
    # Parámetros del request; None = no mandarlo
    params: dict[str, Any] = field(default_factory=dict)
    price_usd_per_mtok: dict[str, float] | None = None
    tunnel: dict[str, Any] | None = None

    def api_key(self) -> str | None:
        """La clave desde el entorno; None si el perfil la necesita y no está definida."""
        if not self.api_key_env:
            return NO_KEY
        return os.environ.get(self.api_key_env) or None


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ProfileError(f"No existe el archivo de perfiles: {path}") from None
    except json.JSONDecodeError as exc:
        raise ProfileError(f"{path} no es un JSON válido: {exc}") from None


def load_profiles(path: Path | None = None) -> tuple[str, dict[str, LLMProfile]]:
    """(perfil por defecto, perfiles por nombre)."""
    path = path or PROFILES_PATH
    data = _read(path)
    profiles: dict[str, LLMProfile] = {}
    known = set(LLMProfile.__dataclass_fields__) - {"name"}  # type: ignore[attr-defined]
    for name, raw in (data.get("profiles") or {}).items():
        unknown = set(raw) - known
        if unknown:
            raise ProfileError(f"El perfil '{name}' tiene claves desconocidas: {', '.join(sorted(unknown))}")
        if not raw.get("base_url") or not raw.get("model"):
            raise ProfileError(f"El perfil '{name}' necesita 'base_url' y 'model'.")
        profiles[name] = LLMProfile(name=name, **raw)
    default = data.get("default")
    if default not in profiles:
        raise ProfileError(f"El perfil por defecto '{default}' no está definido en {path}.")
    return default, profiles


def get_profile(name: str | None = None, path: Path | None = None) -> LLMProfile:
    """El perfil pedido; sin nombre, el de LLM_PROFILE o el por defecto del archivo."""
    default, profiles = load_profiles(path)
    chosen = name or os.environ.get("LLM_PROFILE") or default
    if chosen not in profiles:
        raise ProfileError(f"Perfil de LLM desconocido: '{chosen}'. Perfiles: {', '.join(profiles)}")
    return profiles[chosen]
