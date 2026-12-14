"""`main.py llm`: lista los perfiles de LLM y prueba uno.

    python main.py llm                 # perfiles, cuál es el por defecto y si falta alguna clave
    python main.py llm --check         # prueba el perfil activo (LLM_PROFILE o el por defecto)
    python main.py llm --check ollama  # prueba otro perfil

La prueba revisa que el servidor responda, que el modelo exista y que el modelo llame herramientas
(los agentes actúan con tool calling).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from agente.llm_profiles import LLMProfile, ProfileError, load_profiles


def _key_status(profile: LLMProfile) -> str:
    if not profile.api_key_env:
        return "sin clave"
    return "clave ok" if os.environ.get(profile.api_key_env) else f"FALTA {profile.api_key_env} en .env"


def list_profiles() -> int:
    default, profiles = load_profiles()
    active = os.environ.get("LLM_PROFILE") or default
    print(f"Perfiles de LLM (activo: {active}; se cambia con --llm <perfil> o LLM_PROFILE en .env)\n")
    for name, profile in profiles.items():
        mark = "*" if name == active else " "
        print(f" {mark} {name:<10} {profile.model:<24} {profile.base_url:<32} {_key_status(profile)}")
        if profile.description:
            print(f"   {'':<10} {profile.description}")
    return 0


def _list_models(profile: LLMProfile, key: str) -> list[str]:
    request = urllib.request.Request(profile.base_url.rstrip("/") + "/models",
                                     headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))
    return sorted(m.get("id", "") for m in data.get("data", []))


def ollama_placement(base_url: str, model: str) -> tuple[float, float] | None:
    """(GB del modelo, GB en GPU) si el servidor es Ollama y el modelo está cargado; None si no se sabe."""
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(root + "/api/ps", timeout=5) as response:
            loaded = json.loads(response.read().decode("utf-8")).get("models", [])
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    for entry in loaded:
        if entry.get("name") in {model, f"{model}:latest"} or entry.get("model") in {model, f"{model}:latest"}:
            return entry.get("size", 0) / 1e9, entry.get("size_vram", 0) / 1e9
    return None


def check_profile(name: str | None) -> int:
    from langchain_core.messages import HumanMessage, SystemMessage

    from agente.config import AgentConfig
    from agente.llm_base import ReasoningChatOpenAI, execute_action

    config = AgentConfig(llm_profile=name)
    default, profiles = load_profiles()
    profile = profiles[config.llm_profile]
    print(f"Perfil {profile.name}: {config.llm_model} en {config.llm_base_url}")
    try:
        config.require_api_key()
    except ValueError as exc:
        print(f"  ✗ {exc}")
        return 1

    print("[1/2] Servidor y modelo...")
    try:
        models = _list_models(profile, config.llm_api_key)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  ✗ No responde: {exc}")
        if profile.tunnel:
            print("    ¿Está abierto el túnel? En otra terminal: scripts/tunel_magi.ps1 (Windows) "
                  "o scripts/tunel_magi.sh")
        return 1
    if models and config.llm_model not in models:
        print(f"  ✗ El servidor no tiene '{config.llm_model}'. Modelos: {', '.join(models[:15])}"
              f"{' ...' if len(models) > 15 else ''}")
        return 1
    print(f"  ✓ Responde ({len(models)} modelos)")

    print("[2/2] Llamada con herramientas...")
    llm = ReasoningChatOpenAI(base_url=config.llm_base_url, api_key=config.llm_api_key, model=config.llm_model,
                              temperature=config.temperature, top_p=config.top_p, max_tokens=config.max_tokens,
                              timeout=config.request_timeout, max_retries=0)
    start = time.time()
    try:
        response = llm.bind_tools([execute_action]).invoke([
            SystemMessage(content="Act by calling the execute_action tool exactly once."),
            HumanMessage(content="VALID COMMANDS:\n- wait 1\n- go to habitat\n\nWhat is your next action?"),
        ])
    except Exception as exc:  # noqa: BLE001 - se informa tal cual
        print(f"  ✗ Falló la llamada: {exc}")
        return 1
    latency = time.time() - start
    usage = response.usage_metadata or {}
    if not response.tool_calls:
        print(f"  ✗ El modelo respondió sin llamar la herramienta ({latency:.1f} s): {str(response.content)[:200]}")
        return 1
    print(f"  ✓ {response.tool_calls[0]['name']}({response.tool_calls[0]['args']}) en {latency:.1f} s · "
          f"{usage.get('input_tokens', '?')} tokens de entrada, {usage.get('output_tokens', '?')} de salida")

    placement = ollama_placement(config.llm_base_url, config.llm_model)
    if placement is not None:
        total, on_gpu = placement
        share = on_gpu / total if total else 0.0
        print(f"  Ollama: {total:.1f} GB, {share:.0%} en GPU")
        if share < 0.95:
            print("  ⚠ Parte del modelo corre en CPU: será muy lento y las decisiones pueden pasar el timeout. "
                  "Probablemente hay poca memoria de GPU libre (revisa nvidia-smi en el servidor) o el modelo "
                  "es demasiado grande para lo que queda.")
            return 2
    return 0


def run(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="main.py llm", description="Perfiles de LLM: listar y probar.")
    parser.add_argument("--check", nargs="?", const="", metavar="PERFIL",
                        help="Prueba un perfil (sin nombre, el activo).")
    args = parser.parse_args(argv)
    try:
        if args.check is None:
            return list_profiles()
        return check_profile(args.check or None)
    except ProfileError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
