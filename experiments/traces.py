"""Helpers de trazas comunes a los game loops (TextWorld y la colonia), sin dependencias de entorno."""
from __future__ import annotations

from typing import Any


def storable_trace(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    """Traza sin el razonamiento del modelo (es lo que más pesa en el JSON); se guarda solo su largo."""
    if trace is None:
        return None
    stored = {key: value for key, value in trace.items() if key != "reasoning"}
    stored["reasoning_chars"] = len(trace.get("reasoning") or "")
    return stored
