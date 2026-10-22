"""Helpers puros de la TUI: listas de enteros escritas a mano, archivos de configuración y modelos de Ollama."""
from __future__ import annotations

import glob
import os

CONFIGS_DIR = "test_configs"


def parse_int_list(text: str) -> list[int]:
    """'1-10, 15' → [1, ..., 10, 15]. Levanta ValueError si algún trozo no es un entero o un rango a-b."""
    values: list[int] = []
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk.lstrip("-"):
            start, end = (int(x) for x in chunk.split("-", 1))
            if end < start:
                raise ValueError(f"Rango invertido: '{chunk}'.")
            values += list(range(start, end + 1))
        else:
            values.append(int(chunk))
    return values


def format_int_list(values: list[int]) -> str:
    """Inverso de parse_int_list: agrupa los consecutivos en rangos ([1, 2, 3, 5] → '1-3, 5')."""
    parts: list[str] = []
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[j] + 1:
            j += 1
        parts.append(str(values[i]) if j - i < 2 else f"{values[i]}-{values[j]}")
        if j - i == 1:
            parts.append(str(values[j]))
        i = j + 1
    return ", ".join(parts)


def config_files(kind: str) -> list[str]:
    """JSON de test_configs/: las matrices son los matrix*.json y el resto son sesiones."""
    files = sorted(glob.glob(os.path.join(CONFIGS_DIR, "*.json")))
    is_matrix = [os.path.basename(f).startswith("matrix") for f in files]
    return [f for f, m in zip(files, is_matrix) if m == (kind == "matrix")]


def game_files() -> list[str]:
    """Juegos compilados sueltos de tw/ (los de tw/runs/ son de las sesiones)."""
    return sorted(glob.glob(os.path.join("tw", "*.z8")))


def ollama_models(base_url: str) -> list[str]:
    """Modelos instalados en Ollama sin el sufijo ':latest' (vacío si no responde)."""
    from agente.config import get_installed_ollama_models

    return [m.removesuffix(":latest") for m in get_installed_ollama_models(base_url, timeout=2.0)]
