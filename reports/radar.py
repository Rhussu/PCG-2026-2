"""Ejes de los dos radares del reporte de matriz y su normalización a 0–1 (más afuera = mejor).

- `rate`: la métrica ya es una fracción y más es mejor.
- `inv_rate`: fracción donde menos es mejor (1 − x).
- `inv_max`: conteo donde menos es mejor, contra el máximo de la matriz (1 − x / máx).
- `inv_minmax`: costo donde menos es mejor, escalado entre el mínimo y el máximo de la matriz
  (1 − (x − mín) / (máx − mín)): el más barato queda en el borde y el más caro en el centro. Con 1 − x / máx los
  costos quedaban todos cerca del centro y no se distinguían (decisión del usuario).
El mínimo y el máximo se toman de las medias de todos los grupos (celdas y agregados), no de la selección: así los
radares son comparables.
- `efficiency`: 1 − pasos / max_steps (pasos de las partidas ganadas).
"""
from __future__ import annotations

from typing import Any

from reports.html import metric_label

# (métrica de experiments/stats.py, etiqueta corta del eje, transformación)
MAP_AXES = (
    ("won", "Victorias", "rate"),
    ("lost", "Sin derrotas", "inv_rate"),
    ("steps_won", "Eficiencia", "efficiency"),
    ("score_norm", "Puntaje", "rate"),
    ("rooms_ratio", "Exploración", "rate"),
    ("probe_mean", "Sondeos", "rate"),
    ("probe_final", "Sondeo final", "rate"),
    ("probe_where_is", "Dónde está", "rate"),
    ("probe_direction", "Dirección", "rate"),
    ("probe_inventory", "Inventario", "rate"),
    ("loop_flag", "Sin bucles", "inv_rate"),
    ("max_room_visits", "Pocas revisitas", "inv_max"),
    ("repeated_action_rate", "Sin repeticiones", "inv_rate"),
    ("outside_admissible_rate", "Comandos válidos", "inv_rate"),
    ("env_rejection_rate", "Aceptadas", "inv_rate"),
)

MODEL_AXES = (
    ("prompt_tokens_per_decision", "Prompt liviano", "inv_minmax"),
    ("completion_tokens_per_decision", "Salida breve", "inv_minmax"),
    ("probe_tokens_per_question", "Sondeo liviano", "inv_minmax"),
    ("embedding_tokens_per_decision", "Embeddings livianos", "inv_minmax"),
    ("decision_latency_ms", "Rapidez", "inv_minmax"),
    ("reasoning_chars_per_decision", "Concisión", "inv_minmax"),
    ("tool_call_rate", "Usa la herramienta", "rate"),
    ("probe_tool_call_rate", "Sondeos con herramienta", "rate"),
    ("exact_match_rate", "Calce exacto", "rate"),
    ("truncated_rate", "Sin cortes", "inv_rate"),
)

RADARS = {"map": MAP_AXES, "model": MODEL_AXES}

# Métricas que se muestran como porcentaje en las tablas
FRACTION_KINDS = {"rate", "inv_rate"}


def metric_ranges(groups: list[dict]) -> dict[str, tuple[float, float]]:
    """Mínimo y máximo de las medias de cada métrica entre todos los grupos (para `inv_max` e `inv_minmax`)."""
    ranges: dict[str, tuple[float, float]] = {}
    for group in groups:
        for metric, values in group["metrics"].items():
            mean = values.get("mean")
            if mean is not None:
                low, high = ranges.get(metric, (mean, mean))
                ranges[metric] = (min(low, mean), max(high, mean))
    return ranges


def normalize(kind: str, value: float | None, value_range: tuple[float, float] | None,
              max_steps: int | None) -> float | None:
    """Valor del eje en 0–1 (None si la métrica no aplica)."""
    if value is None:
        return None
    low, high = value_range or (value, value)
    if kind == "rate":
        result = value
    elif kind == "inv_rate":
        result = 1 - value
    elif kind == "inv_max":
        result = 1 - value / high if high else 1.0
    elif kind == "inv_minmax":
        # Si todos los grupos cuestan lo mismo, nadie es más caro: borde
        result = 1 - (value - low) / (high - low) if high > low else 1.0
    elif kind == "efficiency":
        result = 1 - value / max_steps if max_steps else None
    else:
        raise ValueError(f"Transformación desconocida: {kind}")
    return None if result is None else min(max(result, 0.0), 1.0)


def radar_values(group: dict, ranges: dict[str, tuple[float, float]], max_steps: int | None) -> dict[str, dict[str, Any]]:
    """Por radar y eje: valor normalizado y la estadística real (media, IC, n) del grupo."""
    result: dict[str, dict[str, Any]] = {}
    for radar, axes in RADARS.items():
        result[radar] = {}
        for metric, _, kind in axes:
            stats = group["metrics"].get(metric)
            mean = stats["mean"] if stats else None
            result[radar][metric] = {
                "value": normalize(kind, mean, ranges.get(metric), max_steps),
                "mean": mean,
                "ci_low": stats["ci_low"] if stats else None,
                "ci_high": stats["ci_high"] if stats else None,
                "n": stats["n"] if stats else 0,
            }
    return result


def axes_spec() -> dict[str, list[dict[str, str]]]:
    """Ejes de cada radar para el JS del índice (métrica, etiqueta, nombre largo y si es porcentaje)."""
    return {
        radar: [{"metric": m, "label": label, "long": metric_label(m), "fraction": kind in FRACTION_KINDS}
                for m, label, kind in axes]
        for radar, axes in RADARS.items()
    }
