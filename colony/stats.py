"""Estadística de las partidas: media, desviación estándar e IC 95 % por bootstrap."""
from __future__ import annotations

from typing import Any

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95


def describe(values: list[float], seed: int = BOOTSTRAP_SEED, resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """n, media, desviación estándar muestral e IC 95% percentil por bootstrap de la media (sin IC si n < 2)."""
    data = np.asarray(values, dtype=float)
    n = len(data)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    result: dict[str, Any] = {"n": n, "mean": float(data.mean()), "std": None, "ci_low": None, "ci_high": None}
    if n >= 2:
        result["std"] = float(data.std(ddof=1))
        rng = np.random.default_rng(seed)
        means = data[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
        alpha = (1 - CONFIDENCE) / 2
        result["ci_low"], result["ci_high"] = (float(q) for q in np.quantile(means, [alpha, 1 - alpha]))
    return result
