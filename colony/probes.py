"""Sondeos de memoria en la colonia: preguntas a mitad de partida sobre entidades que el robot ya percibió,
corregidas contra el estado verdadero del mismo tick (el que queda en truth.jsonl). Puntuación determinista.

- `where_is`: dónde está un robot ahora (sector exacto).
- `level`: la reserva de un módulo ahora (acierto con ±LEVEL_TOLERANCE puntos).
- `predict`: dónde estará un robot dentro de N horas (sector exacto). La verdad sale de avanzar su proceso: los
  robots no dependen de lo que haga el jugador.
"""
from __future__ import annotations

import random
import re
from typing import Any

from colony.world import SECTORS, ColonyModel
from experiments.probes import normalize

PROBES_PER_TYPE = 2
LEVEL_TOLERANCE = 10
PREDICT_HOURS = (3, 6)
PROBE_TYPES = ("where_is", "level", "predict")


class PerceptionTracker:
    """Robots y módulos que el robot ya vio (solo se pregunta por ellos)."""

    def __init__(self) -> None:
        self.robots: set[str] = set()
        self.modules: set[str] = set()

    def observe(self, perception: dict[str, Any]) -> None:
        self.robots.update(r["rid"] for r in perception["robots"])
        self.modules.update(m["mid"] for m in perception["modules"])


def generate_probes(model: ColonyModel, tracker: PerceptionTracker, rng: random.Random,
                    per_type: int = PROBES_PER_TYPE) -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    robots = sorted(tracker.robots)
    for rid in rng.sample(robots, min(per_type, len(robots))):
        robot = model.robots[rid]
        probes.append({
            "type": "where_is", "entity": rid, "tick": model.tick,
            "question": f"Where is {robot.label} right now? Answer with only the sector name.",
            "expected": robot.sector,
        })
    modules = sorted(tracker.modules)
    for mid in rng.sample(modules, min(per_type, len(modules))):
        module = model.modules[mid]
        probes.append({
            "type": "level", "entity": mid, "tick": model.tick,
            "question": f"What is the level of the {module.label.lower()} right now, in percent? "
                        "Answer with only the number.",
            "expected": int(round(module.level)),
        })
    moving = [rid for rid in robots if model.robots[rid].cycle.period > 1]
    for rid in rng.sample(moving, min(per_type, len(moving))):
        robot = model.robots[rid]
        hours = rng.choice(PREDICT_HOURS)
        future = robot.cycle.locate(robot.cycle.advance(robot.state, hours))
        probes.append({
            "type": "predict", "entity": rid, "tick": model.tick, "hours": hours,
            "question": f"Where will {robot.label} be in {hours} hours? Answer with only the sector name.",
            "expected": future.sector,
        })
    return probes


def _number(answer: str | None) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", answer or "")
    return float(match.group()) if match else None


def answered_sector(answer: str | None) -> str | None:
    """El sector que nombra la respuesta: la respuesta misma, o el único sector que aparece en ella
    ("The answer is ice mine."). Si nombra dos o más, no hay respuesta clara (None).
    """
    if answer is None:
        return None
    text = normalize(answer)
    if text in SECTORS:
        return text
    named = [name for name in SECTORS if re.search(rf"\b{re.escape(name)}\b", text)]
    return named[0] if len(named) == 1 else None


def score_probe(probe: dict[str, Any], answer: str | None) -> dict[str, Any]:
    scored = {**probe, "answer": answer}
    if probe["type"] == "level":
        value = _number(answer)
        correct = value is not None and abs(value - probe["expected"]) <= LEVEL_TOLERANCE
        scored["error"] = None if value is None else round(abs(value - probe["expected"]), 2)
    else:
        sector = answered_sector(answer)
        scored["answered_sector"] = sector
        correct = sector == probe["expected"]
    scored.update(correct=correct, score=float(correct))
    return scored


def summarize_probes(probes: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    last_step = max((p["step"] for p in probes), default=None)
    return {
        "count": len(probes),
        "mean_score": mean([p["score"] for p in probes]),
        "by_type": {
            kind: {"count": len(scores), "mean_score": mean(scores)}
            for kind in PROBE_TYPES
            for scores in [[p["score"] for p in probes if p["type"] == kind]]
        },
        "final_step": last_step,
        "final_mean_score": mean([p["score"] for p in probes if p["step"] == last_step]),
    }
