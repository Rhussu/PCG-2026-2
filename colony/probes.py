"""Sondeos de memoria en la colonia: preguntas a mitad de partida sobre entidades que el robot ya percibió,
corregidas contra el estado verdadero del mismo tick (el que queda en truth.jsonl). Puntuación determinista.

- `where_is`: dónde está un robot ahora (sector exacto).
- `level`: la reserva de un módulo ahora (acierto con ±LEVEL_TOLERANCE puntos).
- `predict`: dónde estará un robot dentro de N horas (sector exacto). La verdad sale de avanzar su proceso: los
  robots no dependen de lo que haga el jugador.

Cada sondeo lleva `stale_expected`, lo que respondería una memoria que solo guarda lo último que vio, y
`discriminative`: si esa respuesta sería incorrecta. Solo los sondeos discriminativos miden si la memoria sigue lo que
cambió mientras el robot no miraba.
"""
from __future__ import annotations

import random
import re
from collections.abc import Iterable
from functools import cache
from typing import Any

from colony.world import ColonyModel

PROBES_PER_TYPE = 2
LEVEL_TOLERANCE = 5
PREDICT_HOURS = (3, 6)
PROBE_TYPES = ("where_is", "level", "predict")

_ARTICLES = {"a", "an", "the", "some"}
_LEADING_PREPOSITIONS = {"in", "on", "inside", "at", "into", "onto", "to"}


class PerceptionTracker:
    """Robots y módulos que el robot ya vio (solo se pregunta por ellos) y lo último que se vio de cada uno."""

    def __init__(self) -> None:
        self.robots: set[str] = set()
        self.modules: set[str] = set()
        self.robot_last: dict[str, str] = {}  # rid -> sector donde se lo vio por última vez
        self.module_last: dict[str, float] = {}  # mid -> último nivel visto

    def observe(self, perception: dict[str, Any]) -> None:
        for robot in perception["robots"]:
            self.robots.add(robot["rid"])
            self.robot_last[robot["rid"]] = perception["sector"]
        for module in perception["modules"]:
            self.modules.add(module["mid"])
            self.module_last[module["mid"]] = float(module["level"])


def generate_probes(model: ColonyModel, tracker: PerceptionTracker, rng: random.Random,
                    per_type: int = PROBES_PER_TYPE) -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    robots = sorted(tracker.robots)
    for rid in rng.sample(robots, min(per_type, len(robots))):
        robot = model.robots[rid]
        stale = tracker.robot_last.get(rid)
        probes.append({
            "type": "where_is", "entity": rid, "tick": model.tick,
            "question": f"Where is {robot.label} right now? Answer with only the sector name.",
            "expected": robot.sector, "stale_expected": stale, "discriminative": stale != robot.sector,
        })
    modules = sorted(tracker.modules)
    for mid in rng.sample(modules, min(per_type, len(modules))):
        module = model.modules[mid]
        expected = int(round(module.level))
        stale = tracker.module_last.get(mid)
        probes.append({
            "type": "level", "entity": mid, "tick": model.tick,
            "question": f"What is the level of the {module.label.lower()} right now, in percent? "
                        "Answer with only the number.",
            "expected": expected, "stale_expected": stale,
            "discriminative": stale is None or abs(stale - expected) > LEVEL_TOLERANCE,
        })
    moving = [rid for rid in robots if model.robots[rid].cycle.period > 1]
    for rid in rng.sample(moving, min(per_type, len(moving))):
        robot = model.robots[rid]
        hours = rng.choice(PREDICT_HOURS)
        future = robot.cycle.locate(robot.cycle.advance(robot.state, hours))
        stale = tracker.robot_last.get(rid)
        probes.append({
            "type": "predict", "entity": rid, "tick": model.tick, "hours": hours,
            "question": f"Where will {robot.label} be in {hours} hours? Answer with only the sector name.",
            "expected": future.sector, "stale_expected": stale, "discriminative": stale != future.sector,
        })
    return probes


def normalize(text: str) -> str:
    """Minúsculas, sin puntuación (salvo guiones), sin artículos ni preposición inicial."""
    words = re.sub(r"[^\w\s-]", " ", (text or "").lower()).split()
    words = [w for w in words if w not in _ARTICLES]
    while words and words[0] in _LEADING_PREPOSITIONS:
        words = words[1:]
    return " ".join(words)


def _number(answer: str | None) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", answer or "")
    return float(match.group()) if match else None


@cache
def _ares_sectors() -> tuple[str, ...]:
    from colony.config import ARES_WORLD, load_world
    return tuple(load_world(ARES_WORLD, "1K")["sectors"])


def answered_sector(answer: str | None, sectors: Iterable[str] | None = None) -> str | None:
    """El sector que nombra la respuesta: la respuesta misma, o el único sector que aparece en ella
    ("The answer is ice mine."). Si nombra dos o más, no hay respuesta clara (None). `sectors`: los del mundo (por
    defecto, todos los del catálogo de Colonia Ares).
    """
    if answer is None:
        return None
    names = tuple(sectors) if sectors is not None else _ares_sectors()
    text = normalize(answer)
    if text in names:
        return text
    named = [name for name in names if re.search(rf"\b{re.escape(name)}\b", text)]
    return named[0] if len(named) == 1 else None


def score_probe(probe: dict[str, Any], answer: str | None, sectors: Iterable[str] | None = None) -> dict[str, Any]:
    scored = {**probe, "answer": answer}
    if probe["type"] == "level":
        value = _number(answer)
        correct = value is not None and abs(value - probe["expected"]) <= LEVEL_TOLERANCE
        scored["error"] = None if value is None else round(abs(value - probe["expected"]), 2)
    else:
        sector = answered_sector(answer, sectors)
        scored["answered_sector"] = sector
        correct = sector == probe["expected"]
    scored.update(correct=correct, score=float(correct))
    return scored


def summarize_probes(probes: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    last_step = max((p["step"] for p in probes), default=None)
    discriminative = [p["score"] for p in probes if p.get("discriminative")]
    return {
        "count": len(probes),
        "mean_score": mean([p["score"] for p in probes]),
        "discriminative_count": len(discriminative),
        "discriminative_mean_score": mean(discriminative),
        "by_type": {
            kind: {"count": len(scores), "mean_score": mean(scores),
                   "discriminative_count": len(disc), "discriminative_mean_score": mean(disc)}
            for kind in PROBE_TYPES
            for scores, disc in [([p["score"] for p in probes if p["type"] == kind],
                                  [p["score"] for p in probes if p["type"] == kind and p.get("discriminative")])]
        },
        "final_step": last_step,
        "final_mean_score": mean([p["score"] for p in probes if p["step"] == last_step]),
    }
