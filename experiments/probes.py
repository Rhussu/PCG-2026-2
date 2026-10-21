"""Sondeos de memoria: preguntas generadas desde los facts de TextWorld, solo sobre lo que el agente percibió,
y su puntuación determinista (sin LLM juez).
"""
from __future__ import annotations

import random
import re
from typing import Any

# Preguntas por tipo en cada corte (el inventario se pregunta una sola vez)
PROBES_PER_TYPE = 3
# Tipos de variable de TextWorld que son cosas ubicables (contenedor, soporte, llave, objeto, comida, cosa fija)
LOCATABLE_TYPES = {"c", "s", "k", "o", "f", "t"}
# Predicado de dirección: north_of(A, B) = "A está al norte de B"
DIRECTION_PREDICATES = {"north_of": "north", "south_of": "south", "east_of": "east", "west_of": "west"}
NOTHING_ANSWERS = {"", "nothing", "none", "no items", "empty", "nothing at all"}

_ARTICLES = {"a", "an", "the", "some"}
_LEADING_PREPOSITIONS = {"in", "on", "inside", "at", "into", "onto", "to"}


def _args(fact) -> list[tuple[str, str]]:
    return [(v.name, v.type) for v in fact.arguments]


def player_room(facts: list) -> str:
    """Sala donde está el jugador según los facts (at(P, sala))."""
    for fact in facts:
        args = _args(fact)
        if fact.name == "at" and args[0][1] == "P":
            return args[1][0]
    return ""


def entity_names(facts: list) -> set[str]:
    """Nombres de las salas y cosas del juego (sin el jugador ni el inventario)."""
    return {name for fact in facts for name, kind in _args(fact) if kind not in {"P", "I"}}


class PerceptionTracker:
    """Registra lo que el agente percibió: nombres que aparecieron en sus observaciones y conexiones que cruzó."""

    def __init__(self) -> None:
        self.seen: set[str] = set()
        # (sala de origen, dirección, sala de destino)
        self.crossed: set[tuple[str, str, str]] = set()

    def observe(self, observation: str, facts: list) -> None:
        for name in entity_names(facts):
            if re.search(rf"\b{re.escape(name)}\b", observation, re.IGNORECASE):
                self.seen.add(name)

    def move(self, room_before: str, action: str, room_after: str) -> None:
        command = action.strip().lower()
        if command.startswith("go ") and room_before and room_after and room_before != room_after:
            self.crossed.add((room_before, command[3:].strip(), room_after))


def generate_probes(facts: list, tracker: PerceptionTracker, rng: random.Random,
                    per_type: int = PROBES_PER_TYPE) -> list[dict[str, Any]]:
    """Preguntas de un corte: hasta `per_type` de ubicación y de dirección (elegidas al azar entre las elegibles)
    y una de inventario. La respuesta esperada sale de los facts actuales.
    """
    locations: dict[str, str] = {}
    carried: list[str] = []
    neighbours: dict[tuple[str, str], str] = {}
    for fact in facts:
        args = _args(fact)
        if fact.name in {"at", "on", "in"} and args[0][1] in LOCATABLE_TYPES:
            if args[1][1] == "I":
                carried.append(args[0][0])
            else:
                locations[args[0][0]] = args[1][0]
        elif fact.name in DIRECTION_PREDICATES:
            neighbours[(args[1][0], DIRECTION_PREDICATES[fact.name])] = args[0][0]

    where = sorted(obj for obj in locations if obj in tracker.seen)
    directions = sorted({(origin, d) for origin, d, _ in tracker.crossed if (origin, d) in neighbours})

    probes = [
        {
            "type": "where_is",
            "question": f"Where is the {obj} right now? Answer with only the name of the room, container or "
                        "supporter where it is.",
            "expected": locations[obj],
        }
        for obj in rng.sample(where, min(per_type, len(where)))
    ]
    probes += [
        {
            "type": "direction",
            "question": f"Which room is to the {direction} of the {origin}? Answer with only the room name.",
            "expected": neighbours[(origin, direction)],
        }
        for origin, direction in rng.sample(directions, min(per_type, len(directions)))
    ]
    probes.append({
        "type": "inventory",
        "question": "What are you carrying right now? Answer with only the item names separated by commas, "
                    "or 'nothing'.",
        "expected": sorted(carried),
    })
    return probes


def normalize(text: str) -> str:
    """Minúsculas, sin puntuación (salvo guiones), sin artículos ni preposición inicial."""
    words = re.sub(r"[^\w\s-]", " ", (text or "").lower()).split()
    words = [w for w in words if w not in _ARTICLES]
    while words and words[0] in _LEADING_PREPOSITIONS:
        words = words[1:]
    return " ".join(words)


def _items(answer: str) -> set[str]:
    if normalize(answer) in NOTHING_ANSWERS:
        return set()
    parts = re.split(r",|\band\b", (answer or "").lower())
    return {normalize(part) for part in parts} - {""}


def score_probe(probe: dict[str, Any], answer: str | None) -> dict[str, Any]:
    """Puntúa una respuesta: coincidencia exacta normalizada para lugares y salas; precisión/recall/F1 por
    conjunto para el inventario (sin nada esperado ni respondido = 1). Sin respuesta = 0.
    """
    scored = {**probe, "answer": answer}
    if probe["type"] == "inventory":
        expected = {normalize(item) for item in probe["expected"]}
        given = _items(answer or "")
        hits = len(expected & given)
        precision = hits / len(given) if given else float(not expected)
        recall = hits / len(expected) if expected else float(not given)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if answer is None:
            precision = recall = f1 = 0.0
        scored.update(precision=round(precision, 4), recall=round(recall, 4), score=round(f1, 4))
    else:
        correct = answer is not None and normalize(answer) == normalize(probe["expected"])
        scored.update(correct=correct, score=float(correct))
    return scored


def summarize_probes(probes: list[dict[str, Any]]) -> dict[str, Any]:
    """Puntaje medio por tipo y total, y el del último corte (sondeo final)."""
    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    by_type = {
        kind: {"count": len(scores), "mean_score": mean(scores)}
        for kind in ("where_is", "direction", "inventory")
        for scores in [[p["score"] for p in probes if p["type"] == kind]]
    }
    last_step = max((p["step"] for p in probes), default=None)
    return {
        "count": len(probes),
        "mean_score": mean([p["score"] for p in probes]),
        "by_type": by_type,
        "final_step": last_step,
        "final_mean_score": mean([p["score"] for p in probes if p["step"] == last_step]),
    }
