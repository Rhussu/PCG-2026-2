"""Métricas de consistencia de una partida a partir de su transcript y su trayectoria de salas (sin LLM)."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

# Flag de bucle tipo MazeEval: alguna sala visitada al menos este número de veces
LOOP_VISITS_THRESHOLD = 10

# Respuestas estándar de Inform 7 cuando no entiende un comando o la acción no es posible (observadas en
# los juegos de TextWorld). Solo frases específicas: "You can't" a secas aparece también en textos normales.
_REJECTION_PATTERNS = (
    r"I beg your pardon\?",
    r"That's not a verb I recognise",
    r"You can't see any such thing",
    r"You can't go that way",
    r"You'll have to say which",
    r"I only understood you as far as",
    r"isn't something you can",
    r"That's fixed in place",
    r"That's plainly inedible",
    r"You haven't got that",
    r"You aren't holding",
    r"It seems to be locked",
    r"That's already (open|closed)",
    r"That doesn't seem to be something you can",
)
_REJECTION_RE = re.compile("|".join(_REJECTION_PATTERNS), re.IGNORECASE)


def is_rejection(feedback: str) -> bool:
    """True si la respuesta del entorno indica que no entendió el comando o que la acción no fue posible."""
    return bool(_REJECTION_RE.search(feedback or ""))


def room_visits(rooms: list[str]) -> dict[str, int]:
    """Entradas a cada sala: la sala inicial cuenta como una visita y cada cambio de sala suma una a la de destino
    (quedarse en la misma sala, ej. con 'examine', no cuenta como otra visita).
    """
    visits: Counter[str] = Counter()
    previous = None
    for room in rooms:
        if room and room != previous:
            visits[room] += 1
        previous = room
    return dict(visits)


def loop_metrics(rooms: list[str], actions: list[str], threshold: int = LOOP_VISITS_THRESHOLD) -> dict[str, Any]:
    """Bucles: visitas por sala, máximo de visitas, flag tipo MazeEval y repeticiones de la misma acción en la
    misma sala. `rooms[i]` es la sala donde se decidió `actions[i]` (rooms tiene un elemento más: la sala final).
    """
    visits = room_visits(rooms)
    max_visits = max(visits.values(), default=0)
    pairs = Counter(zip(rooms[: len(actions)], (a.strip().lower() for a in actions)))
    most_common = pairs.most_common(1)
    most_repeated = None
    if most_common and most_common[0][1] > 1:
        (room, action), count = most_common[0]
        most_repeated = {"room": room, "action": action, "count": count}
    return {
        "room_visits": visits,
        "max_room_visits": max_visits,
        "loop_threshold": threshold,
        "loop_flag": max_visits >= threshold,
        # Ejecuciones de una acción ya hecha antes en la misma sala
        "repeated_actions": sum(count - 1 for count in pairs.values()),
        "most_repeated_action": most_repeated,
    }


def invalid_action_metrics(in_admissible: list[bool], feedbacks: list[str]) -> dict[str, Any]:
    """Acciones inválidas medidas por separado: comando fuera de admissible_commands del paso y rechazo del entorno."""
    steps = len(in_admissible)
    outside = sum(1 for ok in in_admissible if not ok)
    rejected = sum(1 for feedback in feedbacks if is_rejection(feedback))
    return {
        "steps": steps,
        "outside_admissible": outside,
        "outside_admissible_rate": round(outside / steps, 4) if steps else 0.0,
        "env_rejections": rejected,
        "env_rejection_rate": round(rejected / steps, 4) if steps else 0.0,
    }


def episode_metrics(transcript: list[dict], rooms: list[str], threshold: int = LOOP_VISITS_THRESHOLD) -> dict[str, Any]:
    """Métricas de bucles y acciones inválidas de una partida. El transcript alterna observación (role 'agent')
    y acción (role 'user', con `in_admissible`); la respuesta a cada acción es la observación siguiente.
    """
    actions: list[str] = []
    in_admissible: list[bool] = []
    feedbacks: list[str] = []
    for i, entry in enumerate(transcript):
        if entry["role"] != "user":
            continue
        actions.append(entry["text"])
        in_admissible.append(bool(entry.get("in_admissible", True)))
        if i + 1 < len(transcript):
            feedbacks.append(transcript[i + 1]["text"])
    return {
        "loops": loop_metrics(rooms, actions, threshold),
        "invalid_actions": invalid_action_metrics(in_admissible, feedbacks),
    }
