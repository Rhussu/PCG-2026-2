"""Game loop único: una partida de un agente en TextWorld, usada por el engine y por la GUI."""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from textworld import EnvInfos
import textworld.gym

from agente.base import BaseAgent
from controllers.graph_controller import GraphController
from experiments.probes import PerceptionTracker, generate_probes, player_room, score_probe

# Infos que recibe el agente. El resto (facts, location, description, inventory...) solo lo usan el mapa
# y las métricas: mirar la sala o el inventario le cuesta un paso ('look', 'inventory'), y los facts
# romperían la libertad epistémica.
AGENT_INFO_KEYS = ("admissible_commands", "verbs", "command_templates", "objective")

# Infos que se le piden al entorno: las del agente más las del mapa, las métricas y el resultado
ENV_INFOS = EnvInfos(
    admissible_commands=True,
    verbs=True,
    command_templates=True,
    objective=True,
    location=True,
    facts=True,
    won=True,
    lost=True,
    score=True,
    max_score=True,
)


def clean_observation(obs: str) -> str:
    """Limpia el texto de observación removiendo líneas de cabecera con puntaje/turnos."""
    lines = obs.split("\n")
    cleaned = [l for l in lines if not (">" in l and "/" in l and l.strip().startswith(">"))]
    return "\n".join(cleaned).strip()


def storable_trace(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    """Traza sin el razonamiento del modelo (es lo que más pesa en el JSON); se guarda solo su largo."""
    if trace is None:
        return None
    stored = {key: value for key, value in trace.items() if key != "reasoning"}
    stored["reasoning_chars"] = len(trace.get("reasoning") or "")
    return stored


def agent_infos(infos: dict[str, Any]) -> dict[str, Any]:
    """Filtra los infos del entorno y deja solo los que el agente puede ver."""
    return {key: infos[key] for key in AGENT_INFO_KEYS if key in infos}


class Episode:
    """Una partida de un agente en un juego compilado. El engine la juega completa con `run()`
    y la GUI avanza de a un paso con `step()`. Con `probe_every` > 0 sondea la memoria del agente cada
    esos pasos y al terminar (solo si el agente responde sondeos).
    """

    def __init__(
        self,
        agent: BaseAgent,
        game_file: str,
        max_steps: int,
        graph_controller: GraphController | None = None,
        probe_every: int = 0,
        probe_seed: int = 0,
    ) -> None:
        self.agent = agent
        self.game_file = game_file
        self.max_steps = int(max_steps)
        self.graph = graph_controller or GraphController()
        env_id = textworld.gym.register_game(game_file, max_episode_steps=self.max_steps, request_infos=ENV_INFOS)
        self.env = textworld.gym.make(env_id)

        self.observation: str = ""
        self.infos: dict[str, Any] = {}
        self.transcript: list[dict[str, Any]] = []
        self.steps: int = 0
        self.done: bool = False

        self.probe_every = int(probe_every)
        self.probe_seed = probe_seed
        # Sala del jugador antes de cada acción y al final (según los facts): len = pasos + 1
        self.rooms: list[str] = []
        self.perception = PerceptionTracker()
        self.probes: list[dict[str, Any]] = []

    def reset(self) -> str:
        """Reinicia el agente, el mapa y el entorno. Retorna la observación inicial."""
        self.agent.reset()
        self.graph.reset()
        obs, self.infos = self.env.reset()
        self.observation = clean_observation(obs)
        self.graph.update_map(self.infos)
        self.transcript = [{"role": "agent", "text": self.observation}]
        self.steps = 0
        self.done = False
        self.rooms = [player_room(self.infos["facts"])]
        self.perception = PerceptionTracker()
        self.perception.observe(self.observation, self.infos["facts"])
        self.probes = []
        return self.observation

    def step(self) -> str:
        """El agente decide una acción y el entorno la ejecuta. Retorna la acción."""
        if self.done:
            raise RuntimeError("La partida ya terminó.")

        action = self.agent.answer(self.observation, agent_infos(self.infos))
        # Se mide en ambos modos de comandos (en free_guided el agente no ve la lista)
        in_admissible = action in self.infos.get("admissible_commands", [])
        entry: dict[str, Any] = {"role": "user", "text": action, "in_admissible": in_admissible}
        if self.agent.last_trace is not None:
            entry["trace"] = storable_trace(self.agent.last_trace)
        self.transcript.append(entry)

        obs, _, done, self.infos = self.env.step(action)
        # El paso cuenta recién cuando el entorno lo ejecutó (una excepción antes no lo suma)
        self.steps += 1
        self.observation = clean_observation(obs)
        self.transcript.append({"role": "agent", "text": self.observation})
        self.graph.update_map(self.infos)
        self.done = bool(done) or self.steps >= self.max_steps

        room = player_room(self.infos["facts"])
        self.perception.observe(self.observation, self.infos["facts"])
        self.perception.move(self.rooms[-1], action, room)
        self.rooms.append(room)

        if self.probe_every > 0 and self.agent.supports_probes and (self.done or self.steps % self.probe_every == 0):
            self.probe()
        return action

    def probe(self) -> None:
        """Corte de sondeo: genera preguntas sobre lo que el agente percibió, se las hace y las puntúa."""
        rng = random.Random(f"{self.probe_seed}:{self.steps}")
        for probe in generate_probes(self.infos["facts"], self.perception, rng):
            answer = self.agent.answer_probe(probe["question"], self.observation)
            self.probes.append({
                "step": self.steps,
                **score_probe(probe, answer),
                "trace": storable_trace(getattr(self.agent, "last_probe_trace", None)),
            })

    def run(
        self,
        on_step: Callable[[int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """Juega la partida completa. `on_step` recibe el número del paso antes de jugarlo;
        `should_stop` permite cortarla (cancelación) entre pasos.
        """
        self.reset()
        while not self.done:
            if should_stop is not None and should_stop():
                break
            if on_step is not None:
                on_step(self.steps + 1)
            self.step()

    @property
    def won(self) -> bool:
        return bool(self.infos.get("won", False))

    @property
    def lost(self) -> bool:
        return bool(self.infos.get("lost", False))

    @property
    def score(self) -> int:
        return int(self.infos.get("score", 0))

    @property
    def max_score(self) -> int:
        return int(self.infos.get("max_score", 0))

    def close(self) -> None:
        self.env.close()
