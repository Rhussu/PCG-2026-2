"""Game loop de la colonia: una partida de un agente en `ColonyEnv` (reset, step, run, probe, transcript)."""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from agente.base import BaseAgent, fill_template
from colony.env import ColonyEnv
from colony.probes import PerceptionTracker, generate_probes, score_probe

# Lo que ve cualquier agente; la percepción estructurada solo llega a las memorias que la declaran
# (`reads_perception`), por `agent.perceive()`.
AGENT_INFO_KEYS = ("admissible_commands", "command_notes", "objective", "manual")


def storable_trace(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    """Traza sin el razonamiento del modelo (es lo que más pesa en el JSON); se guarda solo su largo."""
    if trace is None:
        return None
    stored = {key: value for key, value in trace.items() if key != "reasoning"}
    stored["reasoning_chars"] = len(trace.get("reasoning") or "")
    return stored


class ColonyEpisode:
    def __init__(self, agent: BaseAgent, env: ColonyEnv, max_steps: int, probe_every: int = 0,
                 probe_seed: int = 0) -> None:
        self.agent = agent
        self.env = env
        self.max_steps = int(max_steps)
        self.probe_every = int(probe_every)
        self.probe_seed = probe_seed
        self.observation = ""
        self.infos: dict[str, Any] = {}
        self.transcript: list[dict[str, Any]] = []
        self.steps = 0
        self.done = False
        self.tracker = PerceptionTracker()
        self.probes: list[dict[str, Any]] = []

    @property
    def reads_perception(self) -> bool:
        return bool(getattr(self.agent, "reads_perception", False))

    def _perceive(self) -> None:
        """Carga lo que el robot percibe ahora en el rastreador de sondeos y en la memoria que se carga sola."""
        perception = self.infos["perception"]
        self.tracker.observe(perception)
        if self.reads_perception:
            self.agent.perceive(perception)

    def reset(self) -> str:
        self.agent.reset()
        self.observation, self.infos = self.env.reset()
        if hasattr(self.agent, "set_oracle"):
            self.agent.set_oracle(self.env.oracle_rules())
        self.transcript = [{"role": "agent", "text": self.observation, "tick": self.env.model.tick}]
        self.steps = 0
        self.done = False
        self.tracker = PerceptionTracker()
        self.probes = []
        self._perceive()
        return self.observation

    def step(self) -> str:
        if self.done:
            raise RuntimeError("La partida ya terminó.")
        visible = {key: self.infos[key] for key in AGENT_INFO_KEYS}
        action = self.agent.answer(self.observation, visible)
        commands = self.infos["admissible_commands"]
        entry: dict[str, Any] = {"role": "user", "text": action, "tick": self.env.model.tick,
                                 "in_admissible": action in commands or fill_template(action, commands) == action}
        if self.agent.last_trace is not None:
            entry["trace"] = storable_trace(self.agent.last_trace)
        # Lo que la memoria creía al decidir (si sabe decirlo): la visualización lo compara con la verdad
        if hasattr(self.agent, "memory_estimate"):
            entry["estimate"] = self.agent.memory_estimate()
        self.transcript.append(entry)

        self.observation, _, done, self.infos = self.env.step(action)
        self.steps += 1
        self.transcript.append({"role": "agent", "text": self.observation, "tick": self.env.model.tick,
                                "valid": self.infos["valid"], "ticks": self.infos["ticks"]})
        self.done = bool(done) or self.steps >= self.max_steps
        self._perceive()

        if (self.probe_every > 0 and self.agent.supports_probes
                and (self.done or self.steps % self.probe_every == 0)):
            self.probe()
        if self.done:
            self.finish()
        return action

    def finish(self) -> None:
        """Si se acabaron las decisiones antes del plazo, el mundo sigue sin el agente hasta el plazo (después del
        último sondeo, que pregunta por lo que había cuando decidió por última vez).
        """
        if not self.env.done:
            self.env.run_out()

    def probe(self) -> None:
        rng = random.Random(f"{self.probe_seed}:{self.steps}")
        for probe in generate_probes(self.env.model, self.tracker, rng):
            answer = self.agent.answer_probe(probe["question"], self.observation)
            self.probes.append({
                "step": self.steps,
                **score_probe(probe, answer, self.env.model.graph.nodes),
                "trace": storable_trace(getattr(self.agent, "last_probe_trace", None)),
            })

    def run(self, on_step: Callable[[int], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> None:
        self.reset()
        while not self.done:
            if should_stop is not None and should_stop():
                break
            if on_step is not None:
                on_step(self.steps + 1)
            self.step()

    def result(self) -> dict[str, Any]:
        """Resultado de la partida para el JSON: por qué terminó (`time_up`, `delivered`, `max_steps` si se acabaron
        las decisiones, o `incomplete` si se cortó) y cómo le fue (`colony.outcome`).
        """
        if self.env.ran_out:
            status = "max_steps"
        else:
            status = self.env.status or ("max_steps" if self.steps >= self.max_steps else "incomplete")
        return {
            "status": status,
            "steps": self.steps,
            "ticks": self.env.model.tick,
            "horizon": self.env.horizon,
            "invalid_actions": sum(1 for e in self.transcript if e["role"] == "agent" and e.get("valid") is False),
            **self.env.outcome(),
        }
