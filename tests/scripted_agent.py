"""Agente de prueba: sigue una lista de comandos y lleva la memoria que se le pida. Usa todo lo que `ColonyEpisode` le
ofrece a un agente: las reglas (`set_oracle`), la percepción (`perceive`), la estimación y los sondeos."""
from agente.base import BaseAgent


class ScriptedAgent(BaseAgent):
    supports_probes = True
    reads_perception = True

    def __init__(self, commands, new_belief, probe_answer="unknown"):
        super().__init__("guion", "scripted", "Sigue una lista de comandos.")
        self.commands, self.new_belief, self.probe_answer = list(commands), new_belief, probe_answer
        self.belief = None
        self.seen = []  # (observación, infos) de cada decisión

    def set_oracle(self, rules):
        self.belief = self.new_belief(rules)

    def perceive(self, perception):
        self.belief.ingest(perception)

    def memory_estimate(self):
        return self.belief.estimate()

    def answer(self, observation, infos):
        self.seen.append((observation, infos))
        command = self.commands[len(self.seen) - 1]
        self.last_trace = {"command": command, "reasoning": "porque sí"}
        return command

    def answer_probe(self, question, observation):
        return self.probe_answer

    def reset(self):
        self.seen = []

    def get_metrics(self):
        return {}

    def get_representation(self):
        return {"type": "scripted", "stats": {"turns": len(self.seen)}}
