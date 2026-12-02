import pytest
from agente.config import AgentConfig
from agente.random_agent import RandomAgent
from experiments.episode import AGENT_INFO_KEYS, Episode

# Compilan o juegan partidas de TextWorld
pytestmark = pytest.mark.textworld

GAME_FILE = "tw/custom_world.z8"


class RecordingAgent(RandomAgent):
    """Agente aleatorio que guarda los infos que recibe en cada paso."""

    def __init__(self) -> None:
        super().__init__(AgentConfig(agent_seed=1, command_mode="admissible"))
        self.received_infos: list[dict] = []

    def answer(self, observation, infos):
        self.received_infos.append(infos)
        return super().answer(observation, infos)


def test_agent_only_sees_whitelisted_infos():
    agent = RecordingAgent()
    episode = Episode(agent, GAME_FILE, max_steps=3)
    try:
        episode.run()
    finally:
        episode.close()

    assert agent.received_infos
    for infos in agent.received_infos:
        assert set(infos) <= set(AGENT_INFO_KEYS)
        assert infos["admissible_commands"]
    # El engine sí tiene los infos completos para el mapa y las métricas
    assert "facts" in episode.infos and "location" in episode.infos


def test_run_stops_at_max_steps_and_records_transcript():
    episode = Episode(RecordingAgent(), GAME_FILE, max_steps=3)
    try:
        episode.run()
    finally:
        episode.close()

    assert episode.done
    assert episode.steps == 3
    # Observación inicial + (acción, observación) por paso
    assert [entry["role"] for entry in episode.transcript] == ["agent"] + ["user", "agent"] * 3
    assert episode.max_score > 0


def test_should_stop_cancels_between_steps():
    episode = Episode(RecordingAgent(), GAME_FILE, max_steps=10)
    try:
        episode.run(should_stop=lambda: episode.steps >= 2)
    finally:
        episode.close()

    assert episode.steps == 2
    assert not episode.done


class ProbedAgent(RecordingAgent):
    """Agente aleatorio que acepta sondeos y responde siempre 'nothing'."""

    supports_probes = True

    def __init__(self) -> None:
        super().__init__()
        self.probe_questions: list[tuple[str, str]] = []

    def answer_probe(self, question, observation):
        self.probe_questions.append((question, observation))
        return "nothing"


def play(agent, max_steps, probe_every):
    episode = Episode(agent, GAME_FILE, max_steps=max_steps, probe_every=probe_every, probe_seed=3)
    try:
        episode.run()
    finally:
        episode.close()
    return episode


def test_probes_every_n_steps_and_at_the_end():
    agent = ProbedAgent()
    episode = play(agent, max_steps=5, probe_every=2)
    assert sorted({p["step"] for p in episode.probes}) == [2, 4, 5]
    # Una pregunta de inventario por corte, y todas puntuadas
    assert sum(p["type"] == "inventory" for p in episode.probes) == 3
    assert all("score" in p for p in episode.probes)
    assert len(agent.probe_questions) == len(episode.probes)
    # Se sondea con la observación actual del corte
    assert agent.probe_questions[-1][1] == episode.observation


def test_agents_without_probe_support_are_not_probed():
    episode = play(RecordingAgent(), max_steps=4, probe_every=2)
    assert episode.probes == []


def test_rooms_and_admissibility_are_recorded_per_step():
    episode = play(RecordingAgent(), max_steps=4, probe_every=0)
    assert len(episode.rooms) == episode.steps + 1
    assert all(episode.rooms)
    actions = [e for e in episode.transcript if e["role"] == "user"]
    # El agente aleatorio siempre elige de la lista
    assert all(e["in_admissible"] for e in actions)


def test_stored_traces_drop_the_reasoning_but_keep_its_length():
    from experiments.episode import storable_trace

    trace = {"command": "go north", "reasoning": "I should explore north.", "tool_called": True}
    assert storable_trace(trace) == {"command": "go north", "tool_called": True, "reasoning_chars": 23}
    assert storable_trace({"command": "look", "reasoning": None})["reasoning_chars"] == 0
    assert storable_trace(None) is None
