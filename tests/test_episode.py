from agente.config import AgentConfig
from agente.random_agent import RandomAgent
from experiments.episode import AGENT_INFO_KEYS, Episode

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
