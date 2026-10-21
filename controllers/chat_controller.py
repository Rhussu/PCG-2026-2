from dataclasses import dataclass
from PySide6.QtCore import QObject, Signal

from agente.factory import create_agent
from experiments.episode import Episode


@dataclass(slots=True)
class ChatMessage:
    role: str
    text: str


class ChatController(QObject):
    state_changed = Signal()

    def __init__(
        self,
        graph_controller,
        game_file: str | None = None,
        max_episode_steps: int = 50,
        agent_type: str = "random",
        agent_config: dict | None = None,
    ) -> None:
        super().__init__()
        self._is_online = True
        self._messages: list[ChatMessage] = []
        self.graph_controller = graph_controller
        self.episode: Episode | None = None

        self.set_agent(agent_type, agent_config)

        if game_file:
            self.start_game(game_file, max_episode_steps=max_episode_steps)

    def set_agent(self, agent_type: str = "random", agent_config: dict | None = None) -> None:
        """Configura el agente activo para las partidas interactivas."""
        self.agente = create_agent(agent_type, agent_config)
        self._model_name = self.agente.name
        self.state_changed.emit()

    def get_agent_representation(self) -> dict:
        """Retorna la representación interna del agente actualmente configurado."""
        if hasattr(self, "agente") and self.agente is not None:
            try:
                return self.agente.get_representation()
            except Exception:
                pass
        return {
            "type": "none",
            "agent_type": "none",
            "name": "Sin Agente",
            "title": "Sin Memoria",
            "description": "No hay un agente activo en la sesión.",
            "data": None,
        }

    @property
    def is_game_active(self) -> bool:
        return self.episode is not None

    def start_game(
        self,
        game_file: str,
        max_episode_steps: int = 50,
        agent_type: str | None = None,
        agent_config: dict | None = None,
    ) -> None:
        if agent_type is not None:
            self.set_agent(agent_type, agent_config)

        if self.episode is not None:
            self.episode.close()

        self.episode = Episode(self.agente, game_file, max_episode_steps, self.graph_controller)
        self.reset_conversation()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_online(self) -> bool:
        return self._is_online

    @property
    def messages(self) -> list[ChatMessage]:
        return list(self._messages)

    def reset_conversation(self) -> None:
        self._messages.clear()
        if self.episode is None:
            self.agente.reset()
            self.state_changed.emit()
            return

        observation = self.episode.reset()
        self._messages.append(ChatMessage(role="agent", text=observation))
        self.state_changed.emit()

    def add_game_message(self, text: str) -> None:
        self._messages.append(ChatMessage(role="agent", text=text))
        self.state_changed.emit()
        
    def add_action_message(self, text: str) -> None:
        self._messages.append(ChatMessage(role="user", text=text))
        self.state_changed.emit()

    def next_step(self) -> None:
        if self.episode is None:
            self.add_game_message("No hay un entorno activo. Inicia uno desde el panel de configuración.")
            return

        if self.episode.done:
            self.add_game_message("El juego ya terminó.")
            return

        action = self.episode.step()
        self.add_action_message(action)
        self.add_game_message(self.episode.observation)
