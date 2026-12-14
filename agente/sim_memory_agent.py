from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from agente.config import AgentConfig
from agente.llm_base import answer_question, execute_action
from agente.prompts import (
    SIM_DECISION_BLOCK,
    SIM_PROBE_BLOCK,
    SNAPSHOT_DECISION_BLOCK,
    SNAPSHOT_PROBE_BLOCK,
    build_memory_prompt,
)
from agente.tool_loop import ToolLoopAgent
from sim.belief import SimBelief, SnapshotBelief
from sim.tools import QUERY_TOOLS, call_sim_tool


class SimMemoryAgent(ToolLoopAgent):
    """Base de las memorias de la colonia que se cargan solas con lo que el robot percibe (`perceive`, que llama el
    episodio). El LLM ve en MEMORY el resumen de la memoria y, si la memoria las tiene, puede hacerle consultas.
    Solo funcionan en la colonia: el episodio entrega las reglas (`set_oracle`), aunque no todas las usan.
    """

    reads_perception = True
    decision_block = ""
    probe_block = ""

    def __init__(self, name: str, agent_type: str, description: str, config: AgentConfig | None = None) -> None:
        super().__init__(name=name, agent_type=agent_type, description=description, config=config)
        self.rules: dict[str, Any] | None = None
        self.belief: SimBelief | SnapshotBelief | None = None
        self.history: list[dict[str, Any]] = []
        self.sim_rounds = 0
        self.sim_queries = 0
        self.sim_rejected_queries = 0
        self.sim_budget_exhausted = 0
        self.sim_ignored_calls = 0
        self.sim_probe_rounds = 0
        self.sim_probe_queries = 0

    def _new_belief(self) -> SimBelief | SnapshotBelief:
        raise NotImplementedError

    # ------------------------------------------------------------------ entrada desde el episodio

    def set_oracle(self, rules: dict[str, Any]) -> None:
        self.rules = rules
        self.belief = self._new_belief()

    def perceive(self, perception: dict[str, Any]) -> None:
        self._require_belief().ingest(perception)

    def _require_belief(self) -> SimBelief | SnapshotBelief:
        if self.belief is None:
            raise RuntimeError(f"{self.agent_type} necesita el episodio de la colonia (set_oracle): solo juega en la "
                               "colonia.")
        return self.belief

    def memory_estimate(self) -> dict[str, Any]:
        """Lo que la memoria cree del presente (el episodio lo guarda en cada decisión)."""
        return self._require_belief().estimate()

    # ------------------------------------------------------------------ memoria

    def reset_memory(self) -> None:
        self.belief = self._new_belief() if self.rules is not None else None
        self.history.clear()

    def observe(self, observation: str, action: str, result: str) -> None:
        self.history.append({"turn": len(self.history) + 1, "observation": observation, "action": action})

    def _recent_turns(self) -> list[dict[str, Any]]:
        window = self.config.sim_recent_window
        return self.history[-window:] if window > 0 else []

    def build_memory_context(self, observation: str) -> str:
        sections = [self._require_belief().summary()]
        recent = self._recent_turns()
        if recent:
            lines = ["Recent turns (oldest first):"]
            for turn in recent:
                lines.append(f"[Turn {turn['turn']}] Observation: {turn['observation']}")
                lines.append(f"[Turn {turn['turn']}] Action: {turn['action']}")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    # ------------------------------------------------------------------ prompt y herramientas

    @property
    def max_tool_rounds(self) -> int:
        return self.config.sim_max_tool_rounds

    def system_prompt(self) -> str:
        return build_memory_prompt(super().system_prompt(), self.decision_block, self.max_tool_rounds)

    def probe_system_prompt(self) -> str:
        return build_memory_prompt(super().probe_system_prompt(), self.probe_block, self.max_tool_rounds)

    def call_memory_tool(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        belief = self._require_belief()
        if not isinstance(belief, SimBelief):
            return "rejected", f"ERROR: Unknown tool '{name}'."
        return call_sim_tool(belief, name, args)

    def count_call(self, name: str, status: str, probing: bool) -> None:
        if status == "ignored":
            self.sim_ignored_calls += 1
        elif probing:
            self.sim_probe_queries += 1
        else:
            self.sim_queries += 1
            self.sim_rejected_queries += int(status == "rejected")

    def count_rounds(self, rounds: int, exhausted: bool, probing: bool) -> None:
        if probing:
            self.sim_probe_rounds += rounds
        else:
            self.sim_rounds += rounds
            self.sim_budget_exhausted += int(exhausted)

    # ------------------------------------------------------------------ métricas y representación

    def extra_metrics(self) -> dict[str, Any]:
        return {
            "sim_rounds": self.sim_rounds,
            "sim_queries": self.sim_queries,
            "sim_rejected_queries": self.sim_rejected_queries,
            "sim_budget_exhausted": self.sim_budget_exhausted,
            "sim_ignored_calls": self.sim_ignored_calls,
            "sim_probe_rounds": self.sim_probe_rounds,
            "sim_probe_queries": self.sim_probe_queries,
        }

    def get_representation(self) -> dict[str, Any]:
        belief = self.belief
        return {
            "type": self.agent_type,
            "agent_type": self.agent_type,
            "name": self.name,
            "state": None if belief is None else belief.to_dict(),
            "summary": None if belief is None else belief.summary(),
            "stats": {
                "robots_seen": 0 if belief is None else len(belief.robot_seen),
                "modules_seen": 0 if belief is None else len(belief.module_seen),
                "turns": len(self.history),
            },
        }


class SimOracleAgent(SimMemoryAgent):
    """Memoria-simulación con reglas oráculo (el techo del experimento): conoce las reglas verdaderas de la colonia
    y carga automáticamente lo que el robot percibe. El LLM la consulta (`predict`, `next_visit`) y ve en MEMORY la
    estimación del presente, con el margen de cada reserva.
    """

    decision_block = SIM_DECISION_BLOCK
    probe_block = SIM_PROBE_BLOCK

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Memoria-Simulación (reglas oráculo)",
            agent_type="sim_oracle",
            description="Simulación interna con las reglas verdaderas de la colonia, alimentada con lo percibido.",
            config=config,
        )

    def _new_belief(self) -> SimBelief:
        return SimBelief(self.rules)

    def tools(self) -> list[BaseTool]:
        return [execute_action, *QUERY_TOOLS]

    def probe_tools(self) -> list[BaseTool]:
        return [answer_question, *QUERY_TOOLS]


class SimSnapshotAgent(SimMemoryAgent):
    """Control sin proyección: la misma memoria automática que `sim_oracle`, pero sin reglas ni consultas. Muestra lo
    último que se vio de cada robot y reserva y hace cuánto. Aproxima a una memoria-grafo con marcas de tiempo y
    permite atribuir la ventaja del oráculo a la proyección.
    """

    decision_block = SNAPSHOT_DECISION_BLOCK
    probe_block = SNAPSHOT_PROBE_BLOCK

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Memoria Instantánea (sin proyección)",
            agent_type="sim_snapshot",
            description="Lo último percibido de cada robot y reserva, con su antigüedad; sin reglas ni proyección.",
            config=config,
        )

    def _new_belief(self) -> SnapshotBelief:
        # No usa las reglas; solo el mapa, si el manual lo trae
        return SnapshotBelief(self.rules["graph"] if self.rules.get("known_map") else None)

    @property
    def max_tool_rounds(self) -> int:
        return 1  # Sin consultas: la única herramienta es la final

    def tools(self) -> list[BaseTool]:
        return [execute_action]

    def probe_tools(self) -> list[BaseTool]:
        return [answer_question]
