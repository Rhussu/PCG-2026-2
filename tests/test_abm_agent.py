from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from abm.model import ABMModel
from abm.tools import QUERY_TOOLS, WRITE_TOOLS, call_tool
from agente.abm_memory_agent import ABMMemoryAgent
from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.factory import create_agent
from agente.prompts import EMPTY_MEMORY, PROBE_SYSTEM_PROMPT
from experiments.engine import metrics_delta
from experiments.episode import storable_trace
from experiments.stats import ABM_METRICS, abm_metrics

OFFLINE = AgentConfig(llm_base_url="http://127.0.0.1:9/v1", embedding_base_url="http://127.0.0.1:9/v1")
COMMANDS = ["go north", "take brass key", "look"]
INFOS = {"admissible_commands": COMMANDS, "verbs": ["go"], "command_templates": ["go north"]}
WRITE_NAMES = {t.name for t in WRITE_TOOLS}
QUERY_NAMES = {t.name for t in QUERY_TOOLS}


class FakeToolModel(FakeMessagesListChatModel):
    """LLM falso que registra los mensajes de cada llamada y las herramientas que se le ofrecieron."""

    received: list = []
    offered: list = []

    def bind_tools(self, tools, **kwargs):
        self.offered.append({t.name for t in tools})
        return self

    def invoke(self, messages, *args, **kwargs):
        self.received.append(list(messages))
        return super().invoke(messages, *args, **kwargs)


def calls(*pairs, **kwargs) -> AIMessage:
    """Respuesta con esas llamadas: pares (herramienta, argumentos)."""
    return AIMessage(
        content=kwargs.get("content", ""),
        tool_calls=[{"name": n, "args": a, "id": f"call_{i}"} for i, (n, a) in enumerate(pairs)],
        additional_kwargs=kwargs.get("additional_kwargs", {}),
    )


def act(command: str = "go north") -> tuple[str, dict]:
    return ("execute_action", {"command": command})


def agent_with(*responses: AIMessage, rounds: int = 4, recent: int = 3, mode: str = "admissible") -> ABMMemoryAgent:
    config = AgentConfig(**{**OFFLINE.__dict__, "abm_max_tool_rounds": rounds, "abm_recent_window": recent,
                            "command_mode": mode})
    agent = ABMMemoryAgent(config=config)
    agent._llm = FakeToolModel(responses=list(responses), received=[], offered=[])
    return agent


def test_factory_creates_the_agent():
    assert isinstance(create_agent("abm_memory", OFFLINE), ABMMemoryAgent)


def test_tool_schemas_are_valid_for_the_llm():
    schemas = {convert_to_openai_tool(t)["function"]["name"]: convert_to_openai_tool(t)["function"]
               for t in (*WRITE_TOOLS, *QUERY_TOOLS)}
    assert schemas["move_player"]["parameters"]["required"] == ["room"]
    assert set(schemas["place_object"]["parameters"]["properties"]) == {"name", "location", "kind"}
    assert "required" not in schemas["lookup"]["parameters"]
    assert len(schemas) == 6


# ---------- Bucle de rondas ----------

def test_action_alone_takes_one_round():
    agent = agent_with(calls(act("look")))
    assert agent.answer("obs", INFOS) == "look"
    assert agent.last_trace["rounds"] == 1
    assert agent.last_trace["budget_exhausted"] is False
    assert agent.last_trace["tool_called"] is True
    assert agent.last_trace["abm_calls"] == []


def test_writes_in_the_same_response_as_the_action_are_applied():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"}), act("look")))
    assert agent.answer("obs", INFOS) == "look"
    assert agent.model.to_dict()["player_room"] == "Kitchen"
    assert agent.last_trace["rounds"] == 1
    assert agent.last_trace["abm_calls"][0]["status"] == "ok"


def test_results_go_back_to_the_llm_before_acting():
    agent = agent_with(
        calls(("move_player", {"room": "Kitchen"}), ("lookup", {"name": "key"})),
        calls(act("look")),
    )
    assert agent.answer("obs", INFOS) == "look"
    second_call = agent._llm.received[1]
    results = [m for m in second_call if isinstance(m, ToolMessage)]
    assert [m.content for m in results] == ["OK: You are in Kitchen.", "unknown"]
    assert [m.tool_call_id for m in results] == ["call_0", "call_1"]
    assert agent.last_trace["rounds"] == 2


def test_rejected_write_explains_and_changes_nothing():
    agent = agent_with(
        calls(("move_player", {"room": "Kitchen"}), ("set_exit", {"room": "Attic", "direction": "north"})),
        calls(act("look")),
    )
    agent.answer("obs", INFOS)
    result = agent._llm.received[1][-1]
    assert result.content.startswith("ERROR: Unknown room 'Attic'")
    assert agent.model.stats()["rooms"] == 1
    assert agent.last_trace["abm_calls"][1]["status"] == "rejected"
    metrics = agent.get_metrics()
    assert (metrics["abm_writes"], metrics["abm_rejected_writes"]) == (2, 1)


def test_last_round_only_offers_the_action():
    agent = agent_with(
        calls(("lookup", {"name": "a"})), calls(("lookup", {"name": "b"})), calls(act("look")), rounds=3
    )
    assert agent.answer("obs", INFOS) == "look"
    offered = agent._llm.offered
    assert len(offered) == 3
    assert "lookup" in offered[0] and "lookup" in offered[1]
    assert offered[2] == {"execute_action"}
    assert agent.last_trace["rounds"] == 3
    assert agent.last_trace["budget_exhausted"] is True
    assert agent.get_metrics()["abm_budget_exhausted"] == 1


def test_write_in_the_last_round_is_not_applied_and_counts_as_no_action():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"})), rounds=1)
    command = agent.answer("obs", INFOS)
    assert agent.model.stats()["rooms"] == 0
    assert agent.last_trace["tool_called"] is False
    assert agent.last_trace["abm_calls"][0]["status"] == "ignored"
    assert command == ""
    assert agent.get_metrics()["abm_ignored_calls"] == 1


def test_calls_after_the_action_are_discarded():
    agent = agent_with(calls(act("look"), ("move_player", {"room": "Kitchen"}), act("go north")))
    assert agent.answer("obs", INFOS) == "look"
    assert agent.model.stats()["rooms"] == 0
    assert [c["status"] for c in agent.last_trace["abm_calls"]] == ["ignored", "ignored"]


def test_without_tool_calls_the_text_goes_as_is_without_retries():
    agent = agent_with(AIMessage(content="<think>hm</think>take brass key"))
    assert agent.answer("obs", INFOS) == "take brass key"
    assert len(agent._llm.received) == 1
    assert agent.last_trace["tool_called"] is False


def test_tool_unknown_to_the_agent_gets_an_error_and_the_loop_goes_on():
    agent = agent_with(calls(("teleport", {"room": "Kitchen"})), calls(act("look")))
    assert agent.answer("obs", INFOS) == "look"
    assert "not available" in agent._llm.received[1][-1].content


def test_tokens_and_reasoning_add_up_over_the_rounds():
    first = calls(("lookup", {"name": "a"}), additional_kwargs={"reasoning": "first"})
    first.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    second = calls(act("look"), content="<think>second</think>")
    second.usage_metadata = {"input_tokens": 150, "output_tokens": 5, "total_tokens": 155}
    agent = agent_with(first, second)
    agent.answer("obs", INFOS)

    trace = agent.last_trace
    assert (trace["prompt_tokens"], trace["completion_tokens"]) == (250, 15)
    assert trace["reasoning"] == "first\n\nsecond"
    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["api_calls"], metrics["abm_rounds"]) == (250, 1, 2)


def test_reasoning_does_not_go_back_to_the_model():
    first = calls(("lookup", {"name": "a"}), content="<think>secret</think>visible")
    agent = agent_with(first, calls(act("look")))
    agent.answer("obs", INFOS)
    echoed = [m for m in agent._llm.received[1] if isinstance(m, AIMessage)]
    assert [m.content for m in echoed] == ["visible"]


def test_stored_trace_keeps_the_calls_and_drops_the_reasoning():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"}), act("look"), additional_kwargs={"reasoning": "abc"}))
    agent.answer("obs", INFOS)
    stored = storable_trace(agent.last_trace)
    assert "reasoning" not in stored and stored["reasoning_chars"] == 3
    assert stored["abm_calls"][0]["result"] == "OK: You are in Kitchen."


# ---------- Memoria ----------

def test_first_turn_shows_empty_memory():
    agent = agent_with(calls(act()))
    agent.answer("start", INFOS)
    assert f"MEMORY:\n{EMPTY_MEMORY}" in agent._llm.received[0][1].content


def test_memory_shows_the_summary_and_the_recent_window():
    responses = [calls(("move_player", {"room": "Kitchen"}), ("set_goal", {"text": "find it"}), act())]
    responses += [calls(act()) for _ in range(4)]
    agent = agent_with(*responses, recent=3)
    for step in range(5):
        agent.answer(f"obs{step}", INFOS)

    memory = agent._llm.received[-1][1].content
    assert "Goal: find it" in memory and "Current room: Kitchen" in memory
    assert "Recent turns (oldest first):" in memory
    assert "[Turn 2] Observation: obs1" in memory and "[Turn 4] Observation: obs3" in memory
    assert "obs0" not in memory


def test_the_model_only_changes_with_the_llm_writes():
    # Sin efectos automáticos: ni execute_action ni la observación siguiente tocan el modelo
    agent = agent_with(calls(act("go north")), calls(act("look")))
    agent.answer("-= Kitchen =-", INFOS)
    agent.answer("-= Attic =-", INFOS)
    assert agent.model.stats()["rooms"] == 0
    assert agent.model.summary() == ""


def test_reset_clears_the_map_and_the_history():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"}), act()), calls(act()))
    agent.answer("one", INFOS)
    agent.answer("two", INFOS)
    agent.reset()
    assert agent.model.stats()["rooms"] == 0
    assert agent.build_memory_context("x") == ""


def test_representation_is_serializable_and_has_a_light_summary():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"}), act()))
    agent.answer("obs", INFOS)
    assert agent.get_representation()["state"]["player_room"] == "Kitchen"
    assert agent.get_representation_summary()["stats"]["rooms"] == 1


# ---------- Prompt ----------

def test_prompt_is_the_common_one_plus_a_descriptive_block():
    classic = ClassicMemoryAgent(config=OFFLINE)
    agent = agent_with(calls(act()), rounds=4)
    assert agent.system_prompt().startswith(classic.system_prompt())
    block = agent.system_prompt()[len(classic.system_prompt()):]
    assert "up to 3 rounds" in block
    assert all(t.name in block for t in (*WRITE_TOOLS, *QUERY_TOOLS))
    assert agent.probe_system_prompt().startswith(PROBE_SYSTEM_PROMPT)


def test_other_agents_keep_a_single_call_and_their_prompt():
    agent = ClassicMemoryAgent(config=OFFLINE)
    agent._llm = FakeToolModel(responses=[calls(act("look"))], received=[], offered=[])
    agent.answer("obs", INFOS)
    assert len(agent._llm.received) == 1
    assert agent._llm.offered == [{"execute_action"}]
    assert "YOUR MEMORY SYSTEM" not in agent._llm.received[0][0].content
    assert "abm_calls" not in agent.last_trace and "rounds" not in agent.last_trace
    assert not any(key.startswith("abm_") for key in agent.get_metrics())


# ---------- Sondeos ----------

def answer(text: str) -> tuple[str, dict]:
    return ("answer_question", {"answer": text})


def test_probe_offers_only_queries_and_the_answer():
    agent = agent_with(calls(answer("kitchen")))
    assert agent.answer_probe("where?", "obs") == "kitchen"
    assert agent._llm.offered[0] == QUERY_NAMES | {"answer_question"}
    assert agent.last_probe_trace["rounds"] == 1


def test_probe_can_query_the_map_before_answering():
    agent = agent_with(
        calls(("move_player", {"room": "Kitchen"}), ("place_object", {"name": "key", "location": "Kitchen"}), act()),
        calls(("lookup", {"name": "key"})),
        calls(answer("Kitchen")),
    )
    agent.answer("obs", INFOS)
    assert agent.answer_probe("where is the key?", "obs") == "Kitchen"
    assert agent._llm.received[2][-1].content == "key -> Kitchen"
    assert agent.last_probe_trace["abm_calls"][0]["status"] == "query"
    metrics = agent.get_metrics()
    assert (metrics["abm_probe_rounds"], metrics["abm_probe_queries"], metrics["abm_queries"]) == (2, 1, 0)
    assert (metrics["probe_calls"], metrics["api_calls"]) == (1, 1)


def test_probe_never_writes_even_if_the_llm_tries():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"})), calls(answer("unknown")))
    assert agent.answer_probe("where?", "obs") == "unknown"
    assert agent.model.stats()["rooms"] == 0
    assert "not available" in agent._llm.received[1][-1].content
    assert agent.get_metrics()["abm_writes"] == 0


def test_probe_counts_tokens_apart():
    first = calls(("lookup", {"name": "a"}))
    first.usage_metadata = {"input_tokens": 40, "output_tokens": 2, "total_tokens": 42}
    second = calls(answer("x"))
    second.usage_metadata = {"input_tokens": 60, "output_tokens": 3, "total_tokens": 63}
    agent = agent_with(first, second)
    agent.answer_probe("q", "obs")
    metrics = agent.get_metrics()
    assert (metrics["probe_prompt_tokens"], metrics["probe_completion_tokens"]) == (100, 5)
    assert metrics["prompt_tokens"] == 0


# ---------- Herramientas ----------

def test_call_tool_marks_writes_and_queries():
    model = ABMModel()
    assert call_tool(model, "move_player", {"room": "Kitchen"}) == ("ok", "OK: You are in Kitchen.")
    assert call_tool(model, "lookup", {"name": "key"}) == ("query", "unknown")
    status, text = call_tool(model, "move_player", {"room": "Attic"})
    assert status == "rejected" and text.startswith("ERROR: You are in Kitchen")


def test_call_tool_ignores_empty_optional_arguments():
    model = ABMModel()
    assert call_tool(model, "move_player", {"room": "Kitchen", "direction": ""})[0] == "ok"
    assert call_tool(model, "set_exit", {"room": "Kitchen", "direction": "north", "target": None})[0] == "ok"
    assert model.stats()["unexplored_exits"] == 1


def test_call_tool_survives_wrong_arguments():
    model = ABMModel()
    for args in ({}, {"place": "Kitchen"}, {"room": ""}):
        status, text = call_tool(model, "move_player", args)
        assert status == "rejected" and "room, direction" in text
    assert call_tool(model, "teleport", {})[0] == "rejected"


def test_call_tool_does_not_expose_other_methods():
    model = ABMModel()
    for name in ("summary", "to_dict", "_add_room", "graph", "_remove_exit"):
        assert call_tool(model, name, {})[0] == "rejected"


# ---------- Métricas ----------

def test_metrics_are_subtracted_per_game():
    agent = agent_with(calls(("move_player", {"room": "Kitchen"}), act()), calls(("lookup", {"name": "a"})), calls(act()))
    agent.answer("one", INFOS)
    before = agent.get_metrics()
    agent.answer("two", INFOS)
    delta = metrics_delta(before, agent.get_metrics())
    assert (delta["abm_writes"], delta["abm_queries"], delta["abm_rounds"], delta["api_calls"]) == (0, 1, 2, 1)


def test_stats_are_per_decision_and_not_applicable_to_other_agents():
    agent = {"abm_rounds": 6, "abm_writes": 4, "abm_rejected_writes": 1, "abm_queries": 2, "abm_budget_exhausted": 1}
    values = abm_metrics(agent, 2)
    assert values["abm_rounds_per_decision"] == 3
    assert values["abm_rejected_write_rate"] == 0.25
    assert values["abm_budget_exhausted_rate"] == 0.5
    assert abm_metrics({}, 2) == dict.fromkeys(ABM_METRICS)


def test_turn_message_structure_is_the_common_one():
    agent = agent_with(calls(act()))
    agent.answer("obs", INFOS)
    system, human = agent._llm.received[0]
    assert isinstance(system, SystemMessage) and isinstance(human, HumanMessage)
    assert "CURRENT OBSERVATION:\nobs" in human.content and "VALID COMMANDS:" in human.content
