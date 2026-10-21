import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.llm_base import LLMAgentBase
from agente.prompts import EMPTY_MEMORY

# Puerto cerrado: los agentes se construyen sin depender de un servidor real
OFFLINE = AgentConfig(llm_base_url="http://127.0.0.1:9/v1", embedding_base_url="http://127.0.0.1:9/v1")
COMMANDS = ["go north", "take brass key", "look"]
INFOS = {
    "admissible_commands": COMMANDS,
    "verbs": ["go", "look", "open", "take"],
    "command_templates": ["go north", "look", "open {c}", "take {o}"],
}


class FakeToolModel(FakeMessagesListChatModel):
    """LLM falso que acepta bind_tools y registra los mensajes recibidos."""

    received: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages, *args, **kwargs):
        self.received.append(messages)
        return super().invoke(messages, *args, **kwargs)


def tool_call(command: str, name: str = "execute_action") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": {"command": command}, "id": "call_1"}])


def classic_with_responses(*responses: AIMessage, window: int = 10, mode: str = "admissible") -> ClassicMemoryAgent:
    config = AgentConfig(**{**OFFLINE.__dict__, "classic_history_window": window, "command_mode": mode})
    agent = ClassicMemoryAgent(config=config)
    agent._llm = FakeToolModel(responses=list(responses), received=[])
    return agent


def test_command_comes_from_the_tool_call():
    agent = classic_with_responses(tool_call("take brass key"))
    assert agent.answer("There is a key here.", INFOS) == "take brass key"


def test_other_tool_calls_are_ignored():
    response = AIMessage(
        content="",
        tool_calls=[
            {"name": "otra_herramienta", "args": {"command": "look"}, "id": "call_1"},
            {"name": "execute_action", "args": {"command": "go north"}, "id": "call_2"},
        ],
    )
    assert LLMAgentBase.extract_command(response) == "go north"


def test_without_tool_call_the_text_is_used_without_think_block():
    response = AIMessage(content="<think>maybe north</think>\ntake brass key")
    assert LLMAgentBase.extract_command(response) == "take brass key"


def test_prompt_shows_empty_memory_on_first_turn():
    agent = classic_with_responses(tool_call("look"))
    agent.answer("You are in the attic.", INFOS)
    human = agent._llm.received[0][1].content
    assert f"MEMORY:\n{EMPTY_MEMORY}" in human
    assert "- take brass key" in human


def test_tokens_are_estimated_when_server_reports_no_usage():
    agent = classic_with_responses(AIMessage(content="go north"))
    assert agent.answer("You are in the attic.", INFOS) == "go north"
    metrics = agent.get_metrics()
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["estimated_token_calls"] == 1
    assert metrics["api_calls"] == 1


def test_reported_usage_is_used_as_is():
    usage = {"input_tokens": 120, "output_tokens": 3, "total_tokens": 123}
    agent = classic_with_responses(AIMessage(content="look", usage_metadata=usage))
    agent.answer("You are in the attic.", INFOS)
    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["completion_tokens"]) == (120, 3)
    assert metrics["estimated_token_calls"] == 0


def test_transition_is_recorded_when_the_result_arrives():
    agent = classic_with_responses(AIMessage(content="go north"), AIMessage(content="look"))
    agent.answer("You are in the attic.", INFOS)
    assert agent.history == []
    agent.answer("You are in the kitchen.", INFOS)
    assert agent.history == [
        {"observation": "You are in the attic.", "action": "go north", "result": "You are in the kitchen."}
    ]


def test_memory_context_respects_the_window():
    agent = classic_with_responses(window=2)
    for i in range(1, 4):
        agent.observe(f"room {i}", f"action {i}", f"room {i + 1}")
    context = agent.build_memory_context("room 4")
    assert "room 1" not in context
    assert "[Turn 2] Observation: room 2" in context
    assert "[Turn 3] Action: action 3" in context


def test_reset_discards_pending_transition():
    agent = classic_with_responses(AIMessage(content="go north"), AIMessage(content="look"))
    agent.answer("You are in the attic.", INFOS)
    agent.reset()
    agent.answer("A new game begins.", INFOS)
    assert agent.history == []
    assert agent.current_step == 1


def test_trace_records_the_tool_call_and_usage():
    usage = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
    response = tool_call("Take Brass Key")
    response.content = "<think>the key is here</think>"
    response.usage_metadata = usage
    agent = classic_with_responses(response)
    agent.answer("There is a key here.", INFOS)
    trace = agent.last_trace
    assert trace["step"] == 1
    assert trace["tool_called"] is True
    assert trace["tool_args"] == {"command": "Take Brass Key"}
    assert trace["reasoning"] == "the key is here"
    assert trace["content"] == ""
    assert (trace["proposed_command"], trace["command"], trace["parse_status"]) == (
        "Take Brass Key", "take brass key", "exact"
    )
    assert (trace["prompt_tokens"], trace["completion_tokens"], trace["tokens_estimated"]) == (120, 30, False)
    assert trace["decision_latency_ms"] >= trace["llm_latency_ms"] >= 0


def test_trace_without_tool_call_and_unmatched_command():
    agent = classic_with_responses(AIMessage(content="dance wildly"))
    assert agent.answer("You are in the attic.", INFOS) == "dance wildly"
    trace = agent.last_trace
    assert trace["tool_called"] is False
    assert trace["tool_args"] is None
    assert trace["parse_status"] == "unmatched"
    assert trace["tokens_estimated"] is True


def test_reasoning_field_from_server_is_kept():
    from agente.llm_base import ReasoningChatOpenAI

    llm = ReasoningChatOpenAI(base_url=OFFLINE.llm_base_url, api_key="EMPTY", model="x")
    response = {
        "model": "x",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "", "reasoning": "the fridge is closed"},
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    message = llm._create_chat_result(response).generations[0].message
    assert message.additional_kwargs["reasoning"] == "the fridge is closed"


def test_free_guided_prompt_shows_guide_instead_of_command_list():
    agent = classic_with_responses(tool_call("open fridge"), mode="free_guided")
    agent.answer("You are in a kitchen.", INFOS)
    system, human = (m.content for m in agent._llm.received[0])
    assert "COMMAND GUIDE" in system and "VALID COMMANDS" not in system
    assert "Verbs: go, look, open, take" in human
    assert "- open {c}" in human
    assert "- take brass key" not in human


def test_free_guided_command_goes_as_is():
    agent = classic_with_responses(tool_call('"Open the fridge."'), mode="free_guided")
    assert agent.answer("You are in a kitchen.", INFOS) == "Open the fridge"
    assert agent.last_trace["parse_status"] == "free"


def test_missing_infos_for_the_mode_raise():
    agent = classic_with_responses(tool_call("look"), mode="free_guided")
    with pytest.raises(ValueError, match="command_templates"):
        agent.answer("You are in a kitchen.", {"admissible_commands": COMMANDS, "verbs": ["look"]})
    agent = classic_with_responses(tool_call("look"))
    with pytest.raises(ValueError, match="admissible_commands"):
        agent.answer("You are in a kitchen.", {"admissible_commands": []})


def answer_call(answer: str) -> AIMessage:
    usage = {"input_tokens": 50, "output_tokens": 4, "total_tokens": 54}
    return AIMessage(content="", usage_metadata=usage,
                     tool_calls=[{"name": "answer_question", "args": {"answer": answer}, "id": "call_p"}])


def test_probe_answer_comes_from_answer_question_and_is_counted_apart():
    usage = {"input_tokens": 120, "output_tokens": 3, "total_tokens": 123}
    agent = classic_with_responses(AIMessage(content="go north", usage_metadata=usage), answer_call("kitchen"))
    agent.answer("You are in the attic.", INFOS)
    assert agent.answer_probe("Which room is to the north of the attic?", "You are in the kitchen.") == "kitchen"

    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["api_calls"]) == (120, 1)
    assert (metrics["probe_prompt_tokens"], metrics["probe_completion_tokens"], metrics["probe_calls"]) == (50, 4, 1)
    assert agent.last_probe_trace["tool_called"] is True
    human = agent._llm.received[1][1].content
    assert "QUESTION:\nWhich room is to the north of the attic?" in human


def test_probe_records_the_pending_transition_but_writes_nothing_else():
    agent = classic_with_responses(AIMessage(content="go north"), answer_call("kitchen"), AIMessage(content="look"))
    agent.answer("You are in the attic.", INFOS)
    agent.answer_probe("Where are you?", "You are in the kitchen.")
    # El sondeo cierra la última transición (y la incluye en su memoria), pero no agrega nada propio
    expected = [{"observation": "You are in the attic.", "action": "go north", "result": "You are in the kitchen."}]
    assert agent.history == expected
    assert "You are in the attic." in agent._llm.received[1][1].content
    # El siguiente turno no vuelve a registrar la transición
    agent.answer("You are in the kitchen.", INFOS)
    assert agent.history == expected


def test_probe_without_tool_call_uses_the_text():
    agent = classic_with_responses(AIMessage(content="<think>hmm</think>\nkitchen"))
    assert agent.answer_probe("Where are you?", "You are in the kitchen.") == "kitchen"
    assert agent.last_probe_trace["tool_called"] is False
