import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.llm_base import LLMAgentBase
from agente.prompts import EMPTY_MEMORY

# Puerto cerrado: los agentes se construyen sin depender de un servidor real
OFFLINE = AgentConfig(llm_base_url="http://127.0.0.1:9/v1")
COMMANDS = ["go to road to crater", "take spare part", "wait <hours>"]
INFOS = {"admissible_commands": COMMANDS}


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


def classic_with_responses(*responses: AIMessage, window: int = 10) -> ClassicMemoryAgent:
    config = AgentConfig(**{**OFFLINE.__dict__, "classic_history_window": window})
    agent = ClassicMemoryAgent(config=config)
    agent._llm = FakeToolModel(responses=list(responses), received=[])
    return agent


def test_command_comes_from_the_tool_call():
    agent = classic_with_responses(tool_call("take spare part"))
    assert agent.answer("There is a spare part here.", INFOS) == "take spare part"


def test_other_tool_calls_are_ignored():
    response = AIMessage(
        content="",
        tool_calls=[
            {"name": "otra_herramienta", "args": {"command": "wait 1"}, "id": "call_1"},
            {"name": "execute_action", "args": {"command": "go to road to crater"}, "id": "call_2"},
        ],
    )
    assert LLMAgentBase.extract_command(response) == "go to road to crater"


def test_without_tool_call_the_text_is_used_without_think_block():
    response = AIMessage(content="<think>maybe the crater</think>\ntake spare part")
    assert LLMAgentBase.extract_command(response) == "take spare part"


def test_prompt_shows_empty_memory_on_first_turn():
    agent = classic_with_responses(tool_call("wait 1"))
    agent.answer("You are in the habitat.", INFOS)
    human = agent._llm.received[0][1].content
    assert f"MEMORY:\n{EMPTY_MEMORY}" in human
    assert "- take spare part" in human


def test_tokens_are_estimated_when_server_reports_no_usage():
    agent = classic_with_responses(AIMessage(content="go to road to crater"))
    assert agent.answer("You are in the habitat.", INFOS) == "go to road to crater"
    metrics = agent.get_metrics()
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["estimated_token_calls"] == 1
    assert metrics["api_calls"] == 1


def test_reported_usage_is_used_as_is():
    usage = {"input_tokens": 120, "output_tokens": 3, "total_tokens": 123}
    agent = classic_with_responses(AIMessage(content="wait 1", usage_metadata=usage))
    agent.answer("You are in the habitat.", INFOS)
    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["completion_tokens"]) == (120, 3)
    assert metrics["estimated_token_calls"] == 0


def test_transition_is_recorded_when_the_result_arrives():
    agent = classic_with_responses(AIMessage(content="go to road to crater"), AIMessage(content="wait 1"))
    agent.answer("You are in the habitat.", INFOS)
    assert agent.history == []
    agent.answer("You are in the crater.", INFOS)
    assert agent.history == [
        {"observation": "You are in the habitat.", "action": "go to road to crater", "result": "You are in the crater."}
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
    agent = classic_with_responses(AIMessage(content="go to road to crater"), AIMessage(content="wait 1"))
    agent.answer("You are in the habitat.", INFOS)
    agent.reset()
    agent.answer("A new game begins.", INFOS)
    assert agent.history == []
    assert agent.current_step == 1


def test_trace_records_the_tool_call_and_usage():
    usage = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
    response = tool_call("Take Spare Part")
    response.content = "<think>the part is here</think>"
    response.usage_metadata = usage
    agent = classic_with_responses(response)
    agent.answer("There is a spare part here.", INFOS)
    trace = agent.last_trace
    assert trace["step"] == 1
    assert trace["tool_called"] is True
    assert trace["tool_args"] == {"command": "Take Spare Part"}
    assert trace["reasoning"] == "the part is here"
    assert trace["content"] == ""
    assert (trace["proposed_command"], trace["command"], trace["parse_status"]) == (
        "Take Spare Part", "take spare part", "exact"
    )
    assert (trace["prompt_tokens"], trace["completion_tokens"], trace["tokens_estimated"]) == (120, 30, False)
    assert trace["decision_latency_ms"] >= trace["llm_latency_ms"] >= 0


def test_trace_without_tool_call_and_unmatched_command():
    agent = classic_with_responses(AIMessage(content="dance wildly"))
    assert agent.answer("You are in the habitat.", INFOS) == "dance wildly"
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
            "message": {"role": "assistant", "content": "", "reasoning": "the road is closed"},
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    message = llm._create_chat_result(response).generations[0].message
    assert message.additional_kwargs["reasoning"] == "the road is closed"


def test_missing_commands_raise():
    agent = classic_with_responses(tool_call("wait 1"))
    with pytest.raises(ValueError, match="admissible_commands"):
        agent.answer("You are in the habitat.", {"admissible_commands": []})


def answer_call(answer: str) -> AIMessage:
    usage = {"input_tokens": 50, "output_tokens": 4, "total_tokens": 54}
    return AIMessage(content="", usage_metadata=usage,
                     tool_calls=[{"name": "answer_question", "args": {"answer": answer}, "id": "call_p"}])


def test_probe_answer_comes_from_answer_question_and_is_counted_apart():
    usage = {"input_tokens": 120, "output_tokens": 3, "total_tokens": 123}
    agent = classic_with_responses(AIMessage(content="go to road to crater", usage_metadata=usage), answer_call("crater"))
    agent.answer("You are in the habitat.", INFOS)
    assert agent.answer_probe("Where is Rover M2?", "You are in the crater.") == "crater"

    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["api_calls"]) == (120, 1)
    assert (metrics["probe_prompt_tokens"], metrics["probe_completion_tokens"], metrics["probe_calls"]) == (50, 4, 1)
    assert agent.last_probe_trace["tool_called"] is True
    human = agent._llm.received[1][1].content
    assert "QUESTION:\nWhere is Rover M2?" in human


def test_probe_records_the_pending_transition_but_writes_nothing_else():
    agent = classic_with_responses(AIMessage(content="go to road to crater"), answer_call("crater"), AIMessage(content="wait 1"))
    agent.answer("You are in the habitat.", INFOS)
    agent.answer_probe("Where are you?", "You are in the crater.")
    # El sondeo cierra la última transición (y la incluye en su memoria), pero no agrega nada propio
    expected = [{"observation": "You are in the habitat.", "action": "go to road to crater", "result": "You are in the crater."}]
    assert agent.history == expected
    assert "You are in the habitat." in agent._llm.received[1][1].content
    # El siguiente turno no vuelve a registrar la transición
    agent.answer("You are in the crater.", INFOS)
    assert agent.history == expected


def test_probe_without_tool_call_uses_the_text():
    agent = classic_with_responses(AIMessage(content="<think>hmm</think>\ncrater"))
    assert agent.answer_probe("Where are you?", "You are in the crater.") == "crater"
    assert agent.last_probe_trace["tool_called"] is False
