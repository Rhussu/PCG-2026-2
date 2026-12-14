"""El bucle de rondas con herramientas (`agente/tool_loop.py`), con la memoria-simulación y un LLM falso."""
from langchain_core.messages import AIMessage, ToolMessage

from ares_fijo import fixed_env
from agente.classic_memory_agent import ClassicMemoryAgent
from agente.config import AgentConfig
from agente.sim_memory_agent import SimOracleAgent
from colony.episode import storable_trace
from test_sim_oracle import OFFLINE, FakeToolModel

COMMANDS = ["wait <hours>", "go to road to greenhouse"]
PREDICT = ("predict", {"entity": "M2", "hours": 0})


def calls(*pairs, **kwargs) -> AIMessage:
    """Respuesta con esas llamadas: pares (herramienta, argumentos)."""
    response = AIMessage(
        content=kwargs.get("content", ""),
        tool_calls=[{"name": n, "args": a, "id": f"call_{i}"} for i, (n, a) in enumerate(pairs)],
        additional_kwargs=kwargs.get("additional_kwargs", {}),
    )
    if "tokens" in kwargs:
        prompt, completion = kwargs["tokens"]
        response.usage_metadata = {"input_tokens": prompt, "output_tokens": completion,
                                   "total_tokens": prompt + completion}
    return response


def act(command: str = "wait 1") -> tuple[str, dict]:
    return ("execute_action", {"command": command})


def answer(text: str) -> tuple[str, dict]:
    return ("answer_question", {"answer": text})


def agent_with(*responses: AIMessage, rounds: int = 4) -> tuple[SimOracleAgent, dict]:
    """Agente con las reglas de Ares y la primera percepción, y los infos de un turno."""
    agent = SimOracleAgent(AgentConfig(**{**OFFLINE.__dict__, "sim_max_tool_rounds": rounds}))
    agent._llm = FakeToolModel(responses=list(responses), received=[], offered=[])
    env = fixed_env("1I", 0)
    _, infos = env.reset()
    agent.set_oracle(env.oracle_rules())
    agent.perceive(infos["perception"])
    return agent, {"admissible_commands": COMMANDS}


def test_action_alone_takes_one_round():
    agent, infos = agent_with(calls(act()))
    assert agent.answer("obs", infos) == "wait 1"
    trace = agent.last_trace
    assert (trace["rounds"], trace["budget_exhausted"], trace["tool_called"]) == (1, False, True)
    assert trace["memory_calls"] == []


def test_results_go_back_to_the_llm_before_acting():
    agent, infos = agent_with(calls(PREDICT, ("predict", {"entity": "Rover Z9", "hours": 1})), calls(act()))
    assert agent.answer("obs", infos) == "wait 1"
    results = [m for m in agent._llm.received[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["call_0", "call_1"]
    assert results[1].content.startswith("ERROR:")
    assert [c["status"] for c in agent.last_trace["memory_calls"]] == ["query", "rejected"]
    metrics = agent.get_metrics()
    assert (metrics["sim_queries"], metrics["sim_rejected_queries"]) == (2, 1)


def test_a_query_in_the_last_round_is_ignored_and_counts_as_no_action():
    agent, infos = agent_with(calls(PREDICT), rounds=1)
    assert agent.answer("obs", infos) == ""
    assert agent.last_trace["tool_called"] is False
    assert agent.last_trace["memory_calls"][0]["status"] == "ignored"
    assert agent.get_metrics()["sim_ignored_calls"] == 1


def test_calls_after_the_action_are_discarded():
    agent, infos = agent_with(calls(act("wait 2"), PREDICT, act("wait 5")))
    assert agent.answer("obs", infos) == "wait 2"
    assert [c["status"] for c in agent.last_trace["memory_calls"]] == ["ignored", "ignored"]
    assert agent.get_metrics()["sim_queries"] == 0


def test_without_tool_calls_the_text_goes_as_is_without_retries():
    agent, infos = agent_with(AIMessage(content="<think>hm</think>wait 3"))
    assert agent.answer("obs", infos) == "wait 3"
    assert len(agent._llm.received) == 1
    assert agent.last_trace["tool_called"] is False


def test_tool_unknown_to_the_agent_gets_an_error_and_the_loop_goes_on():
    agent, infos = agent_with(calls(("teleport", {"sector": "crater"})), calls(act()))
    assert agent.answer("obs", infos) == "wait 1"
    assert "not available" in agent._llm.received[1][-1].content


def test_tokens_and_reasoning_add_up_over_the_rounds():
    agent, infos = agent_with(
        calls(PREDICT, additional_kwargs={"reasoning": "first"}, tokens=(100, 10)),
        calls(act(), content="<think>second</think>", tokens=(150, 5)),
    )
    agent.answer("obs", infos)
    trace = agent.last_trace
    assert (trace["prompt_tokens"], trace["completion_tokens"]) == (250, 15)
    assert trace["reasoning"] == "first\n\nsecond"
    metrics = agent.get_metrics()
    assert (metrics["prompt_tokens"], metrics["api_calls"], metrics["sim_rounds"]) == (250, 1, 2)
    stored = storable_trace(trace)
    assert "reasoning" not in stored and stored["reasoning_chars"] == len("first\n\nsecond")
    assert stored["memory_calls"][0]["tool"] == "predict"


def test_reasoning_does_not_go_back_to_the_model():
    agent, infos = agent_with(calls(PREDICT, content="<think>secret</think>visible"), calls(act()))
    agent.answer("obs", infos)
    echoed = [m for m in agent._llm.received[1] if isinstance(m, AIMessage)]
    assert [m.content for m in echoed] == ["visible"]


def test_a_probe_can_query_and_its_cost_is_counted_apart():
    agent, _ = agent_with(calls(PREDICT, tokens=(40, 2)), calls(answer("crater"), tokens=(60, 3)))
    assert agent.answer_probe("where is M2?", "obs") == "crater"
    assert agent._llm.offered[0] == {"answer_question", "predict", "next_visit"}
    metrics = agent.get_metrics()
    assert (metrics["probe_prompt_tokens"], metrics["probe_completion_tokens"]) == (100, 5)
    assert (metrics["sim_probe_rounds"], metrics["sim_probe_queries"], metrics["sim_queries"]) == (2, 1, 0)
    assert (metrics["prompt_tokens"], metrics["probe_calls"], metrics["api_calls"]) == (0, 1, 0)


def test_a_probe_cannot_act():
    agent, _ = agent_with(calls(act()), calls(answer("unknown")))
    assert agent.answer_probe("where is M2?", "obs") == "unknown"
    assert "not available" in agent._llm.received[1][-1].content


def test_the_prompt_is_the_common_one_plus_the_memory_block():
    classic = ClassicMemoryAgent(OFFLINE)
    agent, _ = agent_with(calls(act()), rounds=4)
    assert agent.system_prompt().startswith(classic.system_prompt())
    block = agent.system_prompt()[len(classic.system_prompt()):]
    assert "up to 3 rounds" in block and "predict and next_visit" in block
    assert agent.probe_system_prompt().startswith(classic.probe_system_prompt())


def test_agents_without_tools_make_a_single_call():
    agent = ClassicMemoryAgent(OFFLINE)
    agent._llm = FakeToolModel(responses=[calls(act())], received=[], offered=[])
    agent.answer("obs", {"admissible_commands": COMMANDS})
    assert len(agent._llm.received) == 1
    assert agent._llm.offered == [{"execute_action"}]
    assert "YOUR MEMORY SYSTEM" not in agent._llm.received[0][0].content
    assert "memory_calls" not in agent.last_trace and "rounds" not in agent.last_trace
