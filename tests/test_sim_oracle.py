import random

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agente.config import AgentConfig
from agente.factory import create_agent, get_available_agents
from agente.sim_memory_agent import SimOracleAgent
from colony.env import ColonyEnv
from colony.episode import ColonyEpisode
from colony.probes import PerceptionTracker, generate_probes, score_probe, summarize_probes
from sim.belief import SimBelief
from sim.tools import call_sim_tool

OFFLINE = AgentConfig(llm_base_url="http://127.0.0.1:9/v1", embedding_base_url="http://127.0.0.1:9/v1",
                      environment="colony")


class FakeToolModel(FakeMessagesListChatModel):
    received: list = []
    offered: list = []

    def bind_tools(self, tools, **kwargs):
        self.offered.append({t.name for t in tools})
        return self

    def invoke(self, messages, *args, **kwargs):
        self.received.append(list(messages))
        return super().invoke(messages, *args, **kwargs)


def calls(*pairs) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{i}"} for i, (n, a) in enumerate(pairs)])


def random_walk(env: ColonyEnv, rng: random.Random, steps: int):
    """Juega al azar y entrega la percepción después de cada acción."""
    _, infos = env.reset()
    yield infos["perception"]
    for _ in range(steps):
        if env.done:
            return
        _, _, _, infos = env.step(rng.choice(env.admissible_commands()))
        yield infos["perception"]


def test_projection_matches_the_truth_for_everything_seen():
    for mission, level in (("intercept", 2), ("keep_alive", 1), ("keep_alive", 2)):
        for seed in range(6):
            env = ColonyEnv(mission, level, seed)
            rng = random.Random(seed)
            belief = None
            for perception in random_walk(env, rng, 30):
                belief = belief or SimBelief(env.oracle_rules())
                belief.ingest(perception)
                model = belief.simulate(0)
                for rid in belief.robot_seen:
                    assert model.robots[rid].view == env.model.robots[rid].view, (mission, seed, rid)
                for mid in belief.module_seen:
                    # Lo percibido está redondeado al entero
                    assert abs(model.modules[mid].level - env.model.modules[mid].level) <= 0.5
                    assert model.modules[mid].state["charge_left"] == env.model.modules[mid].state["charge_left"]


def test_predict_matches_the_future_truth():
    env = ColonyEnv("intercept", 2, 3)
    _, infos = env.reset()
    env.step("go to workshop")
    _, _, _, infos = env.step("wait 12")
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    seen = sorted(belief.robot_seen)
    assert seen
    rid = seen[0]
    future = env.model.robots[rid].cycle.locate(env.model.robots[rid].cycle.advance(env.model.robots[rid].state, 7))
    assert f"at {future.sector}, {future.activity}" in belief.predict(rid, 7)


def test_belief_knows_nothing_it_did_not_perceive():
    env = ColonyEnv("intercept", 0, 2)  # L0: los robots estacionados; su sector es estado, no regla
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    summary = belief.summary()
    m2_sector = env.model.robots["M2"].sector
    m2_line = next(line for line in summary.splitlines() if line.startswith("- Rover M2"))
    assert "never seen" in m2_line and m2_sector not in m2_line
    assert belief.predict("M2", 3).startswith("Unknown")
    assert belief.next_visit("Rover M2", "crater").startswith("Unknown")


def test_sim_tools_explain_errors_instead_of_raising():
    env = ColonyEnv("intercept", 2, 0)
    env.reset()
    belief = SimBelief(env.oracle_rules())
    assert call_sim_tool(belief, "predict", {"entity": "Rover Z9", "hours": 2})[0] == "rejected"
    assert call_sim_tool(belief, "predict", {"entity": "M2", "hours": "soon"})[0] == "rejected"
    assert call_sim_tool(belief, "next_visit", {"entity": "M2", "sector": "moon"})[0] == "rejected"
    assert call_sim_tool(belief, "next_visit", {"entity": "greenhouse", "sector": "greenhouse"})[0] == "rejected"
    assert call_sim_tool(belief, "predict", {"entity": "M2"})[0] == "rejected"
    assert call_sim_tool(belief, "teleport", {})[0] == "rejected"


def agent_with(*responses: AIMessage, rounds: int = 3) -> SimOracleAgent:
    agent = SimOracleAgent(AgentConfig(**{**OFFLINE.__dict__, "sim_max_tool_rounds": rounds}))
    agent._llm = FakeToolModel(responses=list(responses), received=[], offered=[])
    return agent


def test_factory_creates_it_but_it_is_not_offered_for_textworld():
    assert isinstance(create_agent("sim_oracle", OFFLINE), SimOracleAgent)
    assert "sim_oracle" not in {a["id"] for a in get_available_agents()}


def test_agent_queries_the_simulation_and_then_acts():
    agent = agent_with(
        calls(("predict", {"entity": "M2", "hours": 4})),
        calls(("execute_action", {"command": "wait 3"})),
    )
    env = ColonyEnv("intercept", 2, 7)
    episode = ColonyEpisode(agent, env, max_steps=1)
    episode.run()

    system, human = agent._llm.received[0]
    assert "COLONY ESTIMATE" in human.content and "Rover M2" in human.content
    assert "predict" in system.content and "Mars colony" in system.content
    assert agent._llm.offered == [{"execute_action", "predict", "next_visit"}] * 2
    trace = episode.transcript[1]["trace"]
    assert trace["command"] == "wait 3" and trace["rounds"] == 2
    assert trace["abm_calls"][0]["tool"] == "predict" and trace["abm_calls"][0]["status"] == "query"
    assert agent.get_metrics()["sim_queries"] == 1
    assert agent.get_representation_summary()["stats"]["turns"] == 0


def test_last_round_only_offers_the_action():
    agent = agent_with(
        calls(("predict", {"entity": "M2", "hours": 1})),
        calls(("execute_action", {"command": "wait 1"})),
        rounds=2,
    )
    env = ColonyEnv("intercept", 2, 7)
    ColonyEpisode(agent, env, max_steps=1).run()
    assert agent._llm.offered[-1] == {"execute_action"}
    assert agent.get_metrics()["sim_budget_exhausted"] == 1


def test_episode_probes_the_memory_against_the_truth():
    responses = []
    for _ in range(3):
        responses.append(calls(("execute_action", {"command": "wait 6"})))
        responses += [calls(("answer_question", {"answer": "unknown"}))] * 6
    agent = agent_with(*responses)
    env = ColonyEnv("intercept", 2, 7)
    episode = ColonyEpisode(agent, env, max_steps=3, probe_every=1, probe_seed=7)
    episode.run()
    assert episode.probes, "debería haber sondeos sobre lo percibido"
    for probe in episode.probes:
        assert probe["answer"] == "unknown" and probe["score"] == 0.0
        assert probe["type"] in {"where_is", "level", "predict"}
    summary = summarize_probes(episode.probes)
    assert summary["count"] == len(episode.probes) and summary["mean_score"] == 0.0


def test_probes_only_ask_about_what_was_perceived_and_score_against_the_truth():
    env = ColonyEnv("intercept", 2, 4)
    _, infos = env.reset()
    tracker = PerceptionTracker()
    tracker.observe(infos["perception"])
    for command in ["go to workshop", "wait 8", "go to ice mine", "wait 8"]:
        _, _, _, infos = env.step(command)
        tracker.observe(infos["perception"])
    probes = generate_probes(env.model, tracker, random.Random(0))
    assert {p["entity"] for p in probes if p["type"] != "level"} <= tracker.robots
    assert {p["entity"] for p in probes if p["type"] == "level"} <= tracker.modules
    for probe in probes:
        if probe["type"] == "where_is":
            assert score_probe(probe, f"the {probe['expected']}")["correct"]
        elif probe["type"] == "level":
            assert score_probe(probe, f"{probe['expected'] + 9}%")["correct"]
            assert not score_probe(probe, str(probe["expected"] + 11))["correct"]


def test_without_the_colony_it_fails_loudly():
    agent = agent_with(calls(("execute_action", {"command": "go north"})))
    try:
        agent.answer("You are in a kitchen.", {"admissible_commands": ["go north"]})
    except RuntimeError as exc:
        assert "colonia" in str(exc)
    else:
        raise AssertionError("debería fallar sin las reglas de la colonia")


def test_sector_answers_are_read_from_short_sentences_but_not_from_ambiguous_ones():
    probe = {"type": "predict", "expected": "ice mine"}
    assert score_probe(probe, "The answer is ice mine.")["correct"]
    assert score_probe(probe, "Ice Mine")["correct"]
    assert not score_probe(probe, "ice mine or crater")["correct"]
    assert not score_probe(probe, "unknown")["correct"]
    assert not score_probe(probe, None)["correct"]
