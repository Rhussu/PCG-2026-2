import random

import networkx as nx
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from ares_fijo import fixed_env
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
        command = rng.choice(env.admissible_commands()).replace("<hours>", str(rng.randint(1, 12)))
        _, _, _, infos = env.step(command)
        yield infos["perception"]


def test_projection_matches_the_truth_for_everything_seen():
    for level in ("1I", "1K", "2K", "2I", "4"):
        for seed in range(6):
            env = fixed_env(level, seed)
            rng = random.Random(seed)
            belief = None
            for perception in random_walk(env, rng, 30):
                belief = belief or SimBelief(env.oracle_rules())
                belief.ingest(perception)
                model = belief.simulate(0)
                for rid in belief.robot_seen:
                    assert model.robots[rid].view == env.model.robots[rid].view, (level, seed, rid)
                for mid in belief.module_seen:
                    # Lo percibido está redondeado al entero
                    assert abs(model.modules[mid].level - env.model.modules[mid].level) <= 0.5
                    assert model.modules[mid].state["charge_left"] == env.model.modules[mid].state["charge_left"]


def test_predict_matches_the_future_truth():
    env = fixed_env("1I", 3)
    _, infos = env.reset()
    env.step("go to road to workshop")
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
    env = fixed_env("1I", 2)
    _, infos = env.reset()
    assert env.model.robots["M2"].sector != "habitat"  # No lo ve al empezar
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    summary = belief.summary()
    m2_line = next(line for line in summary.splitlines() if line.startswith("- Rover M2"))
    # Sabe su rutina (el manual), pero no dónde está ahora
    assert "never seen" in m2_line and "Routine:" in m2_line and " now" not in m2_line.lower()
    assert belief.predict("M2", 3).startswith("Unknown")
    assert belief.next_visit("Rover M2", "crater").startswith("Unknown")


def test_sim_tools_explain_errors_instead_of_raising():
    env = fixed_env("1I", 0)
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
    env = fixed_env("1I", 7)
    episode = ColonyEpisode(agent, env, max_steps=1)
    episode.run()

    system, human = agent._llm.received[0]
    assert "COLONY ESTIMATE" in human.content and "Rover M2" in human.content
    assert "predict" in system.content and "Mars colony" in system.content
    assert agent._llm.offered == [{"execute_action", "predict", "next_visit"}] * 2  # Ares no trae manual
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
    env = fixed_env("1I", 7)
    ColonyEpisode(agent, env, max_steps=1).run()
    assert agent._llm.offered[-1] == {"execute_action"}
    assert agent.get_metrics()["sim_budget_exhausted"] == 1


def test_episode_probes_the_memory_against_the_truth():
    responses = []
    for _ in range(3):
        responses.append(calls(("execute_action", {"command": "wait 6"})))
        responses += [calls(("answer_question", {"answer": "unknown"}))] * 6
    agent = agent_with(*responses)
    env = fixed_env("1K", 7)  # La entrega no tiene reservas: aquí hay sondeos de niveles
    episode = ColonyEpisode(agent, env, max_steps=3, probe_every=1, probe_seed=7)
    episode.run()
    assert episode.probes, "debería haber sondeos sobre lo percibido"
    for probe in episode.probes:
        assert probe["answer"] == "unknown" and probe["score"] == 0.0
        assert probe["type"] in {"where_is", "level", "predict"}
    summary = summarize_probes(episode.probes)
    assert summary["count"] == len(episode.probes) and summary["mean_score"] == 0.0


def test_probes_only_ask_about_what_was_perceived_and_score_against_the_truth():
    env = fixed_env("1I", 4)
    _, infos = env.reset()
    tracker = PerceptionTracker()
    tracker.observe(infos["perception"])
    for command in ["go to road to workshop", "go to workshop", "wait 8", "go to road to ice mine", "go to ice mine",
                    "wait 8"]:
        _, _, _, infos = env.step(command)
        tracker.observe(infos["perception"])
    probes = generate_probes(env.model, tracker, random.Random(0))
    assert {p["entity"] for p in probes if p["type"] != "level"} <= tracker.robots
    assert {p["entity"] for p in probes if p["type"] == "level"} <= tracker.modules
    for probe in probes:
        if probe["type"] == "where_is":
            assert score_probe(probe, f"the {probe['expected']}")["correct"]
        elif probe["type"] == "level":
            assert score_probe(probe, f"{probe['expected'] + 4}%")["correct"]
            assert not score_probe(probe, str(probe["expected"] + 6))["correct"]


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


# ---------------------------------------------------------------------- mapa conocido, cotas y control sin proyección

from agente.sim_memory_agent import SimSnapshotAgent  # noqa: E402
from sim.belief import SnapshotBelief  # noqa: E402


def test_bound_for_a_robot_never_seen_holds_for_its_true_phase():
    for seed in range(8):
        env = fixed_env("1I", seed)
        env.reset()
        belief = SimBelief(env.oracle_rules())
        text = belief.next_visit("M2", "charging station")
        bound = int(text.split("within ")[1].split(" h")[0])
        robot = env.model.robots["M2"]
        wait, _ = robot.cycle.next_visit(robot.state, "charging station")
        assert wait <= bound, (seed, text)


def test_never_seen_reserve_gets_what_the_rules_guarantee():
    from test_colony_manual import ARES_MANUAL

    env = fixed_env("1K", 0, world=ARES_MANUAL)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    rate = env.model.modules["crater"].supply.consume.rate
    line = next(l for l in belief.summary().splitlines() if l.startswith("- Crater sample freezer"))
    # El manual trae el mapa: sin verla, ya sabe cuánto queda de viaje hasta ella
    assert "never seen" in line and f"drains {rate:g}%/h" in line and "h away" in line and "no known route" not in line
    assert belief.predict("crater", 2).startswith("Unknown level")


def test_margin_uses_the_known_route():
    env = fixed_env("1K", 0)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    _, _, _, infos = env.step("go to road to greenhouse")
    belief.ingest(infos["perception"])
    # En el camino: 1 h para bajar en cualquiera de los dos extremos
    assert belief.road["from"] == "habitat" and belief.sector is None
    assert belief.travel_ticks("habitat") == belief.travel_ticks("greenhouse") == 1
    assert belief.travel_ticks("charging station") == 1 + 3
    _, _, _, infos = env.step("go to greenhouse")
    belief.ingest(infos["perception"])
    assert belief.travel_ticks("habitat") == 2
    assert belief.margin("habitat") == belief.time_to_empty("habitat") - 2
    assert "2 h away (margin" in next(l for l in belief.summary().splitlines() if "Habitat oxygen" in l)


def test_snapshot_keeps_what_it_saw_without_projecting():
    env = fixed_env("1K", 0)
    _, infos = env.reset()
    snap = SnapshotBelief()
    snap.ingest(infos["perception"])
    seen_level = infos["perception"]["modules"][0]["level"]
    for command in ["go to road to greenhouse", "go to greenhouse", "wait 6"]:
        _, _, _, infos = env.step(command)
        snap.ingest(infos["perception"])
    line = next(l for l in snap.summary().splitlines() if "Habitat oxygen" in l)
    assert f"seen 8 h ago at {seen_level}%" in line and "2 h away" in line
    assert snap.estimate()["modules"]["habitat"] == seen_level != round(env.model.modules["habitat"].level)
    assert "drains" not in snap.summary()  # Sin reglas


def test_episode_feeds_each_perception_to_the_memory():
    agent = SimSnapshotAgent(OFFLINE)
    agent._llm = FakeToolModel(responses=[
        calls(("execute_action", {"command": "go to road to greenhouse"})),
        calls(("execute_action", {"command": "go to greenhouse"})),
        calls(("execute_action", {"command": "wait 3"})),
    ], received=[], offered=[])
    env = fixed_env("1K", 0)
    episode = ColonyEpisode(agent, env, max_steps=3)
    episode.run()
    # Vio el invernadero al llegar (tick 2) y no lo volvió a ver: esperó ahí mismo, así que lo ve en su última
    # decisión (tick 5). Después se acabaron las decisiones y el mundo siguió solo hasta el plazo.
    assert agent.belief.module_seen["greenhouse"][0] == episode.transcript[-1]["tick"] == 5
    assert env.model.tick == env.horizon and episode.result()["status"] == "max_steps"
    assert [e["in_admissible"] for e in episode.transcript if e["role"] == "user"] == [True] * 3
    assert agent._llm.offered == [{"execute_action"}] * 3  # Ares no trae manual: no hay read_manual
    assert "COLONY RECORD" in agent._llm.received[0][1].content
    assert "predict" not in agent._llm.received[0][0].content


def test_factory_creates_the_snapshot_control():
    assert isinstance(create_agent("sim_snapshot", OFFLINE), SimSnapshotAgent)
    assert "sim_snapshot" not in {a["id"] for a in get_available_agents()}


def test_probes_are_marked_discriminative_when_the_last_seen_answer_is_wrong():
    env = fixed_env("1K", 0)
    _, infos = env.reset()
    tracker = PerceptionTracker()
    tracker.observe(infos["perception"])
    env.step("go to road to greenhouse")
    env.step("go to greenhouse")
    env.step("wait 12")
    probes = generate_probes(env.model, tracker, random.Random(0))
    habitat = next(p for p in probes if p["entity"] == "habitat")
    assert habitat["stale_expected"] == infos["perception"]["modules"][0]["level"]
    assert habitat["discriminative"] == (abs(habitat["stale_expected"] - habitat["expected"]) > 5)
    scored = [{**score_probe(p, str(p["stale_expected"])), "step": 1} for p in probes]
    summary = summarize_probes(scored)
    assert summary["discriminative_mean_score"] in (None, 0.0)


def test_time_budget_names_the_reserve_that_runs_out_first():
    from test_colony_manual import ARES_MANUAL

    env = fixed_env("1K", 0, world=ARES_MANUAL)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    budget = next(l for l in belief.summary().splitlines() if l.startswith("TIME BUDGET:"))
    hours = float(budget.split()[2])
    # El manual trae el mapa: las reservas nunca vistas entran con su cota menos el viaje hasta ellas
    here = belief.distances_here()
    margins = [m for mid in belief.modules if (m := belief.margin(mid)) is not None]
    bounds = [b - here[belief.modules[mid]["sector"]] for mid in belief.modules
              if mid not in belief.module_seen and (b := belief._at_most_left(mid))]
    assert hours == max(0, round(min(margins + bounds)))
    if min(bounds) < min(margins):
        assert "never seen" in budget


def _arrival_lines_match_a_hand_computation(belief: SimBelief) -> None:
    deadlines = belief._deadlines(belief.simulate(0))
    lines = [l for l in belief.summary().splitlines() if l.startswith(("- to the ", "- off the road at the "))]
    assert len(lines) == len(belief.next_places())
    for line, (dest, ticks) in zip(lines, belief.next_places()):
        assert f" {dest} " in line and f"({ticks} h in all)" in line
        dist = belief.distances_from(dest)
        expected = min(left - ticks - dist.get(belief.modules[mid]["sector"], 0) for mid, left in deadlines.items())
        if expected < 0:
            assert "too late" in line
        else:
            assert f": {expected:.0f} h left" in line


def test_budget_on_arrival_counts_the_trip_and_the_way_back():
    env = fixed_env("1K", 8)
    _, infos = env.reset()
    belief = SimBelief(env.oracle_rules())
    belief.ingest(infos["perception"])
    for command in ["go to road to greenhouse", "go to greenhouse", "go to road to habitat", "go to habitat",
                    "go to road to workshop", "go to workshop"]:
        _, _, _, infos = env.step(command)
        belief.ingest(infos["perception"])
    # El mapa de la memoria es el mismo que descubrió el robot
    assert belief.distances_from("workshop") == nx.single_source_dijkstra_path_length(env.nav_graph(), "workshop",
                                                                                      weight="cost")
    # En un sector: cada vecino por su camino (el pasillo completo)
    assert belief.next_places() == [("habitat", 2), ("ice mine", 3)]
    _arrival_lines_match_a_hand_computation(belief)
    # En un camino: sus dos extremos
    _, _, _, infos = env.step("go to road to ice mine")
    belief.ingest(infos["perception"])
    assert belief.next_places() == [("ice mine", 2), ("workshop", 2)]
    _arrival_lines_match_a_hand_computation(belief)


def test_colony_turn_shows_the_mission_once_and_not_inside_observations():
    from agente.classic_memory_agent import ClassicMemoryAgent

    agent = ClassicMemoryAgent(OFFLINE)
    agent._llm = FakeToolModel(responses=[calls(("execute_action", {"command": "wait 1"}))] * 3, received=[],
                               offered=[])
    env = fixed_env("1K", 0)
    episode = ColonyEpisode(agent, env, max_steps=3)
    episode.run()
    human = agent._llm.received[-1][1].content
    assert human.count(env.objective) == 1 and "MISSION:\n" in human
    assert "MISSION" not in episode.transcript[-1]["text"]  # La última observación (antes de llegar al plazo)
