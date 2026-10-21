import hashlib
import math

import pytest

from langchain_core.messages import AIMessage

from agente.config import AgentConfig
from agente.embeddings import CountingEmbeddings
from agente.rag_memory_agent import RAGMemoryAgent, bm25_scores, tokenize
from experiments.engine import metrics_delta
from tests.test_llm_base import INFOS, OFFLINE, FakeToolModel, tool_call


class FakeEmbeddings(CountingEmbeddings):
    """Bolsa de palabras con hash md5 (determinista entre procesos); informa un token por palabra."""

    def __init__(self) -> None:
        super().__init__(base_url=OFFLINE.embedding_base_url, api_key="EMPTY", model="fake")

    def _request(self, texts):
        vectors = []
        for text in texts:
            vec = [0.0] * 64
            for word in tokenize(text):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors, sum(len(tokenize(t)) for t in texts)


def rag_agent(*responses, top_k: int = 2, recent: int = 1) -> RAGMemoryAgent:
    config = AgentConfig(**{**OFFLINE.__dict__, "rag_top_k": top_k, "rag_recent_window": recent})
    agent = RAGMemoryAgent(config=config, embeddings=FakeEmbeddings())
    agent._llm = FakeToolModel(responses=list(responses), received=[])
    return agent


def play(agent: RAGMemoryAgent, observations: list[str]) -> None:
    for obs in observations:
        agent.answer(obs, INFOS)


OBSERVATIONS = [
    "You are in the kitchen. There is a brass key on the table.",
    "You are in the hallway. A painting hangs on the wall.",
    "You are in the garden. Flowers everywhere.",
    "You are in the cellar. It is dark and damp.",
    "You are in the attic. Dusty boxes lie around.",
]


def test_each_transition_is_indexed_as_a_triple():
    agent = rag_agent(tool_call("go north"), tool_call("look"))
    play(agent, OBSERVATIONS[:2])
    assert len(agent.triples) == 1
    text = agent.triples[0]["text"]
    assert "[Turn 1] Observation: You are in the kitchen" in text
    assert "[Turn 1] Action: go north" in text
    assert "[Turn 1] Result: You are in the hallway" in text


def test_building_the_context_does_not_index_the_current_observation():
    agent = rag_agent(*[tool_call("look")] * 3)
    play(agent, OBSERVATIONS[:3])
    # Dos triples cerrados; la observación actual (turno 3) aún no tiene acción ni resultado
    assert [t["turn"] for t in agent.triples] == [1, 2]
    assert len(agent.vector_store.get_by_ids(["turn-1", "turn-2", "turn-3"])) == 2


def test_retrieved_triples_never_include_the_recent_window():
    agent = rag_agent(*[tool_call("look")] * len(OBSERVATIONS), top_k=10, recent=2)
    play(agent, OBSERVATIONS)
    # 4 triples: los turnos 3 y 4 son la ventana reciente (el 4 tiene como resultado la observación actual)
    assert agent._split()[1] == agent.triples[2:]
    assert sorted(m["turn"] for m in agent.last_retrieved) == [1, 2]
    assert all("You are in the attic" not in m["text"] for m in agent.last_retrieved)


def test_query_is_only_the_observation_even_with_an_objective():
    agent = rag_agent(*[tool_call("look")] * 3)
    infos = {**INFOS, "objective": "Find the golden worm in the attic."}
    for obs in OBSERVATIONS[:3]:
        agent.answer(obs, infos)
    assert agent.last_query == OBSERVATIONS[2]
    prompt = agent._llm.received[-1][1].content
    assert "golden worm" not in prompt


def test_prompt_shows_retrieved_triples_and_recent_turns():
    agent = rag_agent(*[tool_call("look")] * 4, top_k=1, recent=1)
    play(agent, OBSERVATIONS[:3] + ["You are back in the kitchen. The brass key is still on the table."])
    prompt = agent._llm.received[-1][1].content
    assert "Relevant earlier turns (most relevant first):" in prompt
    assert "Recent turns (oldest first):" in prompt
    # La recuperación híbrida trae el triple de la cocina (turno 1), no el del jardín
    assert [m["turn"] for m in agent.last_retrieved] == [1]
    assert "[Turn 3] Action: look" in prompt


def test_bm25_ranks_the_exact_term_and_fusion_combines_both_rankings():
    agent = rag_agent(*[tool_call("look")] * 5, top_k=4, recent=0)
    play(agent, OBSERVATIONS)
    # "brass key" solo aparece en el triple 1 (la cocina no es el resultado de ningún turno)
    retrieved = agent._retrieve("brass key", agent.triples)
    assert retrieved[0]["turn"] == 1
    assert retrieved[0]["bm25_rank"] == 1
    assert all(m["dense_rank"] is not None for m in retrieved)
    expected = 1 / (60 + retrieved[0]["dense_rank"]) + 1 / (60 + retrieved[0]["bm25_rank"])
    assert retrieved[0]["score"] == pytest.approx(expected, abs=1e-6)


def test_bm25_scores_are_never_negative_in_tiny_corpora():
    docs = [tokenize("the brass key"), tokenize("the key")]
    scores = bm25_scores(docs, tokenize("key"))
    assert all(s > 0 for s in scores)
    assert bm25_scores([tokenize("only one doc")], tokenize("doc"))[0] > 0
    assert bm25_scores(docs, tokenize("painting")) == [0.0, 0.0]


def test_zero_top_k_or_zero_window():
    agent = rag_agent(*[tool_call("look")] * 3, top_k=0, recent=0)
    play(agent, OBSERVATIONS[:3])
    assert agent.last_retrieved == []
    assert agent._llm.received[-1][1].content.startswith("MEMORY:\n(empty)")


def test_probe_does_not_write_memory_nor_change_last_query_and_counts_apart():
    answer_call = AIMessage(content="", tool_calls=[{"name": "answer_question", "args": {"answer": "kitchen"}, "id": "c"}])
    agent = rag_agent(*[tool_call("look")] * 3, answer_call)
    play(agent, OBSERVATIONS[:3])
    last_query, last_retrieved = agent.last_query, list(agent.last_retrieved)
    before = agent.get_metrics()
    answer = agent.answer_probe("Where is the brass key?", OBSERVATIONS[3])
    after = agent.get_metrics()
    assert answer == "kitchen"
    # El sondeo cierra la transición pendiente (turno 3) y no indexa nada más
    assert len(agent.triples) == 3
    assert (agent.last_query, agent.last_retrieved) == (last_query, last_retrieved)
    assert after["probe_embedding_tokens"] == len(tokenize("Where is the brass key?"))
    # Los tokens de jugar solo suben por indexar el triple pendiente
    assert after["embedding_tokens"] - before["embedding_tokens"] == len(tokenize(agent.triples[-1]["text"]))


def test_embedding_metrics_are_per_game():
    agent = rag_agent(*[tool_call("look")] * 6)
    play(agent, OBSERVATIONS[:3])
    snapshot = agent.get_metrics()
    # 2 triples indexados + 1 consulta: en los turnos 1 y 2 no hay candidatos fuera de la ventana reciente
    assert snapshot["embedding_calls"] == 3
    agent.reset()
    play(agent, OBSERVATIONS[:3])
    delta = metrics_delta(snapshot, agent.get_metrics())
    assert delta["embedding_calls"] == 3
    assert delta["embedding_tokens"] == snapshot["embedding_tokens"]
    assert delta["total_memories_indexed"] == 2


def test_embedding_errors_are_not_hidden():
    agent = RAGMemoryAgent(config=AgentConfig(**{**OFFLINE.__dict__, "rag_recent_window": 0}))
    agent._llm = FakeToolModel(responses=[tool_call("look")] * 2, received=[])
    agent.answer(OBSERVATIONS[0], INFOS)
    with pytest.raises(RuntimeError, match="embeddings"):
        agent.answer(OBSERVATIONS[1], INFOS)


def test_representation_is_linear_and_has_no_vectors():
    agent = rag_agent(*[tool_call("look")] * 5)
    play(agent, OBSERVATIONS)
    rep = agent.get_representation()
    assert "graph_data" not in rep
    assert len(rep["memories"]) == 4
    assert rep["vector_dimension"] == 64
    assert rep["recent_turns"] == [4]
    assert agent.get_representation_summary()["stats"]["stored_items_count"] == 4
