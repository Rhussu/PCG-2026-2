from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores.in_memory import InMemoryVectorStore

from agente.config import AgentConfig
from agente.embeddings import CountingEmbeddings
from agente.llm_base import LLMAgentBase

# Constante de Reciprocal Rank Fusion (valor estándar de Cormack et al., 2009)
RRF_K = 60
# Parámetros estándar de BM25
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_scores(docs: list[list[str]], query: list[str]) -> list[float]:
    """Puntajes BM25 de cada documento (ya tokenizado) para la consulta. Usa el IDF de Lucene,
    log(1 + (N - df + 0.5) / (df + 0.5)), que nunca es negativo aunque el corpus sea diminuto
    (el de BM25Okapi sí lo es cuando un término aparece en más de la mitad de los documentos).
    """
    n_docs = len(docs)
    if n_docs == 0:
        return []
    avgdl = sum(len(d) for d in docs) / n_docs or 1.0
    df = Counter(term for d in docs for term in set(d))
    freqs = [Counter(d) for d in docs]
    scores = []
    for doc, tf in zip(docs, freqs):
        norm = BM25_K1 * (1 - BM25_B + BM25_B * len(doc) / avgdl)
        score = 0.0
        for term in set(query):
            if tf[term]:
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * (BM25_K1 + 1) / (tf[term] + norm)
        scores.append(score)
    return scores


class RAGMemoryAgent(LLMAgentBase):
    """Agente con memoria RAG híbrida. Cada transición se indexa como un triple episódico
    observación → acción → resultado. En cada turno muestra los últimos turnos y recupera los top-k triples
    anteriores por fusión RRF de dos rankings: similitud de embeddings (bge-m3 en CPU, `pcg-bge-m3`) y BM25.
    La consulta es solo la observación actual (el objetivo no se repite: recordarlo es parte de lo que se mide).
    """

    def __init__(self, config: AgentConfig | None = None, embeddings: Embeddings | None = None) -> None:
        super().__init__(
            name="Agente Memoria RAG Híbrida",
            agent_type="rag_memory",
            description="Triples episódicos recuperados por embeddings + BM25 (fusión RRF) y ventana de turnos recientes.",
            config=config,
        )
        self.embeddings = embeddings or CountingEmbeddings(
            base_url=self.config.embedding_base_url,
            api_key=self.config.embedding_api_key,
            model=self.config.embedding_model,
            timeout=self.config.request_timeout,
        )
        self.vector_store = InMemoryVectorStore(self.embeddings)
        self.triples: list[dict[str, Any]] = []
        self.vector_dimension: int | None = None
        self.last_query: str = ""
        self.last_retrieved: list[dict[str, Any]] = []
        # Embeddings de las consultas de los sondeos: se cuentan aparte, como el resto del costo de sondear
        self.probe_embedding_tokens: int = 0

    def reset_memory(self) -> None:
        """Vacía el almacén y los triples al comenzar una nueva partida."""
        self.vector_store = InMemoryVectorStore(self.embeddings)
        self.triples = []
        self.last_query = ""
        self.last_retrieved = []

    @staticmethod
    def triple_text(turn: int, observation: str, action: str, result: str) -> str:
        return (
            f"[Turn {turn}] Observation: {observation}\n"
            f"[Turn {turn}] Action: {action}\n"
            f"[Turn {turn}] Result: {result}"
        )

    def observe(self, observation: str, action: str, result: str) -> None:
        turn = len(self.triples) + 1
        text = self.triple_text(turn, observation.strip(), action.strip(), result.strip())
        self.vector_store.add_documents([Document(page_content=text, metadata={"turn": turn})], ids=[f"turn-{turn}"])
        self.triples.append({"turn": turn, "observation": observation.strip(), "action": action.strip(), "text": text})

    def _split(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Separa los triples en candidatos a recuperar y ventana reciente (que siempre se muestra)."""
        window = max(0, self.config.rag_recent_window)
        cut = max(0, len(self.triples) - window)
        return self.triples[:cut], self.triples[cut:]

    def _retrieve(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Top-k candidatos por fusión RRF de los rankings de embeddings y de BM25 (desempate: el más reciente)."""
        k = self.config.rag_top_k
        if not candidates or k <= 0 or not query.strip():
            return []
        cutoff = candidates[-1]["turn"]
        query_vector = self.embeddings.embed_query(query)
        self.vector_dimension = len(query_vector)
        dense = self.vector_store.similarity_search_with_score_by_vector(
            query_vector, k=len(candidates), filter=lambda doc: doc.metadata["turn"] <= cutoff
        )
        dense_rank = {doc.metadata["turn"]: (rank, float(score)) for rank, (doc, score) in enumerate(dense, 1)}

        scores = bm25_scores([tokenize(t["text"]) for t in candidates], tokenize(query))
        # Solo entran al ranking BM25 los triples que comparten algún término con la consulta
        lexical = sorted(
            ((s, t["turn"]) for s, t in zip(scores, candidates) if s > 0), key=lambda pair: (-pair[0], -pair[1])
        )
        bm25_rank = {turn: (rank, score) for rank, (score, turn) in enumerate(lexical, 1)}

        fused = []
        for triple in candidates:
            turn = triple["turn"]
            d_rank, d_score = dense_rank.get(turn, (None, None))
            b_rank, b_score = bm25_rank.get(turn, (None, None))
            rrf = sum(1.0 / (RRF_K + r) for r in (d_rank, b_rank) if r is not None)
            fused.append({
                "turn": turn,
                "text": triple["text"],
                "score": round(rrf, 6),
                "dense_rank": d_rank,
                "dense_score": round(d_score, 4) if d_score is not None else None,
                "bm25_rank": b_rank,
                "bm25_score": round(b_score, 4) if b_score is not None else None,
            })
        fused.sort(key=lambda m: (-m["score"], -m["turn"]))
        return fused[:k]

    @staticmethod
    def _render(retrieved: list[dict[str, Any]], recent: list[dict[str, Any]]) -> str:
        sections = []
        if retrieved:
            lines = ["Relevant earlier turns (most relevant first):"]
            lines.extend(m["text"] for m in retrieved)
            sections.append("\n".join(lines))
        if recent:
            # Turnos contiguos: el resultado de cada uno es la observación del siguiente (y el del último, la actual)
            lines = ["Recent turns (oldest first):"]
            for t in recent:
                lines.append(f"[Turn {t['turn']}] Observation: {t['observation']}")
                lines.append(f"[Turn {t['turn']}] Action: {t['action']}")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def build_memory_context(self, observation: str) -> str:
        # Solo se recupera: la observación actual aún no está indexada (su triple se cierra con la siguiente)
        candidates, recent = self._split()
        retrieved = self._retrieve(observation, candidates)
        self.last_query = observation
        self.last_retrieved = retrieved
        return self._render(retrieved, recent)

    def probe_memory_context(self, question: str) -> str:
        # Misma memoria, con la pregunta como consulta; no cambia la última consulta que muestra la representación
        tokens_before = self.embeddings.tokens if isinstance(self.embeddings, CountingEmbeddings) else 0
        candidates, recent = self._split()
        context = self._render(self._retrieve(question, candidates), recent)
        if isinstance(self.embeddings, CountingEmbeddings):
            self.probe_embedding_tokens += self.embeddings.tokens - tokens_before
        return context

    def extra_metrics(self) -> dict[str, Any]:
        counters = self.embeddings.counters() if isinstance(self.embeddings, CountingEmbeddings) else {}
        return {
            "total_memories_indexed": len(self.triples),
            "embedding_calls": counters.get("calls", 0),
            # Tokens de embeddings de jugar (indexar triples y consultas de decisión); los de sondeos van aparte
            "embedding_tokens": counters.get("tokens", 0) - self.probe_embedding_tokens,
            "embedding_latency_ms": round(counters.get("latency_ms", 0.0), 1),
            "probe_embedding_tokens": self.probe_embedding_tokens,
        }

    def get_representation(self) -> dict[str, Any]:
        """Triples indexados y última recuperación (con los rankings de embeddings, BM25 y RRF). Tamaño O(n)."""
        retrieved_by_turn = {m["turn"]: m for m in self.last_retrieved}
        _, recent = self._split()
        recent_turns = [t["turn"] for t in recent]
        memories = [
            {
                "id": f"turn-{t['turn']}",
                "step": t["turn"],
                "category": "triple",
                "text": t["text"],
                "is_recent": t["turn"] in recent_turns,
                "is_retrieved": t["turn"] in retrieved_by_turn,
                "retrieval_score": retrieved_by_turn.get(t["turn"], {}).get("score"),
            }
            for t in self.triples
        ]

        pt_lines = [
            "=== MEMORIA RAG HÍBRIDA (embeddings + BM25, fusión RRF) ===",
            f"Agente: {self.name}",
            f"Modelo de embeddings: {self.config.embedding_model} ({self.vector_dimension or '?'}d)",
            f"Top-k: {self.config.rag_top_k} · Turnos recientes: {self.config.rag_recent_window}",
            f"Triples indexados: {len(self.triples)}",
            f"Última consulta: {self.last_query or '(sin consultas aún)'}",
            "",
            "--- RECUPERADOS EN EL ÚLTIMO TURNO ---",
        ]
        if not self.last_retrieved:
            pt_lines.append("(ninguno)")
        for m in self.last_retrieved:
            pt_lines.append(
                f"[RRF {m['score']} | emb #{m['dense_rank']} | bm25 #{m['bm25_rank'] or '-'}] {m['text']}"
            )
        pt_lines.extend(["", f"--- TURNOS RECIENTES: {recent_turns or '(ninguno)'} ---", "", "--- TRIPLES ---"])
        pt_lines.extend(m["text"] + "\n" for m in memories)

        total_bytes = sum(len(m["text"].encode("utf-8", errors="ignore")) for m in memories)
        return {
            "type": "rag",
            "agent_type": "rag_memory",
            "name": self.name,
            "filename": "almacen_vectorial.idx",
            "title": "Memoria RAG Híbrida",
            "description": "Triples episódicos observación → acción → resultado, recuperados por embeddings y BM25 con fusión RRF, más una ventana de turnos recientes.",
            "plain_text": "\n".join(pt_lines),
            "total_memories": len(memories),
            "vector_dimension": self.vector_dimension,
            "embedding_model": self.config.embedding_model,
            "top_k": self.config.rag_top_k,
            "recent_window": self.config.rag_recent_window,
            "last_query": self.last_query,
            "last_retrieved": self.last_retrieved,
            "recent_turns": recent_turns,
            "memories": memories,
            "stats": {
                "stored_items_count": len(memories),
                "memory_size_bytes": total_bytes + len(memories) * (self.vector_dimension or 0) * 4,
                "turns_remembered": len(memories),
                "vector_dimension": self.vector_dimension,
                "retrieved_count": len(self.last_retrieved),
                "status": "active" if memories else "empty",
            },
        }
