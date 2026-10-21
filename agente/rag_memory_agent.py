from __future__ import annotations

import random
import re
import time
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores.in_memory import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from agente.base import BaseAgent
from agente.config import AgentConfig


class LocalFallbackEmbeddings(Embeddings):
    """Embeddings determinísticos ligeros basados en proyección de n-gramas de palabras
    utilizados automáticamente cuando el endpoint de embeddings en las 2x RTX 4090 no esté disponible.
    """

    def __init__(self, size: int = 128) -> None:
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.size, dtype=np.float32)
        words = re.findall(r"\w+", text.lower())
        if not words:
            return vec.tolist()
        for w in words:
            idx = abs(hash(w)) % self.size
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


RAG_SYSTEM_PROMPT = """You are an autonomous agent with a retrieval-augmented memory (RAG) playing an interactive text adventure game in TextWorld.
You can retrieve relevant past memories and experiences to inform your current decision.

RULES:
1. You must select EXACTLY ONE action from the list of 'VALID COMMANDS'.
2. Respond ONLY with the text of the chosen command, without explanations, reasoning, quotes, or additional text.
"""


class RAGMemoryAgent(BaseAgent):
    """Agente con Memoria Avanzada (RAG - Retrieval-Augmented Generation) utilizando LangChain.
    En lugar de saturar la ventana de contexto linealmente, fragmenta e indexa semánticamente
    las observaciones, habitaciones descubiertas, objetos y acciones previas en un almacén vectorial.
    En cada turno, recupera las memorias más afines al estado actual para enriquecer el razonamiento del LLM.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        super().__init__(
            name="Agente Memoria Avanzada (RAG LangChain)",
            agent_type="rag_memory",
            description="Memoria vectorial semántica con LangChain para recuperar experiencias y hechos relevantes.",
        )
        self.config = config or AgentConfig()
        self.vector_store: InMemoryVectorStore | None = None
        self.embeddings: Embeddings | None = None
        self.total_memories_stored: int = 0
        self.last_query: str = ""
        self.last_retrieved_memories: list[dict[str, Any]] = []

        # Métricas computacionales
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.api_calls_count: int = 0

        self._llm: ChatOpenAI | None = None
        self._init_components()

    def _init_components(self) -> None:
        # 1. Intentar inicializar embeddings remotos en 2x 4090 o usar fallback
        try:
            self.embeddings = OpenAIEmbeddings(
                base_url=self.config.embedding_base_url,
                api_key=self.config.embedding_api_key,
                model=self.config.embedding_model,
                timeout=10.0,
                max_retries=1,
                check_embedding_ctx_length=False,
            )
            # Probar generación para validar conectividad con el endpoint
            self.embeddings.embed_query("probe text")
            self.vector_store = InMemoryVectorStore(self.embeddings)
        except Exception:
            self.embeddings = LocalFallbackEmbeddings()
            self.vector_store = InMemoryVectorStore(self.embeddings)

        # 2. Inicializar cliente LLM
        try:
            self._llm = ChatOpenAI(
                base_url=self.config.llm_base_url,
                api_key=self.config.llm_api_key,
                model=self.config.llm_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.request_timeout,
                max_retries=1,
            )
        except Exception:
            self._llm = None

    def reset(self) -> None:
        """Limpia el almacén vectorial de memoria al reiniciar la partida."""
        if self.embeddings is None:
            self.embeddings = LocalFallbackEmbeddings()
        self.vector_store = InMemoryVectorStore(self.embeddings)
        self.total_memories_stored = 0
        self.current_step = 0
        self.last_query = ""
        self.last_retrieved_memories.clear()

    def _store_experience(self, text: str, category: str, extra_meta: dict[str, Any] | None = None) -> None:
        """Almacena un fragmento estructurado de conocimiento en la memoria vectorial."""
        if not self.vector_store or not text.strip():
            return

        meta = {
            "step": self.current_step,
            "category": category,
            **(extra_meta or {}),
        }
        doc = Document(page_content=text.strip(), metadata=meta)
        try:
            self.vector_store.add_documents([doc])
            self.total_memories_stored += 1
        except Exception:
            # Si los embeddings remotos fallan dinámicamente, cambiar a fallback local
            self.embeddings = LocalFallbackEmbeddings()
            self.vector_store = InMemoryVectorStore(self.embeddings)
            self.vector_store.add_documents([doc])
            self.total_memories_stored += 1

    def _retrieve_relevant_memories(self, query: str) -> list[str]:
        """Recupera los top-k recuerdos semánticamente más similares a la consulta actual."""
        self.last_query = query
        self.last_retrieved_memories.clear()
        if not self.vector_store or self.total_memories_stored == 0:
            return []

        try:
            k = max(1, self.config.rag_top_k)
            docs_with_scores = self.vector_store.similarity_search_with_score(query, k=k)
            recalled_texts: list[str] = []
            for d, score in docs_with_scores:
                recalled_texts.append(d.page_content)
                self.last_retrieved_memories.append({
                    "id": getattr(d, "id", None),
                    "text": d.page_content,
                    "metadata": dict(d.metadata) if hasattr(d, "metadata") else {},
                    "score": round(float(score), 4),
                })
            return recalled_texts
        except Exception:
            try:
                docs = self.vector_store.similarity_search(query, k=max(1, self.config.rag_top_k))
                recalled_texts = [d.page_content for d in docs]
                self.last_retrieved_memories = [
                    {
                        "id": getattr(d, "id", None),
                        "text": d.page_content,
                        "metadata": dict(d.metadata) if hasattr(d, "metadata") else {},
                        "score": 1.0,
                    }
                    for d in docs
                ]
                return recalled_texts
            except Exception:
                return []

    def answer(self, observation: str, valid_commands: list[str]) -> str:
        self.current_step += 1
        t_start = time.time()

        if not valid_commands:
            return "look"

        # 1. Almacenar la nueva observación recibida en la memoria RAG (en inglés para el modelo)
        self._store_experience(
            text=f"Turn {self.current_step}: {observation}",
            category="observation",
        )

        # 2. Recuperar recuerdos afines usando la observación actual como consulta
        recalled = self._retrieve_relevant_memories(observation)
        if recalled:
            recalled_context = "\n".join(f"- Memory {i+1}: {mem}" for i, mem in enumerate(recalled))
        else:
            recalled_context = "(No relevant memories retrieved yet; beginning of exploration)."

        # 3. Formular prompt enriquecido con contexto RAG (estrictamente en inglés para el modelo)
        commands_list_str = "\n".join(f"- {cmd}" for cmd in valid_commands)
        user_message_content = (
            f"RELEVANT RETRIEVED MEMORIES (RAG Memory):\n{recalled_context}\n\n"
            f"CURRENT OBSERVATION:\n{observation}\n\n"
            f"VALID COMMANDS (choose exactly one):\n{commands_list_str}\n\n"
            f"Based on your memories and current observation, what is your exact next action?"
        )

        messages: list[BaseMessage] = [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=user_message_content),
        ]

        raw_action = ""
        prompt_tokens = 0
        completion_tokens = 0

        try:
            if self._llm is None:
                self._init_components()

            if self._llm is None:
                raise RuntimeError(
                    f"No se pudo inicializar el cliente LLM para el modelo '{self.config.llm_model}' en {self.config.llm_base_url}"
                )

            self.api_calls_count += 1
            response = self._llm.invoke(messages)
            raw_action = str(response.content)

            meta = getattr(response, "response_metadata", {}) or {}
            usage = meta.get("token_usage") or getattr(response, "usage_metadata", None) or {}
            if isinstance(usage, dict):
                prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            else:
                prompt_tokens = sum(len(m.content) for m in messages) // 4
                completion_tokens = len(raw_action) // 4

        except Exception as exc:
            # Sin fallbacks: ante cualquier caída del modelo se levanta error para terminar el test inmediatamente
            raise RuntimeError(
                f"Error crítico en el modelo LLM '{self.config.llm_model}' ({self.config.llm_base_url}): {exc}"
            ) from exc

        elapsed_ms = (time.time() - t_start) * 1000.0
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_latency_ms += elapsed_ms

        chosen_action = self.clean_and_match_command(raw_action, valid_commands)

        # 4. Almacenar también la acción tomada en el almacén de memoria episódica (en inglés para el modelo)
        self._store_experience(
            text=f"At turn {self.current_step}, executed action '{chosen_action}' after observation: {observation[:120]}...",
            category="action_decision",
        )

        return chosen_action

    def get_metrics(self) -> dict[str, Any]:
        total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        avg_latency = (
            round(self.total_latency_ms / max(1, self.api_calls_count or self.current_step), 1)
        )
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": total_tokens,
            "avg_inference_latency_ms": avg_latency,
            "api_calls": self.api_calls_count,
            "estimated_cost_usd": 0.0,
            "total_memories_indexed": self.total_memories_stored,
            "status": "online",
            "is_mock": False,
        }

    def get_representation(self) -> dict[str, Any]:
        """Devuelve la representación vectorial detallada, estructurada y topológica de la memoria RAG."""
        raw_items: list[dict[str, Any]] = []
        if self.vector_store and hasattr(self.vector_store, "store"):
            raw_items = list(self.vector_store.store.values())

        memories: list[dict[str, Any]] = []
        vectors: list[list[float]] = []

        retrieved_texts = {m.get("text", "") for m in self.last_retrieved_memories}
        retrieved_ids = {m.get("id") for m in self.last_retrieved_memories if m.get("id")}
        scores_by_text = {m.get("text", ""): m.get("score") for m in self.last_retrieved_memories}
        scores_by_id = {m.get("id"): m.get("score") for m in self.last_retrieved_memories if m.get("id")}

        categories_count: dict[str, int] = {}

        for item in raw_items:
            m_id = str(item.get("id", ""))
            m_text = str(item.get("text", "")).strip()
            m_meta = dict(item.get("metadata", {}))
            m_step = int(m_meta.get("step", 0))
            m_cat = str(m_meta.get("category", "observation"))
            m_vec = item.get("vector") or []

            categories_count[m_cat] = categories_count.get(m_cat, 0) + 1

            is_ret = (m_id in retrieved_ids) or (m_text in retrieved_texts)
            score = scores_by_id.get(m_id) or scores_by_text.get(m_text)

            v_norm = float(np.linalg.norm(m_vec)) if m_vec else 0.0

            memory_obj = {
                "id": m_id,
                "step": m_step,
                "category": m_cat,
                "text": m_text,
                "vector_dim": len(m_vec),
                "vector_sample": [round(float(x), 4) for x in m_vec[:8]] if m_vec else [],
                "vector_norm": round(v_norm, 4),
                "is_retrieved": is_ret,
                "retrieval_score": score,
                "vector": [float(x) for x in m_vec] if m_vec else [],
            }
            memories.append(memory_obj)
            if m_vec:
                vectors.append([float(x) for x in m_vec])

        # Ordenar cronológicamente por step
        memories.sort(key=lambda m: (m["step"], m["category"] != "observation", m["id"]))

        n_mems = len(memories)

        # 1. Calcular Coordenadas 2D para el Grafo
        pca_coords: list[tuple[float, float]] = []
        if n_mems == 0:
            pca_coords = []
        elif n_mems == 1:
            pca_coords = [(0.0, 0.0)]
        elif n_mems == 2:
            pca_coords = [(-80.0, 0.0), (80.0, 0.0)]
        else:
            try:
                X = np.array(vectors, dtype=np.float32)
                Xc = X - np.mean(X, axis=0)
                _, _, vt = np.linalg.svd(Xc, full_matrices=False)
                proj = np.dot(Xc, vt[:2].T)
                span_x = float(np.ptp(proj[:, 0])) or 1.0
                span_y = float(np.ptp(proj[:, 1])) or 1.0
                scale = 260.0 / max(span_x, span_y, 0.001)
                mean_x = float(np.mean(proj[:, 0]))
                mean_y = float(np.mean(proj[:, 1]))
                pca_coords = [
                    (round((float(p[0]) - mean_x) * scale, 2), round((float(p[1]) - mean_y) * scale, 2))
                    for p in proj
                ]
            except Exception:
                pca_coords = []

        if len(pca_coords) != n_mems:
            pca_coords = []
            for idx in range(n_mems):
                angle = (2.0 * np.pi * idx) / max(1, n_mems)
                radius = 70.0 + (idx % 3) * 35.0
                pca_coords.append((round(radius * np.cos(angle), 2), round(radius * np.sin(angle), 2)))

        nodes: list[dict[str, Any]] = []
        for idx, mem in enumerate(memories):
            px, py = pca_coords[idx]
            tx = -140.0 + (idx * 45.0)
            ty = -30.0 if mem["category"] == "observation" else 30.0

            nodes.append({
                "id": mem["id"],
                "step": mem["step"],
                "category": mem["category"],
                "text": mem["text"],
                "label": f"P{mem['step']}: {mem['category'][:3].upper()}",
                "is_retrieved": mem["is_retrieved"],
                "retrieval_score": mem["retrieval_score"],
                "x": px,
                "y": py,
                "pca_coord": (px, py),
                "timeline_coord": (round(tx, 2), round(ty, 2)),
                "vector_norm": mem["vector_norm"],
                "vector_sample": mem["vector_sample"],
            })

        # 2. Calcular aristas (conexiones)
        edges: list[dict[str, Any]] = []
        # Conexiones cronológicas paso a paso
        for i in range(len(nodes) - 1):
            edges.append({
                "source": nodes[i]["id"],
                "target": nodes[i + 1]["id"],
                "type": "chronological",
                "label": "flujo temporal",
                "weight": 1.0,
            })

        # Conexiones de afinidad semántica por similitud coseno
        if len(vectors) >= 2:
            try:
                for i in range(len(memories)):
                    v1 = memories[i]["vector"]
                    if not v1:
                        continue
                    v1_norm = memories[i]["vector_norm"]
                    if v1_norm <= 0:
                        continue
                    for j in range(i + 1, len(memories)):
                        if j == i + 1:
                            continue
                        v2 = memories[j]["vector"]
                        if not v2 or len(v2) != len(v1):
                            continue
                        v2_norm = memories[j]["vector_norm"]
                        if v2_norm <= 0:
                            continue
                        dot = float(np.dot(v1, v2))
                        cosine_sim = dot / (v1_norm * v2_norm)
                        if cosine_sim >= 0.65:
                            edges.append({
                                "source": memories[i]["id"],
                                "target": memories[j]["id"],
                                "type": "semantic",
                                "similarity": round(cosine_sim, 3),
                                "label": f"{int(cosine_sim * 100)}%",
                                "weight": round(cosine_sim, 2),
                            })
            except Exception:
                pass

        total_bytes = sum(len(m["text"].encode("utf-8", errors="ignore")) for m in memories)
        vector_dim = len(vectors[0]) if vectors else (getattr(self.embeddings, "size", 128))

        # Volcado en texto plano estructurado
        pt_lines: list[str] = [
            "=== ALMACÉN VECTORIAL SEMÁNTICO (RAG) ===",
            f"Agente: {self.name}",
            f"Modelo Embeddings: {self.config.embedding_model}",
            f"Dimensión Vectorial: {vector_dim}d",
            f"Top-K Recuperación: {self.config.rag_top_k}",
            f"Total Fragmentos Indexados: {n_mems}",
            f"Última Consulta: {self.last_query or '(Sin consultas aún)'}",
            f"Fragmentos Recuperados en Último Turno: {len(self.last_retrieved_memories)}",
            "",
            "--- RECUERDOS RECUPERADOS RECIENTES ---",
        ]
        if not self.last_retrieved_memories:
            pt_lines.append("(No se han recuperado recuerdos aún)")
        else:
            for idx, r in enumerate(self.last_retrieved_memories):
                score_str = f"Score: {r.get('score', 'N/A')}"
                pt_lines.append(f"[{idx+1}] [{score_str}] {r.get('text', '')}")

        pt_lines.extend([
            "",
            "--- TODOS LOS FRAGMENTOS EN EL ALMACÉN VECTORIAL ---",
        ])
        if not memories:
            pt_lines.append("(Almacén vectorial vacío)")
        else:
            for idx, mem in enumerate(memories):
                pt_lines.append(
                    f"Chunk #{idx+1} [Paso {mem['step']} | {mem['category'].upper()} | {mem['vector_dim']}d]"
                )
                pt_lines.append(f"Texto: {mem['text']}")
                if mem.get("vector_sample"):
                    pt_lines.append(f"Muestra Vector: {mem['vector_sample']} (norm: {mem['vector_norm']})")
                if mem.get("is_retrieved"):
                    pt_lines.append(f"Estado: 🟢 Recuperado en último turno (Score: {mem['retrieval_score']})")
                pt_lines.append("")

        plain_text = "\n".join(pt_lines)

        return {
            "type": "rag",
            "agent_type": "rag_memory",
            "name": self.name,
            "filename": "almacen_vectorial.idx",
            "title": "Almacén Vectorial Semántico (RAG)",
            "description": "Indexa semánticamente observaciones y decisiones episódicas en un espacio de embeddings multidimensional para recuperación afín dirigida por relevancia.",
            "plain_text": plain_text,
            "total_memories": n_mems,
            "vector_dimension": vector_dim,
            "embedding_model": self.config.embedding_model,
            "top_k": self.config.rag_top_k,
            "last_query": self.last_query,
            "last_retrieved": self.last_retrieved_memories,
            "categories_count": categories_count,
            "memories": [
                {k: v for k, v in m.items() if k != "vector"}
                for m in memories
            ],
            "graph_data": {
                "nodes": nodes,
                "edges": edges,
            },
            "stats": {
                "stored_items_count": n_mems,
                "memory_size_bytes": total_bytes + (n_mems * vector_dim * 4),
                "turns_remembered": max((m["step"] for m in memories), default=0),
                "vector_dimension": vector_dim,
                "retrieved_count": len(self.last_retrieved_memories),
                "status": "active" if n_mems > 0 else "empty",
            },
        }

