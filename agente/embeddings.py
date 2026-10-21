from __future__ import annotations

import time

from langchain_core.embeddings import Embeddings
from openai import OpenAI


class CountingEmbeddings(Embeddings):
    """Embeddings de un endpoint compatible con OpenAI (Ollama `/v1/embeddings`) que cuentan llamadas, tokens
    y latencia. Sin fallback: si el endpoint falla se levanta un error.
    """

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0) -> None:
        self.base_url = base_url
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)
        self.calls: int = 0
        self.tokens: int = 0
        self.estimated_calls: int = 0
        self.latency_ms: float = 0.0

    def _request(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        """Pide los vectores al endpoint. Retorna los vectores y los tokens informados (None si no informó)."""
        response = self._client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        usage = getattr(response, "usage", None)
        return vectors, (usage.prompt_tokens if usage and usage.prompt_tokens else None)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        t_start = time.time()
        try:
            vectors, tokens = self._request(texts)
        except Exception as exc:
            raise RuntimeError(f"Error crítico en el modelo de embeddings '{self.model}' ({self.base_url}): {exc}") from exc
        self.latency_ms += (time.time() - t_start) * 1000.0
        self.calls += 1
        if tokens is None:
            # El servidor no informó uso: estimación aproximada de 4 caracteres por token
            tokens = sum(len(t) for t in texts) // 4
            self.estimated_calls += 1
        self.tokens += tokens
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def counters(self) -> dict[str, float]:
        return {"calls": self.calls, "tokens": self.tokens, "latency_ms": self.latency_ms}
