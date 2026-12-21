"""Keep the test suite independent of local provider credentials."""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def offline_providers(monkeypatch, tmp_path):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "test.sqlite"))
    # Empty process variables take precedence over settings in a developer's .env.
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


class _HashEmbedder:
    """Deterministic lightweight bag-of-words embedder for offline tests."""

    dim = 32

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in query.lower().split():
            vec[abs(hash(token)) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


@pytest.fixture
def embedder():
    return _HashEmbedder()
