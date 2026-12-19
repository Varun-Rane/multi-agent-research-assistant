"""RAG retrieval evaluation metrics (Precision@K, Recall@K, MRR, NDCG@K)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top_k = list(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return round(hits / len(top_k), 4)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of relevant items found within the top-k retrieved items."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    top_k = set(list(retrieved_ids)[:k])
    hits = len(top_k & relevant_ids)
    return round(hits / len(relevant_ids), 4)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant item (0.0 if none found)."""
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at rank ``k`` for binary relevance."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top_k = list(retrieved_ids)[:k]
    if not top_k or not relevant_ids:
        return 0.0

    dcg = sum(
        1.0 / math.log2(idx + 1)
        for idx, item in enumerate(top_k, start=1)
        if item in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def evaluate_retrieval_batch(
    cases: Sequence[tuple[Sequence[str], set[str]]],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute macro-averaged Precision@K, Recall@K, MRR, and NDCG@K across queries."""
    if not cases:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    n = len(cases)
    p_sum = sum(precision_at_k(ret, rel, k) for ret, rel in cases)
    r_sum = sum(recall_at_k(ret, rel, k) for ret, rel in cases)
    mrr_sum = sum(reciprocal_rank(ret, rel) for ret, rel in cases)
    ndcg_sum = sum(ndcg_at_k(ret, rel, k) for ret, rel in cases)

    return {
        "precision_at_k": round(p_sum / n, 4),
        "recall_at_k": round(r_sum / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_k": round(ndcg_sum / n, 4),
    }
