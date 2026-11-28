"""Top-three relevance metrics and detailed query ranking records."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def score_run(
    queries: list[dict[str, Any]],
    search: Callable[[str, int], list[dict[str, float | str]]],
    top_k: int = 3,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Compute Hit Rate@k and MRR@k; keep every ranked result for inspection."""
    rows: list[dict[str, Any]] = []
    hits = 0
    reciprocal_ranks: list[float] = []
    for query in queries:
        results = search(query["query"], top_k)
        ranked_ids = [str(result["doc_id"]) for result in results]
        relevant = set(query["relevant_doc_ids"])
        first_rank = next((rank for rank, doc_id in enumerate(ranked_ids, 1)
                           if doc_id in relevant), None)
        hits += first_rank is not None
        reciprocal_ranks.append(1 / first_rank if first_rank is not None else 0.0)
        rows.append({
            "query_id": query["query_id"], "type": query["type"],
            "query": query["query"],
            "relevant_doc_ids": query["relevant_doc_ids"],
            "rankings": results, "first_relevant_rank": first_rank,
            "hit_at_3": first_rank is not None,
            "reciprocal_rank_at_3": reciprocal_ranks[-1],
        })
    count = len(queries)
    return {"hit_rate_at_3": hits / count, "mrr_at_3": sum(reciprocal_ranks) / count}, rows
