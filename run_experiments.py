"""Run all three systems on the same frozen 12-query relevance set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.data import ROOT, load_documents, load_queries
from src.evaluation import score_run
from src.search import RetrievalSystems

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    docs = load_documents()
    queries = load_queries()
    systems = RetrievalSystems(docs, MODEL_NAME)
    methods = {
        "TF-IDF": systems.keyword,
        "Semantic": systems.semantic,
        "Hybrid": systems.hybrid,
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    all_results = {name: score_run(queries, method) for name, method in methods.items()}
    payload = {
        "model": MODEL_NAME,
        "document_count": len(docs),
        "query_count": len(queries),
        "metrics": {name: result[0] for name, result in all_results.items()},
        "runs": {name: result[1] for name, result in all_results.items()},
    }
    (results_dir / "evaluation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # One row per query per approach makes the full top-three ranking easy to filter.
    with (results_dir / "rankings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system", "query_id", "query_type", "query", "relevant_doc_ids",
                         "rank1", "score1", "rank2", "score2", "rank3", "score3",
                         "first_relevant_rank", "hit_at_3", "reciprocal_rank_at_3"])
        for name, (_, rows) in all_results.items():
            for row in rows:
                ranked = row["rankings"]
                flat = [value for item in ranked for value in (item["doc_id"], f"{item['score']:.6f}")]
                writer.writerow([name, row["query_id"], row["type"], row["query"],
                                 ",".join(row["relevant_doc_ids"]), *flat,
                                 row["first_relevant_rank"] or "", row["hit_at_3"],
                                 f"{row['reciprocal_rank_at_3']:.6f}"])
    print("Metric | " + " | ".join(methods))
    print("--- | " + " | ".join(["---:"] * len(methods)))
    for metric, label in (("hit_rate_at_3", "Hit Rate@3"), ("mrr_at_3", "MRR@3")):
        print(label + " | " + " | ".join(
            f"{all_results[name][0][metric]:.3f}" for name in methods
        ))
    print(f"Saved {results_dir / 'evaluation.json'} and {results_dir / 'rankings.csv'}")


if __name__ == "__main__":
    main()
