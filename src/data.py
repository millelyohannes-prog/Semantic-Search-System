"""Strict JSONL loading for the existing document collection and query labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line and reject malformed or duplicate records."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def load_documents(path: Path | None = None) -> list[dict[str, str]]:
    """Load and validate all 30 supplied documents without changing their text."""
    docs = load_jsonl(path or ROOT / "data" / "chapter2.jsonl")
    required = {"id", "topic", "dimension", "text"}
    if len(docs) != 30:
        raise ValueError(f"Expected the supplied 30 documents; found {len(docs)}")
    ids: set[str] = set()
    for row in docs:
        if not required.issubset(row) or not all(row[key] for key in required):
            raise ValueError("Each document must include non-empty id/topic/dimension/text")
        if row["id"] in ids:
            raise ValueError(f"Duplicate document id: {row['id']}")
        ids.add(row["id"])
    return docs


def load_queries(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the pre-labeled evaluation queries and validate their document IDs."""
    docs = load_documents()
    known_ids = {doc["id"] for doc in docs}
    queries = load_jsonl(path or ROOT / "data" / "queries.jsonl")
    if len(queries) < 10:
        raise ValueError("At least 10 evaluation queries are required")
    seen: set[str] = set()
    for row in queries:
        if not {"query_id", "type", "query", "relevant_doc_ids"}.issubset(row):
            raise ValueError(f"Incomplete query record: {row}")
        if row["query_id"] in seen:
            raise ValueError(f"Duplicate query id: {row['query_id']}")
        if not row["relevant_doc_ids"] or not set(row["relevant_doc_ids"]).issubset(known_ids):
            raise ValueError(f"Invalid relevance labels for {row['query_id']}")
        seen.add(row["query_id"])
    return queries
