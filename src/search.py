"""TF-IDF, sentence-transformer, and score-normalized hybrid retrieval."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


class RetrievalSystems:
    """Fit document representations once, then rank each query consistently."""

    def __init__(self, documents: list[dict[str, str]], model_name: str) -> None:
        self.documents = documents
        self.ids = [doc["id"] for doc in documents]
        # Include the short topic label as searchable context; preserve source text.
        self.texts = [f"{doc['topic']}. {doc['text']}" for doc in documents]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)
        self.model = SentenceTransformer(model_name)
        # Normalize once; then a dot product is cosine similarity.
        self.embedding_matrix = self.model.encode(
            self.texts, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=True,
        )

    def _rank(self, scores: np.ndarray, top_k: int) -> list[dict[str, float | str]]:
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {"doc_id": self.ids[index], "score": float(scores[index])}
            for index in order
        ]

    def keyword(self, query: str, top_k: int = 3) -> list[dict[str, float | str]]:
        """TF-IDF query vector and cosine similarity against all document vectors."""
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        return self._rank(scores, top_k)

    def semantic(self, query: str, top_k: int = 3) -> list[dict[str, float | str]]:
        """Encode the query in the same model space and rank by cosine similarity."""
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scores = self.embedding_matrix @ query_vector
        return self._rank(scores, top_k)

    @staticmethod
    def _minmax(scores: np.ndarray) -> np.ndarray:
        """Put two differently scaled score lists on a comparable 0..1 scale."""
        low, high = float(scores.min()), float(scores.max())
        if high - low < 1e-12:
            return np.zeros_like(scores)
        return (scores - low) / (high - low)

    def hybrid(self, query: str, top_k: int = 3, semantic_weight: float = 0.5) -> list[dict[str, float | str]]:
        """Average per-query min-max normalized TF-IDF and embedding scores."""
        query_vector = self.vectorizer.transform([query])
        keyword_scores = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        dense_query = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        semantic_scores = self.embedding_matrix @ dense_query
        combined = ((1 - semantic_weight) * self._minmax(keyword_scores)
                    + semantic_weight * self._minmax(semantic_scores))
        return self._rank(combined, top_k)
