"""Embedding provider implementations for Feed ML."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer

from app.config import Settings
from app.domain import ContentSnapshot
from app.models import MLItemFeature


class EmbeddingProvider(ABC):
    """Abstract embedding provider."""

    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of texts."""

    @abstractmethod
    async def blend_user_embeddings(self, embeddings: Sequence[Sequence[float]]) -> List[float]:
        """Aggregate positive item embeddings into a user vector."""


class HashingSVDProvider(EmbeddingProvider):
    """Deterministic local embedding provider using hashing plus SVD."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.vectorizer = HashingVectorizer(
            n_features=settings.embedding_hashing_features,
            alternate_sign=False,
            norm=None,
        )

    async def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        matrix = self.vectorizer.transform([text or "" for text in texts])
        if len(texts) >= self.settings.embedding_min_batch_for_svd and len(texts) > 1:
            components = min(
                self.settings.embedding_dimensions,
                matrix.shape[1] - 1,
                len(texts) - 1,
            )
            if components > 1:
                reduced = TruncatedSVD(n_components=components, random_state=42).fit_transform(matrix)
                return [self._normalize_and_pad(row) for row in reduced]
        dense = matrix[:, : self.settings.embedding_dimensions].toarray()
        return [self._normalize_and_pad(row) for row in dense]

    async def blend_user_embeddings(self, embeddings: Sequence[Sequence[float]]) -> List[float]:
        if not embeddings:
            return [0.0] * self.settings.embedding_dimensions
        vectors = np.asarray(embeddings, dtype=np.float32)
        mean = vectors.mean(axis=0)
        return self._normalize_and_pad(mean)

    def build_item_text(self, item: MLItemFeature | ContentSnapshot) -> str:
        parts = [
            getattr(item, "caption", "") or "",
            " ".join(getattr(item, "hashtags", []) or []),
            getattr(item, "gig_title", "") or "",
            getattr(item, "gig_urgency", "") or "",
            getattr(item, "location_name", "") or "",
        ]
        return " \n ".join(part.strip() for part in parts if part and part.strip())

    def _normalize_and_pad(self, values: Sequence[float]) -> List[float]:
        vector = np.asarray(values, dtype=np.float32)
        if vector.shape[0] < self.settings.embedding_dimensions:
            vector = np.pad(vector, (0, self.settings.embedding_dimensions - vector.shape[0]))
        else:
            vector = vector[: self.settings.embedding_dimensions]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.astype(float).tolist()
