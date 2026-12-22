# SPDX-License-Identifier: Apache-2.0
"""Normalized cosine retrieval with portable, non-pickle persistence."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rx_embed_align.exceptions import IndexValidationError
from rx_embed_align.miner import validate_concepts
from rx_embed_align.model import Encoder, FloatMatrix, HashingEncoder
from rx_embed_align.models import AlignmentCandidate, AlignmentResult, Concept

Backend = Literal["numpy", "faiss", "hnsw"]


def _normalize(values: FloatMatrix, rows: int) -> FloatMatrix:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise IndexValidationError("encoder returned an invalid matrix shape")
    if not np.isfinite(matrix).all():
        raise IndexValidationError("vectors must be finite")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise IndexValidationError("vectors must have a finite nonzero norm")
    return np.asarray(matrix / norms, dtype=np.float32)


class DrugIndex:
    """Immutable canonical targets plus NumPy, FAISS, or HNSW cosine search.

    Serialized vectors are portable across backends. ANN structures are rebuilt
    at load time, trading startup cost for a small, auditable storage format.
    """

    def __init__(
        self,
        concepts: Iterable[Concept],
        vectors: FloatMatrix,
        encoder: Encoder,
        backend: Backend = "numpy",
    ) -> None:
        self.concepts = tuple(validate_concepts(concepts))
        if not self.concepts:
            raise IndexValidationError("index must contain at least one concept")
        self._vectors = _normalize(vectors, len(self.concepts)).copy()
        self.encoder = encoder
        self.backend = backend
        self._engine: Any = None
        dimensions = self._vectors.shape[1]
        if backend == "faiss":
            import faiss

            self._engine = faiss.IndexHNSWFlat(dimensions, 32, faiss.METRIC_INNER_PRODUCT)
            self._engine.hnsw.efSearch = 100
            self._engine.add(self._vectors)
        elif backend == "hnsw":
            import hnswlib

            self._engine = hnswlib.Index(space="cosine", dim=dimensions)
            self._engine.init_index(
                max_elements=len(self.concepts), ef_construction=100, M=16, random_seed=0
            )
            self._engine.add_items(self._vectors, np.arange(len(self.concepts)), num_threads=1)
            self._engine.set_ef(100)
        elif backend != "numpy":
            raise IndexValidationError(f"unknown backend: {backend}")

    @classmethod
    def build(
        cls,
        concepts: Iterable[Concept],
        encoder: Encoder | None = None,
        *,
        backend: Backend = "numpy",
    ) -> "DrugIndex":
        """Encode targets once; defaults to the untrained offline baseline."""
        records = validate_concepts(concepts)
        selected = encoder if encoder is not None else HashingEncoder()
        vectors = selected.encode([c.canonical_name for c in records])
        return cls(records, vectors, selected, backend)

    def search(self, query: str, *, top_k: int = 5) -> tuple[AlignmentCandidate, ...]:
        """Retrieve at most top_k candidates; uncalibrated confidence is None."""
        if not query.strip():
            raise IndexValidationError("query must not be blank")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise IndexValidationError("top_k must be a positive integer")
        vector = _normalize(self.encoder.encode([query]), 1)
        if vector.shape[1] != self._vectors.shape[1]:
            raise IndexValidationError("query embedding dimensions differ from index")
        count = min(top_k, len(self.concepts))
        if self.backend == "numpy":
            scores = (self._vectors @ vector.T).ravel()
            indices = np.argsort(-scores, kind="stable")[:count]
        elif self.backend == "faiss":
            _, labels = self._engine.search(vector, count)
            indices = labels[0]
        else:
            labels, _ = self._engine.knn_query(vector, k=count, num_threads=1)
            indices = labels[0]
        candidates = []
        for i in indices:
            concept = self.concepts[int(i)]
            score = float(np.clip(self._vectors[int(i)] @ vector[0], -1, 1))
            candidates.append(
                AlignmentCandidate(
                    rxcui=concept.rxcui,
                    canonical_name=concept.canonical_name,
                    tty=concept.tty,
                    raw_score=score,
                )
            )
        return tuple(sorted(candidates, key=lambda c: -c.raw_score))

    def save(self, directory: str | Path) -> None:
        """Write a new directory, never overwrite an existing artifact."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=False)
        metadata = {
            "format_version": 1,
            "encoder": self.encoder.fingerprint,
            "backend": self.backend,
            "concepts": [c.model_dump(mode="json") for c in self.concepts],
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        np.save(target / "vectors.npy", self._vectors, allow_pickle=False)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        encoder: Encoder | None = None,
        *,
        backend: Backend | None = None,
    ) -> "DrugIndex":
        """Validate metadata, encoder identity, and vectors before serving queries."""
        source = Path(directory)
        try:
            metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
            if metadata["format_version"] != 1:
                raise ValueError("unsupported format version")
            fingerprint = metadata["encoder"]
            if encoder is None:
                prefix, dimensions = fingerprint.split(":")
                if prefix != "hashing-v1":
                    raise ValueError("custom index requires its encoder")
                encoder = HashingEncoder(int(dimensions))
            if encoder.fingerprint != fingerprint:
                raise ValueError("encoder fingerprint mismatch")
            concepts = [Concept.model_validate(c) for c in metadata["concepts"]]
            vectors = np.load(source / "vectors.npy", allow_pickle=False)
            return cls(concepts, vectors, encoder, backend or metadata["backend"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise IndexValidationError(f"invalid saved index: {error}") from error


class DrugAligner:
    """Small facade for single and batch alignment against an existing index."""

    def __init__(self, index: DrugIndex) -> None:
        self.index = index

    def align(self, query: str, *, top_k: int = 5) -> AlignmentResult:
        """Align one nonempty query."""
        return AlignmentResult(query=query, candidates=self.index.search(query, top_k=top_k))

    def batch(self, queries: Iterable[str], *, top_k: int = 5) -> list[AlignmentResult]:
        """Preserve input order, including repeated descriptions."""
        return [self.align(query, top_k=top_k) for query in queries]
