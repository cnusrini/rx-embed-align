# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import numpy as np
import pytest

from rx_embed_align import DrugAligner, DrugIndex
from rx_embed_align.exceptions import IndexValidationError, OntologyValidationError
from rx_embed_align.model import FloatMatrix, HashingEncoder
from rx_embed_align.models import Concept


@pytest.mark.parametrize("backend", ["numpy", "faiss", "hnsw"])
def test_backends(backend: str, concepts: list[Concept], tmp_path: Path) -> None:
    from typing import cast

    from rx_embed_align.index import Backend

    if backend != "numpy":
        pytest.importorskip("hnswlib" if backend == "hnsw" else "faiss")
    index = DrugIndex.build(concepts, backend=cast(Backend, backend))
    for concept in concepts:
        result = index.search(concept.canonical_name, top_k=1)
        assert result[0].rxcui == concept.rxcui
        assert result[0].raw_score == pytest.approx(1, abs=1e-6)
        assert result[0].confidence is None
    assert len(index.search("acetaminophen 500 mg tab", top_k=100)) == len(concepts)
    path = tmp_path / "index"
    index.save(path)
    loaded = DrugIndex.load(path)
    assert loaded.search("acetaminophen 500 mg tab") == index.search("acetaminophen 500 mg tab")
    aligner = DrugAligner(loaded)
    results = aligner.batch(["acetaminophen 500 mg tab", "acetaminophen 325 mg tab"], top_k=1)
    assert [r.candidates[0].rxcui for r in results] == ["SYN-001", "SYN-002"]
    with pytest.raises(FileExistsError):
        index.save(path)


class BrokenEncoder:
    fingerprint = "broken:v1"

    def __init__(self, matrix: FloatMatrix) -> None:
        self.matrix = matrix

    def encode(self, texts: object) -> FloatMatrix:
        return self.matrix


@pytest.mark.parametrize(
    "vectors",
    [
        np.zeros((1, 3)),
        np.ones((2, 3)),
        np.ones(3),
        np.ones((1, 0)),
        np.array([[float("nan")]]),
        np.array([[float("inf")]]),
        np.array([[3e38, 3e38]]),
    ],
)
def test_bad_vectors(vectors: FloatMatrix, concepts: list[Concept]) -> None:
    with np.errstate(over="ignore"), pytest.raises(IndexValidationError):
        DrugIndex.build(concepts[:1], BrokenEncoder(vectors))


def test_invalid_queries(concepts: list[Concept]) -> None:
    index = DrugIndex.build(concepts)
    for query in ["", "  ", "!!!"]:
        with pytest.raises(IndexValidationError):
            index.search(query)
    for k in [0, -1, True, 1.5]:
        with pytest.raises(IndexValidationError):
            index.search("drug", top_k=k)  # type: ignore[arg-type]
    with pytest.raises(IndexValidationError):
        DrugIndex.build([])
    with pytest.raises(OntologyValidationError):
        DrugIndex.build([concepts[0], concepts[0]])
    with pytest.raises(IndexValidationError):
        DrugIndex.build(concepts, backend="invalid")  # type: ignore[arg-type]
    index.encoder = HashingEncoder(32)
    with pytest.raises(IndexValidationError, match="dimensions"):
        index.search("drug")


def test_load_validation(tmp_path: Path, concepts: list[Concept]) -> None:
    with pytest.raises(IndexValidationError):
        DrugIndex.load(tmp_path / "absent")
    path = tmp_path / "index"
    DrugIndex.build(concepts).save(path)
    metadata_path = path / "metadata.json"
    original = metadata_path.read_text()
    with pytest.raises(IndexValidationError, match="fingerprint"):
        DrugIndex.load(path, HashingEncoder(32))
    for content in ["{broken", "null", "[]", "{}"]:
        metadata_path.write_text(content)
        with pytest.raises(IndexValidationError):
            DrugIndex.load(path)
    for key, value in [
        ("format_version", 99),
        ("encoder", "custom:v1"),
        ("backend", "unknown"),
        ("concepts", []),
        ("encoder", "hashing-v1:bad"),
    ]:
        data = json.loads(original)
        data[key] = value
        metadata_path.write_text(json.dumps(data))
        with pytest.raises(IndexValidationError):
            DrugIndex.load(path)
    metadata_path.write_text(original)
    np.save(path / "vectors.npy", np.zeros((1, 2)))
    with pytest.raises(IndexValidationError):
        DrugIndex.load(path)


def test_custom_encoder(tmp_path: Path, concepts: list[Concept]) -> None:
    encoder = BrokenEncoder(np.ones((1, 8), dtype=np.float32))
    index = DrugIndex.build(concepts[:1], encoder)
    index.save(tmp_path / "custom")
    loaded = DrugIndex.load(tmp_path / "custom", encoder, backend="numpy")
    assert loaded.search("anything")[0].rxcui == concepts[0].rxcui
