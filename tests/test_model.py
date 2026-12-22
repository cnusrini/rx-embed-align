# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from pydantic import ValidationError

from rx_embed_align.model import HashingEncoder
from rx_embed_align.models import AlignmentCandidate, Concept, Triplet


def test_encoder() -> None:
    encoder = HashingEncoder(32)
    assert encoder.fingerprint == "hashing-v1:32"
    assert encoder.encode([]).shape == (0, 32)
    assert np.array_equal(
        encoder.encode(["Oral Tablet 500 MG"]), encoder.encode(["oral tab 500 mg"])
    )
    assert not np.array_equal(encoder.encode(["500 mg"]), encoder.encode(["325 mg"]))
    with pytest.raises(ValueError):
        HashingEncoder(1)


def test_models() -> None:
    with pytest.raises(ValidationError):
        Concept(rxcui=" ", canonical_name="drug", tty="SCD")
    with pytest.raises(ValidationError):
        Triplet(anchor_noisy="drug", positive_rxcui="1", hard_negative_rxcui="1")
    with pytest.raises(ValidationError):
        AlignmentCandidate(rxcui="1", canonical_name="drug", tty="SCD", raw_score=float("nan"))
    with pytest.raises(ValidationError):
        AlignmentCandidate(rxcui="1", canonical_name="drug", tty="SCD", raw_score=0.5, confidence=2)
