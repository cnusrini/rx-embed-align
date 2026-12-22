# SPDX-License-Identifier: Apache-2.0
"""Small, public-safe offline fixtures."""

from pathlib import Path

import pytest

from rx_embed_align.miner import load_concepts
from rx_embed_align.models import Concept

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def concepts() -> list[Concept]:
    return load_concepts(ROOT / "data/sample/sample_rxnorm_concepts.jsonl")
