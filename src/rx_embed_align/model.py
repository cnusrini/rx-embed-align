# SPDX-License-Identifier: Apache-2.0
"""Encoder interface and a lightweight offline lexical baseline.

HashingEncoder is untrained and is not a biomedical transformer. Its stable
fingerprint binds saved vectors to the same feature definition at query time.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from rx_embed_align.noise import ABBREVIATIONS

FloatMatrix = NDArray[np.float32]


class Encoder(Protocol):
    """Custom encoders must identify their weights, tokenizer, and preprocessing."""

    @property
    def fingerprint(self) -> str:
        """Stable model/configuration identifier."""
        ...

    def encode(self, texts: Sequence[str]) -> FloatMatrix:
        """Return a finite matrix with shape (len(texts), dimensions)."""
        ...


class HashingEncoder:
    """Deterministic token and character-trigram baseline; no downloads."""

    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions

    @property
    def fingerprint(self) -> str:
        return f"hashing-v1:{self.dimensions}"

    def encode(self, texts: Sequence[str]) -> FloatMatrix:
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        inverse = {v: k for k, v in ABBREVIATIONS.items()}
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?|%", text.lower())
            tokens = [inverse.get(token, token) for token in tokens]
            features = [f"word:{token}" for token in tokens]
            for token in tokens:
                padded = f"^{token}$"
                features.extend(f"tri:{padded[i : i + 3]}" for i in range(len(padded) - 2))
            for feature in features:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                column = int.from_bytes(digest, "little") % self.dimensions
                vectors[row, column] += 1
        return vectors
