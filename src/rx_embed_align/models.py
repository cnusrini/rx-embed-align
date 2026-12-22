# SPDX-License-Identifier: Apache-2.0
"""Validated interchange models. Synthetic identifiers are accepted explicitly."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    """Immutable and strict about unexpected fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Concept(Record):
    """A canonical target with optional explicit ontology attributes."""

    rxcui: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    tty: str = Field(min_length=1)
    ingredients: tuple[str, ...] = ()
    strength: str | None = None
    dose_form: str | None = None


class AlignmentCandidate(Record):
    """Cosine score and optional externally calibrated probability."""

    rxcui: str
    canonical_name: str
    tty: str
    raw_score: float = Field(ge=-1, le=1, allow_inf_nan=False)
    confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class AlignmentResult(Record):
    """Ranked candidates for one query; no automatic clinical acceptance."""

    query: str
    candidates: tuple[AlignmentCandidate, ...]


class Triplet(Record):
    """One noisy anchor, its positive, and a distinct ontology sibling."""

    anchor_noisy: str = Field(min_length=1)
    positive_rxcui: str = Field(min_length=1)
    hard_negative_rxcui: str = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_targets(self) -> "Triplet":
        if self.positive_rxcui == self.hard_negative_rxcui:
            raise ValueError("positive and negative must differ")
        return self
