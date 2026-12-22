# SPDX-License-Identifier: Apache-2.0
"""Domain-specific validation failures."""


class RxEmbedAlignError(ValueError):
    """Base exception for invalid alignment inputs."""


class IndexValidationError(RxEmbedAlignError):
    """Index vectors, metadata, or encoder are incompatible."""


class OntologyValidationError(RxEmbedAlignError):
    """Ontology input is malformed or ambiguous."""
