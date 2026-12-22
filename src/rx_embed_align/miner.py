# SPDX-License-Identifier: Apache-2.0
"""Explicit-attribute mining and RxNorm RRF ingestion.

The RRF reader follows RXCUI2 --RELA--> RXCUI1 and ignores suppressed,
non-English, and non-RXNORM atoms. No drug attributes are guessed from names.
"""

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from rx_embed_align.exceptions import OntologyValidationError
from rx_embed_align.models import Concept, Triplet
from rx_embed_align.noise import PharmacyNoise

TARGET_TTYS = {"SCD", "SBD", "GPCK", "BPCK"}
CANONICAL_TTYS = TARGET_TTYS | {"IN", "PIN", "SCDC", "SCDF", "DF"}


def validate_concepts(concepts: Iterable[Concept]) -> list[Concept]:
    """Materialize targets and reject duplicate identifiers."""
    records = list(concepts)
    if len({c.rxcui for c in records}) != len(records):
        raise OntologyValidationError("duplicate concept identifiers")
    return records


def load_concepts(path: str | Path) -> list[Concept]:
    """Load explicit Concept rows from JSONL or a normalized Parquet table.

    Parquet columns must match Concept fields. This is an interchange contract,
    not a claim of compatibility with an unspecified rx-arrow bundle schema.
    """
    source = Path(path)
    if source.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(source).to_pylist()
    else:
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    return validate_concepts(Concept.model_validate(row) for row in rows)


def load_rrf(directory: str | Path) -> list[Concept]:
    """Read canonical targets and supported ingredient/component/form edges.

    SCDC identifiers serve as strength signatures when all ingredients are known.
    Pack targets are omitted from mining because their quantities need a separate
    representation; they remain available as retrieval targets.
    """
    root = Path(directory)
    atoms: dict[str, tuple[str, str]] = {}
    with (root / "RXNCONSO.RRF").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            parts = line.rstrip("\n").split("|")
            if len(parts) < 18:
                raise OntologyValidationError(f"RXNCONSO row {number}: expected 18 fields")
            if (
                parts[1] == "ENG"
                and parts[11] == "RXNORM"
                and parts[16] == "N"
                and parts[12] in CANONICAL_TTYS
            ):
                value = (parts[14], parts[12])
                if parts[0] in atoms and atoms[parts[0]] != value:
                    raise OntologyValidationError(f"ambiguous canonical atom: {parts[0]}")
                atoms[parts[0]] = value
    edges: dict[str, set[str]] = defaultdict(set)
    allowed = {
        "has_ingredient",
        "has_precise_ingredient",
        "consists_of",
        "has_dose_form",
        "tradename_of",
    }
    with (root / "RXNREL.RRF").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            parts = line.rstrip("\n").split("|")
            if len(parts) < 16:
                raise OntologyValidationError(f"RXNREL row {number}: expected 16 fields")
            if (
                parts[10] == "RXNORM"
                and parts[14] == "N"
                and parts[7] in allowed
                and parts[2] == "CUI"
                and parts[6] == "CUI"
            ):
                edges[parts[4]].add(parts[0])
    concepts = []
    for rxcui, (name, tty) in sorted(atoms.items()):
        if tty not in TARGET_TTYS:
            continue
        found: dict[str, set[str]] = defaultdict(set)
        pending, visited = [rxcui], set()
        incomplete = False
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if node in atoms:
                found[atoms[node][1]].add(node)
            else:
                incomplete = True
            pending.extend(edges[node] - visited)
        ingredients = () if incomplete else tuple(sorted(found["IN"] | found["PIN"]))
        strength = "|".join(sorted(found["SCDC"])) or None
        form = "|".join(sorted(found["DF"])) or None
        concepts.append(
            Concept(
                rxcui=rxcui,
                canonical_name=name,
                tty=tty,
                ingredients=ingredients,
                strength=strength,
                dose_form=form,
            )
        )
    return concepts


def mine_triplets(concepts: Iterable[Concept], *, seed: int = 0) -> list[Triplet]:
    """Mine only equal complete ingredient sets with a known strength/form difference."""
    records = validate_concepts(concepts)
    groups: dict[tuple[str, ...], list[Concept]] = defaultdict(list)
    for concept in records:
        if concept.ingredients and concept.tty in {"SCD", "SBD"}:
            groups[tuple(sorted(set(concept.ingredients)))].append(concept)
    noise = PharmacyNoise(seed)
    result = []
    for group in groups.values():
        for positive in sorted(group, key=lambda c: c.rxcui):
            for negative in sorted(group, key=lambda c: c.rxcui):
                strength_diff = (
                    positive.strength is not None
                    and negative.strength is not None
                    and positive.strength != negative.strength
                )
                form_diff = (
                    positive.dose_form is not None
                    and negative.dose_form is not None
                    and positive.dose_form != negative.dose_form
                )
                if positive.rxcui != negative.rxcui and (strength_diff or form_diff):
                    result.append(
                        Triplet(
                            anchor_noisy=noise.augment(positive.canonical_name, typo=True),
                            positive_rxcui=positive.rxcui,
                            hard_negative_rxcui=negative.rxcui,
                        )
                    )
    return result
