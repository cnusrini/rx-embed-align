# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from rx_embed_align.exceptions import OntologyValidationError
from rx_embed_align.miner import load_concepts, load_rrf, mine_triplets
from rx_embed_align.models import Concept


def test_triplets(concepts: list[Concept]) -> None:
    mined = mine_triplets(concepts, seed=2)
    assert mined == mine_triplets(concepts, seed=2)
    assert len(mined) == 10
    mapping = {c.rxcui: c for c in concepts}
    for triplet in mined:
        a, b = mapping[triplet.positive_rxcui], mapping[triplet.hard_negative_rxcui]
        assert a.ingredients == b.ingredients
        assert a.strength != b.strength or a.dose_form != b.dose_form
    unknown = concepts[0].model_copy(
        update={"rxcui": "unknown", "strength": None, "dose_form": None}
    )
    equivalent = concepts[0].model_copy(update={"rxcui": "alias"})
    pack = concepts[0].model_copy(update={"rxcui": "pack", "tty": "GPCK"})
    assert mine_triplets([concepts[0], equivalent, unknown, pack]) == []
    assert mine_triplets([concepts[0].model_copy(update={"ingredients": ()})]) == []
    with pytest.raises(OntologyValidationError):
        mine_triplets([concepts[0], concepts[0]])


def test_load_json_and_parquet(tmp_path: Path, concepts: list[Concept]) -> None:
    path = tmp_path / "concepts.jsonl"
    path.write_text("\n" + concepts[0].model_dump_json() + "\n")
    assert load_concepts(path) == concepts[:1]
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    path = tmp_path / "concepts.parquet"
    pq.write_table(pa.Table.from_pylist([c.model_dump(mode="json") for c in concepts]), path)
    assert load_concepts(path) == concepts


def atom(
    rxcui: str,
    name: str,
    tty: str,
    *,
    sab: str = "RXNORM",
    language: str = "ENG",
    suppress: str = "N",
) -> str:
    fields = [""] * 18
    for i, value in {0: rxcui, 1: language, 11: sab, 12: tty, 14: name, 16: suppress}.items():
        fields[i] = value
    return "|".join(fields) + "|\n"


def rel(subject: str, predicate: str, target: str, *, suppress: str = "N") -> str:
    fields = [""] * 16
    for i, value in {
        0: target,
        2: "CUI",
        4: subject,
        6: "CUI",
        7: predicate,
        10: "RXNORM",
        14: suppress,
    }.items():
        fields[i] = value
    return "|".join(fields) + "|\n"


def rrf_fixture(path: Path) -> None:
    (path / "RXNCONSO.RRF").write_text(
        atom("1", "drug 5 mg tablet", "SCD")
        + atom("2", "drug 10 mg tablet", "SCD")
        + atom("3", "drug 5 mg", "SCDC")
        + atom("4", "drug 10 mg", "SCDC")
        + atom("5", "drug", "IN")
        + atom("6", "oral tablet", "DF")
        + atom("7", "ignored", "SCD", suppress="Y")
        + atom("8", "ignored", "SCD", sab="OTHER")
        + atom("9", "ignored", "SCD", language="SPA")
        + atom("10", "pack", "GPCK")
        + atom("1", "synonym", "SY")
        + atom("1", "prescribable name", "PSN")
    )
    (path / "RXNREL.RRF").write_text(
        rel("1", "consists_of", "3")
        + rel("2", "consists_of", "4")
        + rel("3", "has_ingredient", "5")
        + rel("4", "has_ingredient", "5")
        + rel("1", "has_dose_form", "6")
        + rel("2", "has_dose_form", "6")
        + rel("5", "has_ingredient", "3")  # cycle must terminate
        + rel("1", "irrelevant", "7")
        + rel("1", "has_ingredient", "7", suppress="Y")
        + rel("10", "has_ingredient", "missing")
    )


def test_rrf(tmp_path: Path) -> None:
    rrf_fixture(tmp_path)
    concepts = load_rrf(tmp_path)
    assert {c.rxcui for c in concepts} == {"1", "2", "10"}
    assert concepts[0].ingredients == ("5",)
    assert concepts[0].strength == "3"
    assert concepts[0].dose_form == "6"
    assert len(mine_triplets(concepts)) == 2
    # A partially unresolved ingredient graph must not produce sibling negatives.
    with (tmp_path / "RXNREL.RRF").open("a") as stream:
        stream.write(rel("1", "has_ingredient", "unresolved"))
    assert mine_triplets(load_rrf(tmp_path)) == []
    with (tmp_path / "RXNCONSO.RRF").open("a") as stream:
        stream.write(atom("1", "other canonical name", "SCD"))
    with pytest.raises(OntologyValidationError, match="ambiguous"):
        load_rrf(tmp_path)


@pytest.mark.parametrize("filename", ["RXNCONSO.RRF", "RXNREL.RRF"])
def test_bad_rrf(tmp_path: Path, filename: str) -> None:
    rrf_fixture(tmp_path)
    (tmp_path / filename).write_text("too|short|\n")
    with pytest.raises(OntologyValidationError, match="expected"):
        load_rrf(tmp_path)


def test_rrf_branching_cycle(tmp_path: Path) -> None:
    """Shared pending nodes must not be expanded twice, regardless of set order."""
    (tmp_path / "RXNCONSO.RRF").write_text(
        atom("1", "combination tablet", "SCD")
        + atom("2", "ingredient a", "IN")
        + atom("3", "ingredient b", "IN")
    )
    (tmp_path / "RXNREL.RRF").write_text(
        rel("1", "has_ingredient", "2")
        + rel("1", "has_ingredient", "3")
        + rel("2", "has_ingredient", "3")
        + rel("3", "has_ingredient", "2")
    )
    assert load_rrf(tmp_path)[0].ingredients == ("2", "3")
