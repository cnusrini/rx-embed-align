# SPDX-License-Identifier: Apache-2.0
import random

import pytest

from rx_embed_align.noise import PharmacyNoise, convert_units


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("500 mg", "0.5 g"),
        ("0.5 g", "500 mg"),
        ("1000 mcg", "1 mg"),
        ("1.25 MG", "0.00125 g"),
        ("0.1%", "0.1%"),
        ("5 mg/mL", "5 mg/mL"),
        ("no strength", "no strength"),
        ("0 mg", "0 g"),
    ],
)
def test_units(source: str, expected: str) -> None:
    assert convert_units(source) == expected


def test_concentration() -> None:
    assert convert_units("0.1%", percent_basis="w/w") == "1 mg/g"
    assert convert_units("1 mg/g", percent_basis="w/w") == "0.1%"
    with pytest.raises(ValueError):
        convert_units("1%", percent_basis="w/v")


def test_noise() -> None:
    state = random.getstate()
    original = "Drug 500 mg Oral Tablet Topical Cream Capsule Ointment Solution Suspension"
    result = PharmacyNoise(2).augment(original)
    assert result == "Drug 500 mg Oral tab top crm cap oint soln susp"
    assert PharmacyNoise().augment("Tablet", abbreviate=False) == "Tablet"
    assert PharmacyNoise().augment("500 mg", units=True, suffix="UD") == "0.5 g UD"
    first = PharmacyNoise(7).augment(original, typo=True, permute=True)
    assert first == PharmacyNoise(7).augment(original, typo=True, permute=True)
    assert "500 mg" in first
    assert random.getstate() == state
    assert PharmacyNoise().augment("123", typo=True) == "123"
    with pytest.raises(ValueError):
        PharmacyNoise().augment("  ")
