# SPDX-License-Identifier: Apache-2.0
"""Seeded pharmacy perturbations for synthetic training data.

Percent conversion requires an explicit w/w basis; w/v and unspecified percentages
must not be converted to mg/g. Typos never alter numeric strength tokens.
"""

import random
import re
from decimal import Decimal

ABBREVIATIONS = {
    "tablet": "tab",
    "capsule": "cap",
    "ointment": "oint",
    "cream": "crm",
    "solution": "soln",
    "suspension": "susp",
    "topical": "top",
}
_MASS = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(mcg|mg|g)\b", re.I)
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
_CONCENTRATION = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*mg\s*/\s*g\b", re.I)


def _number(value: Decimal) -> str:
    return format(value.normalize(), "f")


def convert_units(text: str, *, percent_basis: str | None = None) -> str:
    """Convert mass units exactly and optionally w/w percent concentrations."""
    if percent_basis not in (None, "w/w"):
        raise ValueError("percent_basis must be None or 'w/w'")
    if percent_basis == "w/w" and _PERCENT.search(text):
        return _PERCENT.sub(lambda m: f"{_number(Decimal(m[1]) * 10)} mg/g", text)
    if percent_basis == "w/w" and _CONCENTRATION.search(text):
        return _CONCENTRATION.sub(lambda m: f"{_number(Decimal(m[1]) / 10)}%", text)
    # Do not rewrite concentration denominators without a dimensional parser.
    if "/" in text:
        return text

    def replace(match: re.Match[str]) -> str:
        value, unit = Decimal(match[1]), match[2].lower()
        if unit == "mg":
            return f"{_number(value / 1000)} g"
        if unit == "g":
            return f"{_number(value * 1000)} mg"
        return f"{_number(value / 1000)} mg"

    return _MASS.sub(replace, text)


class PharmacyNoise:
    """Stateful local RNG; no mutation of global random state."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def augment(
        self,
        text: str,
        *,
        abbreviate: bool = True,
        units: bool = False,
        percent_basis: str | None = None,
        suffix: str | None = None,
        permute: bool = False,
        typo: bool = False,
    ) -> str:
        """Apply requested perturbations; package/route suffixes are opt-in."""
        if not text.strip():
            raise ValueError("text must not be blank")
        result = convert_units(text, percent_basis=percent_basis) if units else text
        if abbreviate:
            result = re.sub(
                r"\b(" + "|".join(ABBREVIATIONS) + r")\b",
                lambda m: ABBREVIATIONS[m[0].lower()],
                result,
                flags=re.I,
            )
        if typo:
            # Adjacent keyboard substitutions restricted to alphabetic tokens.
            positions = [m.start() for m in re.finditer(r"[a-zA-Z]", result)]
            if positions:
                pos = self._rng.choice(positions)
                keyboard = "qwertyuiopasdfghjklzxcvbnm"
                original = result[pos].lower()
                replacement = keyboard[(keyboard.index(original) + 1) % len(keyboard)]
                result = result[:pos] + replacement + result[pos + 1 :]
        if permute:
            # Keep number/unit groups together.
            tokens = re.findall(r"\d+(?:\.\d+)?\s*(?:mg/g|mcg|mg|g|%)(?!\w)|\S+", result)
            self._rng.shuffle(tokens)
            result = " ".join(tokens)
        if suffix:
            result += " " + suffix
        return result
