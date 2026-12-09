"""Small text helpers shared by entity extraction and the classifiers."""
from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_POSSESSIVE = re.compile(r"(\w)['\u2019]s\b")


def drop_possessive(s: str) -> str:
    """"Kimi's podiums" -> "Kimi podiums" (so names still match)."""
    return _POSSESSIVE.sub(r"\1", s)


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm(s: str) -> str:
    """Lower-case, accent-free, alphanumeric tokens separated by single spaces.
    'Sergio Pérez' -> 'sergio perez', 'Mercedes-AMG' -> 'mercedes amg'."""
    s = drop_possessive(strip_accents(str(s))).lower().replace("'", "").replace("’", "")
    return _NON_ALNUM.sub(" ", s).strip()


def light(s: str) -> str:
    """Lower-case and accent-free, punctuation kept (used for year ranges)."""
    return strip_accents(str(s)).lower().replace("–", "-").replace("—", "-")


def tokens(s: str) -> list[str]:
    return norm(s).split()
