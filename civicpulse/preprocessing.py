"""Text normalization, contraction handling, and corpus-driven spelling correction."""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from typing import Iterable, List, Optional, Set, Tuple

_CONTRACTIONS = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "doesn't": "does not",
    "doesnt": "does not",
    "don't": "do not",
    "dont": "do not",
    "didn't": "did not",
    "didnt": "did not",
    "hasn't": "has not",
    "haven't": "have not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "there's": "there is",
    "it's": "it is",
    "they're": "they are",
    "we're": "we are",
    "i'm": "i am",
}

# Standard domain synonyms / short-hands normalized without hardcoding categories
_TEXT_NORMALIZATIONS = {
    "waterlogging": "waterlogging",
    "water-logging": "waterlogging",
    "waterloging": "waterlogging",
    "streetlights": "streetlights",
    "street-light": "streetlight",
    "street-lights": "streetlights",
    "dustbins": "dustbin",
    "potholes": "pothole",
    "powercut": "power cut",
    "black-out": "blackout",
    "foot-path": "footpath",
    "side-walk": "sidewalk",
    "loudspeakers": "loudspeaker",
    "manholes": "manhole",
    "drains": "drain",
    "pipes": "pipe",
    "taps": "tap",
    "wires": "wire",
    "cables": "cable",
    "dogs": "dog",
    "cows": "cow",
    "monkeys": "monkey",
    "buses": "bus",
    "vehicles": "vehicle",
    "cars": "car",
    "bikes": "bike",
    "scooters": "scooter",
    "pedestrians": "pedestrian",
    "commuters": "commuter",
    "residents": "resident",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def basic_clean(text: str) -> str:
    """Unicode-normalize, lowercase, expand contractions, and clean spacing."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower().strip()
    # Collapse 3+ repeated letters (e.g., "soooo" -> "soo")
    value = re.sub(r"(.)\1{2,}", r"\1\1", value)
    # Replace punctuation separators except apostrophes inside words
    value = re.sub(r"[/|_,;:\-]+", " ", value)
    for k, v in _CONTRACTIONS.items():
        value = re.sub(rf"\b{re.escape(k)}\b", v, value)
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_location(location: Optional[str]) -> str:
    """Normalize area/location strings consistently for grouping and matching."""
    if location is None:
        return ""
    value = unicodedata.normalize("NFKC", str(location)).lower().strip()
    value = re.sub(r"\s*,\s*", ", ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def format_location_display(location: Optional[str]) -> str:
    """Clean display formatting for location strings while preserving casing intent."""
    if location is None or not str(location).strip():
        return "Unspecified Area"
    value = re.sub(r"\s*,\s*", ", ", str(location).strip())
    value = re.sub(r"\s+", " ", value)
    return value


def is_meaningful_complaint(text: Optional[str]) -> Tuple[bool, str]:
    """Validate that input contains meaningful descriptive language."""
    cleaned = basic_clean(text or "")
    if not cleaned:
        return False, "Complaint description is empty."
    tokens = _TOKEN_RE.findall(cleaned)
    alpha_tokens = [t for t in tokens if any(c.isalpha() for c in t) and len(t) >= 2]
    if len(alpha_tokens) < 2:
        return False, "Description has too few meaningful words to classify reliably."
    total_alpha = sum(c.isalpha() for c in cleaned)
    if total_alpha < 5:
        return False, "Description does not contain enough alphabetic text."
    return True, ""


class DomainSpellNormalizer:
    """Corpus-driven spelling normalizer built from training vocabulary.

    Uses edit-distance similarity against tokens observed in the training corpus
    (no hardcoded category rules) so typos like 'pathhole' or 'electrcity'
    map cleanly to known domain terms.
    """

    def __init__(self, known_words: Optional[Iterable[str]] = None) -> None:
        self.vocab: Set[str] = set(known_words or [])
        self._sorted_vocab: List[str] = sorted(self.vocab)
        self._cache: dict[str, str] = {}

    @classmethod
    def from_corpus(cls, texts: Iterable[str], min_freq: int = 1) -> "DomainSpellNormalizer":
        counts: Counter[str] = Counter()
        for t in texts:
            cleaned = basic_clean(t)
            for tok in _TOKEN_RE.findall(cleaned):
                if len(tok) >= 3 and tok.isalpha():
                    counts[tok] += 1
                    norm_tok = _TEXT_NORMALIZATIONS.get(tok, tok)
                    for part in norm_tok.split():
                        counts[part] += 1
        vocab = {w for w, c in counts.items() if c >= min_freq}
        return cls(vocab)

    def normalize(self, text: str) -> str:
        cleaned = basic_clean(text)
        if not cleaned:
            return ""
        tokens = cleaned.split()
        out: List[str] = []
        for tok in tokens:
            mapped = _TEXT_NORMALIZATIONS.get(tok, tok)
            for sub in mapped.split():
                if len(sub) >= 5 and sub.isalpha() and sub not in self.vocab and self._sorted_vocab:
                    if sub in self._cache:
                        sub = self._cache[sub]
                    else:
                        matches = difflib.get_close_matches(sub, self._sorted_vocab, n=1, cutoff=0.82)
                        corrected = matches[0] if matches else sub
                        self._cache[sub] = corrected
                        sub = corrected
                out.append(sub)
        return " ".join(out)
