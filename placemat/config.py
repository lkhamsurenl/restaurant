"""Restaurant-specific configuration: what this tool tracks and how it judges it.

Everything hard about this project is domain-neutral: geocoding a target, the
Overpass name regex, coordinates on ways, coastline simplification, the retrieve
-> filter -> rank -> verify pipeline. What lives here is the part that is specific
to restaurants - which OpenStreetMap venues count, what a visit is judged on, and
what the model needs told about the subject.
"""

from __future__ import annotations

from pathlib import Path

LIBRARY_PATH = Path("library.json")
RECOMMENDATIONS_PATH = Path("recommendations.json")
PAGE_TITLE = "Where We've Eaten"
PAGE_FILE = "index.html"

KINDS = ("restaurant",)
"""Default OpenStreetMap venue kinds for the candidate pool."""

ATTRIBUTES = (
    ("food", "The cooking itself. 1-5."),
    ("vibe", "Room, decor, atmosphere. 1-5."),
    ("quiet", "5 = pleasantly quiet. 1-5."),
    ("service", "Staff and the wait. 1-5."),
    ("value", "What you got for the price. 1-5."),
)
"""The 1-5 axes a visit is scored on. All higher-is-better, so that averaging
across them means anything - which is why a noise dimension is stored as `quiet`
rather than `noise`."""

ATTRIBUTE_KEYS = tuple(key for key, _ in ATTRIBUTES)

SUBJECT = (
    "You recommend restaurants - places to eat a full meal. Judge them on the "
    "cooking first, then the room."
)
"""A paragraph for the prompt describing what is being judged and what separates
a good one from a bad one. This is where domain knowledge that the OpenStreetMap
tags cannot carry gets stated."""

TAG_CAVEAT = (
    "A cuisine tag is one coarse word: `italian` covers a twelve-dollar slice "
    "and a tasting menu, and a tonkatsu specialist is tagged plain `japanese`. "
    "Use the tags to know a venue exists, and your own knowledge of the place "
    "to judge what it actually is."
)
"""The specific way tags mislead, so the model doesn't read a missing or generic
tag as a verdict."""


def validate_scores(scores: dict[str, int]) -> dict[str, int]:
    unknown = set(scores) - set(ATTRIBUTE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown attribute(s) {', '.join(sorted(unknown))}. "
            f"Choose from: {', '.join(ATTRIBUTE_KEYS)}"
        )
    return scores
