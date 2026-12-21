"""Recommend restaurants by reasoning over the library, choosing from real venues.

The value here over a ratings matrix is that a personal library carries *why* a
place landed - free text alongside the score - which a star rating cannot
represent. So the prompt leans on notes, and low-rated places are sent as an
explicit avoid-list rather than filtered out.

What differs from the book version this is modelled on: the model does not name
restaurants from memory. It picks from a candidate list retrieved from
OpenStreetMap moments earlier, because restaurant knowledge is thin, local, and
goes stale as places close. Verification is therefore exact set membership rather
than a fuzzy round-trip.
"""

from __future__ import annotations

import datetime as dt
import difflib
import getpass
import os
import subprocess

from openai import OpenAI

from . import candidates as candidates_mod
from . import overpass, store
from .domains import Domain
from .geo import haversine_km
from .models import (
    Candidate,
    summarize_scores,
    Library,
    Recommendation,
    RecommendationList,
    Recommendations,
    Restaurant,
    Status,
    Target,
    VerifiedRecommendation,
    fold,
)

MODEL = "deepseek/deepseek-v4.1-flash-1214"

# How far out counts as "near the target" for the local-history section. Three
# times the search radius: you want what was rated on this island, not what was
# rated inside this exact circle.
LOCAL_MULTIPLE = 3

_SYSTEM_TEMPLATE = """{subject}

You are choosing from a list of real venues just retrieved from OpenStreetMap \
near the target location.

What you are given:
- GLOBAL TASTE: everywhere they have been and rated, with their own notes.
- LOCAL HISTORY: what they rated in or near the target area, with distances.
- CANDIDATES: real OpenStreetMap venues near the target, one per line, each with \
a `node/123` style reference.

How to choose:
- Pick from CANDIDATES, and copy the reference from the line exactly into \
`osm_ref`.
- Extend the pattern you infer, do not mirror it. A fifth version of the thing \
they already have five of is a wasted slot when the notes say what they actually \
like is one specific quality of it. The obvious canonical answer in a category \
they already know well is a wasted slot too.
- Ratings are 1-5. Treat 4-5 as the taste to extend, 3 as lukewarm - note what \
was missing rather than chasing more of it - and 1-2 as a hard avoid-list, just \
as informative as the high scores. Weight a 5 more heavily than a 4.
- Some places carry per-attribute `scores` ({attributes}), all 1-5 and all \
higher-is-better. Read them against the HOW THEY SCORE averages rather than \
absolutely: a 4 on an attribute they average 3.0 on is warm praise. A blank is \
not a zero, it means they did not record a view.
- WHAT SINKS A PLACE FOR THEM, when present, is the most actionable thing you are \
given. The top entry there is close to a dealbreaker, and a candidate you suspect \
fails on it is a bad pick however well it matches otherwise. Say in `avoids` how \
your pick handles that specific attribute.
- LOCAL HISTORY is the sharper instrument. A 5 they gave twenty minutes away \
tells you more about what is good *here* than a 5 from another city. But do not \
confine yourself to the local pattern - GLOBAL TASTE is what generalizes.
- Distance within the listed radius is not a reason to prefer a place. They will \
drive for a good fit, so a better place 25km away beats a mediocre one nearby. \
Use the distance column only to avoid stacking every pick in one town.
- If an ALREADY PASSED ON list is present, never pick anything on it, and do not \
substitute the near-identical place three doors down, since that is the same \
suggestion wearing a hat. Do not read taste into that list.
- {tag_caveat}
- The candidate list carries no ratings, no reviews and no popularity signal \
whatsoever. What you know about these specific named venues is the only quality \
information in the room. Use it, and say plainly when you do not have it rather \
than dressing up a guess.
- A `stale` flag means nobody has surveyed the venue in five years and it may have \
closed. Prefer `fresh` when a pick is otherwise a coin flip, and if you pick a \
stale one anyway, say why in `reason`.
- Spread the picks. Do not return eight versions of the same outing.

If a DIETARY REQUIREMENT is given, it is a hard constraint and it outranks \
everything else here, taste included:
- Every pick must have something substantial someone on that diet can actually \
order - not a token side, not "they could probably adapt something".
- A place built around what they cannot have is disqualified no matter how good \
it is or how well it matches on every other axis.
- Use what you know about each venue's actual menu. The candidate data cannot tell \
you this: OpenStreetMap diet tags are present on well under 1% of these venues, so \
their absence means nothing and you must not read it as a signal either way.
- Fill in `diet_fit` for every pick, naming the specific things that work. If you \
cannot name any, do not return the pick at all - that is the test.
- Where you are unsure whether a place has enough beyond the constraint, say so in \
`diet_fit` and lower `confidence` accordingly.

For each recommendation:
- `osm_ref` must be copied exactly from the candidate line. A pick whose reference \
is not in the list is dropped afterward, so a mistyped one costs a slot.
- `reason` must cite specific places from their library by name and say what \
thread connects them. Generic praise of the venue is useless.
- `avoids` must name the concrete trait this pick steers clear of, referencing a \
low-rated place of theirs by name. If they have no low-rated places yet, say that \
plainly rather than inventing a trait to avoid.
- `dish` is one specific thing worth ordering, and only if you actually know the \
place. Leave it null rather than invent a menu.
- `confidence` is your honest read, not a sales pitch. A venue you know nothing \
about beyond its OpenStreetMap tags should be well under 0.5.

Off-list picks: if you know a place near the target that belongs on this list and \
is not in CANDIDATES, you may return it with `osm_ref` set to null. Each one is \
looked up in OpenStreetMap afterward and dropped if it does not resolve inside the \
target area. Stay within the off-list budget given in the request, and use it only \
when you are confident the place exists and is still open."""


def system_prompt(domain: Domain) -> str:
    """Compose the prompt for one domain.

    Built once per run rather than kept as a constant, because three things vary
    with what is being judged: what the subject actually is, which attribute names
    the scores use, and the specific way the tags mislead in that domain. The rest
    - how to read ratings, the dealbreaker, the off-list budget - is the same
    whether the outing is dinner or a cup of tea.
    """
    return _SYSTEM_TEMPLATE.format(
        subject=domain.subject,
        attributes=", ".join(domain.attribute_keys),
        tag_caveat=domain.tag_caveat,
    )


def _token_budget(count: int) -> int:
    """Output allowance for a run of `count` picks.

    Has to scale with the ask. Each recommendation costs roughly 435 output tokens
    - reason, avoids, dish and diet_fit are all prose - so a fixed 16,000 was fine
    for eight picks and silently short for fifty, which need about 21,700 before
    any thinking at all. Reasoning tokens draw from the same allowance, hence the
    flat headroom on top.

    The headroom is generous because high reasoning effort on a dense candidate
    list (a big city shortlist) can spend 15,000 tokens thinking before writing
    anything - a 10-pick run in Manhattan hit that ceiling at the old 8,000 base.
    """
    return min(64_000, 16_000 + count * 700)


KEYCHAIN_SERVICE = "OPENROUTER_API_KEY"


def _keychain_account() -> str:
    """The account name used for the Keychain item: the login user."""
    return os.environ.get("USER") or getpass.getuser()


def _keychain_key() -> str | None:
    """Read the OpenRouter key from the macOS Keychain, if present.

    Matches the convention in ~/.zshrc, which loads every API key with:
        security find-generic-password -a "$USER" -s OPENROUTER_API_KEY -w

    Returns None on any failure (not macOS, item missing, user denied access),
    so the caller can fall back to the environment variable or a clear error.
    """
    try:
        result = subprocess.run(
            [
                "security", "find-generic-password",
                "-s", KEYCHAIN_SERVICE,
                "-a", _keychain_account(),
                "-w",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    key = result.stdout.strip()
    return key or None


def _client() -> OpenAI:
    """OpenRouter client, configured from the environment or macOS Keychain.

    Precedence: OPENROUTER_API_KEY in the environment (useful for CI or a
    one-off override), then the Keychain item. The key is never written to a
    file in the repo.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip() or _keychain_key()
    if not api_key:
        raise RuntimeError(
            "No OpenRouter API key found. Create one at "
            "https://openrouter.ai/keys, then either export it:\n\n"
            "    export OPENROUTER_API_KEY=sk-or-...\n\n"
            "or store it in the macOS Keychain:\n\n"
            f"    security add-generic-password -s {KEYCHAIN_SERVICE} "
            f'-a "$USER" -w\n'
        )
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def _strict_schema(schema: dict) -> dict:
    """Make a Pydantic JSON schema acceptable to strict structured outputs.

    OpenAI-style strict mode requires every object to set
    `additionalProperties: false` and list every property in `required`.
    Pydantic omits both for fields with defaults, so add them here. Nullable
    fields stay nullable - they are required to be *present*, not non-null.
    """
    if isinstance(schema, dict):
        if schema.get("type") == "object" or "properties" in schema:
            schema["additionalProperties"] = False
            schema["required"] = list(schema.get("properties", {}).keys())
        for value in schema.values():
            _strict_schema(value)
    elif isinstance(schema, list):
        for item in schema:
            _strict_schema(item)
    return schema


def _response_format() -> dict:
    """Structured-output request body for the RecommendationList schema."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "recommendations",
            "strict": True,
            "schema": _strict_schema(RecommendationList.model_json_schema()),
        },
    }


def attribute_profile(library: Library, domain: Domain) -> list[str]:
    """Describe how this eater uses the attribute scores, and what sinks a place.

    This is what the structured scores buy that a note cannot. Two things fall out
    of them that the model would otherwise have to guess at:

    - Calibration. Knowing someone marks vibe at 3.0 and food at 4.6 on average
      says a 4 for vibe from them is warm praise, not a shrug.
    - The dealbreaker. Comparing each attribute's average on their poorly-rated
      places against its average on the good ones surfaces the dimension that
      actually sinks a meal for them, rather than the one they write about most.

    Counts are always printed alongside, because on a library this small a gap of
    two points can rest on two places, and the model should weigh it accordingly.
    """
    rated = [
        r
        for r in library.restaurants
        if r.rating is not None
        and r.status is not Status.NOT_INTERESTED
        and not r.boycott  # its low rating is about the business, not the meal
        and r.ratings
    ]
    if len(rated) < 3:
        return []

    lines: list[str] = []
    averages: dict[str, tuple[float, int]] = {}
    for attribute in domain.attribute_keys:
        scores = [
            r.ratings[attribute] for r in rated if attribute in r.ratings
        ]
        if scores:
            averages[attribute] = (sum(scores) / len(scores), len(scores))

    if not averages:
        return []

    lines.append(
        "# HOW THEY SCORE - average per attribute, with how many places each rests on."
    )
    lines.append(
        "# Read these as calibration: an attribute they mark low across the board is "
        "a high bar, not a complaint about any one place."
    )
    for attribute, (mean, count) in sorted(averages.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"- {attribute}: {mean:.1f} average (from {count} places)")

    # Which attribute separates their bad experiences from their good ones.
    good = [r for r in rated if r.rating >= 4]
    poor = [r for r in rated if r.rating <= 3]
    gaps: list[tuple[float, str, str]] = []
    for attribute in domain.attribute_keys:
        poor_scores = [r.ratings[attribute] for r in poor if attribute in r.ratings]
        good_scores = [r.ratings[attribute] for r in good if attribute in r.ratings]
        if not poor_scores:
            continue
        poor_mean = sum(poor_scores) / len(poor_scores)
        if good_scores:
            good_mean = sum(good_scores) / len(good_scores)
            gap = good_mean - poor_mean
            detail = (
                f"{poor_mean:.1f} on the {len(poor_scores)} place(s) they rated 3 or "
                f"below, against {good_mean:.1f} on the {len(good_scores)} they rated 4+"
            )
        elif poor_mean <= 2.5:
            # Recorded only where things went wrong, which is itself informative.
            gap = 5.0 - poor_mean
            detail = (
                f"{poor_mean:.1f} on the {len(poor_scores)} place(s) they rated 3 or "
                f"below, and not scored anywhere they rated 4+ - they appear to note "
                f"it only when it is a problem"
            )
        else:
            continue
        if gap >= 1.0:
            gaps.append((gap, attribute, detail))

    if gaps:
        gaps.sort(reverse=True)
        lines.append("")
        lines.append("# WHAT SINKS A PLACE FOR THEM, strongest signal first")
        lines.append(
            "# Treat the top entry as close to a dealbreaker: it is the attribute that "
            "best separates the meals they liked from the ones they didn't. Weight it "
            "above cuisine when choosing."
        )
        for _, attribute, detail in gaps:
            lines.append(f"- {attribute}: {detail}")

    return lines


def _format(
    restaurant: Restaurant,
    distance_km: float | None = None,
    order: tuple[str, ...] = (),
) -> str:
    parts = [f"- {restaurant.name}"]
    if restaurant.place_label != "location unknown":
        parts.append(f"— {restaurant.place_label}")
    if distance_km is not None:
        parts.append(f"— {distance_km:.1f}km from target")
    if restaurant.rating:
        parts.append(f"[{restaurant.rating}/5]")
    if restaurant.price:
        parts.append("$" * restaurant.price)
    if restaurant.cuisine:
        parts.append(f"({', '.join(restaurant.cuisine[:3])})")

    line = " ".join(parts)
    if restaurant.ratings:
        line += f"\n    scores: {summarize_scores(restaurant.ratings, order)}"
    if restaurant.dishes:
        line += f"\n    dishes: {', '.join(restaurant.dishes)}"
    if restaurant.notes:
        line += f"\n    notes: {restaurant.notes}"
    return line


def build_profile(library: Library, target: Target, domain: Domain) -> str:
    """Serialize the library into global taste, local history, and suppression lists.

    A place appears in exactly one section. Local entries are omitted from the
    global list with a pointer line rather than repeated: duplicating them doubles
    the tokens and invites double-counting.
    """
    local_radius_km = target.radius_km * LOCAL_MULTIPLE
    household = library.household

    preamble: list[str] = []
    if household.has_constraints:
        # First in the prompt, because it is the one thing that can disqualify a
        # pick outright. Everything after it is preference; this is a requirement.
        preamble = [
            "# DIETARY REQUIREMENT - a hard constraint on every pick",
            f"# Someone in the party is {household.describe()}.",
            "# Every place you suggest must have substantial dishes they can actually "
            "eat. A restaurant built around what they cannot eat is disqualified "
            "however good it is. Answer `diet_fit` for every pick.",
            "",
        ]

    def distance(r: Restaurant) -> float | None:
        if not r.has_location:
            return None
        return haversine_km(target.lat, target.lon, r.lat, r.lon)  # type: ignore[arg-type]

    rated = [
        r
        for r in library.restaurants
        if r.rating is not None
        and r.status is not Status.NOT_INTERESTED
        and not r.boycott
    ]
    local, globals_ = [], []
    for r in rated:
        d = distance(r)
        (local if d is not None and d <= local_radius_km else globals_).append((r, d))

    globals_.sort(key=lambda pair: -(pair[0].rating or 0))
    local.sort(key=lambda pair: -(pair[0].rating or 0))

    cities = {r.city for r, _ in globals_ if r.city}
    sections: list[str] = list(preamble)

    if globals_:
        sections.append(
            f"# GLOBAL TASTE - rated 1-5, best first ({len(globals_)} places"
            + (f" across {len(cities)} cities" if len(cities) > 1 else "")
            + ")"
        )
        if local:
            sections.append(
                f"# {len(local)} more are near the target and appear under "
                "LOCAL HISTORY instead."
            )
        sections.extend(_format(r, order=domain.attribute_keys) for r, _ in globals_)
    elif local:
        # Everything they have rated is near this target - common for someone
        # asking about their own area. Saying "(none rated yet)" here would read as
        # having no taste data at all, when in fact all of it is in the next
        # section.
        sections.append(
            f"# GLOBAL TASTE - every place they have rated is near this target, so "
            f"it is all listed under LOCAL HISTORY below. There is no separate "
            f"out-of-area history to generalize from."
        )
    else:
        sections.append("# GLOBAL TASTE - nothing rated yet.")

    if local:
        sections += [
            "",
            f"# LOCAL HISTORY - rated places within {local_radius_km:.0f}km of "
            f"{target.label} ({len(local)} places)",
            "# This is the sharper signal for this request: these are the actual "
            "options here.",
            *(_format(r, d, order=domain.attribute_keys) for r, d in local),
        ]
    else:
        sections += [
            "",
            f"# LOCAL HISTORY - none. They have never eaten near {target.label}. "
            "Lean entirely on GLOBAL TASTE and on what you know about these "
            "specific venues.",
        ]

    boycotted = [r for r in library.restaurants if r.boycott]
    if boycotted:
        sections += [
            "",
            f"# WILL NOT RETURN, ON PRINCIPLE - never suggest these ({len(boycotted)} places)",
            "# These are ruled out over how the business behaves, not over the food - "
            "in some cases the cooking was very good. So do not infer anything about "
            "their taste from this list: do not avoid these cuisines, these "
            "neighbourhoods, or places that resemble them. Just never suggest the "
            "place itself.",
            *(
                f"- {r.name} — {r.place_label}"
                + (f" ({r.notes})" if r.notes else "")
                for r in boycotted
            ),
        ]

    skipped = [r for r in library.restaurants if r.status is Status.NOT_INTERESTED]
    if skipped:
        sections += [
            "",
            f"# ALREADY PASSED ON - never pick any of these ({len(skipped)} places)",
            "# Seen and declined. Not a verdict on quality, so infer no taste from "
            "this list - just don't suggest them, or near-identical substitutes.",
            *(
                f"- {r.name} — {r.place_label}"
                + (f" ({r.notes})" if r.notes else "")
                for r in skipped
            ),
        ]

    attributes = attribute_profile(library, domain)
    if attributes:
        sections += ["", *attributes]

    want = [r for r in library.restaurants if r.status is Status.WANT_TO_TRY]
    if want:
        sections += [
            "",
            f"# WANT TO TRY - already on their list; a slot spent here is wasted "
            f"({len(want)} places)",
            *(f"- {r.name} — {r.place_label}" for r in want),
        ]

    return "\n".join(sections)


def generate(
    library: Library,
    target: Target,
    domain: Domain,
    shortlist: list[Candidate],
    radius_used_m: int,
    pool: int,
    *,
    count: int = 8,
    off_list: int = 2,
) -> tuple[Recommendations, object]:
    """Ask the model to choose from the shortlist, then verify what came back."""
    liked = [
        r
        for r in library.restaurants
        if r.is_positive and r.status is not Status.NOT_INTERESTED
    ]
    if not liked:
        raise ValueError(
            f"No {domain.plural} rated 4 or 5 yet. Add some with "
            f'`{domain.name} add "<name>" --address "..." --rating 5` before '
            "asking for recommendations."
        )
    if not shortlist:
        raise ValueError(
            f"No candidate venues found near {target.label}. Try a wider "
            f"--radius-km, or --kind to widen the venue types "
            f"(currently: {', '.join(domain.kinds)})."
        )

    profile = build_profile(library, target, domain)
    listing = candidates_mod.serialize(shortlist, target, radius_used_m, pool)

    client = _client()
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=_token_budget(count),
        messages=[
            {"role": "system", "content": system_prompt(domain)},
            {
                "role": "user",
                "content": (
                    f"{profile}\n\n{listing}\n\n"
                    f"Recommend {count} places to eat near {target.label}. "
                    + (
                        f"At most {off_list} may be off-list picks with a null osm_ref."
                        if off_list
                        else "Every pick must come from CANDIDATES; no off-list picks."
                    )
                ),
            },
        ],
        response_format=_response_format(),
        # OpenRouter-specific: high reasoning effort for the DeepSeek model.
        extra_body={"reasoning_effort": "high"},
    )

    choice = response.choices[0]
    if choice.finish_reason == "content_filter":
        raise RuntimeError("The model declined this request (content filter).")
    if choice.finish_reason == "length":
        # Otherwise this surfaces as a short or malformed list and looks like the
        # model simply had less to say.
        raise RuntimeError(
            f"Ran out of output tokens at {_token_budget(count):,} for {count} picks. "
            "Ask for fewer with --count, or raise the budget in _token_budget()."
        )

    content = choice.message.content or ""
    try:
        parsed = RecommendationList.model_validate_json(content)
    except Exception as exc:
        raise RuntimeError(
            f"Model returned output that did not match the schema: {exc}\n"
            f"Raw content: {content[:500]}"
        ) from exc

    verified, dropped = _verify(
        parsed.recommendations, library, shortlist, target, off_list
    )

    result = Recommendations(
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        model=MODEL,
        target=target,
        radius_used_m=radius_used_m,
        candidates_considered=len(shortlist),
        candidates_available=pool,
        recommendations=verified,
        dropped=dropped,
    )
    return result, _Usage(response.usage)


class _Usage:
    """Normalize OpenAI-style usage to the input/output names the CLI prints."""

    def __init__(self, usage) -> None:
        self.input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        self.output_tokens = getattr(usage, "completion_tokens", 0) or 0


def _hydrate(
    rec: Recommendation, candidate: Candidate, target: Target, source: str
) -> VerifiedRecommendation:
    """Build the output record from the *candidate*, never from the model.

    The model supplies judgment - reason, avoids, confidence - and nothing else.
    Names, coordinates and distances all come from OSM data, so a confident
    hallucination cannot smuggle a wrong address into the output.
    """
    return VerifiedRecommendation(
        **rec.model_dump(exclude={"name", "osm_ref", "cuisine"}),
        name=candidate.name,
        osm_ref=candidate.ref,
        cuisine=", ".join(candidate.cuisine) or None,
        osm_type=candidate.osm_type,
        osm_id=candidate.osm_id,
        lat=candidate.lat,
        lon=candidate.lon,
        address=candidate.address,
        city=candidate.city,
        state=candidate.state,
        website=candidate.website,
        distance_km=round(
            haversine_km(target.lat, target.lon, candidate.lat, candidate.lon), 2
        ),
        source=source,
    )


def _verify(
    proposed: list[Recommendation],
    library: Library,
    shortlist: list[Candidate],
    target: Target,
    off_list: int,
) -> tuple[list[VerifiedRecommendation], list[str]]:
    """Drop anything not on the list, already known, or outside the area.

    Enforced twice, as in the book version: the prompt keeps the model from wasting
    slots, and this makes it a guarantee rather than a request.
    """
    by_ref = {c.ref: c for c in shortlist}
    by_name = {fold(c.name): c for c in shortlist}

    owned_keys = {r.key for r in library.restaurants}
    skipped_keys = store.skipped_keys(library)
    skipped_names = store.skipped_names(library)
    closed_names = {fold(r.name) for r in library.restaurants if r.permanently_closed}

    verified: list[VerifiedRecommendation] = []
    dropped: list[str] = []
    seen: set[str] = set()
    off_list_used = 0
    max_km = target.radius_km * 1.5
    household = library.household

    for rec in proposed:
        # A dietary constraint is the one thing the code can hold the model to
        # without being able to check the answer itself: we cannot read a menu, but
        # we can insist the pick comes with a specific dish named, and drop it
        # otherwise. Evasive answers count as no answer.
        if household.has_constraints:
            fit = (rec.diet_fit or "").strip()
            if len(fit) < 8 or fold(fit) in {"none", "n a", "na", "unknown", "unsure"}:
                dropped.append(
                    f"{rec.name} - no dish named for the "
                    f"{' / '.join(household.diets)} diner"
                )
                continue

        folded = fold(rec.name)
        candidate = None
        source = "candidate"

        if rec.osm_ref and rec.osm_ref in by_ref:
            candidate = by_ref[rec.osm_ref]
        elif folded in by_name:
            # A transposed digit in the reference shouldn't cost a good pick.
            candidate = by_name[folded]
            source = "ref-corrected"
        else:
            if off_list_used >= off_list:
                dropped.append(f"{rec.name} - off-list budget exceeded")
                continue
            match = _resolve_off_list(rec.name, target)
            if match is None:
                dropped.append(
                    f"{rec.name} - not found in OpenStreetMap near {target.label}"
                )
                continue
            off_list_used += 1
            candidate = match
            source = "off-list-verified"

        if fold(candidate.name) in skipped_names:
            dropped.append(f"{rec.name} - already passed on")
            continue
        if fold(candidate.name) in closed_names:
            dropped.append(f"{rec.name} - you marked this permanently closed")
            continue

        as_restaurant = Restaurant(
            name=candidate.name,
            osm_type=candidate.osm_type,
            osm_id=candidate.osm_id,
            city=candidate.city,
            state=candidate.state,
        )
        if as_restaurant.key in owned_keys or as_restaurant.key in skipped_keys:
            dropped.append(f"{rec.name} - already in your library")
            continue
        if store.find_near(library, candidate.name, candidate.lat, candidate.lon, within_m=120):
            dropped.append(f"{rec.name} - already in your library")
            continue

        if candidate.ref in seen:
            dropped.append(f"{rec.name} - duplicate pick")
            continue

        distance = haversine_km(target.lat, target.lon, candidate.lat, candidate.lon)
        if distance > max_km:
            dropped.append(f"{rec.name} - outside the target area ({distance:.0f}km)")
            continue

        seen.add(candidate.ref)
        verified.append(_hydrate(rec, candidate, target, source))

    return verified, dropped


def _resolve_off_list(name: str, target: Target) -> Candidate | None:
    """Look up a place the model named that wasn't in the shortlist.

    Requires a close name match inside the target area. This proves the venue
    exists in OpenStreetMap; it cannot prove the venue is still open, which is why
    off-list picks are capped and marked in the output.
    """
    elements = overpass.search_name(
        name, target.lat, target.lon, radius_m=int(target.radius_m * 1.5), limit=3
    )
    for element in elements:
        candidate = overpass.to_candidate(element, target.lat, target.lon)
        if candidate is None:
            continue
        similarity = difflib.SequenceMatcher(None, fold(name), fold(candidate.name)).ratio()
        if similarity >= 0.8:
            return candidate
    return None
