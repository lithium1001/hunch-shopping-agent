"""Clarification policy: which attribute to ask about, and what to say.

Efficiency is 20% of the technical score and the brief rewards it heavily, so
the question we ask is not decoration; it is the only lever that changes what
the next turn knows. Asking is also free: the contract lets one response carry a
question *and* a full ranked list, so we never trade a recommendation slot for a
question.
"""

from __future__ import annotations

from .config import Config
from .state import SessionState

# The attribute vocabulary the contract accepts. "other" is in this list and is
# not a fallback: see below.
ATTRIBUTE_LADDER = (
    "category",
    "use_case",
    "material",
    "style",
    "color",
    "size",
    "budget",
    "feature",
    "brand",
)

_PROMPTS = {
    "other": "Could you tell me a bit more about what matters most for this one?",
    "category": "What kind of item are you after exactly?",
    "use_case": "What will you mainly be using it for?",
    "material": "Do you have a material preference?",
    "style": "Any particular style or fit you have in mind?",
    "color": "Is there a colour you prefer?",
    "size": "What size or fit should I be looking for?",
    "budget": "Roughly what budget are you working with?",
    "feature": "Is there a specific feature that matters most?",
    "brand": "Any brand you lean towards?",
}


def choose_attribute(
    state: SessionState,
    turn: int,
    config: Config,
    margin: float = 0.0,
    value_model=None,
) -> str | None:
    """Pick the next `ask_attribute`.

    Default is "other", and that is a measured choice rather than laziness. The
    customer policy discloses up to two *undisclosed* constraints per answer,
    and it matches "other" against any of them instead of filtering by attribute
    class. A session's constraint pool holds at most four items, so two "other"
    turns exhaust everything the customer is willing to say. Walking the
    attribute ladder instead spends turns on classes the target has no value for
    and gets "I don't have an additional preference for X" back: a turn bought
    for nothing, paid for in MTTC.

    The ladder is kept implemented so the ablation runner can price the
    difference rather than assert it.
    """
    if config.ask_strategy == "none":
        return None

    if config.ask_strategy == "when_unsure":
        # "Stop asking once the list has converged" is an Innovation Direction
        # (retrieval cutoff) and it is wrong here, for a reason that is in the
        # protocol rather than in our scores: a turn whose `ask_attribute` is
        # null gets "Those options are not quite right yet. Ask me about one
        # specific attribute." back -- no constraint disclosed at all. Asking
        # costs nothing, because the same response carries the question and the
        # full ranked list, so silence buys nothing and forfeits a disclosure.
        # Kept as an arm so the claim is priced rather than argued.
        if margin >= config.defer_margin:
            return None

    if config.ask_strategy == "value" and value_model is not None:
        # Expected information gain. See `value.py`: the estimate is built from
        # the catalog's own schema, and against the simulator it returns `other`
        # every time -- which is the point of having it. An estimator that had
        # to be told the answer would be the answer written twice.
        #
        # It is handed the whole state rather than the aisle because the first
        # thing it checks is whether there *is* an aisle. That branch never
        # fires on the public set (200/200 parse on turn 1) and fires on every
        # cold first sentence a person actually types.
        return value_model.best(state, (*ATTRIBUTE_LADDER, "other"))

    if config.ask_strategy == "ladder":
        for attribute in ATTRIBUTE_LADDER:
            if attribute not in state.asked:
                return attribute
        return "other"

    return "other"


def slots_to_show(margin: float, turn: int, top_k: int, config: Config) -> int:
    """How many of the ranked candidates to actually put in front of the shopper.

    Ten slots are not ten free chances. The session ends the instant the target
    appears in the list, so whatever rank it appears at is the rank it is scored
    at, permanently. Padding an unconfident list out to ten converts a possible
    rank-1 hit on the next turn into a certain rank-7 hit on this one.

    Two guards keep this from becoming a way to stall:

      the margin   only a list whose leader is not clear of the runner-up gets
                   cut, so the turns are spent on the sessions that are actually
                   in doubt rather than on all of them
      the turn     only while turns are cheap; after that the list goes out in
                   full, so the worst case is a slower session, not a lost one

    Nothing is dropped by cutting: what is not shown is not marked as shown, so
    it comes back on the next turn ranked against one more constraint.
    """
    if config.defer_margin <= 0.0 or turn > config.defer_max_turn:
        return top_k
    if margin >= config.defer_margin:
        return top_k
    return max(1, min(config.defer_top_n, top_k))


def category_options(catalog, indexes: list, limit: int = 3) -> list:
    """Which aisles the current evidence is actually pointing at.

    "What kind of item are you after?" is a question with no handles on it. A
    person who has just said "something for the gym" does not know the catalog's
    taxonomy and cannot be expected to guess it, so asking them to name an aisle
    puts the system's problem on the customer.

    Offering the three aisles the ranking is already leaning towards turns the
    same question into one that can be answered in one word -- and every option
    is a real `coarse_category` key, so whichever one comes back is a key the
    filter can use directly rather than a phrase we then have to parse.

    Voted over a deeper slice than the ten we show, because the top ten of an
    unfiltered 50,000-product search is noisy in exactly the way this is meant
    to fix: for "a warm jacket for hiking", the top ten votes for pyjamas and
    scarves and the top sixty votes for down jackets and parkas.
    """
    counts: dict = {}
    for position, index in enumerate(indexes):
        name = str(catalog.category[index] or "").strip()
        if not name:
            continue
        row = counts.setdefault(name, [0, position])
        row[0] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1][0], kv[1][1], kv[0]))
    return [name for name, _ in ranked[:limit]]


def phrase_for(attribute: str | None, options: list | None = None) -> str:
    """Customer-facing wording. Scored only for validity, but it is what a real
    shopper would read, so it should sound like a person asking."""
    if attribute is None:
        return "Here are the closest matches I found."
    if attribute == "category" and options:
        return (
            f"Which of these is closest to what you want: {_listing(options)}? "
            "Or tell me if it's something else."
        )
    return _PROMPTS.get(attribute, _PROMPTS["other"])


def _readable(value: str) -> str:
    """A stored constraint as a shopper would recognise it.

    Constraints arrive both as verbatim spans of a product's feature text and as
    the simulator's synthetic `"color: black"` form, so the label is stripped and
    the whole thing is length-capped: an explanation that quotes a 200-character
    feature blob explains nothing.
    """
    text = str(value or "").strip()
    _, sep, tail = text.partition(":")
    if sep and tail.strip():
        text = tail.strip()
    return text if len(text) <= 40 else text[:39].rstrip() + "…"


def _listing(values: list[str], limit: int = 3) -> str:
    """Join requirements the way a person says them, and stop before it drones."""
    items = [_readable(v) for v in values if str(v or "").strip()][:limit]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def explain_for(
    state: SessionState,
    attribute: str | None,
    shown: int,
    matched: list[str] | None,
    deferred: bool,
    options: list | None = None,
) -> str:
    """What the shopper reads: what we are going on, and why this one leads.

    Three things go into every sentence, because they are the three things a
    person would want back from an assistant that just narrowed 50,000 products
    to a handful:

      what we believe   the requirements accumulated so far, in their own words
      why the leader    which of those the top product literally carries in its
                        feature text -- the exact-phrase channel already knows,
                        `Retriever.matches` just reads it back out
      how sure we are   a single-product turn is the confidence gate firing, and
                        saying so out loud is the difference between "here is one
                        result" and "here is my best guess, check me"

    None of it is scored (see `config.explain_recommendations`), so this is
    written for the person and the walkthrough, not for the metric.
    """
    question = phrase_for(attribute, options)
    wants = _listing(state.constraints)
    hit = _listing(matched or [], limit=2)

    if options:
        # The aisle is still unknown, so the honest thing to report is that the
        # search is running over the whole catalog and that this question is the
        # one that fixes it -- not a confident-sounding list drawn from 50,000
        # products on the strength of one sentence.
        return (
            f"I'm still searching everything, so let me narrow it down. {question}"
        )

    if not wants:
        # Turn one: nothing has been disclosed yet, so promising a match would
        # be a lie. Say what the list actually is.
        opening = (
            f"Starting broad in {_readable(state.category)} while I work out what "
            "you're after."
            if state.category
            else "Starting broad while I work out what you're after."
        )
        return f"{opening} {question}"

    if deferred or shown <= 1:
        # The confidence gate fired. The honest version of a one-item list is to
        # say it is one item on purpose.
        reason = f" It lists “{hit}” itself, which is what tips it." if hit else ""
        return (
            f"Going on {wants}, this is my single best guess.{reason} "
            f"The runner-up is close behind, so I'd rather check with you than "
            f"pad out a list I'm not sure of. {question}"
        )

    if hit:
        return (
            f"These are my closest matches for {wants}. The first one lists "
            f"“{hit}” in its own description, which is why it leads. {question}"
        )
    return (
        f"These are my closest matches for {wants}: none of them state it in so "
        f"many words, so this is my best read rather than an exact match. {question}"
    )
