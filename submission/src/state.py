"""Per-session conversational state: incremental slot filling and intent override.

The competition's four scenarios differ mainly in how state evolves:

    buying           a hard constraint arrives on turn 1, then accumulates
    browsing         nothing on turn 1, everything accumulates from turn 2
    intent_override  turn 3 or 4 invalidates everything said so far
    boundary         one requested attribute comes back empty; keep going

so all four are handled by one tracker with an explicit erase path, rather than
by four branches.

What this file does *not* do any more is read the simulator's sentences. The
literal-marker parsers below are kept, switched off by default, only so the
ablation runner can price what they were worth and what they cost -- see
`understand.py` for why they had to go.
"""

from __future__ import annotations

import re

from .catalog import clean_constraint
from .config import Config
from .understand import Understanding

# The customer simulator's own wording. Matching these is not slot filling: it
# is recognising one speaker's phrasebook, and it scores zero the moment the
# organizer rewords anything. Retained as an ablation arm, not as a default.
_OVERRIDE_PREFIX = "actually, ignore my earlier preference"
_OVERRIDE_MARKER = "What I need is:"
_DISCLOSURE_MARKER = "For that, what matters is:"
_WORD_RE = re.compile(r"[a-z0-9]+")
_PRICE_RE = re.compile(r"(?:\$|<=|under)\s*\d")
_HARD_CONSTRAINT_RE = re.compile(r"A key requirement is:\s*(.+)$")
_CATEGORY_RE = re.compile(r"I'm looking for (.+?)(?:,? but I'm still exploring|\. |$)")


# Which attribute a requirement speaks about, for the one policy that needs to
# know: `override_mode="targeted"` retires the earlier requirements that the
# replacement contradicts, and "contradicts" only means anything within a single
# attribute. The vocabulary is the contract's own attribute names plus the
# ordinary words a shopper uses to fill those slots -- deliberately *not* a copy
# of the evaluator's `classify_constraint`, which we do not import and do not
# fit to. Anything unrecognised is "feature", the catch-all, which is also the
# most common class; that makes the classifier conservative in the direction
# that matters, since a wrong "feature" label groups two requirements that were
# already going to be grouped.
_ATTRIBUTE_WORDS: tuple[tuple[str, frozenset], ...] = (
    ("material", frozenset(
        "leather cowhide suede denim cotton linen wool cashmere silk satin "
        "polyester nylon spandex elastane rayon viscose acrylic fleece velvet "
        "canvas mesh rubber metal steel stainless brass alloy plastic".split())),
    ("color", frozenset(
        "color colour black white blue red pink green grey gray brown beige "
        "navy ivory cream gold silver purple yellow orange multicolor".split())),
    ("size", frozenset(
        "size sizing width wide narrow small medium large petite plus regular "
        "length inseam".split())),
    ("use_case", frozenset(
        "hiking running walking gym training travel outdoor work office winter "
        "summer casual formal wedding party everyday".split())),
    ("style", frozenset(
        "style fit sleeve sleeves neck neckline collar department slim relaxed "
        "loose oversized cropped straight bootcut skinny".split())),
)


def attribute_of(value: str) -> str:
    """Coarse attribute class of one requirement. "feature" is the catch-all."""
    lowered = str(value or "").lower()
    if "budget" in lowered or _PRICE_RE.search(lowered):
        return "budget"
    words = set(_WORD_RE.findall(lowered))
    for attribute, vocabulary in _ATTRIBUTE_WORDS:
        if words & vocabulary:
            return attribute
    return "feature"


class SessionState:
    """Accumulated belief about one shopper. Reset per session."""

    def __init__(
        self,
        profile: dict,
        config: Config,
        understanding: Understanding | None = None,
    ) -> None:
        self.config = config
        self.understanding = understanding
        self.category: str | None = None
        self.constraints: list[str] = []
        # How much each constraint is still believed. Everything starts at 1.0
        # and only an override moves it, so this stays empty on most sessions.
        self.weights: dict[str, float] = {}
        self.utterances: list[str] = []
        self.asked: list[str] = []
        self.override_seen = False
        # Which track this shopper is on. Everyone starts undecided; the first
        # turn that states something moves them, and they stay moved.
        self.track = "exploring"
        # Everything already put in front of this shopper, in display order.
        self.shown: list[int] = []
        self._shown: set = set()
        # Which turn each of them went out on, so that a rejection can age.
        self._shown_turn: dict[int, int] = {}
        self.turns = 0
        # Constraints landed on the most recent turn; see `observe`.
        self.grounded_last = 0
        # Aisles offered in the last question, if it offered any. Written by the
        # pipeline and read only by the walkthrough -- the response contract has
        # nowhere to put structured choices, so they travel inside `message` and
        # this is how a UI recovers them without re-parsing the sentence.
        self.options: list = []
        # Whether the aisle was chosen by the shopper from a menu we offered, as
        # opposed to guessed from their sentence. Two very different levels of
        # certainty, and one component downstream cares which -- see
        # `config.phrase_out_of_pool_confirmed`.
        self.category_confirmed = False
        self.profile_tags: list[str] = (
            list(profile.get("preference_tags") or []) if config.use_profile_tags else []
        )

    # --- ingestion -----------------------------------------------------------
    def observe(self, message: str) -> None:
        message = str(message or "")
        self.turns += 1
        # Category first: its words are excluded from feature grounding, so
        # reading it after the constraints would let the aisle name through as a
        # requirement on the one turn that actually named it.
        if self.category is None:
            self._parse_category(message)
        before = len(self.constraints)
        if self._is_retraction(message):
            self._apply_override(message)
        else:
            self._accumulate(message)
        self._ground(message)
        # How much of this turn we managed to land on the catalog. Zero is the
        # interesting value: the shopper said something and none of it named a
        # product feature we hold, which is either a turn with no content in it
        # ("I don't have a preference for size") or a turn whose content we
        # failed to recognise. Only the second kind is worth a model, and
        # telling them apart is not this layer's job -- see `normalise.py`.
        self.grounded_last = len(self.constraints) - before
        self._route(message, self.grounded_last)

    def _route(self, message: str, grounded: int) -> None:
        """Update the track this shopper is on.

        A retraction is a turn, not a track: someone who changes their mind is
        still someone who knows what they want, so it does not send them back to
        browsing. Everything else moves the track and stays.
        """
        if not self.config.route_intents or self.understanding is None:
            return
        intent = self.understanding.intent(message, grounded, self.track)
        if intent != "retracting":
            self.track = intent

    def prior_scale(self) -> float:
        """How much the popularity prior is worth on this turn.

        This is what the routing is *for*. A shopper who has told us nothing is
        best served by what people actually buy; a shopper who has named three
        specifics is not asking for the bestseller, and leaving popularity at
        full weight floats one above the thing that matches.
        """
        if not self.config.route_intents:
            return 1.0
        return (
            self.config.prior_scale_directed
            if self.track == "directed"
            else self.config.prior_scale_exploring
        )

    def _ground(self, message: str) -> None:
        """Fallback contract: a parser may fail, but it may never cost us.

        Every extractor in this file is a guess about how the shopper phrased
        something, and each one is allowed to be wrong. What is not allowed is
        for a failed guess to leave the retrieval layer with less than the words
        the shopper actually said. So the floor is fixed here: if a turn ends
        with nothing in the bag, the raw sentence goes in as bag-of-words.

        That floor is not hypothetical -- with every extractor switched off, the
        bag alone still scores 0.765. Pinning it makes each extraction upgrade
        below strictly additive: it can win, it cannot lose.
        """
        if not self.config.lexical_fallback:
            return
        if message and not self.query().strip():
            self.utterances.append(message)

    def _is_retraction(self, message: str) -> bool:
        if self.config.override_source == "cue" and self.understanding is not None:
            return self.understanding.is_retraction(message)
        return message.lower().startswith(_OVERRIDE_PREFIX)

    def _apply_override(self, message: str) -> None:
        """Changing your mind is new evidence, not amnesia.

        The obvious reading of "actually, ignore what I said" is: erase the
        slots and keep only what replaced them. That is what this did, and it
        is wrong in both directions.

        Wrong about people: someone who switches from a buckle to leather has
        not stopped wanting a belt that fits, and if you show them the buckled
        one later they may well take it. Wrong about this session: the shopper
        never repeats a constraint once they have said it, so an erased slot is
        unrecoverable, and by the time an override lands the constraint pool is
        usually drained, leaving six turns with nothing left to ask. Six of the
        seven remaining misses are that exact failure.

        So the new requirement arrives at full confidence and the earlier ones
        stay at `override_decay`, still steering the search, no longer deciding
        it. `override_decay = 0.0` restores the erasing version as an ablation.
        """
        new_value = self._read_override_value(message)
        self.override_seen = True

        if self.config.override_decay <= 0.0:
            self.constraints = [new_value] if new_value else []
            self.weights = {}
            keep = self.category if self.config.override_keeps_category else None
            self.utterances = [u for u in (keep, new_value) if u]
            if not new_value and self.config.lexical_fallback:
                # A retraction we could not read the replacement out of. Erasing
                # on that basis throws the turn away, so keep the sentence.
                self.utterances.append(message)
            return

        # A change of mind retires every earlier "no": those rejections were
        # about the requirement that has just been withdrawn.
        self.shown.clear()
        self._shown.clear()
        self._shown_turn.clear()

        if self.config.override_mode == "targeted" and new_value:
            # The organizer's "strong agent": replace what the new requirement
            # contradicts, leave everything else alone. Contradiction is scoped
            # to one attribute, so a shopper who swaps black for white keeps the
            # material they named on turn 1 at full confidence.
            replaced = attribute_of(new_value)
            self.constraints = [
                value for value in self.constraints if attribute_of(value) != replaced
            ]
            self.weights = {
                value: weight
                for value, weight in self.weights.items()
                if value in self.constraints
            }
        else:
            for value in self.constraints:
                self.weights[value] = (
                    self.weights.get(value, 1.0) * self.config.override_decay
                )
        if new_value:
            if new_value not in self.constraints:
                self.constraints.append(new_value)
            self.weights[new_value] = 1.0
        self.utterances.append(message)

    def _accumulate(self, message: str) -> None:
        for value in self._read_constraints(message):
            if value and value not in self.constraints:
                self.constraints.append(value)
        self.utterances.append(message)

    # --- extraction ----------------------------------------------------------
    def _read_constraints(self, message: str) -> list[str]:
        """Slot values out of one turn, by whichever route the config selects."""
        source = self.config.constraint_source
        values: list[str] = []

        if source in ("marker", "both"):
            values.extend(_marker_constraints(message))

        if source in ("ground", "both") and self.understanding is not None:
            # In "both" mode grounding is the second pass, so it only adds what
            # the markers did not already see; in "ground" mode it is the only
            # pass. Either way it never removes anything.
            for value in self.understanding.constraints(message, self.category):
                if value not in values:
                    values.append(value)
        return values

    def _read_override_value(self, message: str) -> str:
        if self.config.constraint_source != "marker" and self.understanding is not None:
            return self.understanding.override_value(message, self.category)
        return clean_constraint(message.split(_OVERRIDE_MARKER, 1)[-1])

    def _match_offered(self, message: str) -> str:
        """Did this turn pick one of the aisles we just offered?

        Checked before the general parser and it has to be, because the general
        parser requires every content word of a catalog category name to appear
        (`category_match_min = 1.0`) and nobody answers a menu by reading the
        whole entry back. Offered "Jackets & Vests Down Jackets & Parkas", a
        person types "down jackets and parkas please" -- four of the five words,
        unmistakable to a human, and a miss for a rule that wants all five.

        Matching against the three strings we ourselves just put on the screen
        is a different and far easier problem than matching against 1,115: the
        candidate set is tiny, we know it was a menu, and whichever one comes
        back is already a `coarse_category` key. This is what makes the offered
        choices behave like buttons even when the interface is a text box.

        Empty when nothing was offered, which is every turn of the public set --
        the aisle parses from the opening line there, so the question that
        creates the offer is never asked.
        """
        offered = [o for o in (self.options or []) if o]
        if not offered:
            return ""
        said = set(_content_words(message))
        if not said:
            return ""
        best, best_key = "", (0.0, 0)
        for option in offered:
            words = set(_content_words(option))
            if not words:
                continue
            hit = len(words & said)
            # Coverage first, then how many words that coverage was over. The
            # second half is not a tidy tie-break, it is the whole thing on real
            # menus: offered "Shirts T-Shirts" and "Shirts Casual Button-Down
            # Shirts", a reply of "casual button-down shirts" covers *both*
            # completely -- the short one because its only content word is
            # "shirts". Coverage alone therefore always picks the vaguest option
            # on offer, which is the opposite of what the customer just said.
            key = (hit / len(words), hit)
            if key > best_key:
                best, best_key = option, key
        return best if best_key[0] >= self.config.option_match_min else ""

    def _parse_category(self, message: str) -> None:
        """Fill the category slot, and keep trying on later turns if it is empty.

        The old parser only ever ran against the opening line, because that was
        the only line whose template it knew. Grounding has no such restriction:
        a shopper who names the category on turn 3 is just as informative as one
        who named it on turn 1.
        """
        value = self._match_offered(message)
        if value:
            self.category = value
            self.category_confirmed = True
            return

        source = self.config.category_source
        if source in ("regex", "both"):
            match = _CATEGORY_RE.search(message)
            if match:
                value = clean_constraint(match.group(1)).rstrip(".")
        if not value and source in ("ground", "both") and self.understanding is not None:
            value = self.understanding.category(message)
        if value:
            self.category = value

    # --- what the shopper has already turned down ----------------------------
    def excluded(self) -> dict:
        """How much of its own score each already-offered product may keep.

        A mapping rather than a set, so that "turned down" can be a matter of
        degree instead of a life sentence: see `config.exclude_recovery` for
        why the absolute version is the one unrecoverable failure in here. The
        empty case is still falsy and membership still reads the same way, so
        callers that only ask "is this one excluded" are unaffected.
        """
        if not self.config.exclude_shown:
            return {}
        recovery = self.config.exclude_recovery
        if recovery <= 0.0:
            # The binary rule, expressed in the graded vocabulary: nothing is
            # ever won back, so every shown product keeps none of its score.
            return {index: 0.0 for index in self._shown}
        keep = {}
        for index in self._shown:
            # Age 1 is "shown on the previous turn", which stays fully demoted:
            # the shopper has only just passed on it.
            age = self.turns - self._shown_turn.get(index, self.turns)
            keep[index] = min(1.0, recovery * max(0, age - 1))
        return keep

    def remember_shown(self, indexes: list[int]) -> None:
        for index in indexes:
            if index not in self._shown:
                self._shown.add(index)
                self.shown.append(index)
                self._shown_turn[index] = self.turns

    # --- consumption ---------------------------------------------------------
    def query(self) -> str:
        """What the lexical channel is allowed to see this turn.

        Storing everything and loading everything are two different decisions,
        and until now this file only made the first one. The default `all` hands
        the retriever every sentence the shopper has spoken plus every slot
        extracted from them, which by turn four is mostly politeness, mostly
        repeated, and mostly about requirements that have already been satisfied
        or withdrawn -- the requirement that actually distinguishes the target is
        one span among many, and BM25 has no way to know which.

        So selection is a knob and the alternatives are named, priced and kept:

            all                   every utterance, then every slot (the original)
            constraints_only      the extracted slots alone
            constraints+category  the aisle first, then the slots
            recent_k              the last `query_recent_k` turns, plus all slots

        The floor from `_ground` still holds underneath: if the selected view is
        empty -- a browsing shopper on turn one has said nothing extractable --
        the raw sentences go back in. Compression may narrow what the retriever
        reads; it may never leave it with less than the words the shopper said.
        """
        return " ".join([*self._context(), *self.profile_tags])

    def _context(self) -> list[str]:
        mode = self.config.query_strategy
        slots = self._weighted()
        if mode == "constraints_only":
            parts = slots
        elif mode == "constraints+category":
            parts = ([self.category] if self.category else []) + slots
        elif mode == "recent_k":
            keep = max(1, self.config.query_recent_k)
            parts = [*self.utterances[-keep:], *slots]
        else:
            parts = [*self.utterances, *slots]
        if not parts and self.config.lexical_fallback:
            parts = list(self.utterances)
        return parts

    def _weighted(self) -> list[str]:
        """The slots, each repeated in proportion to how much it is still believed.

        The phrase channel has read `self.weights` since overrides became a
        decay rather than an erasure, so "I've changed my mind" already costs a
        constraint half its exact-match strength. BM25 never heard any of it:
        it reads the string `query()` builds, and a bag of words has no place to
        put a 0.5. So for a while the shopper said "forget that" and exactly one
        of the two retrieval channels listened.

        Repetition is how a bag of words expresses a weight. At
        `query_weight_scale = 1` every slot appears once, which is the string
        this method has always produced, bit for bit. Above 1 a fully believed
        slot appears more often than a retracted one, and the ratio -- not the
        absolute count -- is what BM25 responds to.

        Only the slots are scaled. The raw sentences stay as they were said,
        because down-weighting somebody's actual words on the strength of our
        reading of them is the erasure mistake in a different coat.
        """
        floor = self.config.query_belief_min
        scale = max(1, int(self.config.query_weight_scale))
        if scale == 1 and floor <= 0.0:
            return list(self.constraints)
        out: list[str] = []
        for value in self.constraints:
            belief = self.weights.get(value, 1.0)
            if belief < floor:
                # Below the floor the slot leaves the bag entirely. A bag of
                # words has no fraction to offer, so the only way down from one
                # copy is zero -- which is erasure, on one channel, and has to
                # be priced as such rather than assumed to be the mild version.
                continue
            out.extend([value] * max(1, int(round(belief * scale))))
        return out


def _content_words(text: str) -> list:
    """Lowercased word tokens, minus the connectives category names are full of.

    Deliberately its own tiny helper rather than `catalog.tokenize`: that one
    drops the shared stopword list, and here the words being compared are
    catalog category names, where "and" and "vests" carry different weight but
    both need to survive.
    """
    return [
        w
        for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(w) > 1 and w not in ("and", "the", "for", "with", "please")
    ]


def _marker_constraints(message: str) -> list[str]:
    """The original template reader, kept intact as a priced ablation arm."""
    values: list[str] = []
    if _DISCLOSURE_MARKER in message:
        body = message.split(_DISCLOSURE_MARKER, 1)[1]
        for piece in body.split(";"):
            value = clean_constraint(piece)
            if value:
                values.append(value)

    hard = _HARD_CONSTRAINT_RE.search(message)
    if hard:
        value = clean_constraint(hard.group(1))
        if value:
            values.append(value)
    return values
