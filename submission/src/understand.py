"""Read slots out of an utterance by grounding it in the catalog.

The layer this replaces matched the customer simulator's literal sentences --
"For that, what matters is:", "I'm looking for X, but I'm still exploring".
Rewording the customer without changing a single constraint took the score from
0.847 to 0.765, and the diagnosis was not degradation but collapse: categories
parsed 200/200 -> 0/200, constraints 1.63 -> 0.00. There was no understanding in
that layer at all, only a template.

The fix is to stop keying on how the shopper said it and start keying on what
they said it *about*. We already hold 50,000 products, 225,670 distinct feature
strings and 1,115 category names; a shopping utterance is mostly made of that
vocabulary. So:

    category    the catalog category name the sentence accounts for
    constraint  the longest span of a clause that is a real product feature

Both are anchored in the product space rather than in a phrasebook, so they
survive any carrier wording that still names the same things -- which is the
only kind of rewording that preserves the shopper's meaning anyway.

Three rules keep grounding from turning noise into requirements, and each one is
here because it fired on real turns:

    clause boundaries   punctuation is dropped for matching, so without this a
                        span happily runs across "leather; 100% Leather"
    slot names          "I don't have a preference for material" must not read
                        as the requirement `Material:` -- that word names the
                        question, not the answer
    the category        "I'm looking for Accessories Belts" must not also file
                        `Accessories` as a feature; it is already the category
"""

from __future__ import annotations

import collections
import math
import re

from .catalog import Catalog
from .config import Config

_WORD_RE = re.compile(r"[a-z0-9]+")

# Sentence and list boundaries. A full stop only counts when followed by space
# or end of string, so measurements ("8.37\" from arch") stay in one piece.
_CLAUSE_RE = re.compile(r"[;?!\n]+|\.(?:\s|$)")

# Function words carry no grounding: they appear in every category name and
# every carrier phrase alike, so letting them count towards a match would make
# "I'm looking for" evidence for something.
_FUNCTION_WORDS = frozenset(
    "a an and the of for to in on at with by or is are be been am was were "
    "it its this that these those my me i you your we our as from".split()
)

# The attribute vocabulary we are allowed to ask about (`policy.ATTRIBUTE_LADDER`)
# plus the obvious spellings a shopper would use for the same slots. These are
# the names of questions, so in a sentence they refer to a slot rather than fill
# one: "no preference on material" says nothing about materials. Nothing here is
# specific to the simulator -- it is the contract's own vocabulary.
_SLOT_NAMES = frozenset(
    "category use_case usecase material style color colour size budget feature "
    "brand other price fit".split()
)


# Tokens that spell out something the punctuation already said. The catalog
# writes "100% Leather" and `8.5"`; a person types "100 percent leather" and
# "8.5 inch", and the tokeniser drops the symbol while keeping the word, so the
# two spellings stop colliding on exactly the spans that identify a product.
# Dropped from both sides -- the index and the utterance -- so they collide
# again. "and" is here for the same reason: the catalog's "&" tokenises away.
_SURFACE_TOKENS = frozenset("percent pct inch inches in and".split())


def normalize(text: str) -> str:
    """Token-level normal form: case, punctuation and spacing are carrier, not
    content, so two spellings of the same feature must collide here."""
    return " ".join(_WORD_RE.findall(text.lower()))


def tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


# Cues that only ever cancel something. Normalized (lowercased, punctuation
# dropped) so "Scratch that." and "scratch that" are one entry.
_RETRACTION_SURE = (
    "scratch that",
    "forget what",
    "forget the",
    "ignore my",
    "ignore what",
    "ignore the",
    "disregard",
    "never mind",
    "nevermind",
    "changed my mind",
    "change my mind",
    "on second thought",
    "start over",
    "no longer",
    "instead of",
    "strike that",
    "my mistake",
    "correction",
)

# Cues that cancel only when the turn also refers back to earlier talk. Each of
# these is ordinary conversational filler on its own.
_RETRACTION_HEDGED = (
    "actually",
    "sorry",
    "wrong",
    "no",
    "instead",
    "rather",
    "scrap",
    "changed",
)

_BACKREFERENCE = (
    "earlier",
    "before",
    "previous",
    "previously",
    "said",
    "asked",
    "mentioned",
    "so far",
    "my mind",
    "last time",
    "that",
    "what i",
)


# --- intent cues ----------------------------------------------------------
# A shopper who states a requirement marks it: English has a small closed set of
# necessity markers, and they are the same ones whatever the sentence around
# them looks like. This catches a requirement we cannot ground -- a brand or a
# fabric the catalog has never heard of -- which a count of matched features
# cannot.
_NECESSITY = (
    "must", "needs to", "need it", "has to", "have to", "should be",
    "required", "requirement", "essential", "at least", "no less",
    "definitely", "really has", "really need", "can t compromise",
    "non negotiable", "it has to", "only want", "specifically",
)

# ...and a shopper who is still deciding marks that too. These are hedges about
# the *decision*, not about any particular attribute.
_HEDGING = (
    "just looking", "just browsing", "having a look", "look around",
    "still exploring", "still looking", "not sure", "no idea",
    "nothing specific", "nothing particular", "haven t decided",
    "haven t narrowed", "narrowed it down", "for now", "at some point",
    "open to", "some ideas", "browsing", "exploring", "whatever",
    "up to you", "your judgment", "your call", "don t mind", "no preference",
    "doesn t matter", "isn t something",
)


class Understanding:
    """Catalog-grounded slot reader. Built once, shared across every session."""

    @classmethod
    def shared(cls, catalog: Catalog, config: Config) -> "Understanding":
        """One index per catalog, reused across configs.

        Nothing built in __init__ depends on the config -- the thresholds are
        read at call time -- so an ablation sweep that hands the pipeline nine
        different configs should not pay for nine passes over 225,670 keys.
        """
        cached = getattr(catalog, "_understanding", None)
        # The surface-token set is the one config field baked into the index, so
        # a config that changes it has to pay for a rebuild. Every other field is
        # read at call time and shares the cached one.
        if cached is None or cached.config.surface_tokens != config.surface_tokens:
            cached = cls(catalog, config)
            catalog._understanding = cached
        cached.config = config
        return cached

    def _tokens(self, text: str) -> list[str]:
        """Tokens with the spelled-out punctuation dropped.

        Applied to the index and to the utterance alike, which is the whole
        point: the catalog writes "100% Leather" and `8.5"`, a person types
        "100 percent leather" and "8.5 inch". The tokeniser throws away the
        symbol and keeps the word, so without this the two spellings stop
        colliding on exactly the spans that identify one product. "and" is in
        the set for the same reason -- the catalog's "&" tokenises to nothing.
        """
        words = _WORD_RE.findall(text.lower())
        return [w for w in words if w not in self._drop] if self._drop else words

    def _normalize(self, text: str) -> str:
        return " ".join(self._tokens(text))

    def __init__(self, catalog: Catalog, config: Config) -> None:
        self.catalog = catalog
        self.config = config
        self._drop = frozenset(config.surface_tokens.split())

        # --- feature vocabulary ----------------------------------------------
        # normalized span -> the catalog's own spelling of it. We hand back the
        # canonical spelling rather than the shopper's, because that is the key
        # the phrase channel in retrieval.py indexes on: grounding the utterance
        # and looking it up become the same step.
        self._canonical: dict[str, str] = {}
        # first token -> the span lengths that actually start with it, longest
        # first. Without this, matching a 60-token sentence means probing every
        # length at every offset; with it, most offsets cost one dict miss.
        lengths: dict[str, set] = collections.defaultdict(set)
        for key in catalog.phrase:
            norm = self._normalize(key)
            if not norm:
                continue
            self._canonical.setdefault(norm, key)
            head, _, _ = norm.partition(" ")
            lengths[head].add(norm.count(" ") + 1)
        self._lengths = {
            head: sorted(sizes, reverse=True) for head, sizes in lengths.items()
        }

        # --- category vocabulary ----------------------------------------------
        self._category_tokens: dict[str, list[str]] = {}
        postings: dict[str, list[str]] = collections.defaultdict(list)
        for name in catalog.by_category:
            terms = [t for t in self._tokens(name) if t not in _FUNCTION_WORDS]
            if not terms:
                continue
            self._category_tokens[name] = terms
            for term in set(terms):
                postings[term].append(name)
        self._category_postings = dict(postings)
        total = max(len(self._category_tokens), 1)
        self._idf = {
            term: math.log(1 + total / len(names))
            for term, names in self._category_postings.items()
        }

    # --- constraints ---------------------------------------------------------
    def constraints(self, message: str, category: str | None = None) -> list[str]:
        """Every maximal span of the sentence that names a real product feature.

        Greedy and left-to-right within each clause: at each offset take the
        longest span that is a catalog feature, then continue after it.
        Longest-first matters -- "100% Leather" and "Leather" are both features,
        and the specific one is the one the shopper meant.

        `category` is what we already believe the shopper is shopping for; its
        words are excluded, because naming the aisle is not naming a feature.
        """
        blocked = set(self._tokens(category)) if category else set()
        found: list[str] = []
        for clause in _CLAUSE_RE.split(message):
            self._ground_clause(self._tokens(clause), blocked, found)
        return found

    def _ground_clause(
        self, words: list[str], blocked: set, found: list[str]
    ) -> None:
        limit = self.config.ground_max_span
        index, count = 0, len(words)
        while index < count:
            spans = self._lengths.get(words[index])
            if not spans:
                index += 1
                continue
            for length in spans:
                if length > limit or index + length > count:
                    continue
                span = words[index : index + length]
                canonical = self._canonical.get(" ".join(span))
                if canonical is None or not self._specific(span, blocked):
                    continue
                if canonical not in found:
                    found.append(canonical)
                index += length
                break
            else:
                index += 1

    def _specific(self, span: list[str], blocked: set) -> bool:
        """Reject spans that name nothing in particular.

        A multi-word span is taken as stated: the retrieval layer discounts it
        by idf anyway, and a long common span is still a real thing the shopper
        asked for. A single word has to earn it -- long enough to be a word at
        all (an apostrophe leaves "I'm" as the token "m", and the catalog does
        contain a feature spelled "M"), not the name of a slot, and not a word
        we already read as the category.
        """
        if len(span) >= 2:
            return not set(span) <= blocked
        word = span[0]
        return (
            len(word) >= 3
            and word not in _SLOT_NAMES
            and word not in _FUNCTION_WORDS
            and word not in blocked
        )

    # --- category ------------------------------------------------------------
    def category(self, message: str) -> str:
        """The catalog category this sentence names, if it names one.

        Scored as idf-weighted coverage of the category's own words, so a
        sentence has to account for essentially all of a name to claim it. Ties
        break towards the more specific name: "Shirts T-Shirts" beats "Shirts".
        """
        present = set(self._tokens(message))
        if not present:
            return ""
        candidates: set[str] = set()
        for term in present:
            candidates.update(self._category_postings.get(term, ()))

        # sorted(), not the set itself: two category names can tie on coverage
        # and specificity, and set iteration order follows string hashing, which
        # Python randomises per process. Without this the same submission scores
        # differently run to run -- it did, by one session.
        best_name, best_key = "", (0.0, 0.0)
        for name in sorted(candidates):
            terms = self._category_tokens[name]
            weights = [self._idf.get(t, 0.0) for t in terms]
            total = sum(weights)
            if total <= 0:
                continue
            covered = sum(w for t, w in zip(terms, weights) if t in present)
            ratio = covered / total
            if ratio < self.config.category_match_min:
                continue
            key = (round(ratio, 6), total)
            if key > best_key:
                best_name, best_key = name, key
        return best_name

    # --- intent --------------------------------------------------------------
    def intent(self, message: str, grounded: int, previous: str = "exploring") -> str:
        """Which of three things is this turn doing?

        Pillar I calls for dual-track routing -- telling a shopper who knows
        what they want apart from one who is still deciding -- and the split has
        to survive rewording, so it reads the same two closed classes of marker
        the retraction detector does, plus one piece of evidence:

            retracting   the turn takes something back
            directed     it states a requirement: either one we could ground in
                         the catalog, or one marked as necessary in language we
                         could not ground (an unknown brand is still a demand)
            exploring    it hedges about the decision and asserts nothing

        The grounded count alone would be a cheaper test and a worse one: it
        cannot see a requirement written in vocabulary the catalog lacks, which
        is exactly the case a private set is free to contain.
        """
        if self.is_retraction(message):
            return "retracting"
        text = " " + normalize(message) + " "
        if grounded or any(f" {cue} " in text for cue in _NECESSITY):
            return "directed"
        if any(f" {cue} " in text for cue in _HEDGING):
            return "exploring"
        return previous

    # --- override ------------------------------------------------------------
    def is_retraction(self, message: str) -> bool:
        """Is this turn taking something back?

        Retraction is a speech act, and English marks it with a small closed set
        of discourse cues rather than with any particular sentence. Some are
        unambiguous on their own -- "scratch that", "never mind", "changed my
        mind" do nothing else. The rest ("actually", "sorry", "no") are common
        enough in ordinary conversation that they only count when the turn also
        points back at something already said.

        That is a real distinction, not a bigger phrasebook: what is listed here
        is the marker vocabulary of a speech act, so it holds across sentences
        it was never written against. Whether that claim survives is exactly
        what the held-out wordings in `eval/paraphrase.py` are for.

        The cost of being wrong is bounded by design: a false positive no longer
        erases anything, it only discounts older constraints.
        """
        text = " " + normalize(message) + " "
        if any(f" {cue} " in text for cue in _RETRACTION_SURE):
            return True
        return any(f" {cue} " in text for cue in _RETRACTION_HEDGED) and any(
            f" {cue} " in text for cue in _BACKREFERENCE
        )

    def override_value(self, message: str, category: str | None = None) -> str:
        """What the shopper is asking for *now*, after a retraction.

        Take the grounded features rather than the text after a known marker: a
        retraction sentence is mostly discourse ("sorry, forget what I said"),
        and the part worth keeping is the part that names a product. Returning
        "" when nothing grounds is deliberate -- the caller's fallback keeps the
        whole sentence, which beats filing the apology itself as a requirement.
        """
        found = self.constraints(message, category)
        return found[-1] if found else ""
