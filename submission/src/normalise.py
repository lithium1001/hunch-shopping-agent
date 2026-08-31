"""Say it in the catalog's words: the one job the LLM is given over the ranking.

The exposure this closes, and its exact size
--------------------------------------------
`eval/exposure.py` splits a reworded shopper into the carrier ("could you help
me find...") and the requirement itself. Rewording the carrier is free. Rewording
the *requirement* -- "pants" -> "trousers", "leather" -> "cowhide" -- costs
**-0.0747** paired, and the shape of that loss is the diagnosis: HitRate barely
moves (1.000 -> 0.985) while MRR collapses (0.9532 -> 0.7450). Nothing is lost
from the pool; the right product stops being first.

The mechanism is not the obvious one. Constraint extraction does not go quiet
under rewording -- it goes *wrong*: average constraints per session rises from
3.38 to 3.81, because "cowhide" is itself a real feature string owned by real
products, just not the shopper's. So the phrase channel fires at full strength
on the wrong evidence. A thesaurus bolted onto the extractor would not see this;
the extractor believes it succeeded.

That fixes the ceiling on this layer at exactly +0.0747, because a perfect
normaliser turns the `synonym` arm back into the `light` arm and no further. It
is a small ceiling, in a condition we invented ourselves -- the organizer's
private set runs the *same* `intent_card()` code, so its constraints are still
verbatim slices of the target's own feature text. This layer is insurance and an
Innovation Direction, and it is priced as such rather than sold as a gain.

Why the LLM is allowed here and nowhere else
---------------------------------------------
The rule this project works to is: natural language to the LLM, everything a
deterministic tool does well to the deterministic tool. Ranking 50,000 products,
spotting a retraction, and choosing which attribute to ask about are all held by
measured deterministic components (five wordings, HitRate 1.000; 30/30
retractions; `other` beats the ladder by 0.0815). "Which catalog word does this
shopper's word mean" is the one question in the pipeline that is *only* about
language, has no lexical answer by construction, and where the deterministic
component is measurably wrong rather than merely untested.

Three properties make it safe to put a model there
---------------------------------------------------
    gated       it runs only when the margin says the ranking is unsure, which
                is the same AUC-0.845 signal the deferral rule already uses. On
                the simulator's own wording that fires on a minority of turns,
                so the token cost is bounded by the confidence of the thing it
                is correcting.
    grounded    the model never writes a term. It picks numbers off a list of
                feature strings that products in this aisle literally carry, and
                anything that is not one of those numbers is discarded whole. A
                hallucinated term cannot reach the ranker because there is no
                path for a string from the model to become a constraint.
    additive    a picked term is added at reduced belief; nothing the shopper
                actually said is removed. The wrong-but-real constraint that
                caused the problem stays, outvoted rather than deleted -- the
                same lesson `override_decay` records, where erasing on a guess
                cost six of seven remaining misses.

And underneath all three: no answer at all is a valid answer. `LLMClient`
returns `None` for every failure there is, and `None` here means the turn is
ranked exactly as it would have been if this file did not exist.
"""

from __future__ import annotations

from .catalog import Catalog, tokenize
from .config import Config

_SYSTEM = (
    "You translate a shopper's words into the exact wording a product catalog "
    "uses. You never invent wording: you only choose from the numbered catalog "
    "terms you are shown."
)

_INSTRUCTION = (
    "Which of the numbered catalog terms mean the same thing as what the shopper "
    "is asking for? Reply with the numbers only, comma separated, at most three, "
    "in order of confidence. Reply NONE if no term matches. No other text."
)


class AisleVocabulary:
    """The feature strings each aisle actually uses, ranked by how common they are.

    Built once per process and only if something asks for it, because it costs a
    pass over the phrase index and the layer that needs it is gated. Everything
    here is derived from `Catalog.phrase`, which is the same index the phrase
    channel scores against -- so a term this offers is a term that can win, not
    merely a term that exists.

    Two filters decide what a useful term is:

        too long      a 180-character feature blob is not a word a shopper means
        too common    a string carried by most of the aisle distinguishes nobody
                      in it, and the phrase channel is idf-weighted anyway, so
                      offering "Imported" would spend a slot on a term that
                      cannot move the ranking

    The ordering is `(-count, term)` rather than `Counter.most_common`, which
    breaks ties by insertion order. That is not pedantry here: this list goes
    into a prompt, the prompt is the cache key, and a cache key that depends on
    dict ordering is a cache that silently stops hitting.
    """

    def __init__(self, catalog: Catalog, config: Config) -> None:
        self.catalog = catalog
        self.config = config
        self._by_aisle: dict = {}
        self._built = False

    def _build(self) -> None:
        if self._built:
            return
        self._built = True
        counts: dict = {}
        limit = self.config.vocab_max_chars
        category = self.catalog.category
        for term, owners in self.catalog.phrase.items():
            if len(term) > limit:
                continue
            for index in owners:
                aisle = counts.setdefault(category[index], {})
                aisle[term] = aisle.get(term, 0) + 1
        self._by_aisle = counts

    def terms_for(self, aisle: str, limit: int) -> list:
        """The `limit` most distinctive short feature strings in one aisle."""
        self._build()
        counts = self._by_aisle.get(aisle)
        if not counts:
            return []
        pool = max(len(self.catalog.by_category.get(aisle) or ()), 1)
        ceiling = pool * self.config.vocab_max_share
        ranked = sorted(
            ((term, n) for term, n in counts.items() if n <= ceiling),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [term for term, _ in ranked[:limit]]

    def lookup(self, term: str, aisle: str) -> int:
        """The tool the model's answer is checked against: how many products in
        this aisle literally carry this exact feature string.

        Zero means the term is not real *here*, whatever it looks like, and the
        pick is dropped. This is the structural half of the anti-hallucination
        contract -- the model picks a number, the number indexes a real string,
        and the string is confirmed against the same index that will score it.
        """
        self._build()
        return int((self._by_aisle.get(aisle) or {}).get(term, 0))


class Normalizer:
    """Turns "cowhide" into the aisle's own word for it, or changes nothing."""

    def __init__(self, catalog: Catalog, config: Config, llm=None) -> None:
        self.catalog = catalog
        self.config = config
        self.llm = llm
        self.vocabulary = AisleVocabulary(catalog, config)
        # What was asked this session, so a repeated sentence is never paid for
        # twice. The disk cache in `llm.py` would return the same answer for
        # free, but this also skips building the prompt at all.
        self._seen: dict = {}
        # Every translation this process made, as (aisle, sentence, terms). Not
        # read by the pipeline: it is what the walkthrough and `eval/` show a
        # reader, because a layer whose decisions cannot be inspected cannot be
        # defended in a report.
        self.log: list = []

    def should_run(self, state, margin: float, turn: int) -> bool:
        """Gate: unsure ranking, a known aisle, and something new to read.

        The margin is the same statistic the deferral rule spends turns on, at
        AUC 0.845 for "is the leading candidate the right one". Reusing it means
        the model is called on the turns where the deterministic stack has
        already said it is not confident -- which is both the cheapest place to
        spend a token and the only place a correction can help.
        """
        if not self.config.use_llm_normalise or self.llm is None:
            return False
        if not self.llm.can_answer():
            # No key and no recorded answer. Asked first because the alternative
            # is paying for an aisle index and a prompt on every unsure turn of
            # every session in order to discover, each time, that there is
            # nowhere to send them.
            return False
        if turn > self.config.llm_max_turn:
            return False
        if margin >= self.config.llm_margin:
            return False
        if self.config.llm_require_ungrounded and state.grounded_last:
            # The shopper just named something the catalog already has a string
            # for. There is nothing to translate, and asking anyway is how a
            # translation layer starts editing sentences that were fine -- which
            # is the failure the first measurement of this layer showed:
            # semantically correct translations of requirements that had never
            # been mistranslated, each one adding a term the target does not own.
            return False
        if not (state.category and state.utterances):
            return False
        return not self.config.llm_require_stated or _states_requirement(state)

    def augment(self, state, margin: float, turn: int) -> list:
        """Add catalog-grounded readings of the latest turn. Returns what it added.

        Never raises and never removes: the worst case is an empty list, which
        leaves the caller with the state it already had.
        """
        try:
            return self._augment(state, margin, turn)
        except Exception:
            return []

    def _augment(self, state, margin: float, turn: int) -> list:
        sentence = state.utterances[-1] if state.utterances else ""
        aisle = state.category or ""
        key = (aisle, sentence)
        if not sentence.strip() or key in self._seen:
            return []
        self._seen[key] = True

        terms = self.vocabulary.terms_for(aisle, self.config.vocab_shortlist)
        if not terms:
            return []
        # Anything the shopper already said in the catalog's own words is not a
        # translation problem. Offering it back would spend a slot on a term the
        # phrase channel has already scored.
        known = set()
        for constraint in state.constraints:
            known.update(tokenize(constraint))
        shortlist = [t for t in terms if not set(tokenize(t)) <= known][
            : self.config.vocab_shortlist
        ]
        if not shortlist:
            return []

        reply = self.llm.complete(
            _prompt(aisle, sentence, shortlist),
            max_tokens=self.config.llm_max_tokens,
        )
        if not reply:
            return []

        added = []
        for position in _read_numbers(reply, len(shortlist))[: self.config.llm_max_terms]:
            term = shortlist[position - 1]
            # The tool call. A pick only survives if the aisle really carries the
            # string, which it does by construction here -- and that is the
            # point: the check is cheap, so there is no excuse for trusting the
            # model's output shape instead of verifying it.
            if self.vocabulary.lookup(term, aisle) <= 0:
                continue
            if term in state.constraints or term in state.utterances:
                continue
            if self.config.llm_apply == "phrase":
                state.constraints.append(term)
                # Reduced belief, because this is our reading of what the
                # shopper meant rather than something they said. It steers, it
                # does not decide -- the same treatment a retracted constraint
                # gets.
                state.weights[term] = self.config.llm_term_weight
            else:
                # The soft channel. A translated word goes into the bag of words
                # and is scored per token by idf, so "cotton" lifts every cotton
                # product a little instead of committing the session to one
                # specific composition the target may not have. See the config
                # docstring: committing was measurably the wrong bet.
                state.utterances.append(term)
            added.append(term)
        if added:
            self.log.append((aisle, sentence, list(added)))
        return added


def _states_requirement(state) -> bool:
    """Did this turn assert something, as opposed to hedge or decline?

    Answered by the intent classifier that already exists, and this is the job
    it turns out to be for. Routing was built to steer the popularity prior and
    priced there at exactly zero -- two operating points, same answer, the knobs
    left at 1.0 as a record of the measurement. The classifier itself was never
    the thing that failed: it agrees with itself across all five wordings.

    Here it answers a question that does change an outcome. Its own docstring
    describes the case this layer exists for -- "a requirement written in
    vocabulary the catalog lacks... an unknown brand is still a demand" -- which
    is a turn carrying a necessity cue and grounding nothing. A hedge ("just
    having a look around for now") carries no requirement to translate, and the
    first measurement of this layer was dominated by exactly those turns: the
    model dutifully answered a browsing opener with `Department: Women`.

    Read fresh from this sentence with no carried-over track, because the
    question is what *this* turn said, not what the shopper has been like.
    Retractions count: "what I need instead is X" is a requirement.
    """
    understanding = getattr(state, "understanding", None)
    if understanding is None:
        return True
    return understanding.intent(state.utterances[-1], 0, "exploring") != "exploring"


def _prompt(aisle: str, sentence: str, shortlist: list) -> list:
    """One self-contained message pair per call -- nothing carries between them.

    Each call sees the aisle, one sentence and one list, and nothing about any
    other turn or session. That is the `Isolate` half of the context work: a
    call that cannot see the rest of the conversation cannot be confused by it,
    and it makes the disk cache reusable across sessions that happen to ask the
    same question.
    """
    catalogue = "\n".join(f"{i}. {term}" for i, term in enumerate(shortlist, 1))
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": (
                f"Aisle: {aisle}\n"
                f'Shopper said: "{sentence}"\n\n'
                f"Catalog terms used in this aisle:\n{catalogue}\n\n"
                f"{_INSTRUCTION}"
            ),
        },
    ]


def _read_numbers(reply: str, ceiling: int) -> list:
    """Parse "2, 7" out of whatever the model actually said.

    Deliberately forgiving about the wrapper and strict about the content: a
    model that answers "I think 2 and 7 fit best" is understood, a model that
    answers "cowhide" is not, and a number outside the list is dropped rather
    than clamped. Everything that survives indexes a real catalog string.
    """
    picks, digits = [], ""
    for character in str(reply) + " ":
        if character.isdigit():
            digits += character
        else:
            if digits:
                value = int(digits)
                if 1 <= value <= ceiling and value not in picks:
                    picks.append(value)
                digits = ""
    return picks
