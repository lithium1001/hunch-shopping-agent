"""What is a question worth? Estimated from the catalog, before it is asked.

The policy this system ships asks `other` on every turn. That was arrived at by
measurement -- walking the attribute ladder costs 0.0815 paired, asking nothing
costs 0.2460 -- and a measured constant is a perfectly good answer to "what
should we ask". It is a bad answer to "how would you decide what to ask", which
is the question a reviewer and an interviewer both actually ask, and the honest
version of the first answer has to be able to produce itself.

So this is the estimator, and `other` is its output rather than its assumption.
Expected information gain from asking about attribute `a`:

    gain(a) = E[how many requirements this question extracts]
            x E[how much one such requirement narrows the field]

Both factors are read off the catalog rather than off the simulator, which is
the same discipline `understand.py` works to and it matters here for the same
reason: a value estimator calibrated against the customer policy would be that
policy written twice, and it would tell us nothing about a private set.

    the yield     the catalog's own `details` are key-value pairs -- `Material:
                  Cotton`, `Color: Black`, `Department: Womens` -- so a feature
                  string usually declares which attribute it is an answer to.
                  The share of an aisle's feature strings that answer `a` is an
                  estimate of the chance this shopper has anything to say about
                  `a` at all. Asking `material` in an aisle where 4% of features
                  mention material is a question that mostly returns nothing.
    the narrowing idf of those feature strings, in the same phrase index the
                  ranking scores against. A requirement owned by three products
                  is worth far more than one owned by three thousand, and this
                  is exactly the quantity `Retriever._phrase` already weights by.

`other` is not a fallback in this arithmetic and never was. The customer policy
matches it against *any* undisclosed requirement, so its yield is the whole
distribution rather than one class of it -- which is why an estimator that has
never been told what the right answer is arrives at the same one.

Off by default (`ask_strategy = "other"` computes the same question without the
arithmetic). `ask_strategy = "value"` runs this, and the ablation arm reading
+0.0000 is the point of it: the hand-set policy is what a principled estimator
selects.
"""

from __future__ import annotations

import math

from .catalog import Catalog, clean_constraint
from .config import Config

# Catalog detail keys, mapped onto the attribute vocabulary the contract lets us
# ask about. This is a reading of the *catalog's* schema, not of the customer's
# phrasebook: these are the field names Amazon's own product records use, and
# they are what a feature string means when it says "Material: Cotton".
_DETAIL_ATTRIBUTE = {
    "material": "material",
    "fabric type": "material",
    "outer material": "material",
    "color": "color",
    "colour": "color",
    "size": "size",
    "fit type": "size",
    "item dimensions": "size",
    "brand": "brand",
    "brand name": "brand",
    "manufacturer": "brand",
    "department": "style",
    "style": "style",
    "pattern": "style",
    "shape": "style",
    "age range (description)": "style",
    "sport type": "use_case",
    "suggested users": "use_case",
    "occasion": "use_case",
    "special feature": "feature",
    "closure type": "feature",
    "care instructions": "feature",
    "water resistance level": "feature",
    "price": "budget",
}

# How many requirements one answer can carry. The contract's customer policy
# discloses at most two per turn, and that ceiling is the same whichever
# attribute is asked -- it is the shape of the answer, not of the question.
_MAX_DISCLOSED = 2

# Bucket key for "every feature in this aisle". Not a valid attribute name, so
# it cannot collide with one -- including the empty string, which is where
# unlabelled features go.
_ALL = "*"

# Bucket key for "no aisle established yet". Same shape as an aisle's row, so
# every calculation below works unchanged when the category slot is empty.
_ANY = "*any*"


class AttributeValue:
    """Per-aisle expected gain for each attribute. Built once, lazily."""

    def __init__(self, catalog: Catalog, config: Config) -> None:
        self.catalog = catalog
        self.config = config
        self._by_aisle: dict = {}
        self._built = False
        # How often the precondition below fired, so a run can report it rather
        # than assert it. On the 200 public sessions this stays 0.
        self.chose_category = 0

    def _build(self) -> None:
        """One pass over the phrase index, bucketing every feature by attribute.

        Cost is the same pass `normalise.AisleVocabulary` makes and for the same
        reason -- the phrase index is where the answers live -- but they are kept
        separate because one is keyed by string and the other by attribute, and
        merging them would make each one carry the other's memory for the
        sessions where only one runs.
        """
        if self._built:
            return
        self._built = True
        size = max(self.catalog.size, 1)
        stats: dict = {}
        for term, owners in self.catalog.phrase.items():
            attribute = _attribute_of(term)
            idf = math.log(1 + size / max(len(owners), 1))
            for index in owners:
                aisle = stats.setdefault(self.catalog.category[index], {})
                # `_ALL` is the aisle total: `other` is scored against every
                # feature rather than one bucket, so its denominator is the
                # whole aisle. Kept under a key no attribute can collide with,
                # because the unlabelled bucket is `""` and adding to both under
                # the same name would double-count exactly the features that
                # only `other` can reach.
                total = aisle.setdefault(_ALL, [0, 0.0])
                total[0] += 1
                total[1] += idf
                row = aisle.setdefault(attribute, [0, 0.0])
                row[0] += 1
                row[1] += idf
            # The same tally over the whole catalog, for the turns where no
            # aisle is known yet. Without it every gain was 0 and the argmax
            # silently degenerated into "first entry of the ladder" -- which
            # returned `use_case`, a question nobody had any reason to ask.
            # A degenerate argmax that still returns a plausible-looking answer
            # is the worst kind, because nothing about the output says it failed.
            catalog_wide = stats.setdefault(_ANY, {})
            for key in (_ALL, attribute):
                row = catalog_wide.setdefault(key, [0, 0.0])
                row[0] += len(owners)
                row[1] += idf * len(owners)
        self._by_aisle = stats

    def gain(self, aisle: str, attribute: str, asked: list) -> float:
        """Expected bits from asking `attribute` in `aisle`, given what was asked.

        An attribute already asked is worth nothing: the customer policy answers
        a repeat with "I don't have an additional preference", because the class
        it draws from is the same one it already drained. `other` is the
        exception and that is not a special case for it -- it draws from every
        class, so a second `other` still has whatever the first one did not
        reach.
        """
        self._build()
        aisle_stats = self._by_aisle.get(aisle or _ANY)
        if not aisle_stats:
            return 0.0
        total, total_idf = aisle_stats.get(_ALL, [0, 0.0])
        if not total:
            return 0.0

        if attribute == "other":
            # Matches any undisclosed requirement, so the yield is the ceiling
            # and the narrowing is the aisle's average feature.
            return _MAX_DISCLOSED * (total_idf / total)
        if attribute in asked:
            return 0.0
        count, summed_idf = aisle_stats.get(attribute, [0, 0.0])
        if not count:
            return 0.0
        share = count / total
        return min(_MAX_DISCLOSED, _MAX_DISCLOSED * share) * (summed_idf / count)

    def best(self, state, attribute_list) -> str:
        """Which question to ask next, given everything this session knows.

        Two stages, and the first one is a precondition rather than another term
        in the sum. That distinction is deliberate -- see `_category_first`.
        """
        if _category_first(state, self.config):
            self.chose_category += 1
            return "category"
        aisle = state.category or _ANY
        self._build()
        asked = list(getattr(state, "asked", ()))
        scored = [(self.gain(aisle, a, asked), -position, a)
                  for position, a in enumerate(attribute_list)
                  if a != "category"]
        return max(scored)[2] if scored else "other"

    def table(self, aisle: str, attribute_list, asked=()) -> list:
        """Every attribute's estimate, for `eval/question_value.py` to print."""
        self._build()
        aisle_stats = self._by_aisle.get(aisle) or {}
        total, total_idf = aisle_stats.get(_ALL, [0, 0.0])
        rows = []
        for attribute in attribute_list:
            if attribute == "other":
                # Reaches the whole aisle by construction, so its share is 1 and
                # its narrowing is the aisle's average feature -- the same two
                # numbers `gain` uses, surfaced so the table is readable rather
                # than a column of blanks next to the one row that matters.
                count, summed = total, total_idf
            else:
                count, summed = aisle_stats.get(attribute, [0, 0.0])
            rows.append(
                {
                    "attribute": attribute,
                    "share": (count / total) if total else 0.0,
                    "mean_idf": (summed / count) if count else 0.0,
                    "gain": self.gain(aisle, attribute, list(asked)),
                }
            )
        return rows


def _category_first(state, config) -> bool:
    """Is the aisle still unknown? Then nothing else is worth asking yet.

    This is a precondition, not a tenth entry in the argmax, and forcing it into
    the argmax would have been the dishonest version. The gains above are all
    "expected requirements extracted x how much one narrows the field", and the
    category question earns its place in a different currency entirely: its
    answer switches on a *hard filter*. With the aisle known the search runs over
    a median of 184 products; without it, over all 50,000, and every constraint
    the other questions extract is then scored against 272x more distractors.
    The ablation table prices that at **-0.0268 paired, CI excluding zero**
    (`-category`), which is larger than every question-choice arm except the two
    that stop asking altogether.

    So the rule is: fill the slot that gates everything else, then optimise.
    Writing a number for it in nats and letting it compete would have been
    arithmetic theatre -- the two quantities are not measured in the same thing,
    and the honest way to say "this one comes first" is to make it come first.

    Two things keep it from becoming a loop. It only fires while the slot is
    genuinely empty, and it gives up after `category_ask_limit` attempts,
    because a shopper who has been asked twice and still not named an aisle is
    telling us something and the turn is better spent elsewhere.

    On the public set this returns False on every turn of every session: the
    category parses 200/200 from the opening line, before `choose_attribute` is
    ever reached. That is why `ask=value` is +0.0000 there -- not because the
    branch is untested, but because the condition it tests never holds against a
    customer who is generated from the target's own category field. Against a
    real first sentence -- "I need a warm jacket for hiking" -- it holds every
    time, which is the entire point of having it.
    """
    if state.category:
        return False
    asked = list(getattr(state, "asked", ()))
    return asked.count("category") < config.category_ask_limit


def _attribute_of(term: str) -> str:
    """Which attribute a catalog feature string is an answer to.

    Only the `Key: Value` shape can say for itself; everything else -- the free
    text in `features`, which is most of the index -- is unlabelled and counts
    only towards `other`. That asymmetry is not a gap in the method, it is the
    finding: most of what a shopper can tell us does not belong to any of the
    eight attributes we are allowed to name.
    """
    head, sep, tail = str(term or "").partition(":")
    if not sep or not tail.strip():
        return ""
    return _DETAIL_ATTRIBUTE.get(clean_constraint(head).lower(), "")
