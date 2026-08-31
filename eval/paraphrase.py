"""How much of our score is template matching rather than understanding?

`state.py` reads slots by matching the simulator's literal wording -- "A key
requirement is:", "For that, what matters is:", "Actually, ignore my earlier
preference". That works because `customer_reply()` emits those exact strings.
A real shopper does not, and the private 800 sessions are not promised to.

This harness rewords every customer utterance while preserving its *content*
exactly -- same constraints, same order, same disclosure timing -- and rescores.
The drop is our template dependence, priced.

    python eval/paraphrase.py
    python eval/paraphrase.py --variant plain

Nothing here touches the submission or the kit; it monkeypatches the two
message-producing functions for the duration of the run only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
from pathlib import Path

import bootstrap
import harness

official = harness.official

# Each variant keeps the semantics and changes only the carrier phrasing.
VARIANTS = {
    "light": {
        "browsing": "I'm after {category}, just having a look around for now.",
        "buying": "I'm after {category}. It really has to have {constraint}.",
        "override_open": "I'm after {category}. {old_value}",
        "disclose": "What counts for me is {joined}.",
        "override": "Actually, forget what I said before. What I need is {new_value}.",
        "no_pref": "I don't really mind about {attribute}.",
        "boundary": "No strong feelings on {attribute}: your call.",
        "no_ask": "Not quite right yet. Ask me about something specific.",
    },
    "plain": {
        "browsing": "Show me some {category}. Nothing specific yet.",
        "buying": "Show me some {category}. Needs {constraint}.",
        "override_open": "Show me some {category}. {old_value}",
        "disclose": "{joined}.",
        "override": "Scratch that. {new_value} is what I want.",
        "no_pref": "No preference on {attribute}.",
        "boundary": "Up to you on {attribute}.",
        "no_ask": "Still not right. Ask me something specific.",
    },
}

# Written before the extraction work in `src/understand.py` began and not read
# until it was finished. `light` and `plain` are development wordings -- once you
# tune an extractor against a test you wrote, that test measures your tuning.
# These two exist so there is a wording the extractor was never fitted to: one
# telegraphic, one talkative, both further from the simulator than the dev pair.
HOLDOUT = {
    "terse": {
        "browsing": "{category}?",
        "buying": "{category}. must be {constraint}",
        "override_open": "{category}. {old_value}",
        "disclose": "{joined}",
        "override": "no, changed my mind - {new_value}",
        "no_pref": "{attribute} whatever",
        "boundary": "{attribute} doesn't matter",
        "no_ask": "nope. be specific",
    },
    "chatty": {
        "browsing": "Hi there! So I've been meaning to pick up {category} "
        "at some point, though honestly I haven't narrowed it down yet.",
        "buying": "Hi there! I'm hoping to find {category}, and the one thing "
        "I really can't compromise on is {constraint}, if that helps.",
        "override_open": "Hi there! I'm hoping to find {category}. {old_value}",
        "disclose": "Sure, happy to say more - the things I keep coming back to "
        "are {joined}, if that narrows it down at all.",
        "override": "Sorry, I think I've been sending you the wrong way. Let me "
        "start over: {new_value}. That's the real requirement.",
        "no_pref": "Honestly {attribute} isn't something I've thought about much.",
        "boundary": "You know, I'll leave {attribute} entirely up to you.",
        "no_ask": "Hmm, none of those are landing. Could you ask me about one "
        "particular thing?",
    },
}


# --- constraint-level exposure ------------------------------------------------
# Every variant above rewords the *carrier* and leaves the requirement itself
# byte-identical, which is why the phrase channel keeps working under all of
# them. That is not the only way an organizer can reword a customer, and it is
# not the interesting one: the exposure nobody has measured is the shopper who
# names the same requirement in their own words.
#
# Two mutations, kept separate on purpose, because they have different fixes:
#
#   surface   the same words, written differently -- hyphens, "100%", casing,
#             "&". A normaliser fixes this and no model is needed.
#   synonym   a different word for the same thing. Only a thesaurus or a vector
#             space fixes this, so this is the arm that decides whether dense
#             retrieval has a job here at all.
#
# Both are applied to the requirement text only. The evaluator's bookkeeping
# (`disclosed`, ground truth, the target id) still uses the original strings, so
# the sessions stay exactly as hard as they were.

_SURFACE_RULES = (
    (re.compile(r"(?i)\b100\s*%"), "100 percent"),
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"(?i)\bw/"), "with "),
    (re.compile(r"[-/]"), " "),
    (re.compile(r'(?i)(\d)\s*"'), r"\1 inch"),
    (re.compile(r"\s+"), " "),
)

# Hand-written, and deliberately conservative: every pair is a word an English
# speaker could use for the other in a shop without being corrected. It is a
# stress test, not a claim about the language.
_SYNONYMS = {
    "pants": "trousers", "sneakers": "trainers", "sweater": "jumper",
    "purse": "handbag", "zipper": "zip", "leather": "cowhide",
    "lightweight": "light", "durable": "long lasting", "elastic": "stretchy",
    "breathable": "airy", "adjustable": "adjustable fit",
    "waterproof": "water repellent", "hypoallergenic": "sensitive skin safe",
    "sterling": "925", "stainless": "surgical grade",
    "washable": "launderable", "polyester": "poly", "imported": "import",
    "cushioned": "padded", "removable": "detachable", "reusable": "re usable",
}
_SYNONYM_RE = re.compile(
    r"(?i)\b(" + "|".join(sorted(_SYNONYMS, key=len, reverse=True)) + r")\b"
)


def surface(text: str) -> str:
    """Same words, written the way a person types them."""
    for pattern, replacement in _SURFACE_RULES:
        text = pattern.sub(replacement, text)
    return text.strip()


def synonym(text: str) -> str:
    """Same requirement, the shopper's word for it rather than the catalog's."""
    return _SYNONYM_RE.sub(lambda m: _SYNONYMS[m.group(1).lower()], surface(text))


MUTATORS = {"surface": surface, "synonym": synonym}

# Same carrier as `light`, so a paired diff against `light` isolates exactly one
# thing: whether the requirement was spelled the catalog's way.
EXPOSURE = {
    "surface": {**VARIANTS["light"], "mutate": "surface"},
    "synonym": {**VARIANTS["light"], "mutate": "synonym"},
}


@contextlib.contextmanager
def reworded(words: dict):
    """Swap the two functions that produce customer text, restore on exit."""
    original_initial = official.initial_message
    original_reply = official.customer_reply
    # Identity unless the variant asks for a constraint-level mutation, so the
    # five wording arms behave exactly as they did before this existed.
    say = MUTATORS.get(words.get("mutate"), lambda text: text)

    def initial_message(sample, category, disclosed):
        scenario = sample["scenario_type"]
        if scenario == "buying" and sample["intent_card"].get("hard_constraints"):
            constraint = str(sample["intent_card"]["hard_constraints"][0])
            disclosed.add(constraint)
            return words["buying"].format(category=category, constraint=say(constraint))
        if scenario == "intent_override":
            old_value = str(sample["behavior"]["override"]["old_value"])
            return words["override_open"].format(
                category=category, old_value=say(old_value)
            )
        return words["browsing"].format(category=category)

    def customer_reply(sample, ask_attribute, disclosed, boundary_used):
        attribute = ask_attribute if isinstance(ask_attribute, str) else None
        if sample["scenario_type"] == "boundary" and not boundary_used and attribute:
            return words["boundary"].format(attribute=attribute), True
        if not attribute:
            return words["no_ask"], boundary_used
        if attribute not in official.ALLOWED_ATTRIBUTES:
            attribute = "other"
        constraints = [
            *[str(v) for v in sample["intent_card"].get("hard_constraints", [])],
            *[str(v) for v in sample["intent_card"].get("soft_preferences", [])],
        ]
        matches = [
            v
            for v in constraints
            if v not in disclosed
            and (attribute == "other" or official.classify_constraint(v) == attribute)
        ][:2]
        if not matches:
            return words["no_pref"].format(attribute=attribute), boundary_used
        disclosed.update(matches)
        spoken = " and ".join(say(value) for value in matches)
        return words["disclose"].format(joined=spoken), boundary_used

    official.initial_message = initial_message
    official.customer_reply = customer_reply
    try:
        yield
    finally:
        official.initial_message = original_initial
        official.customer_reply = original_reply


def _reword_override(samples_behavior: dict, words: dict) -> None:
    """The override line is built in behavior_for, not in customer_reply."""
    for behavior in samples_behavior.values():
        override = behavior.get("override")
        if override:
            say = MUTATORS.get(words.get("mutate"), lambda text: text)
            override["message"] = words["override"].format(
                new_value=say(override["new_value"])
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/paraphrase.json")
    args = parser.parse_args()

    from agent import Agent

    index = harness.load_index()
    _, _, products = index
    samples = harness.load_public_set()
    agent = Agent(harness.require_catalog())

    baseline = harness.score(agent, samples, index)
    print(f"{'variant':<10}{'score':>9}{'HR@10':>8}{'MRR':>8}{'MTTC':>7}   note")
    print("-" * 58)
    print(
        f"{'original':<10}{baseline['recommended_technical_score']:>9.4f}"
        f"{baseline['hit_rate_at_10']:>8.3f}{baseline['mrr']:>8.4f}"
        f"{baseline['mttc']:>7.2f}   simulator's own wording"
    )

    rows = {"original": harness.summarize(baseline)}
    paired_rows = {}
    for name, words in VARIANTS.items():
        # behavior_for caches nothing, so patch the override line via a wrapper.
        original_behavior_for = official.behavior_for

        def behavior_for(scenario, card, rng, _words=words):
            behavior = original_behavior_for(scenario, card, rng)
            if behavior.get("override"):
                behavior["override"]["message"] = _words["override"].format(
                    new_value=behavior["override"]["new_value"]
                )
            return behavior

        official.behavior_for = behavior_for
        try:
            with reworded(words):
                result = harness.score(agent, samples, index)
        finally:
            official.behavior_for = original_behavior_for

        rows[name] = harness.summarize(result)
        paired_rows[name] = bootstrap.paired_delta(
            baseline["sessions"], result["sessions"]
        )["recommended_technical_score"]
        print(
            f"{name:<10}{result['recommended_technical_score']:>9.4f}"
            f"{result['hit_rate_at_10']:>8.3f}{result['mrr']:>8.4f}"
            f"{result['mttc']:>7.2f}   reworded, identical content"
        )

    print()
    for name, delta in paired_rows.items():
        print(
            f"paired  {name:<8} {delta['delta']:+.4f}"
            f"  CI[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"arms": rows, "paired": paired_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
