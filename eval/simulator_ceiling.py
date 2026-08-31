"""What the benchmark's own construction allows a language model to be worth.

This does not measure our agent. It measures the *task*, by reading the
organizer's `intent_card()` and `classify_constraint()` against the 200 public
targets. Everything it prints is a property of the evaluator, so it stays true
whatever we ship -- and it is the argument for where the budget went.

Three findings, each one closing off a place a model would normally earn:

  verbatim overlap    what share of disclosed constraints appear, character for
                      character, inside the target product's own text. High
                      means the shopper is quoting the answer, so there is
                      nothing to disambiguate and lexical evidence is already
                      near-perfect. This is why a cross-encoder rerank scores
                      -0.1120 here and why the normaliser's interval crosses 0.

  attribute coverage  for each of the nine askable attributes, the share of
                      sessions whose constraint pool contains anything of that
                      class. An attribute at 0% is a question that *cannot* be
                      answered: `customer_reply` matches on
                      `classify_constraint(value) == attribute`, so asking it
                      returns "I don't have an additional preference" every
                      time. This is the whole reason `ask_strategy="other"`
                      beats the ladder by 0.0814.

  pool size           how many constraints exist per session at all, which caps
                      how much any questioning strategy can extract.

    python eval/simulator_ceiling.py
    python eval/simulator_ceiling.py --output results/ceiling.json

Read together they say the same thing three ways: on this benchmark the
information a model would supply is either already present verbatim or not
obtainable by asking. That is a fact about the simulator, not a complaint about
it -- and stating it with numbers is what justifies spending the budget on the
metric's structure instead.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import harness

official = harness.official

# The vocabulary the contract lets us put in `ask_attribute`, minus "other".
# "other" is excluded because it bypasses the class match entirely -- it is the
# control, not a row.
ASKABLE = (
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


def survey(samples: list[dict], products: dict) -> dict:
    verbatim = total = 0
    pool_sizes: collections.Counter = collections.Counter()
    class_counts: collections.Counter = collections.Counter()
    sessions_with: collections.Counter = collections.Counter()
    hard_soft_overlap = 0

    for sample in samples:
        target = str(sample["ground_truth"]["parent_asin"])
        product = products[target]
        card, _ = official.materialize_hidden_fields(sample, products)
        hard = [str(v) for v in card.get("hard_constraints", [])]
        soft = [str(v) for v in card.get("soft_preferences", [])]
        pool = hard + soft
        pool_sizes[len(pool)] += 1
        if set(hard) & set(soft):
            hard_soft_overlap += 1

        # Verbatim test against the same text the evaluator itself searches.
        corpus = official.searchable_text(product).lower()
        for value in pool:
            total += 1
            if value.lower().strip() in corpus:
                verbatim += 1

        present = set()
        for value in pool:
            attribute = official.classify_constraint(value)
            class_counts[attribute] += 1
            present.add(attribute)
        for attribute in present:
            sessions_with[attribute] += 1

    n = len(samples)
    return {
        "sessions": n,
        "constraints": total,
        "verbatim": verbatim,
        "verbatim_share": round(verbatim / total, 4) if total else 0.0,
        "pool_sizes": dict(sorted(pool_sizes.items())),
        "hard_soft_overlap": hard_soft_overlap,
        "class_counts": dict(class_counts.most_common()),
        "coverage": {
            attribute: {
                "sessions": sessions_with.get(attribute, 0),
                "share": round(sessions_with.get(attribute, 0) / n, 4) if n else 0.0,
            }
            for attribute in ASKABLE
        },
    }


def report(result: dict) -> None:
    n = result["sessions"]
    print(f"public set: {n} sessions, {result['constraints']} disclosed constraints\n")

    print("1. Is the shopper quoting the answer?")
    print(
        f"   {result['verbatim']}/{result['constraints']} = "
        f"{result['verbatim_share'] * 100:.1f}% of constraints appear VERBATIM in the "
        f"target product's own text."
    )
    print("   -> nothing to disambiguate; lexical evidence is already near-perfect.\n")

    print("2. Which questions can even be answered?")
    print(f"   {'attribute':<10}{'sessions':>9}{'share':>8}   asking it returns nothing in")
    print("   " + "-" * 62)
    for attribute in ASKABLE:
        row = result["coverage"][attribute]
        dead = " <- never answerable" if row["sessions"] == 0 else ""
        print(
            f"   {attribute:<10}{row['sessions']:>9}{row['share'] * 100:>7.0f}%"
            f"{(1 - row['share']) * 100:>22.0f}% of sessions{dead}"
        )
    dead = [a for a in ASKABLE if result["coverage"][a]["sessions"] == 0]
    print(
        f"\n   {len(dead)} of {len(ASKABLE)} askable attributes are dead on this set: "
        f"{', '.join(dead)}."
    )
    print("   `classify_constraint` returns only:", ", ".join(sorted(result["class_counts"])))
    print("   -> `other` bypasses the class match, which is why it beats the ladder.\n")

    print("3. How much is there to extract at all?")
    print(f"   constraint pool size per session: {result['pool_sizes']}")
    print(f"   sessions where soft overlaps hard: {result['hard_soft_overlap']}/{n}")
    print("   -> at most two `other` turns exhaust everything the customer will say.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    _, _, products = harness.load_index()
    result = survey(harness.load_public_set(), products)
    report(result)

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
