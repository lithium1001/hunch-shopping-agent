"""Is asking `other` the right question, or just the one we happened to pick?

The shipped policy asks `other` on every turn and the evidence for it is a score
difference: the attribute ladder costs 0.0815 paired, silence costs 0.2460. That
settles what to do and says nothing about why, which is a weak place to leave a
decision that the brief calls out by name ("clarification strategy").

So this measures the question's value twice, from two sides that share no code:

    ground truth   what the customer policy would actually disclose. Reads the
                   public intent cards and the organizer's own
                   `classify_constraint`, and reports, per attribute, how many
                   requirements the question extracts and how much each one
                   narrows the field (idf in the phrase index the ranker uses).
    the agent's    `submission/src/value.py`, which has seen none of that. It
    estimate       estimates the same two quantities from the catalog's schema
                   alone -- `Material: Cotton` declares that it answers
                   `material` -- and never looks at a card or a simulator.

If the second reproduces the ranking of the first, the hand-set constant has a
derivation rather than a justification, and "we ask `other`" becomes "a value
estimator built from the product catalog selects `other`, and here is the
agreement". If it does not, that is worth knowing before anybody writes the
claim down.

    python eval/question_value.py
    python eval/question_value.py --output results/question_value.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import harness
import splits

official = harness.official
LADDER = (
    "category", "use_case", "material", "style",
    "color", "size", "budget", "feature", "brand",
)
MAX_DISCLOSED = 2


def _card_constraints(sample: dict, products: dict) -> list:
    """The requirements this shopper is willing to disclose, materialised.

    The public rows carry only a `ground_truth.parent_asin`; the card is built
    from that product at evaluation time by `materialize_hidden_fields`. Calling
    the organizer's own function rather than reimplementing it is the point --
    this half of the comparison is supposed to be the simulator's own answer.
    """
    card, _ = official.materialize_hidden_fields(sample, products)
    return [
        *[str(v) for v in card.get("hard_constraints", [])],
        *[str(v) for v in card.get("soft_preferences", [])],
    ]


def ground_truth(samples: list, catalog, products: dict) -> dict:
    """What each question is worth against the real cards.

    Scored as the customer policy scores it: a question matches undisclosed
    requirements of its own class, `other` matches any of them, and at most two
    come back per turn. The narrowing is idf in the phrase index -- the same
    quantity `Retriever._phrase` weights by, so "worth more" here means the same
    thing it means in the ranking.
    """
    size = max(catalog.size, 1)
    stats = {a: {"yield": 0.0, "idf": 0.0, "hits": 0} for a in (*LADDER, "other")}
    for sample in samples:
        constraints = _card_constraints(sample, products)
        for attribute in stats:
            matched = [
                v
                for v in constraints
                if attribute == "other"
                or official.classify_constraint(v) == attribute
            ][:MAX_DISCLOSED]
            stats[attribute]["yield"] += len(matched)
            for value in matched:
                owners = catalog.phrase.get(value) or ()
                stats[attribute]["idf"] += math.log(1 + size / max(len(owners), 1))
                stats[attribute]["hits"] += 1

    rows = []
    for attribute, row in stats.items():
        expected = row["yield"] / max(len(samples), 1)
        mean_idf = row["idf"] / row["hits"] if row["hits"] else 0.0
        rows.append(
            {
                "attribute": attribute,
                "expected_disclosures": round(expected, 4),
                "mean_idf": round(mean_idf, 4),
                "gain": round(expected * mean_idf, 4),
            }
        )
    rows.sort(key=lambda r: -r["gain"])
    return {r["attribute"]: r for r in rows}


def estimated(samples: list, agent):
    """The agent's own estimate, averaged over the aisles it actually sees.

    Averaged rather than taken on one aisle because the estimate is per aisle by
    construction -- asking about material means something different in a jewelry
    aisle than in a coat aisle -- and the comparison being made here is about the
    ranking of attributes, which is a property of the whole set.
    """
    model = agent.pipeline.value_model
    _, categories, _ = harness.load_index()
    totals = {a: [0.0, 0.0, 0] for a in (*LADDER, "other")}
    seen = 0
    from src.catalog import coarse_category

    for sample in samples:
        target = str(sample["ground_truth"]["parent_asin"])
        aisle = coarse_category([str(v) for v in categories.get(target, [])])
        if not aisle or aisle not in agent.catalog.by_category:
            continue
        seen += 1
        for row in model.table(aisle, (*LADDER, "other")):
            bucket = totals[row["attribute"]]
            bucket[0] += row["share"]
            bucket[1] += row["mean_idf"]
            bucket[2] += 1
    rows = {}
    for attribute, (share, idf, n) in totals.items():
        n = max(n, 1)
        share, idf = share / n, idf / n
        expected = MAX_DISCLOSED if attribute == "other" else min(
            MAX_DISCLOSED, MAX_DISCLOSED * share
        )
        rows[attribute] = {
            "attribute": attribute,
            "share": round(share, 4),
            "mean_idf": round(idf, 4),
            "gain": round(expected * idf, 4),
        }
    return rows, seen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/question_value.json")
    args = parser.parse_args()

    from agent import Agent

    samples = harness.load_public_set()
    train, _ = splits.partition(samples)
    agent = Agent(harness.require_catalog())

    _, _, products = harness.load_index()
    truth = ground_truth(train, agent.catalog, products)
    guess, aisles = estimated(train, agent)

    order_truth = sorted(truth, key=lambda a: -truth[a]["gain"])
    order_guess = sorted(guess, key=lambda a: -guess[a]["gain"])

    print(f"train split, n={len(train)} sessions, {aisles} aisles resolved\n")
    header = (
        f"{'attribute':<12}{'E[n] true':>11}{'idf true':>10}{'gain true':>11}"
        f"{'  |':>4}{'share':>8}{'idf est':>9}{'gain est':>10}"
    )
    print(header)
    print("-" * len(header))
    for attribute in order_truth:
        t, g = truth[attribute], guess[attribute]
        print(
            f"{attribute:<12}{t['expected_disclosures']:>11.3f}{t['mean_idf']:>10.2f}"
            f"{t['gain']:>11.3f}{'  |':>4}{g['share']:>8.3f}{g['mean_idf']:>9.2f}"
            f"{g['gain']:>10.3f}"
        )

    print(f"\nargmax, ground truth : {order_truth[0]}")
    print(f"argmax, agent estimate: {order_guess[0]}")
    agree = order_truth[0] == order_guess[0]
    print(
        "\nThe estimator selects the shipped policy."
        if agree
        else "\nThe estimator disagrees with the shipped policy -- read before writing anything."
    )
    print(
        "Both sides are ordinal statements about the same quantity; the levels "
        "are not\ncomparable, because the true yield counts requirements a card "
        "actually holds\nand the estimate counts how much of the aisle's "
        "vocabulary answers that question."
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "ground_truth": truth,
                "estimate": guess,
                "argmax_truth": order_truth[0],
                "argmax_estimate": order_guess[0],
                "agree": agree,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
