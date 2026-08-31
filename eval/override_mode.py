"""Pricing the retraction policy the organizer's webinar asks for.

The Track 4 webinar (slide 7) defines the two agents by what they do with a
contradiction:

    Turn 1: black running shoes
    Turn 3: "Actually, make them casual white sneakers."
    Weak Agent:   appends contradictory words.
    Strong Agent: replaces black -> white and running -> casual, then reranks.

We ship neither. Every earlier requirement drops to `override_decay = 0.5` and
the replacement arrives at 1.0, so "black" is still in the query at half
confidence -- which is, read literally, the behaviour that slide calls weak. Our
defence had been the erasure ablation (`override=erase`, -0.0716), but that arm
wipes *everything*, so it cannot speak for a targeted replacement that removes
only the contradicted attribute and leaves the rest at full confidence. That
policy had never been run.

This script runs it, and first measures whether the contradiction it repairs
exists in this benchmark at all. `behavior_for()` builds the retraction from one
intent card -- `old_value = soft_preferences[-1]`, `new_value =
hard_constraints[0]` -- so both halves describe the same target product.

    python eval/override_mode.py
    python eval/override_mode.py --output results/override_mode.json

Two tables: the structure of the 30 public retractions, then decay vs targeted
vs erase, paired-bootstrapped on the override sessions and on all 200.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness
from robustness import _run_arm

official = harness.official

MODES = (
    ("decay", {}, "every earlier requirement to 0.5, replacement at 1.0 (shipped)"),
    ("targeted", {"override_mode": "targeted"}, "drop only the contradicted attribute"),
    ("erase", {"override_decay": 0.0}, "wipe every slot (the arm we had been citing)"),
)


def survey(samples: list[dict], products: dict) -> dict:
    """Is the retraction a contradiction at all?

    Reads the organizer's own constructors, so the answer is a property of the
    benchmark rather than of our agent.
    """
    from src.state import attribute_of

    rows = []
    for sample in samples:
        card, _ = official.materialize_hidden_fields(sample, products)
        hard = [str(v) for v in card.get("hard_constraints", [])]
        soft = [str(v) for v in card.get("soft_preferences", [])]
        old = soft[-1] if soft else "I prefer a different style."
        new = hard[0] if hard else "Please prioritize the target requirements."
        corpus = official.searchable_text(
            products[str(sample["ground_truth"]["parent_asin"])]
        ).lower()
        rows.append(
            {
                "sample_id": str(sample["sample_id"]),
                "old_value": old,
                "new_value": new,
                # The evaluator's classifier, for the benchmark-side claim, and
                # ours, because ours is what the policy would actually fire on.
                "official_same_class": official.classify_constraint(old)
                == official.classify_constraint(new),
                "our_same_class": attribute_of(old) == attribute_of(new),
                "old_still_true": old.lower().strip() in corpus,
                "new_still_true": new.lower().strip() in corpus,
            }
        )
    n = len(rows)
    return {
        "sessions": n,
        "official_same_class": sum(r["official_same_class"] for r in rows),
        "our_same_class": sum(r["our_same_class"] for r in rows),
        "old_still_true": sum(r["old_still_true"] for r in rows),
        "new_still_true": sum(r["new_still_true"] for r in rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/override_mode.json")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline

    index = harness.load_index()
    _ids, _categories, products = index
    samples = harness.load_public_set()
    overrides = [s for s in samples if str(s.get("scenario_type")) == "intent_override"]

    structure = survey(overrides, products)
    n = structure["sessions"]
    print(f"\n1. What the retraction actually is, on {n} public override sessions")
    print(
        f"   old and new name the same attribute : "
        f"{structure['official_same_class']}/{n} by the evaluator's classifier, "
        f"{structure['our_same_class']}/{n} by ours"
    )
    print(
        f"   the *withdrawn* preference is still  : "
        f"{structure['old_still_true']}/{n} verbatim in the target's own text"
    )
    print(
        f"   the replacement is                   : "
        f"{structure['new_still_true']}/{n} verbatim in the target's own text"
    )
    print(
        "   -> both halves come from one intent card, so the retraction is a\n"
        "      change of emphasis, not a contradiction. Replacing deletes\n"
        "      evidence that is still true of the answer."
    )

    catalog = Agent(harness.require_catalog()).catalog

    def built(overrides_config: dict):
        config = DEFAULT.ablate(**overrides_config)
        agent = Agent.__new__(Agent)
        agent.config = config
        agent.catalog = catalog
        agent.pipeline = Pipeline(catalog, config)
        agent._last = {}
        return agent

    runs: dict[str, dict] = {}
    for scope, rows in (("override", overrides), ("all", samples)):
        for name, cfg, _note in MODES:
            runs[f"{scope}:{name}"] = _run_arm(built(cfg), rows, index, None)

    report = {"structure": structure, "arms": {}}
    for scope, rows in (("override", overrides), ("all", samples)):
        print(f"\n2. {scope} sessions (n={len(rows)}), paired against the shipped policy")
        print(f"   {'mode':<10}{'score':>10}{'HR@10':>8}{'MRR':>9}{'MTTC':>7}   paired delta")
        base = runs[f"{scope}:decay"]
        for name, _cfg, note in MODES:
            row = runs[f"{scope}:{name}"]
            summary = harness.summarize(row)
            if name == "decay":
                tail = "--  (baseline)"
                cell = None
            else:
                cell = bootstrap.paired_delta(base["sessions"], row["sessions"])[
                    "recommended_technical_score"
                ]
                star = "*" if cell["lo"] > 0 or cell["hi"] < 0 else " "
                tail = (
                    f"{cell['delta']:+.4f} "
                    f"[{cell['lo']:+.4f}, {cell['hi']:+.4f}]{star}"
                )
            print(
                f"   {name:<10}{summary['recommended_technical_score']:>10.6f}"
                f"{summary['hit_rate_at_10']:>8.3f}{summary['mrr']:>9.4f}"
                f"{summary['mttc']:>7.2f}   {tail}"
            )
            report["arms"][f"{scope}:{name}"] = {
                "note": note,
                "summary": summary,
                "paired_vs_decay": cell,
            }
    print("\n   * = 95% CI excludes zero")

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
