"""Is the fusion's *scale* wrong, and is fixing it the same as raising the prior?

Where this came from: a dense-retrieval arm read +0.0538 on the `synonym`
exposure, and a control arm that renormalised the lexical score without adding
any vector at all read +0.0514 of it. The vector was worth +0.0024. So the thing
that actually moved the number was arithmetic, not semantics:

    rank_with_margin fuses  lexical_sum + w_prior * prior
    where lexical_sum is an unbounded idf-weighted total and prior is in [0, 1].

When the shopper's words stop matching the catalog, the lexical sum collapses in
*absolute* terms while `w_prior` stays at 0.9, so the balance between evidence
and prior drifts with the condition rather than being a decision we made. Min-max
normalising the lexical side inside the candidate pool pins that balance.

That is a hypothesis with an obvious cheaper rival: **the prior is simply
under-weighted, and any large enough `w_prior` would do the same job.** This
script runs both, because "we added X and the score went up" is not a result
until X's rival has been switched on by itself.

    python eval/fusion_scale.py
    python eval/fusion_scale.py --conditions original,synonym

Standard library only -- no torch, no model, runs on either interpreter.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import bootstrap
import harness
import paraphrase
import robustness

ALL_WORDINGS = {**paraphrase.VARIANTS, **paraphrase.HOLDOUT, **paraphrase.EXPOSURE}


def install_normalised(retriever_cls, prior_weight: float | None):
    """Min-max the lexical score inside the pool before the prior is added.

    `prior_weight=None` keeps the configured `w_prior`; a number overrides it,
    which is how the "does this need the prior at all?" arm is expressed.
    """
    original = retriever_cls.rank_with_margin

    def patched(self, query, constraints, category, top_k, **kwargs):
        scores_out = kwargs.get("scores_out")
        mine: dict = {}
        kwargs["scores_out"] = mine
        result = original(self, query, constraints, category, top_k, **kwargs)
        if not mine:
            return result

        values = list(mine.values())
        low, high = min(values), max(values)
        span = (high - low) or 1.0
        fused = {index: (value - low) / span for index, value in mine.items()}
        if scores_out is not None:
            scores_out.update(fused)

        prior = self.catalog.prior
        weight = (
            self.config.w_prior if prior_weight is None else prior_weight
        ) * kwargs.get("prior_scale", 1.0)
        exclude = kwargs.get("exclude") or {}

        def total(index):
            return fused[index] + weight * prior[index]

        if exclude:
            ranked = sorted(
                fused,
                key=lambda i: (exclude.get(i, 1.0) * total(i), total(i)),
                reverse=True,
            )
        else:
            ranked = sorted(fused, key=total, reverse=True)
        head = ranked[:top_k]
        margin = 0.0
        if len(ranked) >= 2:
            first, second = total(ranked[0]), total(ranked[1])
            margin = (first - second) / first if first else 0.0
        return head, margin

    retriever_cls.rank_with_margin = patched
    return original


def build(catalog, **overrides):
    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline

    config = DEFAULT.ablate(**overrides)
    agent = Agent.__new__(Agent)
    agent.config = config
    agent.catalog = catalog
    agent.pipeline = Pipeline(catalog, config)
    agent._last = {}
    return agent


ARMS = [
    # (label, config overrides, normalise?, prior override when normalising)
    ("baseline", {}, False, None),
    ("w_prior=1.5", {"w_prior": 1.5}, False, None),
    ("w_prior=2.5", {"w_prior": 2.5}, False, None),
    ("w_prior=4.0", {"w_prior": 4.0}, False, None),
    ("w_prior=8.0", {"w_prior": 8.0}, False, None),
    ("normalised", {}, True, None),
    ("normalised,prior=0", {}, True, 0.0),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/fusion_scale.json")
    parser.add_argument("--conditions", default="original,synonym,chatty")
    args = parser.parse_args()

    from agent import Agent
    from src.retrieval import Retriever

    index = harness.load_index()
    samples = harness.load_public_set()
    catalog = Agent(harness.require_catalog()).catalog

    report: dict = {"conditions": {}}
    for name in [c.strip() for c in args.conditions.split(",") if c.strip()]:
        words = None if name == "original" else ALL_WORDINGS.get(name)
        if name != "original" and words is None:
            print(f"  (no wording named {name}; skipped)")
            continue

        print(f"\n{name}")
        print(f"  {'arm':<20}{'score':>10}{'HR@10':>8}{'MRR':>9}{'MTTC':>7}   paired vs baseline")
        rows = []
        base_sessions = None
        for label, overrides, normalise, prior in ARMS:
            agent = build(catalog, **overrides)
            restore = install_normalised(Retriever, prior) if normalise else None
            try:
                arm = robustness._run_arm(agent, samples, index, words)
            finally:
                if restore is not None:
                    Retriever.rank_with_margin = restore
            summary = harness.summarize(arm)
            if base_sessions is None:
                base_sessions = arm["sessions"]
                tail, cell = "--", None
            else:
                cell = bootstrap.paired_delta(base_sessions, arm["sessions"])[
                    "recommended_technical_score"
                ]
                star = "*" if cell["lo"] > 0 or cell["hi"] < 0 else " "
                tail = f"{cell['delta']:+.4f} [{cell['lo']:+.4f}, {cell['hi']:+.4f}]{star}"
            print(
                f"  {label:<20}{summary['recommended_technical_score']:>10.6f}"
                f"{summary['hit_rate_at_10']:>8.3f}{summary['mrr']:>9.4f}"
                f"{summary['mttc']:>7.2f}   {tail}"
            )
            rows.append({"arm": label, "summary": summary, "paired": cell})
        report["conditions"][name] = rows

    print("\n  * = 95% CI excludes zero")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
