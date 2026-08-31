"""Price context construction: does selecting *less* of the state help?

`w10` (Lecture 10, *Agent: Memory + Context Engineering*) frames an agent's
state as four operations -- Write, Select, Compress, Isolate -- and warns about
Context Distraction: "too much irrelevant information overwhelms attention...
simply because there's too much else around it". By that reading this system was
doing Write well and Select not at all: `state.query()` handed the retriever
every sentence the shopper had ever spoken, so by turn four the span that
identifies the target was one of thirty.

This is the experiment that tests the reading instead of assuming it. Four
selection policies, plus a depth ladder for the windowed one, each scored on the
training half under three wordings and then paired-bootstrapped against the
current `all` on the full public set.

It reports one more column than a score table needs -- how many tokens the query
actually costs -- because "same information, less space" is a claim about both
axes, and a compression that loses a point of score to save four tokens has not
compressed anything worth compressing.

    python eval/context.py
    python eval/context.py --output results/context.json

Runs no model and needs no key: this is the deterministic half of the context
work, and it comes first on purpose. A policy that wins here is a policy that
makes an LLM unnecessary at this layer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness
import splits
from paraphrase import VARIANTS
from robustness import _run_arm

ARMS: list[tuple[str, dict, str]] = [
    ("all", {}, "every utterance, then every slot (current default)"),
    ("constraints_only", {"query_strategy": "constraints_only"}, "extracted slots alone"),
    (
        "constraints+category",
        {"query_strategy": "constraints+category"},
        "the aisle, then the slots",
    ),
    ("recent_1", {"query_strategy": "recent_k", "query_recent_k": 1}, "this turn only"),
    ("recent_2", {"query_strategy": "recent_k", "query_recent_k": 2}, "last two turns"),
    ("recent_3", {"query_strategy": "recent_k", "query_recent_k": 3}, "last three turns"),
    ("recent_4", {"query_strategy": "recent_k", "query_recent_k": 4}, "last four turns"),
    ("recent_6", {"query_strategy": "recent_k", "query_recent_k": 6}, "last six turns"),
]


def _query_cost(agent) -> dict:
    """How big the query got, read off the live sessions the run just left behind.

    The final turn's query is the honest place to measure: it is the widest the
    context ever gets, and it is the turn where distraction -- if the diagnosis
    were right -- would be worst.
    """
    states = list(getattr(agent.pipeline, "sessions", {}).values())
    if not states:
        return {}
    lengths = [len(state.query().split()) for state in states]
    return {
        "avg_query_tokens": round(sum(lengths) / len(lengths), 1),
        "max_query_tokens": max(lengths),
        "avg_constraints": round(
            sum(len(s.constraints) for s in states) / len(states), 2
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/context.json")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    train, _ = splits.partition(samples)
    wordings = {"original": None, **VARIANTS}

    rows = []
    baseline_sessions = None
    for name, changes, note in ARMS:
        agent = Agent(harness.require_catalog(), DEFAULT.ablate(**changes))

        # The training half decides. Every wording, because a context policy
        # that only survives the simulator's own sentences is a policy fitted to
        # one speaker.
        train_scores = {
            wording: _run_arm(agent, train, index, words)["recommended_technical_score"]
            for wording, words in wordings.items()
        }

        # The full set is for the paired interval only -- this arm is being
        # priced, not chosen, and the choice was already made two lines up.
        full = _run_arm(agent, samples, index, None)
        cost = _query_cost(agent)
        if name == "all":
            baseline_sessions = full["sessions"]
        paired = (
            None
            if name == "all"
            else bootstrap.paired_delta(baseline_sessions, full["sessions"])[
                "recommended_technical_score"
            ]
        )
        rows.append(
            {
                "arm": name,
                "note": note,
                "train": train_scores,
                "technical_score": full["recommended_technical_score"],
                "hit_rate_at_10": full["hit_rate_at_10"],
                "mrr": full["mrr"],
                "mttc": full["mttc"],
                "paired_vs_all": paired,
                **cost,
            }
        )

    header = (
        f"{'policy':<22}{'train':>8}{'light':>8}{'plain':>8}{'all200':>9}"
        f"{'delta':>9}{'95% CI':>20}{'sig':>5}{'q_tok':>7}   what it selects"
    )
    print(f"train n={len(train)}, full set n={len(samples)}")
    print(header)
    print("-" * len(header))
    for row in rows:
        paired = row["paired_vs_all"]
        if paired is None:
            delta, interval, mark = "", "", ""
        else:
            delta = f"{paired['delta']:+.4f}"
            interval = f"[{paired['lo']:+.4f}, {paired['hi']:+.4f}]"
            mark = "" if paired["lo"] <= 0.0 <= paired["hi"] else "*"
        print(
            f"{row['arm']:<22}{row['train']['original']:>8.4f}"
            f"{row['train']['light']:>8.4f}{row['train']['plain']:>8.4f}"
            f"{row['technical_score']:>9.4f}{delta:>9}{interval:>20}{mark:>5}"
            f"{row.get('avg_query_tokens', 0):>7.1f}   {row['note']}"
        )
    print()
    print("* = paired 95% CI excludes zero.")
    print("q_tok = mean words in the final-turn query, i.e. what the policy costs.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
