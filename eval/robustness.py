"""One command, both readings: score every wording variant and diff two versions.

The discipline set on 2026-08-29 is that no change counts until it has been
priced twice -- once under the simulator's own wording, once under a reworded
customer who says the *same things differently*. `paraphrase.py` establishes the
gap for a single build; this runs the same three arms but keeps the per-session
records, so any two builds can be compared with a paired bootstrap arm by arm.

    python eval/robustness.py --tag v1                      # measure and store
    python eval/robustness.py --tag v2 --against v1         # measure and diff

It also reports what the state layer actually parsed, which is the diagnosis
that matters: a wording change that drops the score by degrading extraction is a
different problem from one that zeroes it out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness
import paraphrase
from paraphrase import HOLDOUT, VARIANTS, reworded

official = harness.official

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _diagnose(agent) -> dict:
    """What did the state layer believe, averaged over the sessions just run?

    Read off the live SessionState objects rather than re-parsing a transcript:
    this is the agent's actual belief, not our reconstruction of it.
    """
    sessions = list(getattr(agent.pipeline, "sessions", {}).values())
    if not sessions:
        return {}
    return {
        "sessions": len(sessions),
        "category_parsed": sum(1 for s in sessions if s.category),
        "avg_constraints": round(
            sum(len(s.constraints) for s in sessions) / len(sessions), 4
        ),
        "override_seen": sum(1 for s in sessions if s.override_seen),
    }


def _run_arm(agent, samples, index, words: dict | None) -> dict:
    agent.pipeline.sessions.clear()
    if words is None:
        result = harness.score(agent, samples, index)
    else:
        # The override line is built in behavior_for, not customer_reply, so it
        # needs its own wrapper -- same shape paraphrase.py uses.
        original_behavior_for = official.behavior_for

        def behavior_for(scenario, card, rng, _words=words):
            behavior = original_behavior_for(scenario, card, rng)
            if behavior.get("override"):
                # The mutator has to run here too. The override line is built in
                # behavior_for rather than in customer_reply, so leaving it out
                # made the constraint-level arms quietly easier than designed:
                # every requirement was respelled except the one that arrives on
                # the override turn.
                say = paraphrase.MUTATORS.get(_words.get("mutate"), lambda t: t)
                behavior["override"]["message"] = _words["override"].format(
                    new_value=say(behavior["override"]["new_value"])
                )
            return behavior

        official.behavior_for = behavior_for
        try:
            with reworded(words):
                result = harness.score(agent, samples, index)
        finally:
            official.behavior_for = original_behavior_for
    result["parser"] = _diagnose(agent)
    return result


def _overrides(pairs: list[str]) -> dict:
    """Parse --set name=value into Config field overrides, typed by the field."""
    from src.config import DEFAULT

    fields = {f.name: f.type for f in __import__("dataclasses").fields(DEFAULT)}
    out: dict = {}
    for pair in pairs or []:
        name, _, raw = pair.partition("=")
        if name not in fields:
            raise SystemExit(f"unknown config field: {name}")
        current = getattr(DEFAULT, name)
        if isinstance(current, bool):
            out[name] = raw.lower() in ("1", "true", "yes", "on")
        elif isinstance(current, int):
            out[name] = int(raw)
        elif isinstance(current, float):
            out[name] = float(raw)
        else:
            out[name] = raw
    return out


def measure(tag: str, holdout: bool = False, overrides: dict | None = None) -> dict:
    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    config = DEFAULT.ablate(**overrides) if overrides else DEFAULT
    agent = Agent(harness.require_catalog(), config)

    arms = {"original": None}
    arms.update(VARIANTS)
    if holdout:
        arms.update(HOLDOUT)

    out: dict[str, dict] = {}
    for name, words in arms.items():
        out[name] = _run_arm(agent, samples, index, words)
    return {"tag": tag, "arms": out}


def _fmt(result: dict) -> str:
    parser = result.get("parser") or {}
    return (
        f"{result['recommended_technical_score']:>9.4f}"
        f"{result['hit_rate_at_10']:>8.3f}{result['mrr']:>8.4f}"
        f"{result['mttc']:>7.2f}"
        f"{parser.get('category_parsed', 0):>7}"
        f"{parser.get('avg_constraints', 0.0):>8.2f}"
        f"{parser.get('override_seen', 0):>7}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="name this build, e.g. v1")
    parser.add_argument("--against", help="tag of a stored build to diff against")
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="also score the two wordings the extractors were never tuned on",
    )
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="override a Config field, e.g. --set constraint_source=both",
    )
    args = parser.parse_args()

    overrides = _overrides(args.set)
    current = measure(args.tag, holdout=args.holdout, overrides=overrides)
    current["config"] = overrides

    print(
        f"{'wording':<10}{'score':>9}{'HR@10':>8}{'MRR':>8}{'MTTC':>7}"
        f"{'cat':>7}{'constr':>8}{'ovr':>7}"
    )
    print("-" * 64)
    for name, result in current["arms"].items():
        print(f"{name:<10}{_fmt(result)}")

    reference = None
    if args.against:
        path = RESULTS / f"robust_{args.against}.json"
        if not path.exists():
            raise SystemExit(f"no stored build at {path}")
        reference = json.loads(path.read_text(encoding="utf-8"))

    paired: dict[str, dict] = {}
    if reference:
        print(f"\npaired vs {reference['tag']}  (delta = {args.tag} - {reference['tag']})")
        print("-" * 64)
        for name, result in current["arms"].items():
            if name not in reference["arms"]:
                continue
            delta = bootstrap.paired_delta(
                reference["arms"][name]["sessions"], result["sessions"]
            )["recommended_technical_score"]
            paired[name] = delta
            print(
                f"{name:<10}{delta['delta']:+.4f}"
                f"  CI[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"
                f"  p={delta['p_variant_higher']:.3f}"
            )

    # The within-build gap is the number the private set actually cares about.
    print("\nwording gap within this build (variant - original)")
    print("-" * 64)
    for name in [n for n in current["arms"] if n != "original"]:
        delta = bootstrap.paired_delta(
            current["arms"]["original"]["sessions"], current["arms"][name]["sessions"]
        )["recommended_technical_score"]
        current["arms"][name]["gap_vs_original"] = delta
        print(
            f"{name:<10}{delta['delta']:+.4f}"
            f"  CI[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"
        )

    current["paired_vs_reference"] = {
        "reference": args.against,
        "deltas": paired,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"robust_{args.tag}.json"
    output.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
