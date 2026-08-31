"""MTTC probe: which sessions burn turns, and why.

MTTC is 2.19 against a theoretical floor of 1.411, so the remaining efficiency
budget is +0.0156 -- small enough that it must be spent on the right sessions or
not at all. This bucket the turns three ways:

  * by scenario, against the floor each scenario can actually reach
  * by first-turn candidate pool size, to test whether a big pool is what costs
    turns (the intuitive story) or whether it is something else
  * by shadow hits -- intent_override sessions where the target was already in
    the top 10 before the override gate opened, which is score we cannot bank
    no matter how good the ranking is

    python eval/probe.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import harness
import metrics
import trace as tracing

# Buckets are on the first turn's pool, because that is the one number the agent
# knows before spending anything.
POOL_BUCKETS = ((0, 200), (200, 500), (500, 2000), (2000, 10**9))


def _bucket(size: int) -> str:
    for low, high in POOL_BUCKETS:
        if low <= size < high:
            return f"{low}-{high}" if high < 10**9 else f"{low}+"
    return "unknown"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyse(traces: list[dict]) -> dict:
    rows = []
    for item in traces:
        result = item["result"]
        turns = item["turns"]
        first = turns[0] if turns else {}
        # Earliest turn the evaluator was allowed to count a hit: turn 1 for
        # everything except intent_override, which is gated on the override turn.
        gate = item["override_turn"] if item["scenario_type"] == "intent_override" else 1
        shadow = [
            t["turn"]
            for t in turns
            if t["target_rank"] is not None and t["turn"] < gate
        ]
        rows.append(
            {
                "sample_id": item["sample_id"],
                "scenario": item["scenario_type"],
                "hit": bool(result["hit"]),
                "first_hit_turn": result["first_hit_turn"],
                "best_rank": result["best_rank"],
                "turns_used": len(turns),
                "first_pool": int(first.get("pool_size", -1)),
                "pool_bucket": _bucket(int(first.get("pool_size", -1))),
                "category": first.get("category"),
                "gate_turn": gate,
                # Turns spent after the earliest turn a hit could have counted.
                "wasted_turns": (
                    max(0, result["first_hit_turn"] - gate)
                    if result["first_hit_turn"] is not None
                    else None
                ),
                "shadow_hit_turns": shadow,
                "constraints_at_hit": len(
                    turns[min(len(turns), result["first_hit_turn"] or len(turns)) - 1][
                        "constraints"
                    ]
                )
                if turns
                else 0,
            }
        )
    return {"rows": rows}


def _table(title: str, key, rows: list[dict]) -> None:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(key(row)), []).append(row)

    print("\n" + title)
    header = (
        f"{'bucket':<16}{'n':>5}{'hit':>7}{'MTTC':>8}{'floor':>8}"
        f"{'slack':>8}{'wasted':>9}{'meanRank':>10}"
    )
    print(header)
    print("-" * len(header))
    for name in sorted(groups):
        group = groups[name]
        hits = [r for r in group if r["hit"]]
        mttc = _mean([float(r["first_hit_turn"] or 11) for r in group])
        floor = _mean([float(r["gate_turn"]) for r in group])
        wasted = _mean([float(r["wasted_turns"]) for r in hits if r["wasted_turns"] is not None])
        rank = _mean([float(r["best_rank"]) for r in hits if r["best_rank"]])
        print(
            f"{name:<16}{len(group):>5}{len(hits) / len(group):>7.3f}{mttc:>8.2f}"
            f"{floor:>8.2f}{mttc - floor:>8.2f}{wasted:>9.2f}{rank:>10.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/probe.json")
    parser.add_argument("--traces", default="results/traces.json")
    parser.add_argument(
        "--wording",
        help="record under a reworded customer instead of the simulator's own "
        "sentences (a key of paraphrase.VARIANTS / HOLDOUT / EXPOSURE)",
    )
    args = parser.parse_args()

    agent, samples, index = tracing.load_agent_and_index()
    if args.wording:
        import paraphrase

        words = {**paraphrase.VARIANTS, **paraphrase.HOLDOUT, **paraphrase.EXPOSURE}[
            args.wording
        ]
        official = harness.official
        original_behavior_for = official.behavior_for

        def behavior_for(scenario, card, rng, _words=words):
            behavior = original_behavior_for(scenario, card, rng)
            if behavior.get("override"):
                say = paraphrase.MUTATORS.get(_words.get("mutate"), lambda t: t)
                behavior["override"]["message"] = _words["override"].format(
                    new_value=say(behavior["override"]["new_value"])
                )
            return behavior

        official.behavior_for = behavior_for
        try:
            with paraphrase.reworded(words):
                result, traces = tracing.run_traced(agent, samples, index)
        finally:
            official.behavior_for = original_behavior_for
    else:
        result, traces = tracing.run_traced(agent, samples, index)
    report = analyse(traces)
    rows = report["rows"]

    summary = metrics.score_sessions(result["sessions"])
    print(
        f"technical_score {summary['recommended_technical_score']:.6f}  "
        f"HR@10 {summary['hit_rate_at_10']:.3f}  MTTC {summary['mttc']:.2f}"
    )

    _table("by scenario", lambda r: r["scenario"], rows)
    _table("by first-turn candidate pool", lambda r: r["pool_bucket"], rows)

    # The floor is not a modelling choice: it is the earliest turn the evaluator
    # is willing to count, summed over sessions.
    floor = _mean([float(r["gate_turn"]) for r in rows])
    mttc = _mean([float(r["first_hit_turn"] or 11) for r in rows])
    reachable = metrics.efficiency_of(floor) - metrics.efficiency_of(mttc)
    print(
        f"\nMTTC {mttc:.3f}  hard floor {floor:.3f}  slack {mttc - floor:.3f} turns"
        f"  ->  at most {metrics.W_EFFICIENCY * reachable:+.4f} technical score left here"
    )

    shadow = [r for r in rows if r["shadow_hit_turns"]]
    print(
        f"shadow hits: {len(shadow)} sessions had the target in the top 10 before the "
        f"scoring gate opened (uncountable by construction)"
    )

    late = sorted(
        (r for r in rows if r["hit"] and (r["wasted_turns"] or 0) > 0),
        key=lambda r: -(r["wasted_turns"] or 0),
    )
    print(f"\nsessions that hit later than they were allowed to ({len(late)} of {len(rows)}):")
    print(f"{'sample_id':<16}{'scenario':<18}{'gate':>5}{'hit':>5}{'wasted':>8}{'pool':>8}")
    print("-" * 60)
    for row in late[:15]:
        print(
            f"{row['sample_id']:<16}{row['scenario']:<18}{row['gate_turn']:>5}"
            f"{row['first_hit_turn']:>5}{row['wasted_turns']:>8}{row['first_pool']:>8}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    Path(args.traces).write_text(json.dumps(traces, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output} and {args.traces}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
