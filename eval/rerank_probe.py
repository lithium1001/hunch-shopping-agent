"""Is there a signal that says "don't bother reranking this one"?

A reranker that runs on every turn pays its cost on every turn, and on this task
most turns are already right: the argument for a tiered design is that the agent
can tell, from its own scores alone, when it is confident. The spec names that
idea directly -- "failure detection, strategy switching, low latency, and low
token cost" is an Innovation Direction, and the confidence has to come from our
own retrieval scores, never from anything the evaluator knows.

So before building a reranker, measure whether the gate is possible at all:

  1. Where is the headroom? A reranker cannot improve HitRate here -- it is
     already 1.000 -- so the whole question is MRR, and MRR only moves if the
     target is currently below rank 1.
  2. Can we tell rank-1 turns from the rest, using only what we compute
     ourselves? Reported as AUC per candidate signal: 0.5 is no signal at all.
  3. What would a gate actually save, and what would a perfect reranker win?

    python eval/rerank_probe.py

Reads `results/traces.json`; runs no model and needs no new dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def auc(scores: list[float], labels: list[int]) -> float:
    """Probability that a positive outranks a negative (ties count a half).

    Rank-based Mann-Whitney, so it needs no threshold and no calibration --
    exactly the question being asked: does this number order the cases at all?
    """
    pairs = sorted(zip(scores, labels))
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    # Average ranks over ties.
    ranks: list[float] = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = average
        i = j + 1
    positive_rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def features(turn: dict) -> dict[str, float]:
    """Everything the agent could know about its own confidence, at inference.

    Nothing here touches the target, the intent card or the simulator: these are
    all read off the score breakdown the retriever produced for its own list.
    """
    exp = turn.get("explain") or []
    totals = [e.get("total", 0.0) for e in exp]
    if not totals:
        return {}
    s1 = totals[0]
    s2 = totals[1] if len(totals) > 1 else 0.0
    s5 = totals[4] if len(totals) > 4 else totals[-1]
    tail = sum(totals) or 1.0
    share = [t / tail for t in totals]
    entropy = -sum(p * math.log(p) for p in share if p > 0)
    top = exp[0]
    return {
        "margin_1_2_rel": (s1 - s2) / s1 if s1 else 0.0,
        "margin_1_2_abs": s1 - s2,
        "margin_1_5_rel": (s1 - s5) / s1 if s1 else 0.0,
        "top1_share": share[0],
        "entropy_top10": entropy,
        "top1_phrase_share": (top.get("phrase", 0.0) / s1) if s1 else 0.0,
        "top1_matched": float(len(top.get("matched") or [])),
        "n_constraints": float(len(turn.get("constraints") or [])),
        "pool_size_log": math.log1p(max(turn.get("pool_size", 0), 0)),
        "turn_index": float(turn.get("turn", 0)),
    }


def main() -> None:
    path = RESULTS / "traces.json"
    if not path.exists():
        raise SystemExit("results/traces.json not found: run `python eval/probe.py`")
    traces = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(traces, dict):
        traces = traces["traces"]

    rows = []
    for trace in traces:
        result = trace.get("result") or {}
        hit_turn = result.get("first_hit_turn")
        if not hit_turn:
            continue  # a miss has no scored turn to reason about
        turn = trace["turns"][hit_turn - 1]
        f = features(turn)
        if not f:
            continue
        rows.append(
            {
                "sample_id": trace["sample_id"],
                "scenario": trace["scenario_type"],
                "rank": result["best_rank"],
                **f,
            }
        )

    n = len(rows)
    at_one = [r for r in rows if r["rank"] == 1]
    below = [r for r in rows if r["rank"] > 1]
    mrr = sum(1 / r["rank"] for r in rows) / max(n, 1)

    print(f"scored turns analysed: {n}")
    print(f"  already at rank 1 : {len(at_one)}  ({100 * len(at_one) / n:.1f}%)")
    print(f"  below rank 1      : {len(below)}  ({100 * len(below) / n:.1f}%)")
    print(f"  MRR over these    : {mrr:.4f}")
    print(f"  MRR if every one of them moved to rank 1: 1.0000 "
          f"(+{0.30 * (1 - mrr):.4f} on TechnicalScore, the absolute ceiling)")

    print("\nwhere the non-rank-1 targets actually sit:")
    buckets: dict[int, int] = {}
    for r in below:
        buckets[r["rank"]] = buckets.get(r["rank"], 0) + 1
    for rank in sorted(buckets):
        gain = 0.30 * (1 - 1 / rank) * buckets[rank] / n
        print(f"  rank {rank:>2}: {buckets[rank]:>3} sessions   "
              f"lifting just these to 1 would add {gain:+.4f}")

    print("\ncan the agent tell, from its own scores, that it is already right?")
    print(f"{'signal':<22}{'AUC':>8}   {'mean @rank1':>12}{'mean @rank>1':>13}")
    print("-" * 60)
    labels = [1 if r["rank"] == 1 else 0 for r in rows]
    names = [k for k in rows[0] if k not in ("sample_id", "scenario", "rank")]
    scored = []
    for name in names:
        values = [r[name] for r in rows]
        a = auc(values, labels)
        m1 = sum(r[name] for r in at_one) / max(len(at_one), 1)
        m2 = sum(r[name] for r in below) / max(len(below), 1)
        scored.append((abs(a - 0.5), a, name, m1, m2))
    for _, a, name, m1, m2 in sorted(scored, reverse=True):
        print(f"{name:<22}{a:>8.3f}   {m1:>12.3f}{m2:>13.3f}")
    print("\nAUC 0.5 = the signal orders these cases no better than a coin.")

    # What a gate would actually buy, at the best single-signal threshold.
    best = max(scored)[2]
    values = sorted({r[best] for r in rows})
    print(f"\ngate on the strongest signal ({best}): what each cut-off costs and covers:")
    print(f"{'threshold':>12}{'skipped':>9}{'of those wrong':>16}{'reranked':>10}"
          f"{'of those already right':>24}")
    print("-" * 72)
    for q in (0.5, 0.6, 0.7, 0.8, 0.9):
        threshold = values[min(int(q * len(values)), len(values) - 1)]
        skip = [r for r in rows if r[best] >= threshold]
        keep = [r for r in rows if r[best] < threshold]
        wrong_skipped = sum(1 for r in skip if r["rank"] > 1)
        right_reranked = sum(1 for r in keep if r["rank"] == 1)
        print(f"{threshold:>12.3f}{len(skip):>9}{wrong_skipped:>16}{len(keep):>10}"
              f"{right_reranked:>24}")
    print(
        "\n'of those wrong' is the cost of the gate: sessions it waves through\n"
        "that a reranker might have fixed. 'of those already right' is what the\n"
        "reranker is put at risk of breaking for nothing."
    )


if __name__ == "__main__":
    main()
