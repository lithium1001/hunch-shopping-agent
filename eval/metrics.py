"""Recompute the official metric block over any subset or resample of sessions.

Everything downstream, bootstrap CI, holdout, per-scenario cuts, works by
slicing the per-session records the evaluator already returned and re-running
the *official* `metric_summary` on the slice. Nothing here reimplements a
metric, because a reimplementation that drifts by 1e-6 would quietly invalidate
every comparison made with it.

`selfcheck()` proves the round-trip: feeding a stored result's own sessions back
through here must reproduce that result's own headline numbers exactly.
"""

from __future__ import annotations

import harness

official = harness.official

# Mirrors evaluator.local_evaluator lines 279-280. Kept as named constants so a
# rule change in the kit is a one-line edit here rather than a hunt.
W_HIT_RATE = 0.50
W_MRR = 0.30
W_EFFICIENCY = 0.20
MISS_TURN_VALUE = official.MAX_TURNS + 1


def efficiency_of(mttc: float | None) -> float:
    """clip((11 - mttc) / 10, 0, 1): the kit's efficiency_formula."""
    if mttc is None:
        return 0.0
    return max(0.0, min(1.0, (MISS_TURN_VALUE - float(mttc)) / 10.0))


def score_sessions(sessions: list[dict]) -> dict:
    """The full headline block for a list of per-session records.

    The official code composes the technical score from the *rounded* values in
    `metric_summary`, so we do too: matching its arithmetic, not just its
    intent.
    """
    summary = official.metric_summary(list(sessions))
    efficiency = efficiency_of(summary["mttc"])
    summary["efficiency"] = round(efficiency, 6)
    summary["recommended_technical_score"] = round(
        W_HIT_RATE * summary["hit_rate_at_10"]
        + W_MRR * summary["mrr"]
        + W_EFFICIENCY * efficiency,
        6,
    )
    return summary


def by_scenario(sessions: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for session in sessions:
        groups.setdefault(session["scenario_type"], []).append(session)
    return {name: score_sessions(groups[name]) for name in sorted(groups)}


def selfcheck(result: dict) -> list[str]:
    """Return a list of mismatches between a stored result and our recomputation.

    Empty list means this module and the official evaluator agree digit for
    digit on the same session records.
    """
    recomputed = score_sessions(result["sessions"])
    problems = []
    for key in ("sample_count", "hit_rate_at_10", "mrr", "mttc", "efficiency",
                "recommended_technical_score"):
        if recomputed[key] != result[key]:
            problems.append(f"{key}: recomputed {recomputed[key]} != stored {result[key]}")
    return problems
