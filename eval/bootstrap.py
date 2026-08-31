"""Bootstrap confidence intervals over the public set, and paired A/B tests.

200 sessions is a small sample. A 0.005 gap between two arms on 200 sessions is
noise, and without an interval there is no way to tell which side of that line a
change falls on. Every number reported from here on carries a CI.

Two modes:

    python eval/bootstrap.py                                  # CI for one run
    python eval/bootstrap.py --against results/rerank.json    # paired A/B

The paired mode is the one that matters for D2: it resamples the *same* session
indices for both arms, so the shared per-session difficulty cancels out and what
is left is the effect of the change. This is what decides whether a reranker is
kept or reverted -- not the point estimate.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import metrics

RESAMPLES = 1000
SEED = 20260829
ALPHA = 0.05
METRICS = ("hit_rate_at_10", "mrr", "mttc", "efficiency", "recommended_technical_score")


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile on a sorted copy. No numpy: the submission is
    stdlib-only and the eval tooling stays runnable in the same environment."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def _resample_indices(n: int, resamples: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]


def confidence_intervals(
    sessions: list[dict], resamples: int = RESAMPLES, seed: int = SEED
) -> dict[str, dict]:
    point = metrics.score_sessions(sessions)
    draws: dict[str, list[float]] = {name: [] for name in METRICS}
    for indices in _resample_indices(len(sessions), resamples, seed):
        summary = metrics.score_sessions([sessions[i] for i in indices])
        for name in METRICS:
            draws[name].append(float(summary[name]))

    return {
        name: {
            "point": point[name],
            "lo": round(_percentile(draws[name], ALPHA / 2), 6),
            "hi": round(_percentile(draws[name], 1 - ALPHA / 2), 6),
        }
        for name in METRICS
    }


def paired_delta(
    baseline: list[dict],
    variant: list[dict],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, dict]:
    """Bootstrap the difference variant - baseline on matched sessions.

    Sessions are aligned by sample_id, not by position: a filtered or reordered
    run would otherwise pair the wrong rows and still produce a plausible number.
    Both runs must cover the same ids, or we would be comparing two different
    questions.
    """
    left = {str(s["sample_id"]): s for s in baseline}
    right = {str(s["sample_id"]): s for s in variant}
    shared = sorted(set(left) & set(right))
    if len(shared) != len(left) or len(shared) != len(right):
        raise SystemExit(
            f"runs cover different sessions: {len(left)} vs {len(right)}, "
            f"{len(shared)} shared"
        )

    base_rows = [left[i] for i in shared]
    var_rows = [right[i] for i in shared]
    base_point = metrics.score_sessions(base_rows)
    var_point = metrics.score_sessions(var_rows)

    draws: dict[str, list[float]] = {name: [] for name in METRICS}
    for indices in _resample_indices(len(shared), resamples, seed):
        base = metrics.score_sessions([base_rows[i] for i in indices])
        var = metrics.score_sessions([var_rows[i] for i in indices])
        for name in METRICS:
            draws[name].append(float(var[name]) - float(base[name]))

    table = {}
    for name in METRICS:
        values = draws[name]
        table[name] = {
            "baseline": base_point[name],
            "variant": var_point[name],
            "delta": round(float(var_point[name]) - float(base_point[name]), 6),
            "lo": round(_percentile(values, ALPHA / 2), 6),
            "hi": round(_percentile(values, 1 - ALPHA / 2), 6),
            # Share of resamples where the variant is higher. For MTTC lower is
            # better, so read that row inverted; the CI sign is unambiguous.
            "p_variant_higher": round(sum(1 for d in values if d > 0) / len(values), 3),
        }
    return table


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _interval(row: dict, digits: int = 3, signed: bool = False) -> str:
    fmt = "+." + str(digits) + "f" if signed else "." + str(digits) + "f"
    return "[" + format(row["lo"], fmt) + ", " + format(row["hi"], fmt) + "]"


def _print_ci(title: str, table: dict[str, dict]) -> None:
    print("\n" + title)
    print(f"{'metric':<30}{'point':>10}{'95% CI lo':>12}{'hi':>10}{'width':>9}")
    print("-" * 71)
    for name, row in table.items():
        width = row["hi"] - row["lo"]
        print(
            f"{name:<30}{row['point']:>10.4f}{row['lo']:>12.4f}"
            f"{row['hi']:>10.4f}{width:>9.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/latest.json")
    parser.add_argument("--against", help="second results file for a paired A/B")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--output", default="results/bootstrap.json")
    args = parser.parse_args()

    result = _load(args.results)
    problems = metrics.selfcheck(result)
    if problems:
        raise SystemExit(
            "stored result disagrees with recomputation:\n  " + "\n  ".join(problems)
        )

    sessions = result["sessions"]
    payload: dict = {
        "source": args.results,
        "resamples": args.resamples,
        "seed": SEED,
        "overall": confidence_intervals(sessions, args.resamples),
    }
    _print_ci(
        f"{args.results} - {len(sessions)} sessions, {args.resamples} resamples",
        payload["overall"],
    )

    # Per-scenario CI. intent_override is 30 sessions, so its interval is wide by
    # construction -- saying so out loud is the point of this block.
    groups: dict[str, list[dict]] = {}
    for session in sessions:
        groups.setdefault(session["scenario_type"], []).append(session)
    payload["by_scenario"] = {}
    print(f"\n{'scenario':<18}{'n':>5}{'score':>9}{'95% CI':>18}{'HR@10':>9}{'HR 95% CI':>18}")
    print("-" * 77)
    for scenario in sorted(groups):
        rows = groups[scenario]
        table = confidence_intervals(rows, args.resamples)
        payload["by_scenario"][scenario] = table
        score = table["recommended_technical_score"]
        hit = table["hit_rate_at_10"]
        print(
            f"{scenario:<18}{len(rows):>5}{score['point']:>9.4f}{_interval(score):>18}"
            f"{hit['point']:>9.3f}{_interval(hit):>18}"
        )

    if args.against:
        variant = _load(args.against)
        table = paired_delta(sessions, variant["sessions"], args.resamples)
        payload["paired"] = {
            "baseline": args.results,
            "variant": args.against,
            "table": table,
        }
        print(f"\npaired A/B - variant {args.against} minus baseline {args.results}")
        print(
            f"{'metric':<30}{'base':>9}{'variant':>9}{'delta':>9}"
            f"{'95% CI of delta':>22}{'P(up)':>8}"
        )
        print("-" * 87)
        for name, row in table.items():
            print(
                f"{name:<30}{row['baseline']:>9.4f}{row['variant']:>9.4f}"
                f"{row['delta']:>+9.4f}{_interval(row, 4, signed=True):>22}"
                f"{row['p_variant_higher']:>8.3f}"
            )
        span = table["recommended_technical_score"]
        if span["lo"] <= 0 <= span["hi"]:
            verdict = "INCONCLUSIVE (CI spans 0)"
        elif span["lo"] > 0:
            verdict = "VARIANT WINS"
        else:
            verdict = "VARIANT LOSES"
        print(f"\nverdict on technical score: {verdict}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
