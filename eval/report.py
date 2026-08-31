"""One command for the whole evidence pack: score + CI + splits + ablation.

This is the D1 exit condition. Anything reported outside this file is a partial
view; anything reported from it carries an interval and a train/holdout label.

    python eval/report.py              # full run, ~60s
    python eval/report.py --fast       # reuse results/latest.json and ablation.json

Reading order of the output is deliberate:

  1. conformance -- is the tooling trustworthy at all
  2. headline with CI -- how wide is the number we keep quoting
  3. train vs holdout -- how much of it is fitting 200 sessions
  4. per scenario -- where the mass actually is
  5. ablation -- what each component is worth
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import bootstrap
import harness
import metrics
import splits

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(script: str) -> None:
    subprocess.run([sys.executable, str(Path(__file__).parent / script)], check=True,
                   stdout=subprocess.DEVNULL)


def _rule(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true",
                        help="reuse stored results instead of re-running")
    parser.add_argument("--results", default="results/latest.json")
    parser.add_argument("--ablation", default="results/ablation.json")
    parser.add_argument("--resamples", type=int, default=bootstrap.RESAMPLES)
    parser.add_argument("--output", default="results/report.json")
    args = parser.parse_args()

    started = time.perf_counter()
    if not args.fast:
        _run("run_eval.py")
        _run("ablation.py")

    result = _load(REPO / args.results)
    ablation = _load(REPO / args.ablation)
    sessions = result["sessions"]
    payload: dict = {"source": args.results, "resamples": args.resamples}

    _rule("1. conformance -- does our tooling agree with the official evaluator")
    problems = metrics.selfcheck(result)
    print("recomputing the stored result from its own session records:",
          "EXACT MATCH" if not problems else "MISMATCH")
    for problem in problems:
        print("  " + problem)
    payload["selfcheck"] = problems or "exact"
    print("(run `python eval/conformance.py` for the stronger check: the official"
          "\n weak baseline reproduced digit for digit through our bridge)")

    _rule("2. headline, with 95% bootstrap CI")
    overall = bootstrap.confidence_intervals(sessions, args.resamples)
    payload["overall"] = overall
    print(f"{'metric':<30}{'point':>10}{'95% CI':>22}{'width':>9}")
    print("-" * 71)
    for name, row in overall.items():
        print(f"{name:<30}{row['point']:>10.4f}"
              f"{bootstrap._interval(row, 4):>22}{row['hi'] - row['lo']:>9.4f}")
    span = overall["recommended_technical_score"]
    print(f"\nAny change smaller than {(span['hi'] - span['lo']) / 2:.4f} on the point"
          f" estimate is inside this interval.\nUse the paired test"
          f" (`bootstrap.py --against`) to judge such a change, not the point value.")

    _rule("3. train / holdout -- how much of the score is in-sample")
    samples = harness.load_public_set()
    train_ids, holdout_ids = splits.split_ids(samples)
    payload["splits"] = {}
    print(f"{'split':<12}{'n':>5}{'score':>10}{'95% CI':>22}{'HR@10':>9}{'MRR':>9}{'MTTC':>8}")
    print("-" * 75)
    for name, ids in (("train", train_ids), ("holdout", holdout_ids), ("all", None)):
        rows = sessions if ids is None else splits.select(sessions, ids)
        table = bootstrap.confidence_intervals(rows, args.resamples)
        point = metrics.score_sessions(rows)
        payload["splits"][name] = {"n": len(rows), "point": point, "ci": table}
        score = table["recommended_technical_score"]
        print(f"{name:<12}{len(rows):>5}{score['point']:>10.4f}"
              f"{bootstrap._interval(score, 4):>22}{point['hit_rate_at_10']:>9.3f}"
              f"{point['mrr']:>9.4f}{point['mttc']:>8.2f}")
    print("\nEvery weight in config.py was chosen while looking at all 200, so today"
          "\nthese two differ only by sampling noise. The split earns its keep from"
          "\nD2 onward: tune on train, open holdout once per candidate version.")

    _rule("4. per scenario")
    payload["by_scenario"] = {}
    print(f"{'scenario':<18}{'n':>5}{'score':>10}{'95% CI':>22}{'HR@10':>9}{'MTTC':>8}")
    print("-" * 72)
    groups: dict[str, list[dict]] = {}
    for session in sessions:
        groups.setdefault(session["scenario_type"], []).append(session)
    for scenario in sorted(groups):
        rows = groups[scenario]
        table = bootstrap.confidence_intervals(rows, args.resamples)
        point = metrics.score_sessions(rows)
        payload["by_scenario"][scenario] = {"n": len(rows), "point": point, "ci": table}
        score = table["recommended_technical_score"]
        print(f"{scenario:<18}{len(rows):>5}{score['point']:>10.4f}"
              f"{bootstrap._interval(score, 4):>22}{point['hit_rate_at_10']:>9.3f}"
              f"{point['mttc']:>8.2f}")

    _rule("5. ablation -- what each component is worth, paired against `full`")
    full = next((row for row in ablation if row["arm"] == "full"), None)
    paired_ok = bool(full and full.get("sessions"))
    print("Every arm ran on the same 200 sessions, so each delta is tested with a")
    print("paired bootstrap against `full`. That cancels the shared per-session")
    print("difficulty; the marginal CI in section 2 would be far too conservative here.")
    print()
    header = (f"{'arm':<16}{'score':>9}{'delta':>9}{'95% CI of delta':>22}"
              f"{'HR@10':>8}{'MTTC':>7}  note")
    print(header)
    print("-" * len(header))
    table_rows = []
    for row in sorted(ablation, key=lambda r: -r["technical_score"]):
        entry = {k: v for k, v in row.items() if k != "sessions"}
        if row["arm"] == "full" or not paired_ok or not row.get("sessions"):
            interval, verdict = "", ""
        else:
            paired = bootstrap.paired_delta(
                full["sessions"], row["sessions"], args.resamples
            )["recommended_technical_score"]
            entry["paired"] = paired
            interval = bootstrap._interval(paired, 4, signed=True)
            verdict = "" if paired["lo"] <= 0 <= paired["hi"] else "  *"
        table_rows.append(entry)
        delta = "" if row["arm"] == "full" else f"{row['delta']:+.4f}"
        print(f"{row['arm']:<16}{row['technical_score']:>9.4f}{delta:>9}{interval:>22}"
              f"{row['hit_rate_at_10']:>8.3f}{row['mttc']:>7.2f}  {row['note']}{verdict}")
    payload["ablation"] = table_rows
    print("\n* = the paired CI excludes zero, i.e. the component's contribution is")
    print("  distinguishable from noise on this set. Unmarked arms are not: their")
    print("  point estimate is real but the set is too small to defend the ordering.")

    output = REPO / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}  ({time.perf_counter() - started:.1f}s)")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
