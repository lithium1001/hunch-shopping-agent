"""Pricing insurance in the failure it insures against.

`exclude_shown` is binary: anything put in front of the shopper goes to the
back of the list and stays there. That is correct while "shown once" really
does mean "turned down" -- and it stops being correct the moment an override is
missed, because the sentence that retired every earlier rejection went unread.
`_apply_override` clears the shown set, so on the public set this never bites:
all 30 override sessions are detected, 30/30.

The private set is 800 sessions of unseen wording. If `_is_retraction` misses
once and the new target was already shown under the old requirement, that
target sits behind every other candidate for the rest of the session. Not a
demotion -- a guaranteed miss.

`config.exclude_recovery` grades the exclusion so that an old rejection decays.
Sweeping it on the public set can only ever show a tie or a loss, because the
public set never exercises the failure. So this measures it where it would do
its work: with retraction detection switched off, which is exactly what a miss
looks like from the ranker's side.

    python eval/exclusion_rescue.py

Runs no model and needs no new dependency. Reports paired CIs against
`exclude_recovery=0` on the same injected sessions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness
from robustness import _run_arm

RESULTS = Path(__file__).resolve().parents[1] / "results"
VALUES = (0.0, 0.1, 0.25, 0.5)


def _blind(agent):
    """Make every retraction unreadable, leaving the sentence as plain input.

    This is the miss, not a simulation of it: `observe` falls through to
    `_accumulate`, the override's new value arrives as one more requirement,
    and the shown set is never cleared. Everything downstream -- ranking,
    exclusion, the defer rule -- runs exactly as it does in production.
    """
    from src.state import SessionState

    original = SessionState._is_retraction
    SessionState._is_retraction = lambda self, message: False
    return original


def _restore(original) -> None:
    from src.state import SessionState

    SessionState._is_retraction = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/exclusion_rescue.json")
    parser.add_argument(
        "--values",
        default=",".join(str(v) for v in VALUES),
        help="comma-separated exclude_recovery values",
    )
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline

    index = harness.load_index()
    samples = harness.load_public_set()
    overrides = [s for s in samples if str(s.get("scenario_type")) == "intent_override"]
    values = [float(v) for v in args.values.split(",")]

    # One index build, reused by every arm -- same hand-built agent as
    # ablation.py, and the same caveat: every attribute the constructor sets
    # has to be set here too, or the evaluator scores the exception as a miss.
    catalog = Agent(harness.require_catalog()).catalog

    def built(value: float):
        config = DEFAULT.ablate(exclude_recovery=value)
        agent = Agent.__new__(Agent)
        agent.config = config
        agent.catalog = catalog
        agent.pipeline = Pipeline(catalog, config)
        agent._last = {}
        return agent

    runs: dict[str, dict] = {}
    for detected in (True, False):
        blinded = None if detected else _blind(None)
        try:
            for value in values:
                key = f"{'detected' if detected else 'missed'}:{value}"
                runs[key] = _run_arm(built(value), overrides, index, None)
        finally:
            if blinded is not None:
                _restore(blinded)

    print(f"\nintent_override sessions only, n={len(overrides)}")
    print("Retraction detected = today. Retraction missed = the failure this insures.")
    for detected in ("detected", "missed"):
        print(f"\n  {detected}")
        print(f"    {'recovery':>9}  {'HR@10':>7}  {'MRR':>7}  {'score':>8}  paired vs 0")
        base = runs[f"{detected}:{values[0]}"]
        for value in values:
            row = runs[f"{detected}:{value}"]
            if value == values[0]:
                tail = "--"
            else:
                cell = bootstrap.paired_delta(
                    base["sessions"], row["sessions"]
                )["recommended_technical_score"]
                star = "*" if cell["lo"] > 0 or cell["hi"] < 0 else " "
                tail = f"{cell['delta']:+.4f} [{cell['lo']:+.4f},{cell['hi']:+.4f}]{star}"
            print(
                f"    {value:>9}  {row['hit_rate_at_10']:>7.3f}  {row['mrr']:>7.4f}"
                f"  {row['recommended_technical_score']:>8.4f}  {tail}"
            )

    RESULTS.mkdir(exist_ok=True)
    path = Path(args.output)
    payload = {k: harness.summarize(v) for k, v in runs.items()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
