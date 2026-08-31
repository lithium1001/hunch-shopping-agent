"""Sweep one Config field across wordings, on the training half only.

The holdout is 60 sessions and opens once per candidate version. A knob swept
against all 200 is a knob fitted to all 200, so this reads `splits.train` and
nothing else -- the number it prints is for choosing, not for reporting.

    python eval/sweep.py --field override_decay --values 0,0.35,0.6,0.85,1.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import harness
import splits
from paraphrase import HOLDOUT, VARIANTS
from robustness import _overrides, _run_arm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", required=True)
    parser.add_argument("--values", required=True, help="comma-separated")
    parser.add_argument("--holdout-wordings", action="store_true")
    parser.add_argument(
        "--set", action="append", metavar="FIELD=VALUE", help="hold another field fixed"
    )
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    train, _ = splits.partition(harness.load_public_set())

    arms = {"original": None}
    arms.update(VARIANTS)
    if args.holdout_wordings:
        arms.update(HOLDOUT)

    fixed = _overrides(args.set)
    header = f"{args.field:<18}" + "".join(f"{name:>10}" for name in arms)
    print(f"train split only, n={len(train)}")
    print(header)
    print("-" * len(header))

    for raw in args.values.split(","):
        config = DEFAULT.ablate(**_overrides([f"{args.field}={raw}", *(args.set or [])]))
        agent = Agent(harness.require_catalog(), config)
        row = f"{raw:<18}"
        for name, words in arms.items():
            result = _run_arm(agent, train, index, words)
            row += f"{result['recommended_technical_score']:>10.4f}"
        print(row)
    if fixed:
        print(f"\nheld fixed: {fixed}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
