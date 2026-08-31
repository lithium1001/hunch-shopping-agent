"""The four-line-patched starter versus us, under all five customer wordings.

`baseline_gap.py` answers "what is our code worth over a starter anyone could
have written" on the simulator's own phrasing. That is the easiest condition for
the patched starter, because its whole advantage is literal keyword overlap with
sentences the evaluator generates from the target's own metadata. Running the
comparison under the paraphrase arms is what shows whether the gap is ours or
the phrasing's.

    python eval/baseline_gap_wordings.py

Standard library only. Re-run whenever the operating point moves -- the starter
side is fixed, but our side is not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import baseline_gap
import bootstrap
import harness
import paraphrase
import robustness

WORDINGS = {"original": None, **paraphrase.VARIANTS, **paraphrase.HOLDOUT}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/five_wording_gap_v10.json")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline

    index = harness.load_index()
    samples = harness.load_public_set()
    catalog = Agent(harness.require_catalog()).catalog

    Starter = baseline_gap._starter_class()
    _Ask, AskAccumulate = baseline_gap._patched_classes(Starter)
    template = Starter(str(harness.require_catalog()))

    def patched_starter():
        """Built the way `baseline_gap.baseline_arm` builds it: the starter's
        own constructor opens the catalog, and every attribute it sets has to be
        set here too or the evaluator scores an exception as a miss."""
        agent = AskAccumulate.__new__(AskAccumulate)
        agent.catalog_path = template.catalog_path
        agent.connection = template.connection
        agent._sessions = set()
        agent._history = {}
        # `_run_arm` clears our pipeline's session cache before scoring; the
        # starter has no pipeline, so give it a no-op stand-in.
        agent.pipeline = type("_NoSessions", (), {"sessions": {}})()
        return agent

    def ours():
        config = DEFAULT.ablate()
        agent = Agent.__new__(Agent)
        agent.config = config
        agent.catalog = catalog
        agent.pipeline = Pipeline(catalog, config)
        agent._last = {}
        return agent

    report = {}
    print(f"  {'wording':<10}{'patched starter':>17}{'ours':>10}   paired gap")
    for name, words in WORDINGS.items():
        base = robustness._run_arm(patched_starter(), samples, index, words)
        mine = robustness._run_arm(ours(), samples, index, words)
        cell = bootstrap.paired_delta(base["sessions"], mine["sessions"])[
            "recommended_technical_score"
        ]
        report[name] = cell
        star = "*" if cell["lo"] > 0 or cell["hi"] < 0 else " "
        print(
            f"  {name:<10}{cell['baseline']:>17.4f}{cell['variant']:>10.4f}   "
            f"{cell['delta']:+.4f} [{cell['lo']:+.4f}, {cell['hi']:+.4f}]{star}"
        )

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
