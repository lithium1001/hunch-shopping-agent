"""Which kind of rewording actually costs us: the carrier, or the requirement?

Every wording arm in `paraphrase.py` rewrites the sentence around the shopper's
requirement and leaves the requirement itself byte-identical. That is why the
exact-phrase channel survives all five of them -- and it means none of them has
ever measured the exposure that a dense retriever would exist to close.

This splits that exposure in two, because the two halves have different fixes:

    surface   the same words spelled differently ("100%" -> "100 percent",
              "water-resistant" -> "water resistant"). A normaliser closes this.
    synonym   a different word for the same thing ("pants" -> "trousers"). Only
              a thesaurus or a vector space closes this.

Both run on the `light` carrier, so a paired diff against `light` isolates one
variable: whether the requirement was spelled the catalog's way.

    python eval/exposure.py

Runs no model and needs no new dependency. What it produces is the number that
says whether a model is worth introducing at all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness
from paraphrase import EXPOSURE, VARIANTS
from robustness import _overrides, _run_arm

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/exposure.json")
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="override a Config field, e.g. --set use_rerank=true. The point of "
        "this switch is that a component can be priced in the condition it was "
        "built for -- the `synonym` arm is where the lexical channel is the one "
        "that failed, and a component aimed at that failure is worth nothing "
        "anywhere else.",
    )
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    overrides = _overrides(args.set)
    agent = Agent(
        harness.require_catalog(), DEFAULT.ablate(**overrides) if overrides else DEFAULT
    )

    arms = {"original": None, "light": VARIANTS["light"], **EXPOSURE}
    results = {name: _run_arm(agent, samples, index, words) for name, words in arms.items()}

    print(f"{'arm':<10}{'score':>9}{'HR@10':>8}{'MRR':>8}{'MTTC':>7}{'constr':>8}   what changed")
    print("-" * 72)
    notes = {
        "original": "the simulator's own sentences",
        "light": "carrier reworded, requirement verbatim",
        "surface": "+ requirement respelled",
        "synonym": "+ requirement said in other words",
    }
    for name, result in results.items():
        print(
            f"{name:<10}{result['recommended_technical_score']:>9.4f}"
            f"{result['hit_rate_at_10']:>8.3f}{result['mrr']:>8.4f}"
            f"{result['mttc']:>7.2f}{result['parser']['avg_constraints']:>8.2f}"
            f"   {notes[name]}"
        )

    print("\npaired vs light  (the carrier held fixed, so this is requirement wording alone)")
    print("-" * 72)
    deltas = {}
    for name in EXPOSURE:
        delta = bootstrap.paired_delta(
            results["light"]["sessions"], results[name]["sessions"]
        )["recommended_technical_score"]
        deltas[name] = delta
        print(
            f"{name:<10}{delta['delta']:+.4f}  CI[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "arms": {k: harness.summarize(v) for k, v in results.items()},
                "paired_vs_light": deltas,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
