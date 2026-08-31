"""Price the LLM normalisation layer in the two conditions that matter.

The mistake this script exists to avoid was made once already, on the reranker:
that layer was judged out on a **-0.1120** measured under the simulator's own
wording, and reversed months later when someone measured it in the condition it
was built for (**+0.0898** under `synonym`). A component aimed at a failure is
worth nothing where that failure does not occur, and measuring it there is not
evidence of anything except where it was measured.

So both arms, every time:

    original   the simulator's own sentences, where the phrase channel already
               owns the answer. The number to watch here is not the gain -- there
               should not be one -- it is whether the layer does any *harm*.
    synonym    the requirement said in other words, where the phrase channel
               fires on the wrong evidence. Ceiling for any fix here is the
               `light` - `synonym` gap, +0.0747.

Both arms are paired against the same arm with `use_llm_normalise=False`, so the
wording, the sampling and the session ids are identical and the only thing that
moved is whether the model was asked.

    python eval/normalise_price.py                     # both arms, all 200
    python eval/normalise_price.py --limit 20          # a cheap first look
    python eval/normalise_price.py --arms synonym

Needs a key in `.env` for the first run; after that the answers are on disk and
every re-run is free and identical. `LLM_CACHE_ONLY=1` forces the replay.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import bootstrap
import env
import harness
from paraphrase import EXPOSURE, VARIANTS
from robustness import _run_arm

ARMS = {
    "original": None,
    "light": VARIANTS["light"],
    "synonym": EXPOSURE["synonym"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default="original,synonym")
    parser.add_argument("--limit", type=int, default=0, help="first N sessions only")
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="override a Config field on the treated arm only, e.g. --set llm_max_terms=1",
    )
    parser.add_argument("--output", default="results/normalise_price.json")
    args = parser.parse_args()

    env.load()
    print(env.describe())

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    if args.limit:
        samples = samples[: args.limit]

    off = Agent(harness.require_catalog(), DEFAULT.ablate(use_llm_normalise=False))
    # Same catalog object, so the second agent costs no index build and the two
    # differ in exactly one config field.
    from robustness import _overrides

    tuned = _overrides(args.set)
    on = Agent.__new__(Agent)
    on.config = DEFAULT.ablate(use_llm_normalise=True, **tuned)
    if tuned:
        print(f"treated arm overrides: {tuned}")
    on.catalog = off.catalog
    on._last = {}
    from src.pipeline import Pipeline

    on.pipeline = Pipeline(off.catalog, on.config)

    rows = []
    for name in args.arms.split(","):
        words = ARMS[name]
        base = _run_arm(off, samples, index, words)

        on.pipeline.normalizer.log.clear()
        on.pipeline.normalizer._seen.clear()
        started = time.perf_counter()
        treated = _run_arm(on, samples, index, words)
        wall = time.perf_counter() - started

        paired = bootstrap.paired_delta(base["sessions"], treated["sessions"])[
            "recommended_technical_score"
        ]
        usage = on.pipeline.llm.usage
        rows.append(
            {
                "arm": name,
                "off": harness.summarize(base),
                "on": harness.summarize(treated),
                "paired": paired,
                "translations": len(on.pipeline.normalizer.log),
                "wall_seconds": round(wall, 1),
                "examples": [
                    {"aisle": a, "said": s, "read_as": t}
                    for a, s, t in on.pipeline.normalizer.log[:12]
                ],
                # Usage is per session by contract, so this is the last
                # session's counter, not the run's. The run-level bill is the
                # call count times the probe's measured prompt size.
                "last_session_usage": usage.read(),
            }
        )

    header = f"{'arm':<10}{'off':>9}{'on':>9}{'delta':>9}{'95% CI':>20}{'sig':>5}{'terms':>7}{'secs':>8}"
    print()
    print(f"n={len(samples)} sessions per arm")
    print(header)
    print("-" * len(header))
    for row in rows:
        paired = row["paired"]
        mark = "" if paired["lo"] <= 0.0 <= paired["hi"] else "*"
        interval = "[{:+.4f}, {:+.4f}]".format(paired["lo"], paired["hi"])
        print(
            f"{row['arm']:<10}{row['off']['recommended_technical_score']:>9.4f}"
            f"{row['on']['recommended_technical_score']:>9.4f}"
            f"{paired['delta']:>+9.4f}{interval:>20}"
            f"{mark:>5}{row['translations']:>7}{row['wall_seconds']:>8.1f}"
        )
    print()
    print("* = paired 95% CI excludes zero. terms = constraints the model added.")

    for row in rows:
        if not row["examples"]:
            continue
        print(f"\nwhat it read, on `{row['arm']}`")
        for example in row["examples"][:8]:
            said = example["said"]
            print(f"  {example['aisle'][:28]:<30}{said[:60]}")
            print(f"  {'':<30}-> {', '.join(example['read_as'])}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
