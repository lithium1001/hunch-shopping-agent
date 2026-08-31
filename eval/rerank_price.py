"""Price the optional reranking layer in both conditions, in the live pipeline.

`rerank_experiment.py` replayed a recording: it froze the turn that scored and
asked what a cross-encoder would have done with the ten products already on the
screen. That isolates the ordering question, which is what it was for, but it
cannot answer the one that decides whether the layer ships -- reordering turn 2
changes what the shopper is shown, which changes what they say on turn 3, which
changes everything downstream. This runs the real agent with `use_rerank` on and
off and diffs the sessions.

Two conditions, because the whole point of this layer is that it only has a job
in one of them:

    original   the simulator's own sentences, where the phrase channel already
               owns the answer and the model can only get in the way
    synonym    the requirement said in other words, where the phrase channel
               goes dark -- the condition `eval/exposure.py` was built to expose

Reported on all 200 and on the 60-session holdout separately, because the blend
weight was chosen on the training half of the replay and only the holdout number
is free of that.

    "D:/Python/Python39/python" eval/rerank_price.py

Must run on 3.9, the interpreter that has torch. On any other one the layer
fails open and every delta would read +0.0000 -- which is why this refuses to
run rather than printing zeros.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import bootstrap
import harness
import splits
from paraphrase import EXPOSURE
from robustness import _run_arm

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(RESULTS / "rerank_price.json"))
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline
    from src.rerank import Reranker

    index = harness.load_index()
    samples = harness.load_public_set()
    _, holdout_ids = splits.split_ids(samples)

    off = Agent(harness.require_catalog())
    on_config = DEFAULT.ablate(use_rerank=True)
    try:
        Reranker(off.catalog, on_config)._load()
    except Exception as exc:
        raise SystemExit(
            f"no local cross-encoder here ({type(exc).__name__}: {exc}).\n"
            "Run this on 3.9: \"D:/Python/Python39/python\" eval/rerank_price.py"
        )

    # Same index, two configs -- every attribute the constructor sets has to be
    # set here too, because a half-built Agent raises inside the evaluator and a
    # raise is scored as a miss rather than as a crash.
    on = Agent.__new__(Agent)
    on.config = on_config
    on.catalog = off.catalog
    on.pipeline = Pipeline(off.catalog, on_config)
    on._last = {}

    conditions = {"original": None, "synonym": EXPOSURE["synonym"]}
    rows = {}
    print(f"{'condition':<10}{'layer':>8}{'score':>9}{'HR@10':>8}{'MRR':>8}"
          f"{'MTTC':>7}{'seconds':>9}")
    print("-" * 59)
    for condition, words in conditions.items():
        rows[condition] = {}
        for label, agent in (("off", off), ("on", on)):
            started = time.perf_counter()
            result = _run_arm(agent, samples, index, words)
            rows[condition][label] = result
            print(f"{condition:<10}{label:>8}"
                  f"{result['recommended_technical_score']:>9.4f}"
                  f"{result['hit_rate_at_10']:>8.3f}{result['mrr']:>8.4f}"
                  f"{result['mttc']:>7.2f}{time.perf_counter() - started:>9.1f}")

    print("\npaired delta (on - off), same sessions, same wording")
    print(f"{'condition':<10}{'set':>9}{'delta':>9}{'CI':>22}{'p':>8}")
    print("-" * 58)
    payload = {}
    for condition, pair in rows.items():
        payload[condition] = {}
        for scope, keep in (("all 200", None), ("holdout 60", holdout_ids)):
            base = pair["off"]["sessions"]
            var = pair["on"]["sessions"]
            if keep is not None:
                base = splits.select(base, keep)
                var = splits.select(var, keep)
            delta = bootstrap.paired_delta(base, var)["recommended_technical_score"]
            payload[condition][scope] = delta
            print(f"{condition:<10}{scope:>9}{delta['delta']:>+9.4f}"
                  f"   CI[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"
                  f"{delta['p_variant_higher']:>8.3f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "alpha": on_config.rerank_alpha,
                "model": on_config.rerank_model,
                "arms": {
                    condition: {k: harness.summarize(v) for k, v in pair.items()}
                    for condition, pair in rows.items()
                },
                "paired": payload,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {output}")
    print(
        "\nA CI that crosses zero is not evidence, in either direction -- the "
        "noise floor\non this set is +-0.0268 and both of these deltas are "
        "measured against it."
    )


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
