"""Proof that our eval bridge scores identically to the official runner.

We do not run `python -m evaluator.local_evaluator` during development, because
that would mean overwriting the organizer's `starter/agent.py` on every
iteration. Instead we call the official `evaluate()` directly. That is only
legitimate if the two paths agree, so we check, rather than assume:

    take the organizer's own weak BM25 starter, run it through OUR bridge, and
    require the result to match `docs/baseline_results.json` exactly.

If this passes, every number our tooling reports is a number the official runner
would have produced.

    python eval/conformance.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import harness

FIELDS = ("sample_count", "hit_rate_at_10", "mrr", "mttc", "efficiency")


def main() -> int:
    published = json.loads(
        (harness.KIT / "docs" / "baseline_results.json").read_text(encoding="utf-8")
    )

    # The organizer's untouched weak starter.
    from starter.agent import Agent as WeakAgent

    index = harness.load_index()
    samples = harness.load_public_set()
    result = harness.score(WeakAgent(harness.require_catalog()), samples, index)

    ok = True
    print(f"{'metric':<18}{'ours':>12}{'published':>12}")
    for field in FIELDS:
        ours, theirs = result[field], published[field]
        match = abs(float(ours) - float(theirs)) < 1e-9
        ok &= match
        print(f"{field:<18}{ours:>12}{theirs:>12}  {'ok' if match else 'MISMATCH'}")

    ours = result["recommended_technical_score"]
    theirs = published["technical_score"]
    match = abs(ours - theirs) < 1e-9
    ok &= match
    print(f"{'technical_score':<18}{ours:>12}{theirs:>12}  {'ok' if match else 'MISMATCH'}")

    print(
        "\nCONFORMANT: our bridge reproduces the published baseline exactly."
        if ok
        else "\nDIVERGENT: do not trust local numbers until this is resolved."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    raise SystemExit(main())
