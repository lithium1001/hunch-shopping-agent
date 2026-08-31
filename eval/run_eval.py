"""Score the submission agent on the 200 public sessions.

    python eval/run_eval.py
    python eval/run_eval.py --output results/v1.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import harness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/latest.json")
    args = parser.parse_args()

    from agent import Agent

    started = time.perf_counter()
    index = harness.load_index()
    samples = harness.load_public_set()
    agent = Agent(harness.require_catalog())
    build_seconds = time.perf_counter() - started

    started = time.perf_counter()
    result = harness.score(agent, samples, index)
    eval_seconds = time.perf_counter() - started

    result["timing_seconds"] = {
        "index_build": round(build_seconds, 2),
        "evaluation": round(eval_seconds, 2),
        "per_session_ms": round(eval_seconds * 1000 / max(len(samples), 1), 2),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(harness.summarize(result), indent=2))
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
