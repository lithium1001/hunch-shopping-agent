"""Record every LLM response the public set produces, so the entry replays offline.

The claim this script exists to make true: *the LLM path is reproducible*. Run
once with a key, and every response is written to `submission/cache/llm/` keyed
on the exact request. From then on the same run makes no network call, produces
the same text, and can be checked by anybody who has the repo and no key at all.

That is the difference between "we have a fallback" and a submission a grader
can verify. `submission_rules.md` asks entrants to say whether their system needs
network access and to describe the offline fallback if there is one; ours is the
same system with the cache in front of it, and the deterministic explanation
underneath for anything the cache does not hold.

    python eval/record.py                 # 200 public sessions, all five wordings off
    python eval/record.py --arms original,synonym
    python eval/record.py --limit 20      # a smaller recording

Reports what it spent: calls, tokens, wall clock, and how much of the run was
already on disk. Re-running it is nearly free and is the check that the recording
is complete -- a second pass that reports 0 live calls is a cache that covers the
whole set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import env
import harness
from paraphrase import EXPOSURE, VARIANTS
from robustness import _run_arm

ARMS = {
    "original": None,
    "light": VARIANTS["light"],
    "plain": VARIANTS.get("plain"),
    "surface": EXPOSURE["surface"],
    "synonym": EXPOSURE["synonym"],
}


class Tally:
    """Adds up what `Usage` reports per session, since the contract resets it."""

    def __init__(self) -> None:
        self.prompt = self.completion = self.calls = self.cached = 0
        self.seconds = 0.0

    def absorb(self, usage) -> None:
        self.prompt += usage.prompt_tokens
        self.completion += usage.completion_tokens
        self.calls += usage.calls
        self.cached += usage.cached
        self.seconds += usage.seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default="original")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="results/record.json")
    args = parser.parse_args()

    env.load()
    print(env.describe())

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    if args.limit:
        samples = samples[: args.limit]

    agent = Agent(harness.require_catalog(), DEFAULT)
    # The tally has to be collected per session, because `usage` is a per-session
    # counter by contract and `reset` clears it. Wrapping reset is the least
    # invasive way to read it without the submission knowing this script exists.
    tally = Tally()
    original_reset = agent.reset
    seen = {"first": True}

    def reset(session_id, profile):
        if not seen["first"]:
            tally.absorb(agent.pipeline.llm.usage)
        seen["first"] = False
        original_reset(session_id, profile)

    agent.reset = reset

    rows = []
    for name in args.arms.split(","):
        words = ARMS[name]
        started = time.perf_counter()
        result = _run_arm(agent, samples, index, words)
        tally.absorb(agent.pipeline.llm.usage)  # the last session
        wall = time.perf_counter() - started
        rows.append(
            {
                "arm": name,
                "sessions": len(samples),
                "technical_score": result["recommended_technical_score"],
                "calls": tally.calls,
                "from_cache": tally.cached,
                "prompt_tokens": tally.prompt,
                "completion_tokens": tally.completion,
                "llm_seconds": round(tally.seconds, 1),
                "wall_seconds": round(wall, 1),
            }
        )
        print(
            f"{name:<10} score={result['recommended_technical_score']:.6f} "
            f"calls={tally.calls} cached={tally.cached} "
            f"tokens={tally.prompt}+{tally.completion} "
            f"llm={tally.seconds:.0f}s wall={wall:.0f}s"
        )
        tally = Tally()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    cache = Path(__file__).resolve().parents[1] / "submission" / "cache" / "llm"
    files = len(list(cache.rglob("*.json"))) if cache.exists() else 0
    print(f"\ncache now holds {files} recorded responses")
    print(f"wrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
