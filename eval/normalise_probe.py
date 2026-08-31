"""How often would the normaliser call, and what would it cost? No key required.

Written before the first paid run, because "low token cost" is an Innovation
Direction and a claim, and a claim about cost that is measured after the bill
arrives is not a design property. The stub answers `None` to everything, so the
ranking is untouched and what comes out is purely the shape of the gate: how
many turns get through it, how many distinct questions those turns ask, and how
big each prompt is.

The distinct-question count is the one that matters for the bill. Prompts are
keyed on (aisle, sentence) and cached on disk, so 200 sessions asking the same
aisle the same thing is one call, not two hundred -- and the private set, which
runs the same `intent_card()` code over different products, should collapse in
the same way.

    python eval/normalise_probe.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import harness
from paraphrase import EXPOSURE, VARIANTS
from robustness import _run_arm


class CountingLLM:
    """An endpoint that is always reachable and always has nothing to say.

    `can_answer` is True so the gate opens and the prompt is actually built --
    that is the thing being measured -- and `complete` returns None, which is
    the same answer a missing key gives, so the ranking that comes out is the
    deterministic one and the arm scores exactly what it scores without this.
    """

    def __init__(self) -> None:
        self.prompts: list = []

    def can_answer(self) -> bool:
        return True

    def start_session(self) -> None:
        return None

    def complete(self, messages, max_tokens=96, temperature=0.0):
        self.prompts.append(messages)
        return None

    class usage:  # noqa: N801 -- stands in for llm.Usage on the response path
        @staticmethod
        def read() -> dict:
            return {"prompt_tokens": 0, "completion_tokens": 0}


def _words(messages) -> int:
    """Rough prompt size. Words, not tokens -- multiply by ~1.3 for the bill."""
    return sum(len(str(m.get("content") or "").split()) for m in messages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/normalise_probe.json")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT

    index = harness.load_index()
    samples = harness.load_public_set()
    arms = {
        "original": None,
        "light": VARIANTS["light"],
        "surface": EXPOSURE["surface"],
        "synonym": EXPOSURE["synonym"],
    }

    agent = Agent(harness.require_catalog(), DEFAULT.ablate(use_llm_normalise=True))
    rows = []
    for name, words in arms.items():
        stub = CountingLLM()
        agent.pipeline.llm = stub
        agent.pipeline.normalizer.llm = stub
        agent.pipeline.normalizer._seen.clear()
        result = _run_arm(agent, samples, index, words)
        # Deduplicated the way the disk cache deduplicates: identical prompts
        # are one paid call however many sessions ask them.
        distinct = {json.dumps(p, sort_keys=True) for p in stub.prompts}
        sizes = [_words(p) for p in stub.prompts]
        rows.append(
            {
                "arm": name,
                "technical_score": result["recommended_technical_score"],
                "gated_turns": len(stub.prompts),
                "distinct_prompts": len(distinct),
                "avg_prompt_words": round(sum(sizes) / max(len(sizes), 1), 1),
                "sessions": len(samples),
            }
        )

    header = (
        f"{'arm':<10}{'score':>9}{'gated':>8}{'distinct':>10}"
        f"{'words/call':>12}{'per session':>13}"
    )
    print(f"stubbed endpoint -- no call is made, so the scores must be unchanged")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['arm']:<10}{row['technical_score']:>9.4f}{row['gated_turns']:>8}"
            f"{row['distinct_prompts']:>10}{row['avg_prompt_words']:>12.1f}"
            f"{row['gated_turns'] / row['sessions']:>13.2f}"
        )
    print()
    print("distinct = what the disk cache would actually pay for.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
