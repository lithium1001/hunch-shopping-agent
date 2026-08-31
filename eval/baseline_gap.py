"""Price this submission against a *minimally patched* official baseline.

The honest question is not "how far are we above the weak baseline": the weak
baseline never asks a question and never remembers a turn, so that gap flatters
us. The question is: how much of our lead survives once the baseline is given
the two behaviours any competent entry would add?

Two patches, applied to the official `starter.Agent` by subclassing (the kit
under `official_starter_kit/` is never modified):

    +ask        one line   -- emit ask_attribute="other" instead of None
    +accumulate three lines -- search the concatenated history, not the last turn

Whatever is left between "+ask +accumulate" and `full` is what our 656 lines
actually bought, and it is reported with a paired bootstrap rather than as a
point estimate.

    python eval/baseline_gap.py
    python eval/baseline_gap.py --output results/baseline_gap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness


def _starter_class():
    """The official weak baseline, imported from the read-only kit."""
    import sys

    kit = str(harness.KIT)
    if kit not in sys.path:
        sys.path.insert(0, kit)
    from starter.agent import Agent as Starter

    return Starter


def _patched_classes(Starter):
    class Ask(Starter):
        """Starter with exactly one line changed."""

        def respond(self, session_id, user_message, turn, top_k):
            response = Starter.respond(self, session_id, user_message, turn, top_k)
            response["ask_attribute"] = "other"
            return response

    class AskAccumulate(Ask):
        """Ask, plus the only state the baseline lacks: what was said before."""

        def reset(self, session_id, user_profile):
            Starter.reset(self, session_id, user_profile)
            self._history.setdefault(session_id, []).clear()

        def respond(self, session_id, user_message, turn, top_k):
            said = self._history.setdefault(session_id, [])
            said.append(user_message)
            return Ask.respond(self, session_id, " ".join(said), turn, top_k)

    return Ask, AskAccumulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/baseline_gap.json")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline

    index = harness.load_index()
    samples = harness.load_public_set()
    catalog_path = harness.require_catalog()

    Starter = _starter_class()
    Ask, AskAccumulate = _patched_classes(Starter)

    # One FTS5 build, shared by all three baseline arms.
    template = Starter(catalog_path)

    def baseline_arm(cls):
        agent = cls.__new__(cls)
        agent.catalog_path = template.catalog_path
        agent.connection = template.connection
        agent._sessions = set()
        agent._history = {}
        return agent

    # One catalog build, shared by both of ours.
    mine = Agent(catalog_path)

    def our_arm(**changes):
        config = DEFAULT.ablate(**changes)
        agent = Agent.__new__(Agent)
        agent.config = config
        agent.catalog = mine.catalog
        agent.pipeline = Pipeline(mine.catalog, config)
        # Every attribute the constructor sets has to be set here too. `_last`
        # arrived with the crash fallback in v5 and this line did not, which
        # made the whole script raise on the first reset -- a hand-built Agent
        # is only cheap while it stays a faithful copy.
        agent._last = {}
        return agent

    # Every Config switch off at once: what the code is worth with no tuning.
    ALL_OFF = dict(
        w_phrase=0.0,
        w_prior=0.0,
        use_category_filter=False,
        use_profile_tags=False,
        override_keeps_category=False,
        ask_strategy="none",
    )

    arms = [
        ("starter", baseline_arm(Starter), "official weak baseline, as shipped"),
        ("+ask", baseline_arm(Ask), "one line: ask_attribute='other'"),
        ("+ask+accum", baseline_arm(AskAccumulate), "three more lines: keep the history"),
        ("ours (knobs off)", our_arm(**ALL_OFF), "our code, every Config switch off"),
        ("ours (full)", our_arm(), "the submission"),
    ]

    rows = []
    sessions_by_arm = {}
    for name, agent, note in arms:
        result = harness.score(agent, samples, index)
        sessions_by_arm[name] = result["sessions"]
        rows.append(
            {
                "arm": name,
                "note": note,
                "technical_score": result["recommended_technical_score"],
                "hit_rate_at_10": result["hit_rate_at_10"],
                "mrr": result["mrr"],
                "mttc": result["mttc"],
            }
        )

    # The number that matters: full vs the four-line baseline, paired on the
    # same 200 sessions. A point-estimate gap of this size would otherwise be
    # indistinguishable from the +/-0.0268 noise floor.
    paired = bootstrap.paired_delta(
        sessions_by_arm["+ask+accum"], sessions_by_arm["ours (full)"]
    )["recommended_technical_score"]

    header = f"{'arm':<18}{'score':>9}{'HR@10':>8}{'MRR':>8}{'MTTC':>7}   note"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['arm']:<18}{row['technical_score']:>9.4f}{row['hit_rate_at_10']:>8.3f}"
            f"{row['mrr']:>8.4f}{row['mttc']:>7.2f}   {row['note']}"
        )

    print(
        f"\npaired  ours(full) - (+ask+accum) = {paired['delta']:+.4f}"
        f"  CI[{paired['lo']:+.4f}, {paired['hi']:+.4f}]"
        f"  p(ours higher) = {paired['p_variant_higher']:.3f}"
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"arms": rows, "paired_full_vs_patched": paired}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
