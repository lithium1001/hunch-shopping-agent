"""Does the simulated customer ever say the same requirement twice?

Written to check a claim this project had started relying on -- "the customer
never repeats itself, so every past turn carries unique evidence" -- which was
read off `customer_reply`'s `disclosed` set and is only true of the path that
set guards. Two other paths write customer text and neither consults it:

    initial_message   the `intent_override` opening speaks `old_value`
                      (= soft_preferences[-1]) and does **not** add it to
                      `disclosed`, so the same requirement can be disclosed
                      again later as if it were new
    the override turn the evaluator's own loop sends `override.message`, which
                      contains `new_value` (= hard_constraints[0]); it adds that
                      to `disclosed` only at that moment, so anything already
                      disclosed earlier is repeated by that line

So this replays the real agent through the real evaluator with the two text
producers wrapped, records every requirement each session actually hears, and
counts the repeats instead of arguing about them.

    python eval/repetition_probe.py
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import harness

official = harness.official


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/repetition.json")
    args = parser.parse_args()

    from agent import Agent

    index = harness.load_index()
    samples = harness.load_public_set()
    agent = Agent(harness.require_catalog())

    # session -> list of (source, value) in the order the customer said them.
    said: dict = collections.defaultdict(list)
    current = {"sample": None}

    original_initial = official.initial_message
    original_reply = official.customer_reply

    def initial_message(sample, category, disclosed):
        current["sample"] = str(sample["sample_id"])
        text = original_initial(sample, category, disclosed)
        card = sample["intent_card"]
        values = [
            *[str(v) for v in card.get("hard_constraints", [])],
            *[str(v) for v in card.get("soft_preferences", [])],
        ]
        # Record by membership rather than by parsing: the opening is a template
        # around a requirement, and what matters is which requirement it carried.
        for value in values:
            if value and value in text:
                said[current["sample"]].append(("opening", value))
        return text

    def customer_reply(sample, ask_attribute, disclosed, boundary_used):
        before = set(disclosed)
        text, boundary_used = original_reply(sample, ask_attribute, disclosed, boundary_used)
        for value in sorted(set(disclosed) - before):
            said[current["sample"]].append(("reply", value))
        return text, boundary_used

    official.initial_message = initial_message
    official.customer_reply = customer_reply
    try:
        result = harness.score(agent, samples, index)
    finally:
        official.initial_message = original_initial
        official.customer_reply = original_reply

    # The override line is sent by the evaluator loop itself, not by either
    # function above, so it is reconstructed from the materialised behaviour.
    _, _, products = harness.load_index()
    scenario = {str(s["sample_id"]): str(s["scenario_type"]) for s in samples}
    turns = {str(s["sample_id"]): 0 for s in samples}
    for session in result["sessions"]:
        turns[str(session["sample_id"])] = session["first_hit_turn"] or 10
    for sample in samples:
        sid = str(sample["sample_id"])
        if scenario[sid] != "intent_override":
            continue
        _, behavior = official.materialize_hidden_fields(sample, products)
        override = behavior.get("override") or {}
        if override and turns[sid] >= int(override.get("turn", 3)):
            said[sid].append(("override", str(override.get("new_value", ""))))

    rows = []
    for sid, entries in said.items():
        counts = collections.Counter(value for _, value in entries if value)
        repeats = {value: n for value, n in counts.items() if n > 1}
        if repeats:
            rows.append(
                {
                    "sample_id": sid,
                    "scenario": scenario.get(sid, "?"),
                    "repeated": repeats,
                    "sequence": [f"{source}:{value[:40]}" for source, value in entries],
                }
            )

    by_scenario = collections.Counter(r["scenario"] for r in rows)
    totals = collections.Counter(scenario.values())
    print(f"{'scenario':<18}{'sessions':>10}{'with a repeat':>16}{'share':>8}")
    print("-" * 52)
    for name in sorted(totals):
        n = by_scenario.get(name, 0)
        print(f"{name:<18}{totals[name]:>10}{n:>16}{n / totals[name]:>8.1%}")
    print("-" * 52)
    print(f"{'ALL':<18}{len(samples):>10}{len(rows):>16}{len(rows) / len(samples):>8.1%}")

    if rows:
        print("\nfirst few, as the customer actually said them")
        for row in rows[:5]:
            print(f"\n  {row['sample_id']} ({row['scenario']})")
            for step in row["sequence"]:
                print(f"    {step}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
