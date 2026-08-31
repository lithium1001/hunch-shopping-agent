"""Dump the missed sessions as readable transcripts, with a root-cause split.

Seven sessions out of 200 miss. Seven is few enough to read individually, and
reading them is the only way to tell whether they are seven separate problems or
one defect wearing seven hats. The output is deliberately plain text: it is
meant to be read start to finish, not grepped.

    python eval/failures.py                 # the misses
    python eval/failures.py --rank-above 3  # also sessions that hit at rank 4+
    python eval/failures.py --sample public_0002
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import trace as tracing


def classify(item: dict) -> str:
    """Coarse root cause for one missed session.

    Ordered most-specific first. These are hypotheses to read against the
    transcript, not verdicts -- the point is to see whether the misses cluster.
    """
    turns = item["turns"]
    scenario = item["scenario_type"]
    ranks = [t["target_rank"] for t in turns if t["target_rank"] is not None]
    gate = item["override_turn"] if scenario == "intent_override" else 1

    if not turns:
        return "no-turns"
    if ranks and all(t["turn"] < gate for t in turns if t["target_rank"] is not None):
        return "gated: ranked correctly only before the override gate opened"
    if item["target"] not in _pool_ids(item):
        return "recall: target never entered any top 10"
    if ranks:
        return f"ranking: best rank {min(ranks)} reached but never top 10 after the gate"
    return "recall: target never entered any top 10"


def _pool_ids(item: dict) -> set[str]:
    ids: set[str] = set()
    for turn in item["turns"]:
        ids.update(turn["recommendations"])
    return ids


def render(item: dict) -> str:
    result = item["result"]
    lines = [
        "=" * 78,
        f"{item['sample_id']}  [{item['scenario_type']}]  "
        f"hit={result['hit']}  first_hit_turn={result['first_hit_turn']}  "
        f"best_rank={result['best_rank']}",
        f"target      {item['target']}  {item['target_title'][:90]}",
    ]
    if item["scenario_type"] == "intent_override":
        lines.append(f"gate        override lands on turn {item['override_turn']}")
    if item["preference_tags"]:
        lines.append(f"profile     {', '.join(item['preference_tags'])}")

    card = item.get("intent_card") or {}
    if card:
        lines.append("intent card (hidden from the agent):")
        for key, value in card.items():
            lines.append(f"    {key:<12} {value}")

    lines.append("-" * 78)
    for turn in item["turns"]:
        rank = turn["target_rank"]
        marker = f"target@{rank}" if rank else "target absent"
        lines.append(f"turn {turn['turn']}  pool={turn['pool_size']}  {marker}")
        lines.append(f"    customer  {turn['user_message']}")
        lines.append(f"    category  {turn['category']}")
        lines.append(f"    slots     {turn['constraints']}")
        lines.append(f"    agent ask {turn['ask_attribute']}  |  {turn['message']}")
        lines.append(f"    top10     {' '.join(turn['recommendations'][:10])}")
    lines.append(f"root cause  {classify(item)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", default="results/traces.json",
                        help="reuse a traces file from probe.py instead of re-running")
    parser.add_argument("--sample", help="render one sample_id regardless of outcome")
    parser.add_argument("--rank-above", type=int, default=0,
                        help="also include hits whose best rank is worse than this")
    parser.add_argument("--output", default="results/failures.txt")
    args = parser.parse_args()

    path = Path(args.traces)
    if path.exists():
        traces = json.loads(path.read_text(encoding="utf-8"))
    else:
        agent, samples, index = tracing.load_agent_and_index()
        _, traces = tracing.run_traced(agent, samples, index)

    if args.sample:
        selected = [t for t in traces if t["sample_id"] == args.sample]
    else:
        selected = [
            t
            for t in traces
            if not t["result"]["hit"]
            or (args.rank_above and (t["result"]["best_rank"] or 99) > args.rank_above)
        ]

    misses = [t for t in traces if not t["result"]["hit"]]
    causes: dict[str, list[str]] = {}
    for item in misses:
        causes.setdefault(classify(item), []).append(item["sample_id"])

    body = "\n\n".join(render(item) for item in selected)
    header_lines = [
        f"{len(misses)} misses out of {len(traces)} sessions; "
        f"rendering {len(selected)} transcripts",
        "",
        "root cause breakdown:",
    ]
    for cause in sorted(causes, key=lambda c: -len(causes[c])):
        header_lines.append(f"  {len(causes[cause]):>3}  {cause}")
        header_lines.append(f"       {', '.join(causes[cause])}")
    header = "\n".join(header_lines)

    print(header)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(header + "\n\n" + body + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
