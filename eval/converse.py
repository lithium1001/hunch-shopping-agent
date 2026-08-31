"""Talk to the agent -- with the simulator's sentences, or with your own.

Two customers, one agent. That contrast is the point of this script and of the
walkthrough it is meant to feed:

    --official   replays a public session through the real evaluator loop, so
                 what you see is exactly what produced the score
    --script     runs sentences you wrote, which no benchmark contains
    (no flag)    reads sentences from stdin, one turn at a time

The interesting difference is visible on the first turn. The simulator's opening
line is generated from the target's own `categories` field, so the aisle parses
200 times out of 200 and the agent goes straight to draining requirements. A
person types "I need a warm jacket for hiking" -- which names no catalog
category -- so the aisle is unknown, the search is running over all 50,000
products, and the value estimator asks for the aisle instead, offering the three
it can see the evidence leaning towards.

Both behaviours come out of the same estimator with no branch on "is this a
benchmark". That is why `ask=value` scores +0.0000 on the public set and still
changes what happens the moment a real sentence arrives.

    python eval/converse.py --official public_0002
    python eval/converse.py --script demo
    python eval/converse.py --strategy other --script demo    # the shipped default
    echo "I need hiking boots" | python eval/converse.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import env
import harness

official = harness.official

# Sentences a person would type. Nothing here names a catalog category, which is
# the whole reason they are useful: every one of them lands on the branch the
# public set never reaches.
SCRIPTS = {
    "demo": [
        "I need a warm jacket for hiking in winter, nothing too bulky",
        "down jackets and parkas please",
        "something waterproof would be great",
    ],
    "gift": [
        "looking for a gift for my dad, he wears a lot of plaid shirts",
        "casual button-down shirts",
        "he is a big guy, XXL",
    ],
    "vague": [
        "hi! can you help me find some comfy sneakers for standing all day at work?",
        "fashion sneakers",
        "my feet get really hot so breathable please",
    ],
}


def _state_line(agent, session_id: str) -> str:
    state = agent.pipeline.sessions.get(session_id)
    if state is None:
        return ""
    if state.category:
        pool = len(agent.pipeline.retriever.candidate_pool(state.category))
        aisle = f"{state.category} ({pool} products"
        aisle += ", chosen by you)" if state.category_confirmed else ", parsed)"
    else:
        aisle = f"unknown -- searching all {agent.catalog.size:,}"
    return (
        f"      aisle       {aisle}\n"
        f"      requirements {state.constraints or '(none yet)'}"
    )


def _show(agent, session_id: str, turn: int, said: str, response: dict) -> None:
    print(f"\n  you   {said}")
    print(_state_line(agent, session_id))
    print(f"\n  agent {response['message']}")
    print(f"      asking for  {response['ask_attribute']!r}")
    for rank, item in enumerate(response["recommendations"][:3], 1):
        index = agent.catalog.ids.index(item["parent_asin"])
        print(f"      {rank}. {agent.catalog.title[index][:66]}")
    extra = len(response["recommendations"]) - 3
    if extra > 0:
        print(f"      ... and {extra} more")
    usage = response.get("usage") or {}
    if usage.get("prompt_tokens"):
        print(
            f"      tokens so far {usage['prompt_tokens']} prompt / "
            f"{usage['completion_tokens']} completion"
        )


def run_script(agent, lines: list) -> None:
    session_id = "walkthrough"
    agent.reset(session_id, {})
    for turn, said in enumerate(lines, 1):
        _show(agent, session_id, turn, said, agent.respond(session_id, said, turn, 10))


def run_stdin(agent) -> None:
    session_id = "walkthrough"
    agent.reset(session_id, {})
    print("type a message per line, blank line to stop")
    for turn in range(1, 11):
        try:
            said = input("\n> ").strip()
        except EOFError:
            return
        if not said:
            return
        _show(agent, session_id, turn, said, agent.respond(session_id, said, turn, 10))


def run_official(agent, sample_id: str) -> None:
    """One public session, driven by the organizer's own customer policy.

    Uses `initial_message` / `customer_reply` / `materialize_hidden_fields`
    directly rather than a transcript, so the sentences are the ones the scored
    run actually saw -- including the fact that the opening line names the
    aisle, which is the single difference that decides everything below.
    """
    samples = harness.load_public_set()
    _, categories, products = harness.load_index()
    matched = [s for s in samples if str(s["sample_id"]) == sample_id]
    if not matched:
        raise SystemExit(f"no such sample: {sample_id}")
    sample = matched[0]
    card, behavior = official.materialize_hidden_fields(sample, products)
    effective = {**sample, "intent_card": card, "behavior": behavior}
    target = str(sample["ground_truth"]["parent_asin"])
    aisle = official.coarse_category(categories.get(target, []))

    session_id = "official"
    agent.reset(session_id, sample["user_profile"])
    disclosed: set = set()
    boundary_used = False
    override_applied = sample["scenario_type"] != "intent_override"
    said = official.initial_message(effective, aisle, disclosed)

    print(f"  scenario {sample['scenario_type']}   target {target}")
    for turn in range(1, 11):
        response = agent.respond(session_id, said, turn, 10)
        _show(agent, session_id, turn, said, response)
        ranked = official.normalize_recommendations(
            response.get("recommendations"), agent.catalog.ids
        )
        if override_applied and target in ranked:
            print(f"\n  >>> found at rank {ranked.index(target) + 1} on turn {turn}")
            return
        override = (behavior.get("override") or {})
        if not override_applied and turn + 1 == int(override.get("turn", 3)):
            override_applied = True
            if override.get("new_value"):
                disclosed.add(str(override["new_value"]))
            said = str(override.get("message", ""))
        else:
            said, boundary_used = official.customer_reply(
                effective, response.get("ask_attribute"), disclosed, boundary_used
            )
    print("\n  >>> not found in 10 turns")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", metavar="SAMPLE_ID")
    parser.add_argument("--script", choices=sorted(SCRIPTS))
    parser.add_argument(
        "--strategy",
        default="value",
        choices=("value", "other"),
        help="`value` runs the estimator, which asks for the aisle when it is "
        "missing. `other` is the shipped default and behaves identically on "
        "the public set -- run both to see that the difference only ever "
        "appears on a sentence the benchmark does not contain.",
    )
    args = parser.parse_args()

    env.load()
    from agent import Agent
    from src.config import DEFAULT

    agent = Agent(harness.require_catalog(), DEFAULT.ablate(ask_strategy=args.strategy))
    print(f"ask_strategy={args.strategy}  {env.describe()}")

    if args.official:
        run_official(agent, args.official)
    elif args.script:
        run_script(agent, SCRIPTS[args.script])
    else:
        run_stdin(agent)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
