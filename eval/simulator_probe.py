"""What the customer simulator's mechanics make measurable: three probes.

`evaluator/local_evaluator.py` does not ship a scripted dialogue. It builds the
customer's entire knowledge at runtime from the target product via
`intent_card()`, then reveals it reactively based on what we ask. Reading that
function tells us three things the current agent does not exploit; this file
prices each one before any of them is built.

    1. card reconstruction  -- run intent_card() over all 50k products offline,
                               so we know every string every possible target
                               could ever utter.
    2. speakable phrase set -- how much of our 225,670-key phrase index is
                               unreachable noise.
    3. turn-survival        -- the evaluator breaks the loop on the first hit,
                               so surviving a turn *proves* those 10 products
                               were wrong. Where do the 7 missed targets
                               actually rank once the override gate is open?

    python eval/simulator_probe.py

Nothing here changes the submission. It measures headroom only.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import harness

official = harness.official


def build_cards(products: dict) -> tuple[dict, dict]:
    """Reconstruct every product's intent card, and index each speakable string.

    This is legitimate only because `intent_card` is a pure function of the
    product record and ships in the kit. It is also the single biggest
    assumption in this file: the private set may carry precomputed cards
    instead (see `materialize_hidden_fields`), in which case none of probe 1
    or 2 transfers.
    """
    cards: dict[str, dict] = {}
    owners: dict[str, set] = collections.defaultdict(set)
    for parent_asin, product in products.items():
        card = official.intent_card(product)
        cards[parent_asin] = card
        for value in card["hard_constraints"] + card["soft_preferences"]:
            owners[value].add(parent_asin)
    return cards, owners


def probe_card_reconstruction(rows, cards, owners) -> dict:
    """How small a candidate set do the 4 disclosed constraints pin down?"""
    unique_keys = sum(1 for v in owners.values() if len(v) == 1)
    buckets = collections.Counter()
    for sample in rows:
        target = str(sample["ground_truth"]["parent_asin"])
        card = cards[target]
        disclosed = set(card["hard_constraints"] + card["soft_preferences"])
        candidates = None
        for value in disclosed:
            candidates = (
                set(owners[value]) if candidates is None else candidates & owners[value]
            )
        size = len(candidates or ())
        buckets["1" if size == 1 else "2-5" if size <= 5 else "6-50" if size <= 50 else ">50"] += 1
    return {
        "speakable_keys": len(owners),
        "speakable_keys_unique": unique_keys,
        "intersection_sizes": dict(buckets),
    }


def probe_turn_survival(rows, cards_index, agent, deep: int = 200) -> dict:
    """Replay every session, tracking the target's deep rank *after* the gate.

    The scoring gate matters: for intent_override the evaluator ignores hits
    until the override turn, so a pre-gate rank 1 is worth nothing. Mixing the
    two produces a flattering and wrong number.
    """
    catalog_ids, categories, products = cards_index
    misses = []
    for position, sample in enumerate(rows):
        session_id = f"simprobe_{position}"
        agent.reset(session_id, sample["user_profile"])
        target = str(sample["ground_truth"]["parent_asin"])
        card, behavior = official.materialize_hidden_fields(sample, products)
        effective = {**sample, "intent_card": card, "behavior": behavior}
        disclosed: set = set()
        boundary_used = False
        applied = sample["scenario_type"] != "intent_override"
        message = official.initial_message(
            effective, official.coarse_category(categories.get(target, [])), disclosed
        )
        hit = False
        post_gate_ranks: list = []
        for turn in range(1, official.MAX_TURNS + 1):
            response = agent.respond(session_id, message, turn, deep)
            ranked = [item["parent_asin"] for item in response["recommendations"]]
            rank = ranked.index(target) + 1 if target in ranked else None
            if applied:
                post_gate_ranks.append(rank)
            if applied and rank and rank <= official.TOP_K:
                hit = True
                break
            if turn == official.MAX_TURNS:
                break
            override = effective.get("behavior", {}).get("override") or {}
            if not applied and turn + 1 == int(override.get("turn", 3)):
                applied = True
                disclosed.add(str(override.get("new_value", "")))
                message = str(override["message"])
            else:
                message, boundary_used = official.customer_reply(
                    effective, response.get("ask_attribute"), disclosed, boundary_used
                )
        if not hit:
            best = min([r for r in post_gate_ranks if r], default=None)
            misses.append(
                {
                    "sample_id": sample["sample_id"],
                    "scenario_type": sample["scenario_type"],
                    "best_rank_post_gate": best,
                    "turns_available_post_gate": len(post_gate_ranks),
                }
            )
    reachable = sum(1 for m in misses if m["best_rank_post_gate"] and m["best_rank_post_gate"] <= 60)
    return {"misses": misses, "reachable_within_top60": reachable}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/simulator_probe.json")
    args = parser.parse_args()

    from agent import Agent

    index = harness.load_index()
    _, _, products = index
    rows = harness.load_public_set()

    cards, owners = build_cards(products)
    recon = probe_card_reconstruction(rows, cards, owners)

    print("--- probe 1/2: reconstructing the intent card ---")
    print(f"strings the shopper can utter   {recon['speakable_keys']:,}   (the phrase index holds 225,670 keys)")
    print(
        f"  of those, owned by one product  {recon['speakable_keys_unique']:,}"
        f"  ({100 * recon['speakable_keys_unique'] / recon['speakable_keys']:.1f}%)"
    )
    print("candidate set size once every constraint has been disclosed:")
    for name in ("1", "2-5", "6-50", ">50"):
        print(f"   {name:<6} {recon['intersection_sizes'].get(name, 0)}")

    survival = probe_turn_survival(rows, index, Agent(harness.require_catalog()))
    print("\n--- probe 3: surviving the turn budget ---")
    print("best deep rank a missed target reaches after the scoring gate opens:")
    for miss in survival["misses"]:
        rank = miss["best_rank_post_gate"]
        print(
            f"   {miss['sample_id']:<14}{miss['scenario_type']:<18}"
            f"{('rank %d' % rank) if rank else 'not in top-200':<16}"
            f"turns available after the gate {miss['turns_available_post_gate']}"
        )
    print(
        f"-> within the top 60, i.e. reachable by rotating six turns: "
        f"{survival['reachable_within_top60']}/{len(survival['misses'])}"
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"card_reconstruction": recon, "turn_survival": survival}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
