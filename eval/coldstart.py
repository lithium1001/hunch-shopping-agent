"""Does the aisle question earn its keep when the aisle is genuinely unknown?

The 200 public sessions never answer this. Their opening message is
`"I'm looking for {coarse_category}, ..."`, so the aisle is handed over in the
first sentence and parses 200/200 on turn one. Every question we ask is
therefore asked from inside the right aisle already, and `ask_strategy="value"`
-- whose first move is to ask *which* aisle -- is indistinguishable from the
shipped `"other"` there. That is not evidence the aisle question is useless; it
is evidence the public set cannot see it.

A person opening a shopping app does not name a catalog category. They say
"something warm for hiking" or "a gift for my dad". So this builds the set the
public one is missing: the same frozen catalog, the same intent-card
construction, the same deterministic `customer_reply` from turn two onward --
but an opening line that names **no** aisle.

    python eval/coldstart.py                  # build (cached) + score both arms
    python eval/coldstart.py --show 3         # print full dialogues
    python eval/coldstart.py --n 240 --rebuild

Two limits, stated because they bound what the number means:

  the opening lines are written by us, so this measures a condition we invented
  -- exactly like `exposure.py`. The spec says both splits use the same fixed
  scenario mix, so the private 800 almost certainly open with
  `"I'm looking for {category}"` too. This is not a private-set prediction; it
  is the answer to "is the aisle question dead weight, or merely untested?".

  everything the *scorer* touches is the organizer's: the catalog, the intent
  card, `customer_reply`, `normalize_recommendations`, `metric_summary`. Only
  the first user message is ours.
"""

from __future__ import annotations

import argparse
import json
import random
import uuid
from pathlib import Path

import bootstrap
import harness

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "eval" / "data" / "coldstart.jsonl"

official = harness.official

# How a person opens: an occasion, a recipient or a property -- never an aisle.
# The `{}` is filled from the target's own feature text, so the requirement is
# real even though the carrier is vague.
OPENERS = (
    "I need something {} -- no idea what it is called though",
    "looking for a gift, something {}",
    "do you have anything {}?",
    "I want something {}, help me out",
    "shopping for myself, something {}",
    "trying to find something {} if that makes sense",
)


def _leaks(text: str, aisle: str) -> bool:
    """True if the sentence gives the aisle away for free.

    A "cold" set that leaks the category is the public set with extra steps, so
    any opener sharing a content word with the aisle name is redrawn.
    """
    words = {w for w in aisle.lower().replace("&", " ").split() if len(w) > 3}
    lowered = text.lower()
    return any(w in lowered for w in words)


def build(n: int, seed: int = 20260831) -> list[dict]:
    """Sample real targets, one per aisle, and give each a cold opening line."""
    _, categories, products = harness.load_index()
    rng = random.Random(seed)
    pool: dict[str, list[str]] = {}
    for parent_asin, product in products.items():
        aisle = official.coarse_category(categories.get(parent_asin, []))
        if not aisle or aisle == "clothing item":
            continue
        title = str(product.get("title") or "").strip()
        features = [f for f in (product.get("features") or []) if 8 <= len(str(f)) <= 90]
        if len(features) >= 3 and 15 < len(title) < 110:
            pool.setdefault(aisle, []).append(parent_asin)

    # One target per aisle, so no single corner of the catalog dominates.
    aisles = sorted(a for a, members in pool.items() if len(members) >= 30)
    rng.shuffle(aisles)
    samples: list[dict] = []
    for aisle in aisles:
        if len(samples) >= n:
            break
        parent_asin = rng.choice(pool[aisle])
        product = products[parent_asin]
        features = [str(f) for f in (product.get("features") or []) if 8 <= len(str(f)) <= 90]
        hook = next(
            (
                text
                for text in (f.strip().rstrip(".").lower() for f in features)
                if 10 <= len(text) <= 55 and not _leaks(text, aisle)
            ),
            None,
        )
        if hook is None:
            continue
        opening = rng.choice(OPENERS).format(hook)
        if _leaks(opening, aisle):
            continue
        samples.append(
            {
                "sample_id": "cold_{:04d}".format(len(samples) + 1),
                "scenario_type": "browsing",
                "aisle": aisle,
                "opening": opening,
                "ground_truth": {"parent_asin": parent_asin},
                "user_profile": {
                    "preference_tags": [],
                    "purchase_frequency": "unknown",
                    "rating_style": "unknown",
                    "summary": "No prior history.",
                },
            }
        )
    return samples


def load(n: int, rebuild: bool = False) -> list[dict]:
    if CACHE.exists() and not rebuild:
        rows = [
            json.loads(line)
            for line in CACHE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) >= n:
            return rows[:n]
    rows = build(n)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def run(agent, samples: list[dict], index, show: int = 0) -> dict:
    """Score one arm. From turn two the customer is the organizer's own policy."""
    catalog_ids, _, products = index
    sessions = []
    for position, sample in enumerate(samples):
        session_id = "cold_" + uuid.uuid4().hex
        agent.reset(session_id, sample["user_profile"])
        target = str(sample["ground_truth"]["parent_asin"])
        card, behavior = official.materialize_hidden_fields(sample, products)
        effective = {**sample, "intent_card": card, "behavior": behavior}
        disclosed: set[str] = set()
        boundary_used = False
        user_message = sample["opening"]  # the one substitution
        hit_turn = best_rank = None
        transcript = []
        for turn in range(1, official.MAX_TURNS + 1):
            try:
                response = agent.respond(session_id, user_message, turn, 10)
            except Exception:
                response = {"message": "", "ask_attribute": None, "recommendations": []}
            ranked = official.normalize_recommendations(response.get("recommendations"), catalog_ids)
            transcript.append(
                (user_message, response.get("ask_attribute"), response.get("message", ""), len(ranked))
            )
            if target in ranked:
                best_rank, hit_turn = ranked.index(target) + 1, turn
                break
            if turn == official.MAX_TURNS:
                break
            user_message, boundary_used = official.customer_reply(
                effective, response.get("ask_attribute"), disclosed, boundary_used
            )
        sessions.append(
            {
                "sample_id": sample["sample_id"],
                "scenario_type": "browsing",
                "hit": hit_turn is not None,
                "first_hit_turn": hit_turn,
                "best_rank": best_rank,
                "reciprocal_rank": 0.0 if best_rank is None else 1.0 / best_rank,
            }
        )
        if position < show:
            print("\n--- {}  aisle={}".format(sample["sample_id"], sample["aisle"]))
            print("    target: {}".format(str(products[target].get("title"))[:70]))
            for turn, (said, ask, message, shown) in enumerate(transcript, 1):
                print("    T{} customer: {}".format(turn, said))
                print("       agent[{}] shown={}: {}".format(ask, shown, message[:150]))
            print(
                "    => {}".format(
                    "rank {} turn {}".format(best_rank, hit_turn) if hit_turn else "MISS"
                )
            )

    overall = official.metric_summary(sessions)
    efficiency = max(0.0, min(1.0, (11.0 - float(overall["mttc"])) / 10.0))
    return {
        **overall,
        "efficiency": round(efficiency, 6),
        "recommended_technical_score": round(
            0.50 * overall["hit_rate_at_10"] + 0.30 * overall["mrr"] + 0.20 * efficiency, 6
        ),
        "sessions": sessions,
    }


def arms_over(base, ablate):
    """Both arms sharing one built index -- a second build costs ~17s per string."""
    from src.pipeline import Pipeline

    value_config = ablate(ask_strategy="value")
    twin = type(base).__new__(type(base))
    twin.config = value_config
    twin.catalog = base.catalog
    twin.pipeline = Pipeline(base.catalog, value_config)
    twin._last = {}
    return {"other (shipped)": base, "value (asks the aisle)": twin}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=180)
    parser.add_argument("--show", type=int, default=0, help="print this many dialogues")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    from agent import Agent
    from src.config import DEFAULT

    samples = load(args.n, args.rebuild)
    index = harness.load_index()
    print(
        "cold-start set: {} sessions, {} distinct aisles".format(
            len(samples), len({s["aisle"] for s in samples})
        )
    )
    print("opening lines name no catalog aisle; from turn 2 the customer is the organizer's\n")

    base = Agent(harness.require_catalog())
    arms = arms_over(base, DEFAULT.ablate)

    results = {}
    header = "{:<26}{:>8}{:>9}{:>8}{:>9}".format("arm", "HR", "MRR", "MTTC", "score")
    print(header)
    print("-" * len(header))
    for name, agent in arms.items():
        result = run(agent, samples, index, show=args.show)
        results[name] = result
        print(
            "{:<26}{:>8.4f}{:>9.4f}{:>8.3f}{:>9.4f}".format(
                name,
                result["hit_rate_at_10"],
                result["mrr"],
                result["mttc"],
                result["recommended_technical_score"],
            )
        )

    names = list(results)
    table = bootstrap.paired_delta(results[names[0]]["sessions"], results[names[1]]["sessions"])
    print("\npaired bootstrap, {} minus {}:".format(names[1], names[0]))
    for metric, row in table.items():
        crosses = "" if (row["lo"] > 0 or row["hi"] < 0) else "   (crosses 0)"
        print(
            "  {:<28} {:+.4f}  CI[{:+.4f}, {:+.4f}]{}".format(
                metric, row["delta"], row["lo"], row["hi"], crosses
            )
        )

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                {
                    "arms": {
                        k: {m: v for m, v in r.items() if m != "sessions"}
                        for k, r in results.items()
                    },
                    "paired_delta": table,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("\nwrote {}".format(args.output))


if __name__ == "__main__":
    main()
