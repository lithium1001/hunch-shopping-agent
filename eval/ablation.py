"""Price every component by turning it off.

The indexes are built once and shared across arms, so a full sweep costs one
build plus ~3s per arm instead of ~9s per arm.

    python eval/ablation.py
    python eval/ablation.py --output results/ablation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bootstrap
import harness

ARMS: list[tuple[str, dict, str]] = [
    ("full", {}, "all four components"),
    ("-phrase", {"w_phrase": 0.0}, "drop the exact-phrase channel"),
    ("-prior", {"w_prior": 0.0}, "drop the purchase-likelihood prior"),
    ("-bm25", {"w_bm25": 0.0}, "drop lexical BM25"),
    ("-category", {"use_category_filter": False}, "search the whole catalog"),
    ("ask=ladder", {"ask_strategy": "ladder"}, "walk the attribute ladder"),
    ("ask=none", {"ask_strategy": "none"}, "never ask a question"),
    (
        "ask=when_unsure",
        {"ask_strategy": "when_unsure"},
        "retrieval cutoff: stop asking once the list has converged",
    ),
    (
        "ask=value",
        {"ask_strategy": "value"},
        "expected-information-gain argmax instead of the hand-set `other`",
    ),
    ("-profile", {"use_profile_tags": False}, "ignore preference_tags"),
    # --- language understanding ---------------------------------------------
    # Each of these swaps one grounded reader back for the template it replaced.
    # On the simulator's own wording the templates are competitive, which is the
    # point: their price is not visible here at all, only under `robustness.py`.
    (
        "-understanding",
        {
            "constraint_source": "marker",
            "category_source": "regex",
            "override_source": "marker",
        },
        "read the simulator's sentences instead of the catalog",
    ),
    ("-ground_slots", {"constraint_source": "marker"}, "constraints by template only"),
    ("-ground_cat", {"category_source": "regex"}, "category by template only"),
    ("-cue_override", {"override_source": "marker"}, "retraction by literal prefix"),
    ("+both_slots", {"constraint_source": "both"}, "template first, then grounding"),
    ("override=erase", {"override_decay": 0.0}, "wipe every slot on a retraction"),
    (
        "override=erase-cat",
        {"override_decay": 0.0, "override_keeps_category": False},
        "wipe the category too (only reachable while erasing)",
    ),
    ("-fallback", {"lexical_fallback": False}, "no bag-of-words floor under the parsers"),
    ("-routing", {"route_intents": False}, "no exploring/directed track"),
    ("-exclude_shown", {"exclude_shown": False}, "re-offer what the shopper passed on"),
    # Expected to be exactly 0.0 here, and that is the point: the public set
    # detects 30/30 retractions, so the graded exclusion never gets to do its
    # job. eval/exclusion_rescue.py is where it is actually priced.
    ("-exclude_recovery", {"exclude_recovery": 0.0}, "make exclusion permanent again"),
    # Context construction. These three remove history rather than a component,
    # and they are in the table because the innovation direction "dynamic
    # context construction" reads as an instruction to select less -- so the
    # price of selecting less has to be on the record, not asserted. Full ladder
    # and query-token cost in eval/context.py.
    (
        "ctx=slots",
        {"query_strategy": "constraints_only"},
        "retrieve on the extracted slots alone, not the transcript",
    ),
    (
        "ctx=slots+cat",
        {"query_strategy": "constraints+category"},
        "the aisle and the slots -- 64% fewer query tokens",
    ),
    (
        "ctx=recent2",
        {"query_strategy": "recent_k", "query_recent_k": 2},
        "a two-turn window over the transcript",
    ),
    # The lexical channel's real inputs. `-slots_in_bag` removes every extracted
    # constraint from the word bag and reads +0.0000 exactly: the slots were
    # never in BM25 to begin with, they are a phrase-channel signal, and that is
    # what makes `ctx=slots` above an emptying rather than a compression.
    ("-slots_in_bag", {"query_belief_min": 1.1}, "no extracted slots in the BM25 bag"),
    ("+query_tf", {"bm25_query_tf": True}, "let a repeated query term count twice"),
    (
        "+query_tf_belief",
        {"bm25_query_tf": True, "query_weight_scale": 2},
        "and weight the slots by belief, so BM25 hears a retraction",
    ),
    (
        "phrase_in_pool",
        {"phrase_out_of_pool": 0.0},
        "confine the phrase channel to the category pool",
    ),
    ("-defer", {"defer_margin": 0.0}, "always fill all ten slots, however unsure"),
    (
        "-surface_canon",
        {"surface_tokens": ""},
        "match spelled-out units literally (free here, costs on `surface`)",
    ),
    ("defer=top3", {"defer_top_n": 3}, "show three when unsure instead of one"),
    (
        "defer=every_turn",
        {"defer_max_turn": 10},
        "defer for the whole session: the arm where HitRate breaks",
    ),
    (
        "route=prior0.6",
        {"prior_scale_directed": 0.6},
        "the routing hypothesis: back off popularity once the shopper is specific",
    ),
    # The two explanation arms. Both are expected to read exactly +0.0000, and
    # that is what they are for: the spec says the simulator reads
    # `ask_attribute` and "uses this field instead of guessing from prose", so
    # `message` cannot move the score. A line of +0.0000 is the evidence for
    # that sentence; a claim in a README is not. Note they are not redundant --
    # the first removes the LLM's wording and keeps the deterministic
    # explanation, the second removes both and reverts to the fixed prompt.
    ("-llm_message", {"use_llm_message": False}, "deterministic explanation, no model"),
    ("-explain", {"explain_recommendations": False}, "one fixed sentence per attribute"),
    # The optional layers. `rerank` now ships on and self-disables, so its arm
    # removes like every other one; `llm_normalise` still ships off and adds.
    # The adding arm is skipped -- loudly -- where it cannot actually run,
    # because a layer that fails open reports a tidy +0.0000 that is
    # indistinguishable from the layer having no effect. `-rerank` needs no such
    # guard: on an interpreter without torch it is the shipped behaviour, and
    # the +0.0000 it reports is the true answer rather than a masked one.
    ("-rerank", {"use_rerank": False}, "force the pure standard-library ordering"),
    (
        "+llm_normalise",
        {"use_llm_normalise": True},
        "let the model translate ungrounded requirements (needs key or cache)",
    ),
]


def _rerank_available(catalog, config) -> bool:
    """Can the optional layer actually run here?

    Asked before the arm runs rather than discovered during it: the layer fails
    open by design, so an arm scored without the model looks exactly like an arm
    where the model changed nothing. One is a missing dependency and the other
    is a finding, and the table must not blur them.
    """
    from src.rerank import Reranker

    try:
        Reranker(catalog, config)._load()
        return True
    except Exception:
        return False


def _llm_available(config) -> bool:
    """Can the LLM layers produce anything here -- a key, or a recorded answer?

    Asked for the same reason `_rerank_available` is: these layers fail open, so
    an arm run without an endpoint scores identically to an arm where the model
    had no effect, and the table must not print one while meaning the other.
    """
    from src.llm import LLMClient

    try:
        return LLMClient(config).can_answer()
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/ablation.json")
    parser.add_argument(
        "--set",
        action="append",
        metavar="FIELD=VALUE",
        help="hold a Config field at a different value for every arm, so the "
             "whole table can be re-read at another operating point",
    )
    args = parser.parse_args()

    from robustness import _overrides

    from src.catalog import Catalog
    from src.config import DEFAULT

    base_overrides = _overrides(args.set or [])
    if base_overrides:
        print("operating point:", base_overrides)
        print()
    from src.pipeline import Pipeline
    from agent import Agent

    index = harness.load_index()
    samples = harness.load_public_set()

    # One index build, reused by every arm.
    base = Agent(harness.require_catalog())
    catalog: Catalog = base.catalog

    rows = []
    full_score = None
    for name, changes, note in ARMS:
        config = DEFAULT.ablate(**{**base_overrides, **changes})
        if changes.get("use_rerank") and not _rerank_available(catalog, config):
            print(f"skipping {name}: no local cross-encoder on this interpreter "
                  f"(torch lives on 3.9 -- see submission/src/rerank.py)")
            continue
        if changes.get("use_llm_normalise") and not _llm_available(config):
            # Same trap, different layer. With no key and an empty cache the
            # normaliser returns None on every turn and scores +0.0000, which
            # reads exactly like "the model changed nothing".
            print(f"skipping {name}: no key in the environment and no recorded "
                  f"responses (run eval/record.py, or see eval/env.py)")
            continue
        # Rebuild the prior only when its own shape changed; otherwise reuse.
        # Hand-built to skip the 6s index rebuild, which means every attribute
        # the constructor sets has to be set here too -- a partially built agent
        # fails inside the evaluator, where the exception is scored as a miss.
        agent = Agent.__new__(Agent)
        agent.config = config
        agent.catalog = catalog
        agent.pipeline = Pipeline(catalog, config)
        agent._last = {}

        result = harness.score(agent, samples, index)
        score = result["recommended_technical_score"]
        if name == "full":
            full_score = score
            full_sessions = result["sessions"]

        # Paired against the full arm on the same session ids, because the point
        # estimate alone cannot tell a real component from resampling noise --
        # the floor on this set is +-0.0268, which is wider than half this table.
        paired = (
            None
            if name == "full"
            else bootstrap.paired_delta(full_sessions, result["sessions"])[
                "recommended_technical_score"
            ]
        )
        rows.append(
            {
                "arm": name,
                "note": note,
                "technical_score": score,
                "delta": None if full_score is None else round(score - full_score, 6),
                "paired": paired,
                "hit_rate_at_10": result["hit_rate_at_10"],
                "mrr": result["mrr"],
                "mttc": result["mttc"],
                "by_scenario": {
                    k: v["hit_rate_at_10"] for k, v in result["scenario_metrics"].items()
                },
                # Per-session records so arms can be compared with a paired
                # bootstrap. Comparing two arms by their point estimates alone
                # is the wrong test: they ran on the same 200 sessions, so the
                # shared per-session difficulty has to be cancelled out before
                # a 0.01 gap means anything.
                "sessions": result["sessions"],
            }
        )

    header = (
        f"{'arm':<16}{'score':>9}{'delta':>9}{'95% CI':>20}{'sig':>5}"
        f"{'HR@10':>8}{'MRR':>8}{'MTTC':>7}   note"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        delta = "" if row["arm"] == "full" else f"{row['delta']:+.4f}"
        paired = row["paired"]
        if paired is None:
            interval, mark = "", ""
        else:
            interval = f"[{paired['lo']:+.4f}, {paired['hi']:+.4f}]"
            # A CI that touches zero is not a weak result, it is an absent one:
            # the arm is indistinguishable from the full system on this sample.
            mark = "" if paired["lo"] <= 0.0 <= paired["hi"] else "*"
        print(
            f"{row['arm']:<16}{row['technical_score']:>9.4f}{delta:>9}{interval:>20}{mark:>5}"
            f"{row['hit_rate_at_10']:>8.3f}{row['mrr']:>8.4f}{row['mttc']:>7.2f}   {row['note']}"
        )
    print()
    print("* = paired 95% CI excludes zero. No star means no evidence, whatever")
    print("  the point estimate looks like -- the noise floor here is +-0.0268.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    main()
