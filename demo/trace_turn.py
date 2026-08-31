"""Record every algorithmic call one turn makes, without touching `submission/`.

The rule this file works to is the same one `eval/trace.py` works to: the thing
being demonstrated has to be the thing being submitted, so nothing here may
require a hook inside the package. What it does instead is wrap -- three
functions in `src.pipeline`'s namespace and one method on the narrator are
swapped for recording versions for the duration of a single `respond`, and put
back afterwards. The agent never knows.

Everything else is recomputed afterwards from the same public methods the
pipeline used (`candidate_pool`, `Retriever.explain`, `AttributeValue.table`),
which is exact rather than approximate because those are pure functions of state
the turn has already settled.

What comes out is one list of stages, in the order the turn actually executed
them. That order is the point of the console: a reader should be able to watch
50,000 products become ten and see which component did each part of it.
"""

from __future__ import annotations

import contextlib
import time


@contextlib.contextmanager
def _recording(pipeline, sink: dict):
    """Swap in recorders for the decisions a turn makes but does not return."""
    from src import pipeline as pipeline_module

    original_slots = pipeline_module.slots_to_show
    original_choose = pipeline_module.choose_attribute
    original_write = type(pipeline.narrator).write

    def slots_to_show(margin, turn, top_k, config):
        result = original_slots(margin, turn, top_k, config)
        sink["margin"] = margin
        sink["slots"] = result
        sink["top_k"] = top_k
        return result

    def choose_attribute(state, turn, config, margin=0.0, value_model=None):
        result = original_choose(state, turn, config, margin, value_model)
        sink["attribute"] = result
        sink["ask_margin"] = margin
        return result

    def write(self, state, attribute, catalog, ranked, matched, deferred, options=None):
        started = time.perf_counter()
        result = original_write(
            self, state, attribute, catalog, ranked, matched, deferred, options
        )
        sink["narrator_ms"] = round((time.perf_counter() - started) * 1000, 1)
        sink["narrator_text"] = result
        sink["matched"] = list(matched or [])
        sink["deferred"] = bool(deferred)
        return result

    pipeline_module.slots_to_show = slots_to_show
    pipeline_module.choose_attribute = choose_attribute
    type(pipeline.narrator).write = write
    try:
        yield
    finally:
        pipeline_module.slots_to_show = original_slots
        pipeline_module.choose_attribute = original_choose
        type(pipeline.narrator).write = original_write


def _row(label, value, note=""):
    return {"label": label, "value": value, "note": note}


def observe(agent, session_id: str, said: str, turn: int, top_k: int = 10, display=None) -> dict:
    """Run one turn and return the response plus the full call chain."""
    sink: dict = {}
    usage_before = _usage_snapshot(agent)
    started = time.perf_counter()
    with _recording(agent.pipeline, sink):
        response = agent.respond(session_id, said, turn, top_k)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    state = agent.pipeline.sessions.get(session_id)
    stages = _stages(agent, state, sink, response, said, usage_before)
    return {
        "turn": turn,
        "said": said,
        "message": response["message"],
        "ask_attribute": response["ask_attribute"],
        "options": list(getattr(state, "options", []) or []),
        "usage": response.get("usage") or {},
        "elapsed_ms": elapsed_ms,
        "stages": stages,
        "summary": _summary(agent, state, sink),
        "recommendations": _recommendations(agent, state, response, display),
    }


def _summary(agent, state, sink) -> dict:
    """The handful of numbers the storefront itself needs.

    Lifted out of the stage list rather than dug back out of it in JavaScript:
    the shop surface should be able to say "showing one of ten, because the top
    two were too close to call" without knowing that the confidence gate is
    stage five.
    """
    pool = agent.pipeline.retriever.candidate_pool(state.category)
    margin = sink.get("margin", 0.0)
    return {
        "aisle": state.category or "",
        "aisle_confirmed": bool(state.category_confirmed),
        "pool": len(pool),
        "catalog": agent.catalog.size,
        "slots": sink.get("slots", 0),
        "top_k": sink.get("top_k", 10),
        "deferred": bool(sink.get("deferred")),
        "margin": None if margin == float("inf") else round(margin, 2),
        "requirements": list(state.constraints),
    }


def _usage_snapshot(agent) -> dict:
    usage = agent.pipeline.llm.usage
    return {"calls": usage.calls, "cached": usage.cached, "prompt": usage.prompt_tokens}


def _stages(agent, state, sink, response, said, usage_before) -> list:
    config = agent.config
    catalog = agent.catalog
    stages = []

    # 1 -- understanding ------------------------------------------------------
    rows = [
        _row(
            "category slot",
            state.category or "(still unknown)",
            "chosen from the options we offered"
            if state.category_confirmed
            else f"source={config.category_source}",
        ),
        _row("grounded this turn", state.grounded_last, "new constraints read out of this sentence"),
        _row("constraints held", len(state.constraints), "; ".join(state.constraints[:4])),
        _row("retraction cue", "yes" if state.override_seen else "no", f"source={config.override_source}"),
        _row("track", state.track, "route_intents" if config.route_intents else "off"),
    ]
    if state.weights:
        rows.append(
            _row(
                "belief weights",
                "; ".join(f"{k[:28]}={v:.2f}" for k, v in list(state.weights.items())[:4]),
                f"override_decay={config.override_decay}",
            )
        )
    stages.append({"id": "understand", "title": "1 · Understanding", "component": "state.py + understand.py", "rows": rows})

    # 2 -- candidate pool -----------------------------------------------------
    pool = agent.pipeline.retriever.candidate_pool(state.category)
    pool_size = len(pool)
    stages.append({
        "id": "pool",
        "title": "2 · Candidate pool",
        "component": "retrieval.candidate_pool",
        "rows": [
            _row("catalog", f"{catalog.size:,}", "frozen, read-only"),
            _row(
                "pool",
                f"{pool_size:,}",
                "category filter applied" if state.category else "no aisle known -- searching everything",
            ),
            _row("reduction", f"{catalog.size / max(pool_size, 1):.0f}x", ""),
        ],
    })

    # 3 -- the four channels --------------------------------------------------
    head = [r["index"] for r in _explained(agent, state, response)]
    breakdown = agent.pipeline.retriever.explain(
        head, state.query(), state.constraints, state.category, state.weights
    )
    fired = [c for c in state.constraints if catalog.phrase.get(c)]
    stages.append({
        "id": "score",
        "title": "3 · Scoring, four routes",
        "component": "retrieval.rank_with_margin",
        "rows": [
            _row("query words", len(state.query().split()), f"strategy={config.query_strategy}"),
            _row("BM25", f"w={config.w_bm25}", "runs on the raw sentences -- the slots add nothing here"),
            _row("exact phrase", f"w={config.w_phrase}", f"{len(fired)}/{len(state.constraints)} constraints own a catalog string"),
            _row("popularity prior", f"w={config.w_prior}", f"scaled x{state.prior_scale():.2f} by track"),
            _row("out-of-aisle reach", config.phrase_out_of_pool_confirmed if state.category_confirmed else config.phrase_out_of_pool,
                 "aisle confirmed by the shopper" if state.category_confirmed else "kept, in case our aisle guess was wrong"),
        ],
        "table": breakdown,
    })

    # 4 -- optional layers ----------------------------------------------------
    usage = agent.pipeline.llm.usage
    normaliser = "on" if config.use_llm_normalise else "off (priced at -0.0016 / -0.0003, CI crosses 0)"
    stages.append({
        "id": "optional",
        "title": "4 · Optional layers",
        "component": "normalise.py + rerank.py",
        "rows": [
            _row("LLM constraint translation", normaliser, f"gate: margin<{config.llm_margin} and the turn grounded nothing"),
            _row("cross-encoder rerank", "on" if config.use_rerank else "off (forced)", "off by default; degrades to lexical without torch (-0.0119 here, +0.0084 under synonym, neither now favourable)"),
        ],
    })

    # 5 -- confidence ---------------------------------------------------------
    margin = sink.get("margin", 0.0)
    stages.append({
        "id": "confidence",
        "title": "5 · How much of the list to show",
        "component": "policy.slots_to_show",
        "rows": [
            _row("top1 - top2 margin", "inf" if margin == float("inf") else f"{margin:.2f}",
                 f"threshold {config.defer_margin} -- AUC 0.845 for 'is top-1 right'"),
            _row("slots shown", f"{sink.get('slots', '?')} of {sink.get('top_k', 10)}",
                 "confidence gate fired" if sink.get("deferred") else "confident enough to fill the list"),
            _row("already shown", len(state.shown), f"exclude_recovery={config.exclude_recovery} per turn of age"),
        ],
    })

    # 6 -- the question -------------------------------------------------------
    rows = [_row("strategy", config.ask_strategy, ""), _row("asked", repr(sink.get("attribute")), "")]
    if config.ask_strategy == "value":
        table = agent.pipeline.value_model.table(
            state.category or "*any*",
            ("category", "use_case", "material", "style", "color", "size", "budget", "feature", "brand", "other"),
            state.asked,
        )
        best = max(table, key=lambda r: r["gain"])["attribute"]
        rows.append(_row("estimator argmax", best, "expected requirements x idf, from the catalog schema"))
        if not state.category:
            rows.append(_row("precondition", "aisle unknown -> ask for it first",
                             "a hard filter is not one term among nine"))
        stages.append({
            "id": "ask", "title": "6 · Which question is worth asking",
            "component": "value.py + policy.choose_attribute", "rows": rows, "gains": table,
        })
    else:
        stages.append({"id": "ask", "title": "6 · Which question is worth asking",
                       "component": "policy.choose_attribute", "rows": rows})

    # 7 -- the sentence -------------------------------------------------------
    spoken = sink.get("narrator_text")
    calls = usage.calls - usage_before["calls"]
    cached = usage.cached - usage_before["cached"]
    if spoken:
        who = "LLM (replayed from cache)" if cached else "LLM (live call)"
    elif config.explain_recommendations:
        who = "deterministic explain_for() -- the model returned nothing"
    else:
        who = "fixed prompt per attribute"
    stages.append({
        "id": "voice",
        "title": "7 · What the shopper reads",
        "component": "narrate.py -> policy.explain_for -> policy.phrase_for",
        "rows": [
            _row("written by", who, f"{sink.get('narrator_ms', 0)} ms"),
            _row("model", config.llm_model if config.use_llm_message else "(disabled)", ""),
            _row("tokens this session", f"{usage.prompt_tokens} + {usage.completion_tokens}",
                 f"{calls} call(s) this turn, {cached} from cache"),
            _row("scored?", "no -- the simulator reads ask_attribute, never the prose", "-llm_message = +0.0000 CI[0,0]"),
        ],
    })
    return stages


def _explained(agent, state, response) -> list:
    position = getattr(agent, "_demo_position", None)
    if position is None:
        position = {asin: i for i, asin in enumerate(agent.catalog.ids)}
        agent._demo_position = position
    return [
        {"index": position[item["parent_asin"]]}
        for item in response["recommendations"]
        if item["parent_asin"] in position
    ]


def _recommendations(agent, state, response, display=None) -> list:
    catalog = agent.catalog
    indexes = [r["index"] for r in _explained(agent, state, response)]
    rows = agent.pipeline.retriever.explain(
        indexes, state.query(), state.constraints, state.category, state.weights
    )
    out = []
    for rank, row in enumerate(rows, 1):
        index = row["index"]
        card = (display or [])[index] if display and index < len(display) else {}
        out.append({
            "rank": rank,
            "parent_asin": catalog.ids[index],
            "title": catalog.title[index],
            "category": catalog.category[index],
            "store": card.get("store", ""),
            "price": card.get("price"),
            "rating": card.get("rating"),
            "reviews": card.get("reviews"),
            "bm25": row["bm25"],
            "phrase": row["phrase"],
            "prior": row["prior"],
            "total": row["total"],
            "matched": row["matched"],
        })
    return out
