"""Instrumentation: record what the agent saw and did on every turn.

The official evaluator returns one summary row per session -- hit, first hit
turn, best rank -- which is enough to score and not nearly enough to debug. This
wrapper sits between the evaluator and our Agent and records the turn-by-turn
internals: the message that arrived, the constraints parsed out of it, the size
of the candidate pool, the attribute asked, and the ranked list returned.

It wraps rather than modifies. `submission/` is the deliverable and stays free
of eval-only hooks, so nothing measured here can change what gets submitted.
"""

from __future__ import annotations

import harness

official = harness.official


def _pool_size(agent, category) -> int:
    """Size of the candidate pool the retriever would search this turn.

    `candidate_pool` returns either a range over the whole catalog or a stored
    category list; both support len(), and we never materialise the range.
    """
    try:
        return len(agent.pipeline.retriever.candidate_pool(category))
    except Exception:
        return -1


class TracingAgent:
    """Delegating proxy. Contract-identical to Agent, plus a transcript."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.traces: list[dict] = []
        self._current: dict | None = None
        # parent_asin -> internal index. Built once: rebuilding it per turn is
        # 50,000 entries times 600 turns, which dwarfs the run it instruments.
        self._position = {asin: i for i, asin in enumerate(agent.catalog.ids)}

    # The evaluator calls reset() once per sample, in sample order, so appending
    # here keeps traces aligned 1:1 with the sample list.
    def reset(self, session_id: str, user_profile: dict) -> None:
        self.agent.reset(session_id, user_profile)
        self._current = {
            "session_id": session_id,
            "preference_tags": list((user_profile or {}).get("preference_tags") or []),
            "turns": [],
        }
        self.traces.append(self._current)

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        before_category = None
        before_constraints: list[str] = []
        before_override = False
        before_shown = 0
        state = self.agent.pipeline.sessions.get(session_id)
        if state is not None:
            before_category = state.category
            before_constraints = list(state.constraints)
            before_override = bool(state.override_seen)
            before_shown = len(state.shown)

        response = self.agent.respond(session_id, user_message, turn, top_k)
        state = self.agent.pipeline.sessions.get(session_id)
        category = getattr(state, "category", None)
        constraints = list(getattr(state, "constraints", []))
        override_seen = bool(getattr(state, "override_seen", False))

        record = {
            "turn": turn,
            "user_message": str(user_message),
            "category": category,
            "constraints": constraints,
            "override_seen": override_seen,
            "pool_size": _pool_size(self.agent, category),
            "ask_attribute": response.get("ask_attribute"),
            "message": response.get("message"),
            "recommendations": [
                r.get("parent_asin") for r in response.get("recommendations") or []
            ],
            # What this turn contributed, as opposed to what was already known.
            # The walkthrough needs the delta to show slots filling up.
            "new_constraints": [c for c in constraints if c not in before_constraints],
            "category_filled_now": bool(category) and not before_category,
            "retraction_now": override_seen and not before_override,
            "weights": dict(getattr(state, "weights", {}) or {}),
            # Products this turn had to step over because the shopper had
            # already seen and not taken them.
            "skipped": before_shown,
            "track": getattr(state, "track", None),
        }
        record["explain"] = self._explain(state, record["recommendations"])
        if self._current is not None:
            self._current["turns"].append(record)
        return response

    def _explain(self, state, recommendations: list[str]) -> list[dict]:
        """Per-channel score breakdown for the list we just returned.

        Best effort: this is instrumentation, and a walkthrough with no bar chart
        is better than a run that crashed while drawing one.
        """
        if state is None or not recommendations:
            return []
        try:
            indexes = [
                self._position[a] for a in recommendations if a in self._position
            ]
            return self.agent.pipeline.retriever.explain(
                indexes,
                query=state.query(),
                constraints=state.constraints,
                category=state.category,
                weights=state.weights,
            )
        except Exception:
            return []


def run_traced(agent, samples, index) -> tuple[dict, list[dict]]:
    """Score `agent` on `samples` while recording transcripts.

    Returns the official result dict plus one trace per sample, enriched with
    the ground truth and the hidden behaviour the simulator drew -- both of which
    the agent itself never sees, and both of which are needed to explain a miss.
    """
    _, _, products = index
    tracer = TracingAgent(agent)
    result = harness.score(tracer, samples, index)

    for sample, trace, session in zip(samples, tracer.traces, result["sessions"]):
        target = str(sample["ground_truth"]["parent_asin"])
        card, behavior = official.materialize_hidden_fields(sample, products)
        trace["sample_id"] = str(sample["sample_id"])
        trace["scenario_type"] = str(sample["scenario_type"])
        trace["target"] = target
        trace["target_title"] = str(products.get(target, {}).get("title", ""))
        trace["intent_card"] = card
        trace["behavior"] = behavior
        trace["override_turn"] = int((behavior.get("override") or {}).get("turn", 0) or 0)
        trace["result"] = session

        # Rank of the target in each turn's list. Our ids all come from the
        # catalog and are deduped in agent._conform, so the evaluator's
        # normalize_recommendations is a no-op on them and positions match.
        for record in trace["turns"]:
            recommendations = record["recommendations"]
            record["target_rank"] = (
                recommendations.index(target) + 1 if target in recommendations else None
            )

    return result, tracer.traces


def load_agent_and_index():
    """Build the submission Agent and the shared catalog index once."""
    from agent import Agent

    index = harness.load_index()
    samples = harness.load_public_set()
    agent = Agent(harness.require_catalog())
    return agent, samples, index
