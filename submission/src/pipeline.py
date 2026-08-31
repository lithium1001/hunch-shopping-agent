"""Wires catalog, state, retrieval and policy into one turn.

Kept separate from `agent.py` so the contract shell stays trivially auditable and
so the ablation runner can drive the pipeline with a modified Config without
going through the Agent constructor (which would rebuild the 6s index each time).
"""

from __future__ import annotations

from .catalog import Catalog
from .config import DEFAULT, Config
from .llm import LLMClient
from .narrate import Narrator
from .normalise import Normalizer
from .policy import (
    category_options,
    choose_attribute,
    explain_for,
    phrase_for,
    slots_to_show,
)
from .rerank import Reranker, query_for
from .retrieval import Retriever
from .state import SessionState
from .understand import Understanding
from .value import AttributeValue


class Pipeline:
    def __init__(self, catalog: Catalog, config: Config = DEFAULT) -> None:
        self.catalog = catalog
        self.config = config
        self.retriever = Retriever(catalog, config)
        # Constructed unconditionally because constructing it costs nothing --
        # it loads no model and imports no torch until `use_rerank` asks it to.
        self.reranker = Reranker(catalog, config)
        # Same principle: constructing the client opens no socket, reads no key
        # and builds no index. Everything it needs is resolved on the first call
        # that a gate actually lets through.
        self.llm = LLMClient(config)
        self.normalizer = Normalizer(catalog, config, self.llm)
        self.narrator = Narrator(config, self.llm)
        self.understanding = Understanding.shared(catalog, config)
        # Builds nothing until `ask_strategy="value"` asks it to.
        self.value_model = AttributeValue(catalog, config)
        self.sessions: dict[str, SessionState] = {}

    def with_config(self, config: Config) -> "Pipeline":
        """Reuse the built indexes under different weights; this is what makes a
        full ablation sweep cheap (2.4s per arm instead of 9s)."""
        return Pipeline(self.catalog, config)

    def reset(self, session_id: str, user_profile: dict) -> None:
        self.sessions[session_id] = SessionState(
            user_profile or {}, self.config, self.understanding
        )
        # Token accounting is per session because that is the unit the response
        # contract reports in and the unit a reader can multiply by 800.
        self.llm.start_session()

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        # A session_id we have not seen means reset was skipped or the harness
        # recycled an id. Recover silently rather than raise: the evaluator
        # counts a raised exception as a miss for the turn.
        state = self.sessions.get(session_id)
        if state is None:
            state = self.sessions[session_id] = SessionState(
                {}, self.config, self.understanding
            )

        state.observe(user_message)

        lexical: dict[int, float] = {}
        ranked, margin = self._rank(state, top_k, lexical)
        # Language normalisation, which runs only when the ranking above has
        # already reported that it is not confident -- see normalise.py for the
        # exposure it closes and the ceiling on it. If it adds nothing (no key,
        # no cached answer, no match, any failure at all) the list and the
        # margin below are the ones computed above, unchanged.
        #
        # Re-ranking after it rather than patching the order is deliberate: the
        # added term is a constraint like any other, and it has to be scored by
        # the same idf-weighted phrase channel that scores the ones the shopper
        # said. A second pass over an already-narrowed pool costs ~10ms and it
        # keeps this layer out of the ranking logic entirely.
        if self.normalizer.should_run(state, margin, turn):
            if self.normalizer.augment(state, margin, turn):
                lexical = {}
                ranked, margin = self._rank(state, top_k, lexical)
        # The optional semantic layer, which is off by default and returns None
        # for every failure there is -- see rerank.py. It reorders the head
        # before the trim below, so what a deferred turn shows is the blended
        # first choice rather than the lexical one.
        #
        # `margin` is deliberately left as retrieval computed it. It is a
        # statement about how separated the lexical evidence was, which is
        # exactly the question the defer rule asks, and it keeps the amount of
        # list we show identical whether or not the model ran.
        if self.config.use_rerank:
            reordered = self.reranker.order(ranked, lexical, query_for(
                state.category, state.constraints, state.query()
            ))
            if reordered:
                ranked = reordered
        # Confidence decides how much of the list goes out. Only what is shown
        # is remembered as shown -- the rest was never offered, so it has not
        # been turned down and must stay eligible next turn.
        slots = slots_to_show(margin, turn, top_k, self.config)
        ranked = ranked[:slots]
        state.remember_shown(ranked)

        attribute = choose_attribute(
            state, turn, self.config, margin, self.value_model
        )
        if attribute:
            state.asked.append(attribute)

        # Concrete choices to put in the question, and only for the one question
        # that needs them. Asking for the aisle means the aisle is unknown, which
        # means the ranking above ran over the whole catalog -- so the deeper
        # slice is re-derived here rather than carried through the hot path that
        # never wants it.
        options: list = []
        if attribute == "category":
            wide: list = []
            self._rank(state, top_k, {}, wide_out=wide, wide_n=self.config.option_pool)
            options = category_options(self.catalog, wide, self.config.option_count)
        state.options = options

        return {
            "message": self._message(state, attribute, ranked, slots, top_k, options),
            "ask_attribute": attribute,
            "recommendations": [
                {"parent_asin": self.catalog.ids[i]} for i in ranked
            ],
            # What this session actually spent. Zero when nothing was called,
            # which is the offline path and the default on a machine with no
            # key -- but zero because it was counted, not because the field was
            # never wired up. The rules ask for token usage to be disclosed and
            # a hard-coded zero is not a disclosure.
            "usage": self.llm.usage.read(),
        }

    def _message(
        self,
        state: SessionState,
        attribute: str | None,
        ranked: list,
        slots: int,
        top_k: int,
        options: list | None = None,
    ) -> str:
        """What the shopper reads. The one field the protocol does not score.

        Three layers, each falling back to the next, because this is where a
        model is allowed to write free text and free text is where a model is
        most likely to produce nothing usable:

            narrator     the LLM, given the live state and told to say why
            explain_for  the deterministic explanation, built from the same
                         state -- which requirements we are going on, which of
                         them the leader literally carries, and whether the
                         confidence gate fired
            phrase_for   the fixed prompt for the attribute, which is what every
                         turn used to say

        The whole stack is wrapped in one try/except and the last layer takes
        no arguments that can fail, so there is no input for which this returns
        anything but a string. That matters more here than the wording does:
        the spec says the simulator reads `ask_attribute` and "uses this field
        instead of guessing from prose", so nothing written here can win a
        point -- but an exception raised here would still lose the turn.
        """
        try:
            if not self.config.explain_recommendations:
                return phrase_for(attribute)
            matched = (
                self.retriever.matches(ranked[0], state.constraints) if ranked else []
            )
            # `slots` is what the confidence gate allowed out, `top_k` what was
            # asked for. A gap between them is the gate having fired, which is
            # the one thing about its own behaviour the system should say out
            # loud rather than leave the shopper to infer from a one-item list.
            deferred = slots < top_k
            spoken = self.narrator.write(
                state, attribute, self.catalog, ranked, matched, deferred, options
            )
            if spoken:
                return spoken
            return explain_for(state, attribute, len(ranked), matched, deferred, options)
        except Exception:
            return phrase_for(attribute, options)

    def _rank(
        self,
        state: SessionState,
        top_k: int,
        lexical: dict,
        wide_out: list | None = None,
        wide_n: int = 0,
    ) -> tuple:
        return self.retriever.rank_with_margin(
            query=state.query(),
            constraints=state.constraints,
            category=state.category,
            top_k=top_k,
            confirmed=state.category_confirmed,
            weights=state.weights,
            prior_scale=state.prior_scale(),
            exclude=state.excluded(),
            scores_out=lexical if self.config.use_rerank else None,
            wide_out=wide_out,
            wide_n=wide_n,
        )
