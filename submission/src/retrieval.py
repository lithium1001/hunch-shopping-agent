"""Multi-route retrieval: BM25 + exact-phrase + purchase-likelihood prior.

The three channels are fused by weighted sum rather than by rank (RRF) because
the phrase channel is extremely sparse: most turns it fires on a handful of
products or none at all, and rank fusion would dilute a near-certain match down
to the same level as a mediocre BM25 hit.
"""

from __future__ import annotations

import collections
import math
from typing import Iterable

from .catalog import Catalog, tokenize
from .config import Config


class Retriever:
    def __init__(self, catalog: Catalog, config: Config) -> None:
        self.catalog = catalog
        self.config = config

    def candidate_pool(self, category: str | None) -> Iterable[int]:
        """Narrow to a coarse category when we could parse one.

        Pool sizes across the 200 public targets: median 184, p75 379, max 1,354
: a 250x reduction from the full catalog on a typical session.
        """
        cfg = self.config
        if cfg.use_category_filter and category:
            pool = self.catalog.by_category.get(category)
            if pool and len(pool) >= cfg.min_pool_size:
                return pool
        return range(self.catalog.size)

    def _bm25(self, query: str, pool: Iterable[int]) -> dict[int, float]:
        cat, cfg = self.catalog, self.config
        pool_set = pool if isinstance(pool, range) else set(pool)
        scores: dict[int, float] = collections.defaultdict(float)
        max_df = cat.size * cfg.bm25_max_df

        for term, query_count in collections.Counter(tokenize(query)).items():
            postings = cat.postings.get(term)
            if not postings or len(postings) > max_df:
                continue  # absent, or so common it only adds noise
            idf = math.log(1 + (cat.size - len(postings) + 0.5) / (len(postings) + 0.5))
            # Query-side term frequency, which this scorer has always computed
            # and never used -- see `config.bm25_query_tf` for why that matters
            # more than it looks.
            weight = query_count if cfg.bm25_query_tf else 1
            for index, term_freq in postings:
                if index in pool_set:
                    scores[index] += weight * idf * (term_freq * (cfg.bm25_k1 + 1)) / (
                        term_freq
                        + cfg.bm25_k1
                        * (1 - cfg.bm25_b + cfg.bm25_b * cat.doc_len[index] / cat.avg_doc_len)
                    )
        return scores

    def _phrase(
        self,
        constraints: list[str],
        scores: dict[int, float],
        weights: dict[str, float] | None = None,
        pool: set | None = None,
        outside: float = 1.0,
    ) -> None:
        """Add the exact-phrase channel in place, idf-weighted.

        Deliberately additive, never an AND intersection. The simulator injects
        synthetic constraints ("leather", "color: black", "budget around $29.99")
        alongside the verbatim ones, and those synthetic tokens can coincide with
        some unrelated product's literal feature text. Intersecting on all
        constraints empties the candidate set on 139 of the 200 public sessions;
        soft weighting keeps the signal without the cliff.
        """
        cat = self.catalog
        for constraint in constraints:
            owners = cat.phrase.get(constraint)
            if not owners:
                continue
            idf = math.log(1 + cat.size / len(owners))
            # A constraint the shopper has since talked their way out of still
            # counts, just for less: see state.SessionState._apply_override.
            belief = (weights or {}).get(constraint, 1.0)
            for index in owners:
                # The phrase index covers all 50,000 products, so a constraint
                # can lift something the category filter already ruled out.
                # Discounted rather than dropped: dropping it costs 0.0171 and
                # breaks HitRate -- see `config.phrase_out_of_pool`.
                reach = 1.0 if (pool is None or index in pool) else outside
                if reach <= 0.0:
                    continue
                scores[index] += self.config.w_phrase * idf * belief * reach

    def matches(self, index: int, constraints: list[str]) -> list[str]:
        """Which of the shopper's stated requirements this product actually has.

        The brief asks for recommendations a person can see the reason for, and
        the phrase channel already knows the reason: a constraint fired on this
        product because the product literally carries that feature string. This
        just reads that back out. Nothing here goes on the wire -- the response
        contract allows `parent_asin` and `score` and nothing else -- it is for
        the walkthrough UI and for explaining a miss.
        """
        owners = self.catalog.phrase
        return [c for c in constraints if index in set(owners.get(c) or ())]

    def explain(
        self,
        indexes: list[int],
        query: str,
        constraints: list[str],
        category: str | None,
        weights: dict[str, float] | None = None,
    ) -> list[dict]:
        """Per-channel score breakdown for an already-ranked list of products."""
        cfg = self.config
        pool = self.candidate_pool(category)
        bm25 = self._bm25(query, pool) if cfg.w_bm25 else {}
        phrase: dict[int, float] = collections.defaultdict(float)
        if cfg.w_phrase:
            self._phrase(constraints, phrase, weights)
        prior = self.catalog.prior

        rows = []
        for index in indexes:
            parts = {
                "bm25": round(cfg.w_bm25 * bm25.get(index, 0.0), 4),
                "phrase": round(phrase.get(index, 0.0), 4),
                "prior": round(cfg.w_prior * prior[index], 4),
            }
            rows.append(
                {
                    "index": index,
                    **parts,
                    "total": round(sum(parts.values()), 4),
                    "matched": self.matches(index, constraints),
                }
            )
        return rows

    def rank(
        self,
        query: str,
        constraints: list[str],
        category: str | None,
        top_k: int,
        weights: dict[str, float] | None = None,
        prior_scale: float = 1.0,
        exclude: dict | None = None,
    ) -> list[int]:
        return self.rank_with_margin(
            query, constraints, category, top_k, weights, prior_scale, exclude
        )[0]

    def rank_with_margin(
        self,
        query: str,
        constraints: list[str],
        category: str | None,
        top_k: int,
        confirmed: bool = False,
        weights: dict[str, float] | None = None,
        prior_scale: float = 1.0,
        exclude: dict | None = None,
        scores_out: dict | None = None,
        wide_out: list | None = None,
        wide_n: int = 0,
    ) -> tuple[list[int], float]:
        """Ranked candidates, plus how far the leader is clear of the runner-up.

        The margin is returned rather than recomputed by the caller because it
        falls out of the sort for free, and because it is the only number this
        class knows that says anything about its own reliability: `rerank_probe`
        puts it at AUC 0.845 for "is the top candidate the right one", stable
        from 0.828 to 0.857 across the five wordings, while pool size (0.533)
        and the phrase channel's share of the top score (0.476) are coins.

        It is measured after exclusion, on the list about to be shown, because
        that is the list the caller has to decide about.
        """
        cfg = self.config
        pool = self.candidate_pool(category)

        scores: dict[int, float] = collections.defaultdict(float)
        if cfg.w_bm25:
            for index, value in self._bm25(query, pool).items():
                scores[index] += cfg.w_bm25 * value
        outside = (
            cfg.phrase_out_of_pool_confirmed if confirmed else cfg.phrase_out_of_pool
        )
        if cfg.w_phrase:
            self._phrase(
                constraints,
                scores,
                weights,
                (pool if isinstance(pool, range) else set(pool))
                if outside < 1.0 and category
                else None,
                outside,
            )

        if not scores:
            # Nothing matched at all. Rather than return an empty list: which
            # scores zero for the turn: fall back to the pool ranked on prior
            # alone, which is still a far better guess than nothing.
            pool_list = list(pool)[:2000]
            scores = {index: 0.0 for index in pool_list}

        prior = self.catalog.prior
        # `prior_scale` is the dual-track routing arriving at the one place it
        # changes an answer: see state.SessionState.prior_scale.
        weight = cfg.w_prior * prior_scale

        def total(index: int) -> float:
            return scores[index] + weight * prior[index]

        if exclude:
            # Already-rejected products are demoted rather than deleted: they go
            # to the back of the list, never off the end. A short list wastes the
            # turn outright, whereas a repeat only repeats.
            #
            # `exclude` says how much of its own score each one may keep, which
            # is 0.0 under the old binary rule and climbs back with age under
            # `config.exclude_recovery`. The second element of the key orders
            # equally-demoted products among themselves by their real score, so
            # that at keep=0.0 this sort is the old one exactly.
            def demoted(index: int) -> tuple[float, float]:
                value = total(index)
                return (exclude.get(index, 1.0) * value, value)

            ranked = sorted(scores, key=demoted, reverse=True)
        else:
            ranked = sorted(scores, key=total, reverse=True)

        head = ranked[:top_k]
        # A deeper slice of the same sort, for the caller that needs to know
        # what *kind* of thing is winning rather than which ten. It is a slice
        # of a list that already exists, and it is only taken when a caller
        # passes somewhere to put it, so the default path pays nothing.
        if wide_out is not None and wide_n > 0:
            wide_out.extend(ranked[:wide_n])
        # The fused per-candidate score, handed back through a caller-supplied
        # dict rather than a third return value: the optional reranker needs the
        # lexical side of its blend, and every other caller -- including the
        # analysis tools -- keeps the two-value shape it already unpacks.
        if scores_out is not None:
            scores_out.update({index: total(index) for index in head})
        # One candidate and nothing to compare it against is not confidence, but
        # there is also no second place to be unsure about: infinity keeps the
        # caller's threshold test from firing on an artefact of an empty pool.
        margin = total(head[0]) - total(head[1]) if len(head) > 1 else float("inf")
        return head, margin
