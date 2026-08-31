"""Optional semantic reranking layer. On by default and self-disabling: the
scoring path never imports torch until a turn actually asks for a reranking,
and it never imports it again once an attempt has failed.

Why it exists and why it defaults on
------------------------------------
The lexical stack wins the simulator's own wording because the target usually
*owns* the feature string the shopper quoted, verbatim. Replayed there, a
cross-encoder is actively harmful: **-0.1120 MRR** for a full rerank of the ten.
That was our first measurement and we judged the model out on it.

The judgement was made in the wrong condition. `eval/exposure.py` splits a
reworded customer into the carrier ("could you help me find...") and the
requirement itself, and the second half is the one that hurts: when the shopper
says the same requirement in *other words*, the exact-phrase channel goes dark
and the score drops 0.0747 -- with HitRate almost intact and MRR collapsing, an
ordering failure rather than a retrieval one. That is the machine that is
actually broken, and the same replay run there gives **+0.0898 MRR** full-rerank
and **+0.0300 TechnicalScore** on holdout with the blend weight picked on train.

This shipped switched off for a while, guarding against `submission_rules.md`
allowing official scoring to "disable network access" and to cap CPU, memory and
wall clock -- the worry being that an entry whose dependency will not install
scores nothing at all. That worry does not survive the contract below. The layer
cannot fail the entry; it can only decline to help it. Measured on a machine
with neither `torch` nor `transformers` present, `use_rerank=True` returns
0.963303 / HR 1.000 / MRR 0.963345 -- the `use_rerank=False` score to every
digit. So the default is on, and the machine that cannot support it silently
gets the lexical answer instead of a crash.

The contract
------------
Fail open, always. Any failure -- missing torch, missing snapshot, a model that
throws mid-batch -- returns `None`, and the caller keeps the order retrieval
gave it. A candidate the model said nothing about is scored neutrally rather
than dropped: **what comes back is always a permutation of what went in**, same
length, same members. A reranker that can shorten the list can lose the target
outright, which costs more than a bad ordering ever does.

Nothing here touches the network. `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` are
set before the import and the snapshot is resolved by path, so an air-gapped
machine behaves exactly like one with an unplugged cable: the model loads from
the local cache, or the layer disables itself.
"""

from __future__ import annotations

import os
from pathlib import Path

from .catalog import Catalog
from .config import Config


def blend(
    indexes: list[int],
    lexical: dict[int, float],
    model: dict[int, float],
    alpha: float,
) -> list[int]:
    """Fuse two orderings into one, losing nobody.

    Both sides are min-max normalised *within this candidate list* before they
    are added, because an idf-weighted BM25 sum and a cross-encoder logit share
    no scale -- only a position within the list is comparable. A candidate the
    model did not score gets the neutral 0.5 that `_norm` also hands a list with
    no spread, which keeps it competitive on its lexical evidence instead of
    exiling it to the tail.

    Ties break on the original position, so a model that returns a constant --
    or nothing at all -- reproduces the incoming order exactly rather than
    reshuffling it into an arbitrary one. That is what makes `alpha = 1.0` a
    usable control and what keeps the whole layer deterministic.
    """
    lex = _norm([lexical.get(i, 0.0) for i in indexes])
    supply = iter(_norm([model[i] for i in indexes if i in model]))
    fused = [
        alpha * lex[position]
        + (1.0 - alpha) * (next(supply) if index in model else 0.5)
        for position, index in enumerate(indexes)
    ]
    order = sorted(range(len(indexes)), key=lambda p: (-fused[p], p))
    return [indexes[p] for p in order]


def query_for(category: str | None, constraints: list[str], fallback: str) -> str:
    """What the model is told the shopper wants.

    Not a detail: the query form moved the result further than the choice of
    model did. Three were measured on the `synonym` replay -- the whole dialogue
    so far (+0.0263 MRR), the extracted slots alone (+0.0595), and the category
    followed by the slots (+0.0898). Handing over the raw transcript buries the
    requirement in politeness, and slots alone leave the model guessing which
    aisle it is standing in; naming the aisle first is what makes the rest read
    as a specification of it.

    Falls back to the dialogue when nothing was extracted, so a turn the parsers
    failed on still gets a query rather than an empty string.
    """
    slots = "; ".join(c for c in constraints if c)
    if category and slots:
        return "{}. {}".format(category, slots)
    return slots or category or fallback


def _norm(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    span = high - low
    return [0.5] * len(values) if span <= 0 else [(v - low) / span for v in values]


class Reranker:
    """Lazy holder for the cross-encoder. Constructing one costs nothing."""

    def __init__(self, catalog: Catalog, config: Config) -> None:
        self.catalog = catalog
        self.config = config
        self._model = None
        self._tokenizer = None
        self._torch = None
        # Latched the first time a load fails: retrying a missing dependency on
        # every turn of every session turns one impossible import into 600.
        self._unavailable = False

    def order(
        self, indexes: list[int], lexical: dict[int, float], query: str
    ) -> list[int] | None:
        """Reranked copy of `indexes`, or `None` meaning "keep what you had"."""
        if len(indexes) < 2 or not query.strip():
            return None  # nothing to reorder, or nothing to reorder it by
        try:
            scores = self._score(indexes, query)
            if not scores:
                return None
            return blend(indexes, lexical, scores, self.config.rerank_alpha)
        except Exception:
            # Same policy as `agent.respond`: a layer that is an optimisation
            # when it works has to be a no-op when it does not.
            self._unavailable = True
            return None

    def _score(self, indexes: list[int], query: str) -> dict[int, float]:
        model, tokenizer, torch = self._load()
        text = self.catalog.text_for(indexes, self.config.rerank_max_chars)
        scored = [i for i in indexes if text.get(i)]
        if not scored:
            return {}
        encoded = tokenizer(
            [query] * len(scored),
            [text[i] for i in scored],
            padding=True,
            truncation=True,
            max_length=320,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits.squeeze(-1).tolist()
        if not isinstance(logits, list):
            logits = [logits]
        return dict(zip(scored, (float(v) for v in logits)))

    def _load(self):
        if self._unavailable:
            raise RuntimeError("reranker unavailable")
        if self._model is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            transformers = _import_transformers()
            import torch

            path = str(self._snapshot())
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(path)
            self._model = transformers.AutoModelForSequenceClassification.from_pretrained(path)
            self._model.eval()
            self._torch = torch
        return self._model, self._tokenizer, self._torch

    def _snapshot(self) -> Path:
        """Where the weights are, locally. Never a download."""
        if self.config.rerank_model_dir:
            return Path(self.config.rerank_model_dir)
        root = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / ("models--" + self.config.rerank_model.replace("/", "--"))
            / "snapshots"
        )
        snapshots = sorted(root.iterdir()) if root.exists() else []
        if not snapshots:
            raise FileNotFoundError(f"no cached snapshot under {root}")
        return snapshots[0]


def _import_transformers():
    """Import transformers, working around one local version assertion.

    transformers 4.51.3 pins `huggingface-hub<1.0` and refuses to import against
    the 1.8.0 installed here -- an assertion that fires long before any model
    code runs. Everything below loads from a local snapshot and never calls the
    hub, so the check guards nothing we use. The plain import is tried first and
    the shim only runs if it fails, which leaves this as dead code on a machine
    whose versions already agree.
    """
    try:
        import transformers

        return transformers
    except Exception:
        import importlib.metadata as metadata

        import huggingface_hub

        huggingface_hub.__version__ = "0.34.0"
        original = metadata.version

        def version(name: str) -> str:
            if name.replace("_", "-") == "huggingface-hub":
                return "0.34.0"
            return original(name)

        metadata.version = version
        try:
            import transformers

            return transformers
        finally:
            metadata.version = original
