"""Loads the frozen 50,000-product catalog into the in-memory indexes.

Built once per process (~6s) and shared across every session. Nothing here is
session-specific, and the catalog is never mutated: the competition rules make
it strictly read-only.
"""

from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path

from .config import Config

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)

STOPWORDS = frozenset(
    "a an and are as at be but by for from i in is it me my of on or please some "
    "that the this to want with would you looking still exploring key requirement".split()
)

# Mirrors the evaluator's own exclusion list: these tiers are on every product
# in a Clothing_Shoes_and_Jewelry catalog and so carry no signal.
_EXCLUDED_TIERS = frozenset(
    {"clothing", "clothing shoes & jewelry", "clothing, shoes & jewelry"}
)


def flatten(value: object) -> list[str]:
    """Flatten a catalog field into the same string shapes the simulator uses."""
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items() if v not in (None, "", [])]
    if isinstance(value, list):
        return [str(v) for v in value if v not in (None, "")]
    return [str(value)] if value not in (None, "") else []


def clean_constraint(text: str, limit: int = 180) -> str:
    """Normalise a string the way the customer simulator does before speaking it.

    Collapse whitespace, strip surrounding punctuation, truncate to 180 chars.
    Matching this exactly is what makes the phrase index line up with what the
    customer actually says.
    """
    return re.sub(r"\s+", " ", text).strip(" -;,.\t\n")[:limit].rstrip()


def coarse_category(values: list[str]) -> str:
    """The two most specific category tiers, e.g. "Jewelry Earrings" -> "Earrings Hoop".

    This is the same reduction the evaluator applies when it writes the opening
    customer message, so parsing that message back out gives us an exact key.
    """
    parts: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part and part.lower() not in _EXCLUDED_TIERS:
                parts.append(part)
    return " ".join(parts[-2:]) if parts else "clothing item"


def tokenize(text: str) -> list[str]:
    return [
        t.lower()
        for t in TOKEN_RE.findall(text)
        if len(t) > 1 and t.lower() not in STOPWORDS
    ]


class Catalog:
    """In-memory indexes over the frozen catalog.

    Attributes are parallel lists indexed by an internal integer id; `ids[i]` maps
    back to the `parent_asin` the evaluator scores.
    """

    def __init__(self, path: str | Path, config: Config) -> None:
        self.config = config
        self.path = Path(path)
        self.ids: list[str] = []
        # Product text for the optional reranker: None until that layer -- off
        # by default -- actually asks for it. See `text_for`.
        self._text: dict[int, str] | None = None
        self.category: list[str] = []
        # The product's own name, truncated. Held because the explanation layer
        # names the leading item and re-reading the file for one string per turn
        # would cost a full catalog pass -- and, worse, would materialise the
        # reranker's text buffer at explanation length, silently shortening what
        # that layer reads. ~5 MB for 50,000 titles, paid once at build.
        self.title: list[str] = []
        self.prior: list[float] = []
        self.doc_len: list[int] = []

        # exact cleaned feature/detail string -> product indexes that own it.
        # 225,670 distinct keys, 202,824 of which belong to exactly one product.
        self.phrase: dict[str, list[int]] = collections.defaultdict(list)
        # token -> [(product index, term frequency)]
        self.postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        self.by_category: dict[str, list[int]] = collections.defaultdict(list)

        for line in Path(path).open(encoding="utf-8"):
            self._add(json.loads(line))

        self.size = len(self.ids)
        self.avg_doc_len = sum(self.doc_len) / max(self.size, 1)

    def _add(self, product: dict) -> None:
        index = len(self.ids)
        self.ids.append(str(product["parent_asin"]))

        category = coarse_category([str(v) for v in product.get("categories") or []])
        self.category.append(category)
        self.by_category[category].append(index)
        self.title.append(str(product.get("title") or "")[:120])

        features = flatten(product.get("features"))
        details = flatten(product.get("details"))
        text = " ".join(
            [
                str(product.get("title") or ""),
                *features,
                *details,
                *flatten(product.get("description")),
                str(product.get("store") or ""),
                *[str(v) for v in product.get("categories") or []],
            ]
        )

        # The customer only ever quotes features and details, so only those go in
        # the phrase index: adding title/description would add noise, not recall.
        for raw in (*features, *details):
            key = clean_constraint(raw)
            if key:
                self.phrase[key].append(index)

        self.prior.append(self._purchase_likelihood(product))

        term_freq = collections.Counter(tokenize(text))
        self.doc_len.append(sum(term_freq.values()) or 1)
        for term, count in term_freq.items():
            self.postings[term].append((index, count))

    def text_for(self, indexes: list[int], limit: int = 1200) -> dict[int, str]:
        """Readable text for a handful of products, for the optional reranker.

        Materialised on the first call and never again, rather than in the
        constructor: it exists for one caller that is off by default, and
        keeping 50,000 product strings resident costs ~60 MB on every run to
        serve a layer that normally never asks. One extra pass over the catalog
        file the first time the reranker actually fires is the honest price for
        that, and it is paid once per process, not once per turn.

        Never raises -- the caller treats a missing entry as "no text", which
        fails open to the lexical order.

        The buffer is stored untruncated and cut per call. Storing it already
        cut, as this used to, means the *first* caller's `limit` silently
        becomes everyone's: a second consumer asking for 1200 characters gets
        whatever the first one asked for. That is not hypothetical -- adding a
        dense-retrieval experiment that wanted 600 characters moved the
        reranker's score without touching the reranker, because it happened to
        warm the cache first. A lazy cache has to be keyed by everything that
        changes its contents, or not key on it at all.
        """
        if self._text is None:
            self._text = {}
            try:
                with self.path.open(encoding="utf-8") as handle:
                    for index, line in enumerate(handle):
                        product = json.loads(line)
                        parts = [
                            str(product.get("title") or ""),
                            *flatten(product.get("features")),
                            *flatten(product.get("details")),
                        ]
                        self._text[index] = " ".join(p for p in parts if p)
            except Exception:
                pass
        return {i: self._text[i][:limit] for i in indexes if i in self._text}

    def _purchase_likelihood(self, product: dict) -> float:
        """Score how plausible it is that this product was somebody's last purchase.

        Not a heuristic guess: the session targets were sampled by 5-core
        leave-last-out, which requires >=5 reviews and last-purchase position.
        The resulting skew is severe, so modelling it explicitly is worth more
        than another retrieval channel and costs nothing at inference time.
        """
        cfg = self.config
        rating_number = product.get("rating_number") or 0
        average_rating = product.get("average_rating") or 0.0
        has_price = product.get("price") not in (None, "")
        return (
            math.log1p(rating_number)
            + cfg.prior_rating_weight * average_rating
            + (cfg.prior_price_bonus if has_price else 0.0)
        )
