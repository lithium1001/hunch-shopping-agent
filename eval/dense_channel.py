"""Pricing the one retrieval route the brief names that we do not have.

Pillar I asks for an in-memory pipeline "combining keyword, category, and
**vector similarity**". We have the first two and a cross-encoder reranker, but
never a dense retrieval channel -- so the honest thing is to build one and put a
number on it rather than to argue from the reranker's result.

What this adds: a bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`, 22M)
embeds every catalog product once, embeds the running query each turn, and its
cosine similarity enters the fused score as a fifth weighted channel, min-max
normalised inside the candidate pool exactly as `rerank.py` normalises its own
signal. Nothing else changes: same pool, same prior, same display policy.

    python eval/dense_channel.py                  # sweep the weight, then price it
    python eval/dense_channel.py --weights 0.5    # one weight only
    python eval/dense_channel.py --quick          # original wording only

Runs on Python 3.9 (the interpreter that has torch). The catalog embedding is
computed once and cached to disk; the first run pays ~1-2 min for it.

Why it is priced across wordings rather than once: the reranker taught us that
a semantic layer measured only under the simulator's own phrasing is measured in
the condition where it has no job. The shopper quotes the target's own feature
strings verbatim in 94.2% of constraints, so lexical evidence is already near
perfect there -- and the interesting question is what happens when it is not.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import bootstrap
import harness
import paraphrase
import robustness

ALL_WORDINGS = {
    **paraphrase.VARIANTS,
    **paraphrase.HOLDOUT,
    **paraphrase.EXPOSURE,
}

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "results" / "dense_catalog.npy"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 256
MAX_CHARS = 600


# --- the model ------------------------------------------------------------
def _snapshot() -> Path:
    root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / ("models--" + MODEL.replace("/", "--"))
        / "snapshots"
    )
    snapshots = sorted(root.iterdir()) if root.exists() else []
    if not snapshots:
        raise SystemExit(
            f"no cached snapshot of {MODEL} under {root}.\n"
            "This experiment needs the weights locally; it never downloads."
        )
    return snapshots[0]


def _encoder():
    """Tokenizer + model + device, loaded strictly from the local snapshot."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from rerank_experiment import _import_transformers

    transformers = _import_transformers()
    import torch

    path = str(_snapshot())
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.AutoModel.from_pretrained(path).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, torch, device


def _embed(texts, tokenizer, model, torch, device, batch=BATCH):
    """Mean-pooled, L2-normalised sentence embeddings -- the all-MiniLM recipe."""
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            enc = tokenizer(
                chunk, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(pooled, dim=1).cpu())
    return torch.cat(out) if out else None


def catalog_matrix(catalog, tokenizer, model, torch, device):
    """One embedding per catalog row, cached on disk after the first build."""
    import numpy

    if CACHE.exists():
        matrix = numpy.load(CACHE)
        if matrix.shape[0] == len(catalog.ids):
            print(f"catalog embeddings: loaded {matrix.shape} from {CACHE.name}")
            return torch.from_numpy(matrix).to(device)
        print("cached matrix has the wrong shape; rebuilding")

    started = time.perf_counter()
    text = catalog.text_for(list(range(len(catalog.ids))), MAX_CHARS)
    texts = [text.get(i, "") for i in range(len(catalog.ids))]
    matrix = _embed(texts, tokenizer, model, torch, device)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    numpy.save(CACHE, matrix.numpy())
    print(
        f"catalog embeddings: built {tuple(matrix.shape)} in "
        f"{time.perf_counter() - started:.0f}s -> {CACHE.name}"
    )
    return matrix.to(device)


# --- the channel ----------------------------------------------------------
def install(retriever_cls, matrix, tokenizer, model, torch, device, weight: float):
    """Add the dense channel to `rank_with_margin` for the duration of a run.

    Patched in from the evaluation side rather than added to `submission/`,
    because the point of the exercise is to find out whether it earns a place
    there. The insertion point is the same one every other channel uses: a
    weighted term added to the fused score before the prior is applied.
    """
    original = retriever_cls.rank_with_margin
    cache: dict = {}
    stats = {"turns": 0, "encode_s": 0.0}

    def patched(self, query, constraints, category, top_k, **kwargs):
        scores_out = kwargs.get("scores_out")
        mine: dict = {}
        kwargs["scores_out"] = mine
        result = original(self, query, constraints, category, top_k, **kwargs)
        if not mine:
            return result
        # NOTE: weight == 0.0 deliberately still takes the path below. That is
        # the control arm: it min-max renormalises the lexical score exactly as
        # the dense arms do, and adds nothing. Without it, every dense arm
        # differs from the baseline in *two* ways -- the new channel, and a
        # rescaling that changes how much the popularity prior is worth
        # relative to the lexical sum -- and the measurement cannot say which
        # one moved the number.

        text = str(query or "")
        if weight and text not in cache:
            started = time.perf_counter()
            cache[text] = _embed([text], tokenizer, model, torch, device)[0].to(device)
            stats["encode_s"] += time.perf_counter() - started
        stats["turns"] += 1

        indexes = list(mine)
        if weight:
            sims = (matrix[indexes] @ cache[text]).tolist()
        else:
            sims = [0.0] * len(indexes)
        low, high = min(sims), max(sims)
        span = (high - low) or 1.0
        base = list(mine.values())
        blow, bhigh = min(base), max(base)
        bspan = (bhigh - blow) or 1.0
        # Both signals are min-max normalised inside the pool before they are
        # mixed: a BM25 sum and a cosine share no scale, the same reason
        # `rerank.py` normalises before blending.
        fused = {
            index: (value - blow) / bspan + weight * ((sim - low) / span)
            for (index, value), sim in zip(mine.items(), sims)
        }
        if scores_out is not None:
            scores_out.update(fused)
        return _rerank_from(self, fused, top_k, kwargs)

    retriever_cls.rank_with_margin = patched
    return original, stats


def _rerank_from(retriever, fused: dict, top_k: int, kwargs: dict):
    """Re-sort on the fused score, keeping exclusion and margin semantics."""
    exclude = kwargs.get("exclude") or {}
    prior = retriever.catalog.prior
    weight = retriever.config.w_prior * kwargs.get("prior_scale", 1.0)

    def total(index):
        return fused[index] + weight * prior[index]

    if exclude:
        ranked = sorted(
            fused, key=lambda i: (exclude.get(i, 1.0) * total(i), total(i)), reverse=True
        )
    else:
        ranked = sorted(fused, key=total, reverse=True)
    head = ranked[:top_k]
    margin = 0.0
    if len(ranked) >= 2:
        first, second = total(ranked[0]), total(ranked[1])
        margin = (first - second) / first if first else 0.0
    return head, margin


def uninstall(retriever_cls, original) -> None:
    retriever_cls.rank_with_margin = original


# --- the experiment -------------------------------------------------------
def run(weight: float, words: dict | None, index, samples, catalog, bundle) -> dict:
    from agent import Agent
    from src.config import DEFAULT
    from src.pipeline import Pipeline
    from src.retrieval import Retriever

    matrix, tokenizer, model, torch, device = bundle
    # The cross-encoder is switched off for the whole experiment. Leaving it on
    # would measure "dense channel on top of a second semantic layer", and the
    # question is what a dense route is worth against the shipped lexical
    # pipeline -- which on a clean scoring machine is what runs.
    config = DEFAULT.ablate(use_rerank=False)
    agent = Agent.__new__(Agent)
    agent.config = config
    agent.catalog = catalog
    agent.pipeline = Pipeline(catalog, config)
    agent._last = {}

    original = stats = None
    if weight is not None:
        original, stats = install(
            Retriever, matrix, tokenizer, model, torch, device, weight
        )
    try:
        result = robustness._run_arm(agent, samples, index, words)
    finally:
        if original is not None:
            uninstall(Retriever, original)
    result["dense_stats"] = stats
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/dense_channel.json")
    parser.add_argument("--weights", default="0.25,0.5,1.0")
    parser.add_argument("--quick", action="store_true", help="original wording only")
    parser.add_argument("--conditions", default="", help="comma-separated wordings")
    args = parser.parse_args()

    from agent import Agent

    index = harness.load_index()
    samples = harness.load_public_set()
    catalog = Agent(harness.require_catalog()).catalog

    tokenizer, model, torch, device = _encoder()
    print(f"bi-encoder: {MODEL} on {device}")
    matrix = catalog_matrix(catalog, tokenizer, model, torch, device)
    bundle = (matrix, tokenizer, model, torch, device)

    weights = [float(w) for w in args.weights.split(",")]
    if args.conditions:
        conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    else:
        conditions = ["original"] if args.quick else [
        "original", "light", "plain", "terse", "chatty", "surface", "synonym"
    ]

    report: dict = {"model": MODEL, "weights": weights, "conditions": {}}
    for name in conditions:
        words = None if name == "original" else ALL_WORDINGS.get(name)
        if name != "original" and words is None:
            print(f"  (no wording named {name}; skipped)")
            continue
        base = run(None, words, index, samples, catalog, bundle)
        rows = []
        print(f"\n{name}")
        print(f"  {'w_dense':>8}{'score':>10}{'HR@10':>8}{'MRR':>9}{'MTTC':>7}   paired vs off")
        summary = harness.summarize(base)
        print(
            f"  {'off':>8}{summary['recommended_technical_score']:>10.6f}"
            f"{summary['hit_rate_at_10']:>8.3f}{summary['mrr']:>9.4f}"
            f"{summary['mttc']:>7.2f}   --"
        )
        rows.append({"weight": None, "summary": summary, "paired": None})
        for weight in [0.0] + weights:
            arm = run(weight, words, index, samples, catalog, bundle)
            summary = harness.summarize(arm)
            cell = bootstrap.paired_delta(base["sessions"], arm["sessions"])[
                "recommended_technical_score"
            ]
            star = "*" if cell["lo"] > 0 or cell["hi"] < 0 else " "
            print(
                f"  {('control' if weight == 0.0 else format(weight, '.2f')):>8}{summary['recommended_technical_score']:>10.6f}"
                f"{summary['hit_rate_at_10']:>8.3f}{summary['mrr']:>9.4f}"
                f"{summary['mttc']:>7.2f}   {cell['delta']:+.4f} "
                f"[{cell['lo']:+.4f}, {cell['hi']:+.4f}]{star}"
            )
            rows.append({"weight": weight, "summary": summary, "paired": cell,
                         "stats": arm.get("dense_stats")})
        report["conditions"][name] = rows

    print("\n  * = 95% CI excludes zero")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
