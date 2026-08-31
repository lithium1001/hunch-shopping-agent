"""Would a cross-encoder actually improve the ranking here? Offline, before building anything.

`rerank_probe.py` established the headroom (91 of 200 scored turns sit below rank
1, worth at most +0.0973) and that the agent can tell its confident turns from
its unsure ones (AUC 0.83-0.86, stable across five wordings). Neither says a
reranker *wins*: our top-1 is driven by a product literally owning the feature
strings the shopper quoted, and a model trained on web passages may well be
worse at that than the lexical evidence is.

So measure it the cheap way first: replay the turn that scored, rerank the ten
products that were returned, and see what happens to MRR. Holding the hit turn
fixed isolates the ordering question, which is the only thing left; HitRate is
already 1.000. Nothing here touches `submission/`.

    "D:/Python/Python39/python" eval/rerank_experiment.py

Runs on the 3.9 interpreter, which is the one with torch. Installs nothing: the
`transformers` on disk refuses to import against `huggingface_hub` 1.8.0, so its
version check is satisfied with a metadata shim rather than a downgrade.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ALPHAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.0)


def _import_transformers():
    """Import transformers without changing anything on disk.

    transformers 4.51.3 pins `huggingface-hub>=0.30.0,<1.0` and the installed hub
    is 1.8.0, so the import aborts on a version assertion before any model code
    runs. Everything below loads from a local snapshot and never calls the hub,
    so the assertion is the only thing in the way: satisfy it in-process instead
    of downgrading a package the rest of the machine may depend on.
    """
    import importlib.metadata as metadata

    import huggingface_hub

    huggingface_hub.__version__ = "0.34.0"
    original = metadata.version

    def version(name: str) -> str:
        if name.replace("_", "-") == "huggingface-hub":
            return "0.34.0"
        return original(name)

    metadata.version = version
    import transformers  # noqa: E402

    return transformers


def _snapshot() -> Path:
    """Local path of the cached model, so nothing reaches for the network."""
    base = Path.home() / ".cache" / "huggingface" / "hub"
    root = base / ("models--" + MODEL.replace("/", "--")) / "snapshots"
    snapshots = sorted(root.iterdir()) if root.exists() else []
    if not snapshots:
        raise SystemExit(f"model not cached under {root}")
    return snapshots[0]


def _catalog_text(asins: set[str]) -> dict[str, str]:
    """What the reranker reads about each product."""
    import sys

    sys.path.insert(0, str(REPO / "eval"))
    import harness

    text: dict[str, str] = {}
    with harness.require_catalog().open(encoding="utf-8") as handle:
        for line in handle:
            product = json.loads(line)
            asin = str(product.get("parent_asin"))
            if asin not in asins:
                continue
            parts = [str(product.get("title") or "")]
            for field in ("features", "details"):
                value = product.get(field)
                if isinstance(value, dict):
                    parts += [f"{k}: {v}" for k, v in value.items()]
                elif isinstance(value, list):
                    parts += [str(v) for v in value]
            text[asin] = " ".join(p for p in parts if p)[:1200]
    return text


def _queries(turn: dict, trace: dict, upto: int) -> dict[str, str]:
    """Three ways of telling the model what the shopper wants.

    Which one to hand a cross-encoder is not obvious and the answer moves the
    result more than the model choice does, so all three get measured.
    """
    said = " ".join(t["user_message"] for t in trace["turns"][:upto])
    slots = "; ".join(turn.get("constraints") or [])
    category = turn.get("category") or ""
    return {
        "raw_dialogue": said,
        "slots": slots or said,
        "category+slots": (f"{category}. {slots}" if slots else category or said),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--output", default=str(RESULTS / "rerank_experiment.json"))
    parser.add_argument(
        "--traces",
        default=str(RESULTS / "traces.json"),
        help="which recording to replay -- `results/traces_synonym.json` is the "
        "run where the lexical channel is the one that failed",
    )
    args = parser.parse_args()

    traces = json.loads(Path(args.traces).read_text(encoding="utf-8"))
    if isinstance(traces, dict):
        traces = traces["traces"]

    cases = []
    for trace in traces:
        result = trace.get("result") or {}
        hit_turn = result.get("first_hit_turn")
        if not hit_turn:
            continue
        turn = trace["turns"][hit_turn - 1]
        cases.append(
            {
                "sample_id": trace["sample_id"],
                "scenario": trace["scenario_type"],
                "target": trace["target"],
                "rank": result["best_rank"],
                "recs": turn["recommendations"],
                "margin": _margin(turn),
                "lex": [float(e.get("total", 0.0)) for e in (turn.get("explain") or [])],
                "queries": _queries(turn, trace, hit_turn),
            }
        )

    asins = {a for c in cases for a in c["recs"]}
    print(f"scored turns: {len(cases)} | distinct products to embed: {len(asins)}")
    text = _catalog_text(asins)

    transformers = _import_transformers()
    import torch

    path = _snapshot()
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(path))
    model = transformers.AutoModelForSequenceClassification.from_pretrained(str(path))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"model: {MODEL} on {device} ({sum(p.numel() for p in model.parameters()):,} params)")

    scores: dict[str, list[list[float]]] = {}
    for name in ("raw_dialogue", "slots", "category+slots"):
        pairs = [(c["queries"][name], text.get(a, a)) for c in cases for a in c["recs"]]
        out: list[float] = []
        with torch.no_grad():
            for i in range(0, len(pairs), args.batch):
                chunk = pairs[i : i + args.batch]
                encoded = tokenizer(
                    [q for q, _ in chunk],
                    [d for _, d in chunk],
                    padding=True,
                    truncation=True,
                    max_length=320,
                    return_tensors="pt",
                ).to(device)
                out += model(**encoded).logits.squeeze(-1).tolist()
        # Cut the flat score list back into per-case rows by the length each
        # case actually had. Not a fixed ten: since the agent started holding
        # back the tail of an unconfident list, a scored turn can carry one
        # candidate or ten, and slicing by a constant silently misaligns every
        # case after the first short one.
        rows, offset = [], 0
        for case in cases:
            rows.append(out[offset : offset + len(case["recs"])])
            offset += len(case["recs"])
        scores[name] = rows
        print(f"  scored {len(pairs):,} pairs for query form '{name}'")

    print()
    _report(cases, scores, args.output)
    _blend(cases, scores)
    _split_check(cases, scores)
    _gated_blend(cases, scores)


def _norm(values: list[float]) -> list[float]:
    """Min-max inside one candidate list. The two scores live on unrelated
    scales (a BM25-plus-idf sum and a logit) so nothing can be blended until
    each is expressed as a position within its own list."""
    low, high = min(values), max(values)
    span = high - low
    return [0.5] * len(values) if span <= 0 else [(v - low) / span for v in values]


def _blend(cases: list[dict], scores: dict) -> None:
    """Nobody ships a cross-encoder as a total replacement: blend and re-check.

    This is the reranker's fairest shot: keep the lexical evidence as the spine
    and let the model nudge. If it cannot win any weight above zero, it does not
    belong in the pipeline at all.
    """
    base = _mrr([c["rank"] for c in cases])
    print("blended: alpha x lexical + (1 - alpha) x cross-encoder, "
          "each min-max normalised within the ten\n")
    print(f"{'query form':<18}" + "".join(f"{a:>9.2f}" for a in ALPHAS))
    print("-" * 88)
    for name, rows in scores.items():
        line = f"{name:<18}"
        for alpha in ALPHAS:
            ranks = []
            for case, row in zip(cases, rows):
                lex = case["lex"]
                if len(lex) != len(case["recs"]):
                    ranks.append(case["rank"])
                    continue
                ln, cn = _norm(lex), _norm(row)
                fused = [alpha * a + (1 - alpha) * b for a, b in zip(ln, cn)]
                order = sorted(range(len(fused)), key=lambda i: -fused[i])
                ranks.append(next(
                    (p for p, i in enumerate(order, 1)
                     if case["recs"][i] == case["target"]), len(order)))
            line += f"{_mrr(ranks) - base:>+9.4f}"
        print(line)
    print("\nvalues are delta MRR against no reranking. alpha = 1.0 is the "
          "lexical order\nrecovered exactly, which is the control that says the "
          "harness itself is right.")


def _margin(turn: dict) -> float:
    exp = turn.get("explain") or []
    if len(exp) < 2:
        return 0.0
    return float(exp[0].get("total", 0.0)) - float(exp[1].get("total", 0.0))


def _mrr(ranks: list[int]) -> float:
    return sum(1.0 / r for r in ranks) / max(len(ranks), 1)


def _reranked_rank(case: dict, row: list[float]) -> int:
    order = sorted(range(len(case["recs"])), key=lambda i: -row[i])
    for position, index in enumerate(order, 1):
        if case["recs"][index] == case["target"]:
            return position
    return len(case["recs"])


def _report(cases: list[dict], scores: dict, output: str) -> None:
    base_ranks = [c["rank"] for c in cases]
    base = _mrr(base_ranks)
    n = len(cases)
    print(f"{'policy':<34}{'MRR':>9}{'Δ MRR':>9}{'Δ score':>10}"
          f"{'@1':>6}{'better':>8}{'worse':>7}{'model calls':>13}")
    print("-" * 96)
    print(f"{'no rerank (today)':<34}{base:>9.4f}{'':>9}{'':>10}"
          f"{sum(1 for r in base_ranks if r == 1):>6}{'':>8}{'':>7}{0:>13}")

    payload = {"baseline_mrr": round(base, 6), "n": n, "policies": {}}
    margins = sorted(c["margin"] for c in cases)
    gates = [("all", None)] + [
        (f"gate p{int(q * 100)}", margins[min(int(q * n), n - 1)]) for q in (0.3, 0.5, 0.7)
    ]

    for name, rows in scores.items():
        for gate_name, threshold in gates:
            ranks, calls, better, worse = [], 0, 0, 0
            for case, row in zip(cases, rows):
                if threshold is not None and case["margin"] >= threshold:
                    ranks.append(case["rank"])  # confident: keep the lexical order
                    continue
                calls += 1
                new = _reranked_rank(case, row)
                ranks.append(new)
                better += new < case["rank"]
                worse += new > case["rank"]
            mrr = _mrr(ranks)
            label = f"{name} · {gate_name}"
            print(f"{label:<34}{mrr:>9.4f}{mrr - base:>+9.4f}{0.30 * (mrr - base):>+10.4f}"
                  f"{sum(1 for r in ranks if r == 1):>6}{better:>8}{worse:>7}{calls * 10:>13}")
            payload["policies"][label] = {
                "mrr": round(mrr, 6),
                "delta_mrr": round(mrr - base, 6),
                "delta_score": round(0.30 * (mrr - base), 6),
                "at_rank_1": sum(1 for r in ranks if r == 1),
                "moved_up": better,
                "moved_down": worse,
                "pair_scorings": calls * 10,
            }
        print()

    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    print(
        "\nΔ score is the TechnicalScore effect of the MRR change alone "
        "(0.30 weight),\nholding the hit turn fixed. Noise floor on this set is "
        "±0.0268."
    )




def _fused_ranks(cases: list[dict], rows: list[list[float]], alpha: float) -> list[int]:
    ranks = []
    for case, row in zip(cases, rows):
        lex = case["lex"]
        if len(lex) != len(case["recs"]):
            ranks.append(case["rank"])
            continue
        ln, cn = _norm(lex), _norm(row)
        fused = [alpha * a + (1 - alpha) * b for a, b in zip(ln, cn)]
        order = sorted(range(len(fused)), key=lambda i: -fused[i])
        ranks.append(next(
            (p for p, i in enumerate(order, 1) if case["recs"][i] == case["target"]),
            len(order)))
    return ranks


def _split_check(cases: list[dict], scores: dict) -> None:
    """Pick alpha on train, read the answer on holdout: the only honest version.

    The blend curve above was fitted and read on the same 200 sessions, which is
    the exact thing the tuning discipline forbids. One free parameter on 200
    points is enough to manufacture a gain, so the number that counts is the one
    from sessions the choice never saw.
    """
    import sys

    sys.path.insert(0, str(REPO / "eval"))
    import harness
    import splits

    train_ids, _ = splits.split_ids(harness.load_public_set())
    index = [i for i, c in enumerate(cases) if str(c["sample_id"]) in train_ids]
    held = [i for i, c in enumerate(cases) if str(c["sample_id"]) not in train_ids]
    print(f"\ntrain {len(index)} / holdout {len(held)}: alpha chosen on train only")
    print(f"{'query form':<18}{'best alpha':>12}{'train dMRR':>12}"
          f"{'holdout dMRR':>14}{'holdout dScore':>16}")
    print("-" * 74)
    for name, rows in scores.items():
        best_alpha, best_gain = 1.0, 0.0
        for alpha in ALPHAS:
            ranks = _fused_ranks([cases[i] for i in index],
                                 [rows[i] for i in index], alpha)
            gain = _mrr(ranks) - _mrr([cases[i]["rank"] for i in index])
            if gain > best_gain:
                best_alpha, best_gain = alpha, gain
        ranks = _fused_ranks([cases[i] for i in held], [rows[i] for i in held],
                             best_alpha)
        out = _mrr(ranks) - _mrr([cases[i]["rank"] for i in held])
        print(f"{name:<18}{best_alpha:>12.2f}{best_gain:>+12.4f}"
              f"{out:>+14.4f}{0.30 * out:>+16.4f}")
    print("\nholdout is 60 sessions: its own noise is far wider "
          "than these numbers.")




def _gated_blend(cases: list[dict], scores: dict) -> None:
    """The tiered design, priced: blend only where the agent is unsure.

    Both knobs -- the blend weight and the confidence cut-off -- are chosen on
    train and read once on holdout, because two free parameters on 200 sessions
    will fit anything. The column that decides this is `model calls`: a tier
    that keeps the gain while not running the model is the only version of this
    worth the dependency.
    """
    import sys

    sys.path.insert(0, str(REPO / "eval"))
    import harness
    import splits

    train_ids, _ = splits.split_ids(harness.load_public_set())
    tr = [i for i, c in enumerate(cases) if str(c["sample_id"]) in train_ids]
    ho = [i for i, c in enumerate(cases) if str(c["sample_id"]) not in train_ids]
    margins = sorted(c["margin"] for c in cases)

    def evaluate(idx, rows, alpha, threshold):
        sub = [cases[i] for i in idx]
        sub_rows = [rows[i] for i in idx]
        unsure = [k for k, c in enumerate(sub) if c["margin"] < threshold]
        blended = _fused_ranks([sub[k] for k in unsure],
                               [sub_rows[k] for k in unsure], alpha)
        ranks = [c["rank"] for c in sub]
        for k, r in zip(unsure, blended):
            ranks[k] = r
        return _mrr(ranks) - _mrr([c["rank"] for c in sub]), len(unsure)

    print(chr(10) + "tiered: blend only when the top-1/top-2 margin is small")
    print(f"{'query form':<18}{'alpha':>7}{'cut-off':>10}{'train dMRR':>12}"
          f"{'holdout dMRR':>14}{'hold dScore':>13}{'model calls':>13}")
    print("-" * 87)
    for name, rows in scores.items():
        best = (0.0, 1.0, float("inf"))
        for alpha in ALPHAS:
            for q in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8):
                threshold = margins[min(int(q * len(margins)), len(margins) - 1)] if q else float("inf")
                gain, _ = evaluate(tr, rows, alpha, threshold)
                if gain > best[0]:
                    best = (gain, alpha, threshold)
        gain, alpha, threshold = best
        out, calls = evaluate(ho, rows, alpha, threshold)
        shown = "none" if threshold == float("inf") else f"{threshold:.1f}"
        print(f"{name:<18}{alpha:>7.2f}{shown:>10}{gain:>+12.4f}"
              f"{out:>+14.4f}{0.30 * out:>+13.4f}{calls * 10:>13}")
    print(chr(10) + "model calls counts query-product pairs scored on the 60 holdout "
          "sessions;" + chr(10) + "600 is every candidate, 0 is the reranker never running.")

if __name__ == "__main__":
    main()
