"""Build the walkthrough UI into one double-clickable HTML file.

    python demo/build.py

Why a build step rather than a page that fetches its data: a static page opened
from the filesystem cannot `fetch()` a sibling JSON -- browsers treat `file://`
as an opaque origin and block it -- so the walkthrough would be dead on exactly
the machine it is meant to be demoed from. Inlining the data means the artifact
is one file that opens by double-clicking, with no server, no build tool and no
network.

Boundaries (Information Document 4.3 puts UI/UX out of scope, so this earns no
points and must not cost any):

  * lives in `demo/`, never imported by `submission/`
  * adds no dependency to anything that ships
  * reads `results/` and the catalog; writes only `demo/index.html`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(REPO / "submission"))


def _load(name: str) -> dict | list | None:
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _traces() -> list[dict]:
    traces = _load("traces.json")
    if traces is None:
        raise SystemExit(
            "results/traces.json not found. Generate it first:\n"
            "  python eval/probe.py"
        )
    return traces if isinstance(traces, list) else traces["traces"]


def _products(asins: set[str]) -> dict[str, dict]:
    """Metadata for just the products that appear somewhere in the walkthrough.

    Streaming the catalog and keeping ~4k of 50k rows is what makes the inlined
    payload a few MB instead of a few hundred.
    """
    import harness

    wanted = {}
    with harness.require_catalog().open(encoding="utf-8") as handle:
        for line in handle:
            product = json.loads(line)
            asin = str(product.get("parent_asin"))
            if asin not in asins:
                continue
            categories = [str(v) for v in product.get("categories") or []]
            wanted[asin] = {
                "t": str(product.get("title") or "")[:180],
                "p": product.get("price"),
                "r": product.get("average_rating"),
                "n": product.get("rating_number"),
                "s": str(product.get("store") or "")[:60],
                "c": " / ".join(categories[-2:]),
            }
    return wanted


def _sessions(traces: list[dict]) -> tuple[list[dict], set[str]]:
    seen: set[str] = set()
    out = []
    for trace in traces:
        result = trace.get("result") or {}
        card = trace.get("intent_card") or {}
        turns = []
        for record in trace.get("turns", []):
            recommendations = record.get("recommendations") or []
            seen.update(recommendations)
            turns.append(
                {
                    "n": record.get("turn"),
                    "msg": record.get("user_message"),
                    "reply": record.get("message"),
                    "ask": record.get("ask_attribute"),
                    "cat": record.get("category"),
                    "catNew": bool(record.get("category_filled_now")),
                    "cons": record.get("constraints") or [],
                    "consNew": record.get("new_constraints") or [],
                    "retract": bool(record.get("retraction_now")),
                    "weights": record.get("weights") or {},
                    "pool": record.get("pool_size"),
                    "skipped": record.get("skipped") or 0,
                    "track": record.get("track"),
                    "recs": recommendations,
                    "exp": record.get("explain") or [],
                    "rank": record.get("target_rank"),
                }
            )
        seen.add(str(trace.get("target")))
        out.append(
            {
                "id": trace.get("sample_id"),
                "scenario": trace.get("scenario_type"),
                "target": trace.get("target"),
                "targetTitle": trace.get("target_title"),
                "hit": bool(result.get("hit")),
                "rank": result.get("best_rank"),
                "hitTurn": result.get("first_hit_turn"),
                "overrideTurn": trace.get("override_turn") or 0,
                "tags": trace.get("preference_tags") or [],
                "card": {
                    "hard": card.get("hard_constraints") or [],
                    "soft": card.get("soft_preferences") or [],
                },
                "turns": turns,
            }
        )
    return out, seen


def _evidence() -> dict:
    """Headline numbers, the ablation table and the five-wording table."""
    report = _load("report.json") or {}
    latest = _load("latest.json") or {}
    ablation = _load("ablation.json") or []
    # `robust_current.json` is whatever build the walkthrough is describing: 
    # copy the tagged file over it after a measurement run, so this never has to
    # chase a version number.
    v1 = _load("robust_current.json") or _load("robust_v1.json") or {}
    v0 = _load("robust_v0full.json") or {}

    wordings = []
    for name, arm in (v1.get("arms") or {}).items():
        before = ((v0.get("arms") or {}).get(name) or {})
        gap = arm.get("gap_vs_original") or {}
        wordings.append(
            {
                "name": name,
                "score": arm.get("recommended_technical_score"),
                "before": before.get("recommended_technical_score"),
                "hr": arm.get("hit_rate_at_10"),
                "mrr": arm.get("mrr"),
                "mttc": arm.get("mttc"),
                "parsed": arm.get("parser") or {},
                "beforeParsed": before.get("parser") or {},
                "gap": gap.get("delta"),
                "gapLo": gap.get("lo"),
                "gapHi": gap.get("hi"),
            }
        )

    arms = []
    for row in ablation if isinstance(ablation, list) else []:
        arms.append(
            {
                "arm": row.get("arm"),
                "note": row.get("note"),
                "score": row.get("technical_score"),
                "delta": row.get("delta"),
                "hr": row.get("hit_rate_at_10"),
                "mttc": row.get("mttc"),
            }
        )

    return {
        "headline": {
            "score": latest.get("recommended_technical_score"),
            "hr": latest.get("hit_rate_at_10"),
            "mrr": latest.get("mrr"),
            "mttc": latest.get("mttc"),
            "scenarios": latest.get("scenario_metrics") or {},
            "timing": latest.get("timing_seconds") or {},
        },
        "ablation": arms,
        "wordings": wordings,
        "paired": (report.get("ablation") if isinstance(report, dict) else None) or {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(Path(__file__).parent / "index.html"))
    parser.add_argument(
        "--pages",
        action="store_true",
        help="also write docs/index.html, which is what GitHub Pages serves",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="keep only the first N sessions"
    )
    args = parser.parse_args()

    traces = _traces()
    if args.limit:
        traces = traces[: args.limit]

    sessions, asins = _sessions(traces)
    payload = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "sessions": sessions,
        "products": _products(asins),
        "evidence": _evidence(),
    }

    template = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # `</script>` inside a string literal would close the tag early.
    blob = blob.replace("</", "<\\/")
    page = template.replace("/*__DATA__*/null", blob)

    # `template.html` is a body-only fragment; a standalone document wants the
    # title in the head, so lift it across when putting the shell back on.
    title = "Shopping Copilot"
    start = page.find("<title>")
    if start != -1:
        end = page.index("</title>") + len("</title>")
        title = page[start:end]
        page_local = page[:start] + page[end:]
    else:
        title, page_local = f"<title>{title}</title>", page

    output = Path(args.output)
    output.write_text(
        '<!doctype html>\n<html lang="zh">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"{title}\n</head>\n<body>\n{page_local}\n</body>\n</html>\n",
        encoding="utf-8",
    )
    size = output.stat().st_size / 1_000_000
    print(
        f"wrote {output}  ({size:.1f} MB, {len(sessions)} sessions, "
        f"{len(payload['products'])} products)"
    )
    if args.pages:
        pages = REPO / "docs" / "index.html"
        pages.parent.mkdir(parents=True, exist_ok=True)
        pages.write_text(output.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"wrote {pages}  (GitHub Pages serves /docs on the default branch)")
    print("Open index.html by double-clicking. No server, no network, no build.")


if __name__ == "__main__":
    main()
