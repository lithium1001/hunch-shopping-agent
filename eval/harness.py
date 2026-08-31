"""Bridge to the official evaluator, kept read-only.

The organizer's kit under `official_starter_kit/` is never modified: not the
evaluator, not `starter/agent.py`, not the public labels. We import the official
scoring code and hand it our own Agent, which is exactly what
`evaluator.local_evaluator.main()` does internally.

`conformance.py` proves the two paths agree by reproducing the published weak
baseline through this bridge, digit for digit.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _find_kit() -> Path:
    """Where the organizer's kit is, across the layouts people actually end up with.

    The kit is not vendored here, so its location depends on how it was
    unpacked: the release zip nests one directory, and unzipping the GitHub
    archive inside that nests a second. Rather than assert one shape, look for
    the directory that has an `evaluator/` in it and take the first hit, in
    order of how specific the guess is.
    """
    roots = [
        REPO / "official_starter_kit",
        REPO,
        REPO.parent / "official_starter_kit",
    ]
    for root in roots:
        if not root.exists():
            continue
        if (root / "evaluator" / "local_evaluator.py").exists():
            return root
        for child in sorted(root.glob("*/")):
            if (child / "evaluator" / "local_evaluator.py").exists():
                return child
            for grandchild in sorted(child.glob("*/")):
                if (grandchild / "evaluator" / "local_evaluator.py").exists():
                    return grandchild
    # Nothing found. Return the documented location so the error message names
    # the path the README tells people to use.
    return REPO / "official_starter_kit"


KIT = _find_kit()
CATALOG = KIT / "data" / "catalog.jsonl"
PUBLIC_SET = KIT / "data" / "public_set.jsonl"
SUBMISSION = REPO / "submission"


def _bootstrap_paths() -> None:
    for path in (str(KIT), str(SUBMISSION)):
        if path not in sys.path:
            sys.path.insert(0, path)


_bootstrap_paths()

# Imported after the path fix. The official module imports the official weak
# starter at module load; harmless, and it keeps the kit importable as shipped.
try:
    import evaluator.local_evaluator as official  # noqa: E402
except ModuleNotFoundError as exc:  # pragma: no cover - setup error, not a bug
    raise SystemExit(
        f"Could not import the organizer's evaluator from {KIT}.\n"
        "The participant kit is not redistributed here. Download it and place\n"
        "it so that these two paths resolve from the repository root:\n"
        "    official_starter_kit/evaluator/local_evaluator.py\n"
        "    official_starter_kit/data/catalog.jsonl\n"
        "Any extra directory levels inside official_starter_kit/ are fine; the\n"
        "harness searches for the one holding evaluator/."
    ) from exc


def require_catalog() -> Path:
    if not CATALOG.exists():
        raise SystemExit(
            f"Catalog not found at {CATALOG}\n"
            f"Decompress it first:\n"
            f"  python -c \"import gzip,shutil;"
            f"shutil.copyfileobj(gzip.open(r'{KIT / 'catalog.jsonl.gz'}','rb'),"
            f"open(r'{CATALOG}','wb'))\""
        )
    return CATALOG


def load_public_set() -> list[dict]:
    return official.load_jsonl(PUBLIC_SET)


def load_index():
    """Return the official catalog index tuple (ids, categories, products)."""
    return official.catalog_index(require_catalog())


def score(agent, samples, index) -> dict:
    """Run the official `evaluate`: the same function `main()` calls."""
    catalog_ids, categories, products = index
    return official.evaluate(agent, samples, catalog_ids, categories, products)


def summarize(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "sessions"}
