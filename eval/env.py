"""Load `.env` into `os.environ`: for the eval side only, never the submission.

The rules are explicit that "API keys must be passed through environment
variables and never committed", and they list "API keys or secrets" under
disallowed submission contents. `submission/src/llm.py` therefore reads
`os.environ` and knows nothing about files; this is the piece that puts the key
there on a development machine, and it deliberately lives outside `submission/`
so that it cannot be shipped by accident.

`.env` itself is gitignored (`.env.example` is the tracked documentation of the
variable names). Nothing here fails if the file is absent: a machine with no
`.env` is a machine running the offline path, which is a supported mode rather
than an error.

    import env; env.load()
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(path: Path | None = None, override: bool = False) -> dict:
    """Read KEY=VALUE lines into `os.environ`. Returns what it set.

    `override` defaults to False so that an environment variable set on the
    command line wins over the file -- which is how a one-off run against a
    different model or with `LLM_CACHE_ONLY=1` is done without editing anything.
    """
    target = Path(path) if path else REPO / ".env"
    loaded: dict = {}
    if not target.exists():
        return loaded
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or (not override and key in os.environ):
            continue
        os.environ[key] = value
        loaded[key] = value
    return loaded


def describe() -> str:
    """One line saying which route is configured, with no secret in it."""
    if os.environ.get("INTERNAL_LLM_BASE_URL"):
        route, key = "internal gateway", os.environ.get("INTERNAL_LLM_API_KEY", "")
    else:
        route, key = "openrouter", os.environ.get("OPENROUTER_API_KEY", "")
    model = os.environ.get("HUNCH_MODEL") or "(config default)"
    return f"route={route} model={model} key={'set' if key else 'absent'}"


if __name__ == "__main__":
    print(f"loaded {len(load())} variables from {REPO / '.env'}")
    print(describe())
