"""Competition entry point: the `Agent` class the official harness imports.

Deliberately thin. Everything it does is guard the contract; the reasoning lives
in `src/`. Two rules govern this file:

1. `respond` must never raise. The evaluator catches exceptions and scores the
   turn as a miss, so a crash is strictly worse than a bad guess.
2. `respond` must never return a malformed dict, for the same reason.

Requires no network access, no API key, and no model credentials.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make `src` importable no matter how the harness invokes this file: as a
# module, as a script, or from a different working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from src.catalog import Catalog  # noqa: E402
from src.config import DEFAULT, Config  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

ALLOWED_ATTRIBUTES = frozenset(
    {
        "category", "material", "color", "size", "style",
        "brand", "budget", "feature", "use_case", "other",
    }
)
MAX_TURNS = 10


class Agent:
    """Multi-turn shopping agent over the frozen Amazon clothing catalog."""

    def __init__(
        self,
        catalog_path: str | Path = "data/catalog.jsonl",
        config: Config = DEFAULT,
    ) -> None:
        self.config = config
        self.catalog = Catalog(catalog_path, config)
        self.pipeline = Pipeline(self.catalog, config)
        # Last list we successfully produced for each session. This is the
        # fallback's inventory, not state the pipeline reads.
        self._last: dict[str, list[dict]] = {}

    def reset(self, session_id: str, user_profile: dict) -> None:
        self._last.pop(session_id, None)
        self.pipeline.reset(session_id, user_profile or {})

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        try:
            response = self.pipeline.respond(
                session_id, str(user_message), int(turn), int(top_k)
            )
            conformed = self._conform(response, top_k)
            if conformed["recommendations"]:
                self._last[session_id] = conformed["recommendations"]
            return conformed
        except Exception:
            # Degrade rather than let the harness score a crash, and degrade to
            # the best thing we still have: the list this session was last shown.
            # An empty list scores zero for the turn no matter what the target
            # is, while the previous list at least still reflects everything the
            # shopper had said up to the turn that worked -- and a turn we
            # cannot parse is precisely the turn whose new information we would
            # be guessing at anyway.
            #
            # The question keeps going out too. The customer policy discloses
            # nothing at all on a turn where `ask_attribute` is null, so
            # dropping the question would spend the recovery turn twice.
            #
            # Silent by design: stderr noise during official scoring is not
            # worth the marginal debuggability.
            return {
                "message": "Let me keep looking.",
                "ask_attribute": "other",
                "recommendations": list(self._last.get(session_id) or []),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }

    def _conform(self, response: dict, top_k: int) -> dict:
        """Enforce the published contract on our own output before returning it.

        The evaluator already normalises recommendations, but validating here
        means a bug in the pipeline shows up as a weaker answer rather than as an
        invalid submission.
        """
        attribute = response.get("ask_attribute")
        if attribute is not None and attribute not in ALLOWED_ATTRIBUTES:
            attribute = "other"

        seen: set[str] = set()
        recommendations: list[dict] = []
        for item in response.get("recommendations") or []:
            parent_asin = str(item.get("parent_asin", "")).strip()
            if parent_asin and parent_asin not in seen:
                seen.add(parent_asin)
                recommendations.append({"parent_asin": parent_asin})
            if len(recommendations) >= max(int(top_k), 0):
                break

        return {
            "message": str(response.get("message") or ""),
            "ask_attribute": attribute,
            "recommendations": recommendations,
            "usage": _usage(response.get("usage")),
        }


def _usage(reported: object) -> dict:
    """Token counts, conformed like everything else that leaves this file.

    The field is optional in the contract and it is the one place where a
    number we produce is read by somebody else's parser, so it gets the same
    treatment as `ask_attribute`: coerced to the declared shape, never negative,
    and zero if anything about it is unreadable. A malformed `usage` is not
    worth risking a turn over.
    """
    counts = reported if isinstance(reported, dict) else {}
    out = {}
    for field in ("prompt_tokens", "completion_tokens"):
        try:
            out[field] = max(0, int(counts.get(field) or 0))
        except (TypeError, ValueError):
            out[field] = 0
    return out
