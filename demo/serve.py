"""Local console for the shopping agent. Standard library only, no build step.

    python demo/serve.py            then open http://127.0.0.1:8420

Three entrances, because the interesting thing about this system is the gap
between them:

    official   replays one of the 200 public sessions, driven by the organizer's
               own `initial_message` / `customer_reply` / `behavior_for`. What
               you see is what produced 0.963303 -- the same customer, the same
               turn loop, the same stopping rule.
    yourself   you type. Nothing here is a benchmark sentence, the aisle does
               not parse, and the agent asks which of three aisles you meant --
               a branch the public set never reaches.
    hunt       you pick the hidden target first, then describe it in your own
               words and see whether the agent gets there. The scoring rule is
               the organizer's -- first turn the target appears in the ten, and
               the rank it appears at -- so this is the only entrance where a
               human-written session produces a real MRR.

Why a server rather than another self-contained HTML file: `demo/index.html` is
the static evidence walkthrough and stays that way, but a page cannot run BM25
over 50,000 products, and freezing a transcript would defeat the point of an
entrance whose whole job is to accept a sentence nobody has seen. `http.server`
is in the standard library, so this adds no dependency to anything -- and it is
in `demo/`, which `submission/` never imports.

Boundaries, same as the rest of `demo/`: the Information Document puts UI out of
scope, so this earns no points and must not cost any. It imports the agent
read-only and mutates nothing it did not create.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "results" / "report.json"
sys.path.insert(0, str(REPO / "eval"))
sys.path.insert(0, str(REPO / "submission"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import env  # noqa: E402
import harness  # noqa: E402
import trace_turn  # noqa: E402

official = harness.official
HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()

# Where the shared palette starts and ends inside demo/template.html.
DARK = ':root[data-theme="dark"]{'
CLOSE = "}" + chr(10)


def _reference() -> dict:
    """The published full-set numbers, so the score panel has something to sit against.

    Read per request and allowed to be missing: `results/` is not a dependency
    of the console, and a fresh clone that has not run the harness should still
    get a working page -- just without the reference row to compare against.
    """
    try:
        overall = json.loads(REPORT.read_text(encoding="utf-8"))["overall"]
        return {k: v["point"] for k, v in overall.items() if isinstance(v, dict) and "point" in v}
    except Exception:
        return {}


def _page() -> bytes:
    """The console, with the palette lifted out of the static walkthrough.

    One source of truth for the colours rather than two: `template.html` already
    defines the light and dark token blocks, and a console that drifted away
    from the page it sits next to would look like two projects. Read on every
    request so editing either file shows up on refresh -- this is a local demo
    server, not a thing under load.
    """
    page = (HERE / "console.html").read_text(encoding="utf-8")
    try:
        template = (HERE / "template.html").read_text(encoding="utf-8")
        start = template.index(":root{")
        end = template.index(CLOSE, template.index(DARK)) + len(CLOSE)
        page = page.replace("/*TOKENS*/", template[start:end])
    except Exception:
        # Missing or restructured template: the page still works, it just falls
        # back to the browser's defaults instead of crashing the console.
        pass
    return page.encode("utf-8")


class World:
    """One agent per ask_strategy, built once. Sessions live in memory."""

    def __init__(self) -> None:
        env.load()
        self.index = harness.load_index()
        self.samples = harness.load_public_set()
        self.by_id = {str(s["sample_id"]): s for s in self.samples}
        from agent import Agent
        from src.config import DEFAULT

        print("building the catalog index ...")
        self.agents = {"value": Agent(harness.require_catalog(), DEFAULT.ablate(ask_strategy="value"))}
        # The shipped default shares the built catalog -- rebuilding it would
        # cost another seven seconds to change one string.
        shipped = Agent.__new__(Agent)
        shipped.config = DEFAULT
        shipped.catalog = self.agents["value"].catalog
        from src.pipeline import Pipeline

        shipped.pipeline = Pipeline(shipped.catalog, DEFAULT)
        shipped._last = {}
        self.agents["other"] = shipped
        self.sessions: dict = {}
        self.display = self._load_display()
        print(f"ready -- {self.agents['value'].catalog.size:,} products, {len(self.samples)} public sessions")

    def _load_display(self) -> list:
        """Price, rating and store for every product, for the storefront cards.

        `Catalog` holds none of this and should not: the ranker never reads a
        price, and adding 50,000 unused strings to the thing being submitted to
        make a demo prettier is exactly the sort of cost a demo is not allowed
        to impose. So the display fields are loaded here, in `demo/`, by one
        extra pass over the same file.
        """
        rows = []
        try:
            with harness.require_catalog().open(encoding="utf-8") as handle:
                for line in handle:
                    product = json.loads(line)
                    rows.append({
                        "price": product.get("price"),
                        "rating": product.get("average_rating"),
                        "reviews": product.get("rating_number"),
                        "store": str(product.get("store") or ""),
                    })
        except Exception:
            return []
        return rows

    def agent(self, strategy: str):
        return self.agents.get(strategy) or self.agents["other"]

    def search(self, query: str, limit: int = 24) -> list:
        """Title substring search, so a person can find a product to hunt for.

        Deliberately dumb -- a literal `in` over titles. This is the picker for
        choosing a target, not part of the agent, and using the real retriever
        here would let someone pick a product *because* the retriever already
        ranks it first, which is exactly the bias the hunt is meant to avoid.
        """
        needle = " ".join(str(query or "").lower().split())
        if len(needle) < 2:
            return []
        catalog = self.agents["value"].catalog
        found = []
        for index, title in enumerate(catalog.title):
            if needle in str(title).lower():
                display = self.display[index] if index < len(self.display) else {}
                found.append({
                    "parent_asin": catalog.ids[index],
                    "title": title,
                    "category": str(catalog.category[index] or ""),
                    "price": display.get("price"),
                    "store": display.get("store", ""),
                })
                if len(found) >= limit:
                    break
        return found

    # --- session lifecycle ---------------------------------------------------
    def start(self, mode: str, strategy: str, sample_id: str = "", target: str = "") -> dict:
        token = uuid.uuid4().hex[:12]
        agent = self.agent(strategy)
        session = {"token": token, "mode": mode, "strategy": strategy, "turn": 0, "done": False}
        if mode == "hunt":
            # The human picked the hidden target. They now have to describe it
            # without naming it, and the organizer's stopping rule decides the
            # rest: the session ends the turn the target enters the ten, at the
            # rank it entered. No intent card and no simulated customer -- the
            # person *is* the customer, which is the whole point of this mode.
            catalog = agent.catalog
            index = catalog.ids.index(target) if target in set(catalog.ids) else -1
            if index < 0:
                return {"error": "unknown target"}
            session.update(
                target=str(target),
                target_title=str(catalog.title[index]),
                target_category=str(catalog.category[index] or ""),
            )
            agent.reset(token, {})
            session["profile"] = {}
        elif mode == "official":
            sample = self.by_id.get(sample_id) or self.samples[0]
            card, behavior = official.materialize_hidden_fields(sample, self.index[2])
            effective = {**sample, "intent_card": card, "behavior": behavior}
            target = str(sample["ground_truth"]["parent_asin"])
            aisle = official.coarse_category(self.index[1].get(target, []))
            session.update(
                sample=effective,
                target=target,
                disclosed=set(),
                boundary_used=False,
                override_applied=sample["scenario_type"] != "intent_override",
                next_said=official.initial_message(effective, aisle, session.setdefault("disclosed", set())),
                scenario=str(sample["scenario_type"]),
                sample_id=str(sample["sample_id"]),
            )
            agent.reset(token, sample["user_profile"])
            session["profile"] = sample["user_profile"]
        else:
            agent.reset(token, {})
            session["profile"] = {}
        self.sessions[token] = session
        return session

    def step(self, token: str, said: str = "") -> dict:
        session = self.sessions.get(token)
        if session is None:
            return {"error": "unknown session"}
        if session["done"]:
            return {"error": "session finished"}
        agent = self.agent(session["strategy"])
        session["turn"] += 1
        turn = session["turn"]
        if session["mode"] == "official":
            said = session["next_said"]

        payload = trace_turn.observe(agent, token, said, turn, 10, self.display)
        payload["mode"] = session["mode"]

        if session["mode"] == "official":
            payload.update(self._advance(session, agent, payload, turn))
        elif session["mode"] == "hunt":
            payload.update(self._score_hunt(session, agent, payload, turn))
        elif turn >= 10:
            session["done"] = True
            payload["outcome"] = {"state": "out_of_turns"}
        return payload

    def _score_hunt(self, session, agent, payload, turn) -> dict:
        """Apply the organizer's stopping rule to a session a person is driving.

        Identical to `_advance` in the part that matters -- first turn the target
        appears in the ten, and the rank it appears at -- minus the simulated
        customer, because in this mode the next message is typed by a human.
        """
        target = session["target"]
        ranked = official.normalize_recommendations(
            [{"parent_asin": r["parent_asin"]} for r in payload["recommendations"]],
            agent.catalog.ids,
        )
        if target in ranked:
            session["done"] = True
            rank = ranked.index(target) + 1
            return {"outcome": {"state": "hit", "rank": rank, "turn": turn,
                                "target": target, "target_title": session["target_title"],
                                "reciprocal_rank": round(1.0 / rank, 4)}}
        if turn >= 10:
            session["done"] = True
            return {"outcome": {"state": "miss", "target": target,
                                "target_title": session["target_title"]}}
        return {}

    def _advance(self, session, agent, payload, turn) -> dict:
        """Run the organizer's customer policy forward exactly as the scorer does."""
        target = session["target"]
        ranked = official.normalize_recommendations(
            [{"parent_asin": r["parent_asin"]} for r in payload["recommendations"]],
            agent.catalog.ids,
        )
        if session["override_applied"] and target in ranked:
            session["done"] = True
            rank = ranked.index(target) + 1
            return {"outcome": {"state": "hit", "rank": rank, "turn": turn,
                                "target": target, "target_title": self._title(agent, target),
                                "reciprocal_rank": round(1.0 / rank, 4)}}
        if turn >= 10:
            session["done"] = True
            return {"outcome": {"state": "miss", "target": target,
                                "target_title": self._title(agent, target)}}

        behavior = session["sample"].get("behavior") or {}
        override = behavior.get("override") or {}
        if not session["override_applied"] and turn + 1 == int(override.get("turn", 3)):
            session["override_applied"] = True
            if override.get("new_value"):
                session["disclosed"].add(str(override["new_value"]))
            session["next_said"] = str(override.get("message", ""))
            return {"next_is_override": True}
        session["next_said"], session["boundary_used"] = official.customer_reply(
            session["sample"], payload["ask_attribute"], session["disclosed"], session["boundary_used"]
        )
        return {}

    @staticmethod
    def _title(agent, parent_asin: str) -> str:
        """The hidden target, revealed only once the session is over.

        Never sent while the session is live: the spec is explicit that private
        intent cards, ground truth and simulator state are never handed to the
        agent, and a console that leaked the answer into the browser mid-session
        would be demonstrating something other than what gets scored.
        """
        try:
            return agent.catalog.title[agent.catalog.ids.index(parent_asin)]
        except Exception:
            return ""

    def catalogue(self) -> list:
        rows = []
        for sample in self.samples:
            rows.append({
                "sample_id": str(sample["sample_id"]),
                "scenario": str(sample["scenario_type"]),
                "difficulty": str(sample.get("difficulty_bucket") or ""),
                "tags": list((sample.get("user_profile") or {}).get("preference_tags") or []),
            })
        return rows


class Handler(BaseHTTPRequestHandler):
    world: World = None  # set in main()

    def log_message(self, *args) -> None:  # quieter console
        return

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, status: int = 200) -> None:
        self._send(json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html", "/console"):
            return self._send(_page(), "text/html; charset=utf-8")
        if self.path == "/api/samples":
            return self._json(self.world.catalogue())
        if self.path == "/api/reference":
            payload = _reference()
            payload["sample_count"] = len(self.world.samples)
            return self._json(payload)
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._json({"error": "bad json"}, 400)
        try:
            with LOCK:
                # One agent, many browser tabs: the pipeline keeps per-session
                # state in a dict keyed by token, but the recording wrappers in
                # trace_turn patch module-level names, so turns are serialised.
                if self.path == "/api/search":
                    return self._json({"results": self.world.search(body.get("q", ""))})
                if self.path == "/api/start":
                    session = self.world.start(
                        body.get("mode", "human"), body.get("strategy", "other"),
                        body.get("sample_id", ""), body.get("target", ""),
                    )
                    if "error" in session:
                        return self._json(session, 400)
                    return self._json({
                        "token": session["token"], "mode": session["mode"],
                        "strategy": session["strategy"],
                        "scenario": session.get("scenario", ""),
                        "sample_id": session.get("sample_id", ""),
                        "profile": session.get("profile", {}),
                        "opening": session.get("next_said", ""),
                        "target": session.get("target", ""),
                        "target_title": session.get("target_title", ""),
                        "target_category": session.get("target_category", ""),
                    })
                if self.path == "/api/step":
                    return self._json(self.world.step(body.get("token", ""), body.get("said", "")))
        except Exception as error:  # noqa: BLE001 -- a demo must not 500 silently
            return self._json({"error": f"{type(error).__name__}: {error}"}, 500)
        self._json({"error": "not found"}, 404)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    Handler.world = World()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\n  console  http://{args.host}:{args.port}\n  ctrl-c to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
