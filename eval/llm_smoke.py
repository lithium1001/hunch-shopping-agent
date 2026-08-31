"""Prove the LLM fallback chain with fake responses, before any real key is used.

Every branch in `submission/src/llm.py` that can go wrong is exercised here
against a canned transport, because the branches that matter are exactly the
ones a live run will not show you: a working endpoint never produces the
HTTP-200-wrapped 504, and a machine with a key never produces the no-key path.
The reranker taught this lesson once already -- a layer that fails open is a
layer whose failures are silent, so they have to be provoked on purpose.

What each case asserts is the same one sentence in different clothes: **the
caller gets `None` and nothing raises**. That is the whole contract. The score
of the deterministic system is the floor under the LLM system precisely because
`None` means "carry on as before".

    python eval/llm_smoke.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

from src.config import DEFAULT  # noqa: E402
from src.llm import LLMClient, strip_think  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  ok    {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}  {detail}")


def ok_body(text: str = "leather", prompt: int = 30, completion: int = 4) -> dict:
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


class Recorder:
    """A transport with a script: each call pops the next scripted outcome."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, url, payload, headers, timeout):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else ok_body()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client(cache: Path, transport, **overrides) -> LLMClient:
    import os

    os.environ["LLM_CACHE_DIR"] = str(cache)
    os.environ["OPENROUTER_API_KEY"] = overrides.pop("key", "test-key")
    os.environ.pop("INTERNAL_LLM_BASE_URL", None)
    os.environ.pop("LLM_CACHE_ONLY", None)
    return LLMClient(DEFAULT.ablate(**overrides), transport=transport)


MESSAGES = [{"role": "user", "content": "normalise: trousers"}]


class Answering:
    """A client that always answers, with whatever you hand it."""

    def __init__(self, reply) -> None:
        self.reply = reply
        self.asked = 0

    def can_answer(self) -> bool:
        return True

    def complete(self, messages, max_tokens=96, temperature=0.0):
        self.asked += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class FakeState:
    """The three fields the two layers read, and nothing else."""

    def __init__(self) -> None:
        self.category = "Accessories Belts"
        self.constraints = ["Genuine Leather"]
        self.weights = {}
        self.utterances = ["it really has to be cowhide"]
        self.understanding = None
        self.grounded_last = 0


def _check_layers(root) -> None:
    """The failure modes that matter are the ones a live endpoint never shows.

    A working model returns a sentence and picks a number in range. What has to
    be proved is the other side: a model that raises, answers with prose where a
    number was asked for, picks an index off the end of the list, or returns a
    bulleted essay where a message was wanted. Each of those must leave the turn
    exactly as the deterministic system would have left it.
    """
    from src.config import DEFAULT
    from src.narrate import Narrator
    from src.normalise import Normalizer

    class Vocab:
        def terms_for(self, aisle, limit):
            return ["100% Leather", "Buckle closure", "Imported"]

        def lookup(self, term, aisle):
            return 3 if term in ("100% Leather", "Buckle closure") else 0

    def normalizer(reply, **overrides):
        config = DEFAULT.ablate(use_llm_normalise=True, **overrides)
        layer = Normalizer(None, config, Answering(reply))
        layer.vocabulary = Vocab()
        return layer

    state = FakeState()
    added = normalizer("1").augment(state, 0.0, 1)
    check("a valid pick is applied", added == ["100% Leather"], f"got {added}")
    check("and it reaches the query bag", "100% Leather" in state.utterances)

    for label, reply in (
        ("prose instead of a number", "I think it means leather"),
        ("an index off the end", "97"),
        ("an empty answer", ""),
        ("a refusal", "NONE"),
        ("an exception", RuntimeError("model exploded")),
    ):
        fresh = FakeState()
        got = normalizer(reply).augment(fresh, 0.0, 1)
        check(f"{label} adds nothing", got == [], f"got {got}")
        check(f"{label} leaves state untouched", fresh.constraints == ["Genuine Leather"])

    # An index that is real but names a term the aisle does not carry: the tool
    # check is the only thing standing between the model and a bad constraint.
    fresh = FakeState()
    got = normalizer("3").augment(fresh, 0.0, 1)
    check("a term the aisle does not carry is dropped", got == [], f"got {got}")

    class Catalog:
        title = ["Beltox Reversible Leather Belt"]

    def narrator(reply):
        return Narrator(DEFAULT, Answering(reply))

    spoken = narrator("Going on genuine leather, this one leads.").write(
        FakeState(), "other", Catalog(), [0], ["Genuine Leather"], True
    )
    check("a good sentence is used", spoken == "Going on genuine leather, this one leads.")

    for label, reply in (
        ("None", None),
        ("blank", "   "),
        ("too short to be a message", "ok"),
        ("an exception", RuntimeError("model exploded")),
    ):
        spoken = narrator(reply).write(
            FakeState(), "other", Catalog(), [0], [], False
        )
        check(f"{label} falls through to the deterministic layer", spoken is None)

    spoken = narrator(
        "- These are the closest matches for leather.\n- Anything else?"
    ).write(FakeState(), "other", Catalog(), [0], [], False)
    check(
        "a bulleted answer keeps its first real sentence",
        spoken == "These are the closest matches for leather.",
        f"got {spoken!r}",
    )
    spoken = narrator("- one\n- two\n- three").write(
        FakeState(), "other", Catalog(), [0], [], False
    )
    check("a list of fragments falls through instead", spoken is None)


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="llm-smoke-"))
    try:
        print("happy path")
        transport = Recorder(ok_body("leather"))
        llm = client(root / "a", transport)
        llm.start_session()
        check("returns the model's text", llm.complete(MESSAGES) == "leather")
        check("counts prompt tokens", llm.usage.prompt_tokens == 30)
        check("counts completion tokens", llm.usage.completion_tokens == 4)
        check("one live call", transport.calls == 1)

        print("cache")
        # Same request, same process: the second one must not reach the wire.
        check("second call is a cache hit", llm.complete(MESSAGES) == "leather")
        check("no second request", transport.calls == 1)
        check("hit is counted as cached", llm.usage.cached == 1)
        replay = client(root / "a", Recorder(ok_body("different")))
        replay.start_session()
        check("a fresh client replays the recording", replay.complete(MESSAGES) == "leather")

        print("cache-only mode (what a grader with no key gets)")
        import os

        os.environ["LLM_CACHE_ONLY"] = "1"
        offline = Recorder(ok_body("should never be reached"))
        cold = client(root / "b", offline)
        os.environ["LLM_CACHE_ONLY"] = "1"
        cold.start_session()
        check("miss with no network returns None", cold.complete(MESSAGES) is None)
        check("no socket was opened", offline.calls == 0)
        os.environ.pop("LLM_CACHE_ONLY", None)

        print("no key")
        nokey = client(root / "c", Recorder(ok_body()), key="")
        nokey.start_session()
        check("absent key returns None", nokey.complete(MESSAGES) is None)

        print("transient failures")
        # A 503 then a good body: the retry is the whole point of classifying.
        flaky = Recorder(urllib.error.HTTPError("u", 503, "busy", None, None), ok_body("ok"))
        retried = client(root / "d", flaky)
        retried.start_session()
        check("retries a 503 and succeeds", retried.complete(MESSAGES) == "ok")
        check("used both attempts", flaky.calls == 2)

        dead = Recorder(*[urllib.error.HTTPError("u", 503, "busy", None, None)] * 3)
        giveup = client(root / "e", dead)
        giveup.start_session()
        check("gives up after the retry budget", giveup.complete(MESSAGES) is None)
        check("does not retry forever", dead.calls == 2)

        print("the HTTP-200 error body (this endpoint's favourite failure)")
        wrapped = Recorder({"error": {"code": 504, "message": "aborted"}}, ok_body("late"))
        recovered = client(root / "f", wrapped)
        recovered.start_session()
        check("reads the body, not the status line", recovered.complete(MESSAGES) == "late")

        fatal = Recorder({"error": {"code": 400, "message": "bad request"}})
        rejected = client(root / "g", fatal)
        rejected.start_session()
        check("a 400 in the body is not retried", rejected.complete(MESSAGES) is None)
        check("only one attempt for a fatal error", fatal.calls == 1)

        print("malformed responses")
        for label, body in (
            ("no choices", {"choices": []}),
            ("no message", {"choices": [{}]}),
            ("empty content", ok_body("")),
            ("not a dict", []),
        ):
            junk = client(root / f"h-{label}", Recorder(body))
            junk.start_session()
            check(f"{label} returns None", junk.complete(MESSAGES) is None)

        print("hard failures never escape")
        boom = client(root / "i", Recorder(RuntimeError("socket exploded")))
        boom.start_session()
        check("an arbitrary exception returns None", boom.complete(MESSAGES) is None)

        print("per-session call cap")
        capped = Recorder(*[ok_body(f"v{i}") for i in range(10)])
        budget = client(root / "j", capped, llm_max_calls_per_session=2)
        budget.start_session()
        for i in range(5):
            budget.complete([{"role": "user", "content": f"q{i}"}])
        check("stops at the cap", capped.calls == 2, f"made {capped.calls}")
        budget.start_session()
        budget.complete([{"role": "user", "content": "q9"}])
        check("the cap resets per session", capped.calls == 3)

        print("the two layers that use it, fed rubbish on purpose")
        _check_layers(root)

        print("reasoning-model output")
        check("closed think span", strip_think("<think>hmm</think>answer") == "answer")
        check(
            "unterminated think span keeps only the prefix",
            strip_think("prefix<think>ran out of tokens") == "prefix",
        )
        check("plain text is untouched", strip_think(" answer ") == "answer")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n{PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
