"""Optional LLM client. Pure standard library, off by default, fails open.

Why this file has no third-party import
---------------------------------------
`submission_rules.md` reserves the right to score entries with network access
disabled and under capped CPU, memory and wall clock, and warns that
"exceptions, invalid output, and timeouts may count as a miss". Those three
sentences decide the whole shape of this module:

  no dependency   an `openai` or `httpx` that will not install turns a working
                  entry into a zero. `urllib.request` speaks the same
                  `/chat/completions` contract and is already on the box.
  no key in code  the key is read from `os.environ` and from nowhere else. The
                  loader that puts it there lives in `eval/`, outside the
                  submission, because the rules say keys travel as environment
                  variables and never as committed files.
  no exception    every failure there is -- missing key, DNS, timeout, HTTP 500,
                  a body that is not JSON, an upstream error wrapped in a 200 --
                  returns `None`. The caller then does what it would have done
                  if this file did not exist.
  no unbounded    one hard deadline per call and a per-session call cap, both
      wait        enforced here rather than trusted to the server.

The cache is the other half of the determinism story
----------------------------------------------------
Responses are cached on disk keyed by the exact request, and the cache ships
with the submission. So the LLM path replays bit-for-bit on a grader's machine
with the network unplugged and no key set: every call that was recorded is a
hit, and any call that was not falls through to `None` and the deterministic
path. That is what lets us report one reproducible score for the offline
reference implementation and a mean +- sd for the live one, instead of asking a
reader to trust an unrepeatable run.

Reading a cache entry never touches the network, so `LLM_CACHE_ONLY=1` is a
complete offline mode rather than a promise.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "google/gemma-4-31b-it"

# Transient failures worth one more try. The list, and the reason the phrases
# sit next to the codes, both come from an earlier project of ours: OpenRouter wraps an upstream
# timeout in an HTTP **200** whose body is `{"error": {"code": 504}}`, so a
# client that only inspects the status line reads a gateway failure as a
# successful response that happens to contain no choices.
_RETRYABLE_CODES = {408, 429, 500, 502, 503, 504, 524}
_RETRYABLE_PHRASES = ("aborted", "timeout", "timed out", "gateway", "temporarily unavailable")

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def strip_think(text: str) -> str:
    """Drop `<think>...</think>` spans that reasoning models emit.

    Done by string surgery rather than by regex because an unterminated span is
    the common failure -- a model that hits its token ceiling mid-thought sends
    an opening tag and no closing one -- and the honest reading of that is that
    everything after the tag is thinking, not answer.
    """
    out = str(text or "")
    while _THINK_OPEN in out:
        head, _, tail = out.partition(_THINK_OPEN)
        if _THINK_CLOSE not in tail:
            return head.strip()
        out = head + tail.partition(_THINK_CLOSE)[2]
    return out.strip()


class Usage:
    """Per-session token counter.

    The response contract carries `usage: {prompt_tokens, completion_tokens}`
    and the rules ask entrants to disclose "model choice, approximate cost,
    token usage, latency". Reporting zeros because nothing was called is
    honest; reporting zeros because nobody counted is not. This is the counter,
    reset per session by the pipeline.
    """

    __slots__ = (
        "prompt_tokens",
        "completion_tokens",
        "calls",
        "cached",
        "seconds",
        "_reported_prompt",
        "_reported_completion",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.cached = 0
        self.seconds = 0.0
        # What `read()` has already handed to the caller. See `read()`.
        self._reported_prompt = 0
        self._reported_completion = 0

    def add(self, prompt: int, completion: int, seconds: float, cached: bool) -> None:
        self.prompt_tokens += int(prompt or 0)
        self.completion_tokens += int(completion or 0)
        self.calls += 1
        self.seconds += float(seconds or 0.0)
        if cached:
            self.cached += 1

    def read(self) -> dict:
        """What this *turn* spent -- not what the session has spent so far.

        The evaluator accumulates the field across turns
        (`total_prompt_tokens += usage["prompt_tokens"]`, local_evaluator.py),
        and the contract's own example shows a single response's counts. So a
        running total reported every turn is counted again on each later turn:
        a 3-turn session would report 3*c1 + 2*c2 + c3 instead of c1+c2+c3, and
        our 200 sessions read 245,279 tokens where 124,159 were spent. Handing
        back the delta since the previous read makes the harness's sum the true
        total, which is the number the disclosure rules are asking for.

        The cumulative counters stay on the object; `record.py` reads those.
        """
        prompt = self.prompt_tokens - self._reported_prompt
        completion = self.completion_tokens - self._reported_completion
        self._reported_prompt = self.prompt_tokens
        self._reported_completion = self.completion_tokens
        return {"prompt_tokens": prompt, "completion_tokens": completion}


class LLMClient:
    """One endpoint, one deadline, one cache. Returns text or `None`.

    `transport` exists so the fallback chain can be tested without a network and
    without a key: hand in a callable that returns a canned body and every
    branch below -- cache write, cache hit, malformed body, error body,
    exception -- is reachable from a test. The default transport is the only
    place in this package that opens a socket.
    """

    def __init__(self, config, transport=None) -> None:
        self.config = config
        self._transport = transport or _http_post
        self.usage = Usage()
        # Latched once a call has failed for a reason that will not change
        # within this process (no key, no network, cache-only). Retrying a
        # missing key on every turn of every session turns one impossible
        # request into 600 timeouts, which is how a fail-open layer becomes a
        # miss.
        self._disabled = False
        self._session_calls = 0
        self._last_call = 0.0
        self._cache_dir = self._resolve_cache_dir()

    # --- environment ---------------------------------------------------------
    @property
    def model(self) -> str:
        return (os.environ.get("HUNCH_MODEL")
                or self.config.llm_model
                or DEFAULT_MODEL)

    @property
    def base_url(self) -> str:
        internal = os.environ.get("INTERNAL_LLM_BASE_URL")
        return (internal or os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")

    @property
    def api_key(self) -> str:
        if os.environ.get("INTERNAL_LLM_BASE_URL"):
            return os.environ.get("INTERNAL_LLM_API_KEY", "")
        return os.environ.get("OPENROUTER_API_KEY", "")

    @property
    def cache_only(self) -> bool:
        """Replay recorded answers and never open a socket.

        This is the mode a grader gets by default: no key in the environment is
        the same thing as cache-only, because a call without a key could only
        fail. `LLM_CACHE_ONLY=1` asks for it explicitly, which is what the
        offline reference run does even on a machine that has a key.
        """
        return os.environ.get("LLM_CACHE_ONLY", "").strip() not in ("", "0", "false", "False")

    def _resolve_cache_dir(self) -> Path:
        override = os.environ.get("LLM_CACHE_DIR")
        if override:
            return Path(override)
        return Path(__file__).resolve().parent.parent / self.config.llm_cache_dir

    def can_answer(self) -> bool:
        """Could a call produce anything at all, before one is built?

        A key that can be used, or a cache that could hold the answer. Neither
        means the layer is inert on this machine, and the callers use it to skip
        building the prompt -- and, in `normalise.py`, an index -- for a question
        that has nowhere to go. Cheap and conservative: `True` here is permission
        to try, not a promise, and every caller still handles `None`.
        """
        if self._disabled:
            return False
        if self.api_key and not self.cache_only:
            return True
        return self._cache_dir.exists()

    # --- session bookkeeping -------------------------------------------------
    def start_session(self) -> None:
        self.usage.reset()
        self._session_calls = 0

    # --- the one entry point -------------------------------------------------
    def complete(
        self, messages: list, max_tokens: int = 96, temperature: float = 0.0
    ) -> str | None:
        """Model text for `messages`, or `None` meaning "carry on without me".

        `None` is not an error path bolted on the side -- it is the contract.
        Every caller in this package is written so that `None` produces exactly
        the output the deterministic system produced before this file existed,
        and that property is what makes the offline score and the online score
        two readings of one system rather than two systems.
        """
        try:
            return self._complete(messages, max_tokens, temperature)
        except Exception:
            # Nothing above this line may reach `agent.respond`. An exception
            # there is scored as a miss for the turn, and no amount of semantic
            # improvement pays for a lost session.
            self._disabled = True
            return None

    def _complete(self, messages: list, max_tokens: int, temperature: float):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            # Zero temperature is not a quality preference. It is the only way a
            # cached transcript and a live call can be the same experiment.
            "temperature": float(temperature),
        }
        key = _cache_key(payload)

        hit = self._cache_read(key)
        if hit is not None:
            self.usage.add(
                hit.get("prompt_tokens", 0), hit.get("completion_tokens", 0), 0.0, True
            )
            return hit.get("text")

        if self._disabled or self.cache_only or not self.api_key:
            # A miss with no way to fill it. Said with a return rather than a
            # raise, because the caller's fallback is the answer here.
            return None
        if self._session_calls >= self.config.llm_max_calls_per_session:
            # The budget is enforced by counting calls, not by trusting the gate
            # upstream to fire rarely. "Low token cost" is a claim that has to
            # be bounded by the code, not by a measurement of one run.
            return None

        self._throttle()
        started = time.perf_counter()
        body = self._request_with_retry(payload)
        elapsed = time.perf_counter() - started
        if body is None:
            return None

        text = _read_text(body)
        if text is None:
            return None
        usage = body.get("usage") or {}
        record = {
            "text": text,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "model": self.model,
        }
        self._session_calls += 1
        self.usage.add(record["prompt_tokens"], record["completion_tokens"], elapsed, False)
        self._cache_write(key, record)
        return text

    # --- transport -----------------------------------------------------------
    def _request_with_retry(self, payload: dict):
        """At most `llm_retries` extra attempts, and only while the clock allows.

        The budget is the point. A retry that starts at second 9 of a 10-second
        allowance is not resilience, it is a timeout with extra steps, and the
        evaluator scores a timeout as a miss.
        """
        deadline = time.perf_counter() + self.config.llm_budget_seconds
        attempts = 1 + max(0, self.config.llm_retries)
        for attempt in range(attempts):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.5:
                return None
            timeout = min(self.config.llm_timeout, remaining)
            try:
                body = self._transport(
                    f"{self.base_url}/chat/completions", payload, self._headers(), timeout
                )
            except Exception as error:  # noqa: BLE001 -- classified, then swallowed
                if attempt + 1 < attempts and _retryable(error):
                    continue
                return None
            # The HTTP-200-with-an-error-body case. It looks like success at the
            # status line and like a crash at the parse, and it is the failure
            # this endpoint actually produces most often.
            error_body = body.get("error") if isinstance(body, dict) else None
            if error_body:
                if attempt + 1 < attempts and _retryable(error_body):
                    continue
                return None
            return body
        return None

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # Identifies the caller without identifying the entrant: no name, no
            # email, nothing that makes this more than a request.
            "User-Agent": "techjam-conversational-search",
        }

    def _throttle(self) -> None:
        """Space calls out when the endpoint asks for it (free tiers do)."""
        interval = _float_env("HUNCH_MIN_INTERVAL", self.config.llm_min_interval)
        if interval <= 0:
            return
        wait = interval - (time.perf_counter() - self._last_call)
        if 0 < wait <= interval:
            time.sleep(wait)
        self._last_call = time.perf_counter()

    # --- cache ---------------------------------------------------------------
    def _cache_path(self, key: str) -> Path:
        # Sharded by the first two characters: a flat directory of a few
        # thousand files is slow to list on Windows and unpleasant in a diff.
        return self._cache_dir / key[:2] / (key + ".json")

    def _cache_read(self, key: str):
        try:
            path = self._cache_path(key)
            if not path.exists():
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            # A corrupt entry is a cache miss, not a failure. The alternative is
            # letting one bad file take out a whole run.
            return None

    def _cache_write(self, key: str, record: dict) -> None:
        try:
            path = self._cache_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        except Exception:
            # A read-only filesystem is a legitimate place to be scored on.
            return


def _cache_key(payload: dict) -> str:
    """Stable digest of the exact request.

    `sort_keys` matters more than it looks. Key order here comes from literals
    we control today, but a digest that depended on insertion order would
    silently invalidate every recorded answer the day someone reorders a dict,
    and the symptom would be a cache that quietly stopped hitting rather than an
    error anybody notices.
    """
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def _read_text(body: dict):
    try:
        choices = body.get("choices") or []
        message = (choices[0] or {}).get("message") or {}
        text = strip_think(message.get("content") or "")
        return text or None
    except Exception:
        return None


def _retryable(error: object) -> bool:
    code = None
    if isinstance(error, dict):
        code = error.get("code")
    elif isinstance(error, urllib.error.HTTPError):
        code = error.code
    try:
        if int(code) in _RETRYABLE_CODES:
            return True
    except (TypeError, ValueError):
        pass
    text = str(error).lower()
    return any(phrase in text for phrase in _RETRYABLE_PHRASES)


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _http_post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    """The only socket in the package. Raises; the caller classifies."""
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))
