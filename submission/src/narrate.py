"""The LLM writes what the shopper reads. The one place a model is unambiguously
the right tool and cannot cost a point.

Why here
--------
The protocol is explicit about which field it scores: the simulator reads
`ask_attribute` and "uses this field instead of guessing from prose". `message`
is validated for type and then ignored. So this is the only component in the
system where a language model is doing the thing language models are for --
writing a sentence a person will read -- with a downside of exactly zero. The
`-explain` ablation arm exists to demonstrate that rather than assert it: an arm
that reads +0.0000 is evidence, a claim in a README is not.

That is also why it is the layer that ships on. The competition brief names
transparent recommendation explanations as an innovation direction, the rules
ask entrants to disclose "model choice, approximate cost, token usage, latency,
and any fallback behavior", and until this file existed our answer to all four
was a zero produced by having called nothing. The normalisation layer next door
was the honest attempt to put a model somewhere it could win points; it was
measured, it did not, and it is off. This one is not competing for points and
does not need to.

What it is told, and what it is not trusted with
-------------------------------------------------
The prompt is the compressed state -- aisle, accumulated requirements, the
leading product's title, which requirements that product literally carries, and
whether the confidence gate fired -- and not the transcript. That is the
`Compress` and `Isolate` pair from the same lecture the context work came from,
and it is measured rather than assumed: `eval/context.py` prices the same
compression on the retrieval side at 64% fewer tokens for -0.0090, and here it
costs nothing at all because nothing downstream reads this text.

Two things it is not allowed to do. It never sees or writes a `parent_asin`: the
recommendation list is built before this runs and is not passed in, so there is
no path by which a hallucinated identifier could reach the response and be
scored as an invalid recommendation. And it never gets the last word on whether
there is a message -- `None` from the client, an empty reply, or a reply that
does not look like a sentence all fall through to the deterministic
`policy.explain_for`, which is built from the same state and says the same
things in fixed words.
"""

from __future__ import annotations

_SYSTEM = (
    "You are a shopping assistant talking to one customer. You are given what "
    "the assistant currently believes and what it is about to show. Write the "
    "one thing the customer should read: what you are going on, why the first "
    "item leads, and the question you need answered next. If you are showing "
    "only one item, say that it is a single best guess and that you would "
    "rather check than pad the list. Two sentences at most, plain and specific, "
    "no lists, no markdown, no product IDs, no invented details."
)


class Narrator:
    """Writes `message`, or returns None and lets the deterministic layer write it."""

    def __init__(self, config, llm=None) -> None:
        self.config = config
        self.llm = llm

    def write(self, state, attribute, catalog, ranked, matched, deferred, options=None):
        try:
            return self._write(
                state, attribute, catalog, ranked, matched, deferred, options
            )
        except Exception:
            return None

    def _write(self, state, attribute, catalog, ranked, matched, deferred, options):
        if not self.config.use_llm_message or self.llm is None:
            return None
        if not self.llm.can_answer():
            return None
        reply = self.llm.complete(
            _prompt(state, attribute, catalog, ranked, matched, deferred, options),
            max_tokens=self.config.llm_message_tokens,
        )
        return _clean(reply, self.config.llm_message_chars)


def _prompt(state, attribute, catalog, ranked, matched, deferred, options=None) -> list:
    """The state, compressed. Not the transcript.

    Everything here is something the system already computed for its own
    reasons: the aisle came from the category parser, the requirements from the
    slot extractor, `carries` from the same `Retriever.matches` the phrase
    channel scores with, and `showing` from the confidence gate. The model is
    given the reasoning, not asked to reconstruct it -- which is what keeps two
    sentences of prose from becoming a second, unmeasured opinion about the
    ranking.
    """
    lines = [f"Aisle: {state.category or 'not established yet'}"]
    wants = [c for c in state.constraints if str(c or "").strip()][:6]
    lines.append(
        "Customer's requirements so far: " + ("; ".join(wants) if wants else "none stated yet")
    )
    if ranked:
        title = _title(catalog, ranked[0])
        if title:
            lines.append(f"Leading item: {title}")
    if matched:
        lines.append("It literally lists: " + "; ".join(matched[:3]))
    lines.append(
        "Showing: one item only, because the top two scored too close to call"
        if deferred
        else f"Showing: {len(ranked)} items"
    )
    if options:
        # The choices are computed by `policy.category_options` from the live
        # ranking, and the model is told to offer exactly those. It may reword
        # the sentence around them; it may not invent an aisle, because an aisle
        # that is not a `coarse_category` key is one the filter cannot use.
        lines.append(
            "The aisle is still unknown and the search is running over the whole "
            "catalog. Ask which of these it is, using exactly these names and no "
            "others, and say they can name something else instead: "
            + "; ".join(options)
        )
    elif attribute:
        lines.append(f"You must end by asking about: {attribute}")
    else:
        lines.append("You are not asking a question this turn.")
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _title(catalog, index: int) -> str:
    """The leading product's own name, from the index built at load.

    Deliberately not `Catalog.text_for`, which is the reranker's buffer: that
    one is materialised on first use at whatever length the first caller asked
    for, so naming a product here would have quietly capped the reranker's
    reading at explanation length. Two callers, two lifetimes, two fields.
    """
    titles = getattr(catalog, "title", None)
    if not titles or index >= len(titles):
        return ""
    return str(titles[index]).strip()[:120]


def _clean(reply, limit: int):
    """Accept a sentence, reject a performance.

    A model asked for two sentences sometimes returns a bulleted plan, a
    preamble, or a paragraph with an ID in it. Rather than parse those, this
    takes the first non-empty line, strips list markers and quotes, caps the
    length, and returns None if what is left is too short to be a message --
    at which point `policy.explain_for` writes it instead. Cheap to check, and
    the fallback is genuinely good, so there is no reason to accept anything
    doubtful.
    """
    text = str(reply or "").strip()
    if not text:
        return None
    for line in text.splitlines():
        line = line.strip().lstrip("-*•0123456789. ").strip('"').strip()
        if len(line) >= 20:
            return line[:limit].strip()
    return None
