# Submission bundle

Everything the organizer needs to score this entry. Self-contained: copy this
directory next to the official kit's `data/` and it runs.

```
submission/
  agent.py           Agent class the harness imports: contract guard only
  requirements.txt   empty by design (standard library only)
  src/
    config.py        every weight and ablation switch, in one place
    catalog.py       loads the frozen catalog, builds the in-memory indexes
    retrieval.py     BM25 + exact-phrase + purchase-likelihood prior, fused
    state.py         slot accumulation and intent-override decay
    policy.py        clarification strategy (which attribute to ask)
    value.py         expected information gain per attribute, from the catalog
                     schema -- it selects `other`, which is what we ship
    pipeline.py      wires the above into one turn
    narrate.py       the LLM writes `message` -- ON, and the only model in the
                     scoring path. Cannot move the score; see "Model policy"
    normalise.py     OPTIONAL LLM constraint translation -- off, priced, kept
    llm.py           standard-library HTTP client: hard timeout, disk cache,
                     returns None for every failure there is
    rerank.py        OPTIONAL cross-encoder layer -- off, and never imported
                     while it is off. See "The optional reranking layer" below
  cache/llm/         recorded model responses, so the LLM path replays offline
                     and bit-for-bit with no key and no network
```

## Interface

```python
from agent import Agent

agent = Agent("data/catalog.jsonl")     # builds indexes once (7-30 s, disk-bound)
agent.reset(session_id, user_profile)
agent.respond(session_id, user_message, turn=1, top_k=10)
```

Matches `docs/agent_api_contract.json`. `respond` never raises and never returns
a malformed dict: the evaluator scores an exception as a miss, so degrading to
a valid empty turn is strictly better than crashing.

## Requirements

- **Python 3.10+** (PEP 604 annotations; also verified bit-identical on 3.9.13)
- **No third-party dependencies of any kind**, including on the LLM path --
  the client is `urllib.request` from the standard library
- **No API key required.** With no key in the environment the model layer
  replays `cache/llm/` and, for anything not recorded there, falls back to a
  deterministic explanation. Nothing opens a socket in that mode.

As shipped, `use_rerank` is `False`, so `import torch` never executes at all and
`0.963303` is the score in every environment. Switched on, the layer still
resolves weights from a local cache only and latches itself off after one failed
load -- but at this operating point it is worth **-0.0119 (CI excludes 0)** under
the simulator's own wording, which is why it is off. Its four sets of measurements
are in `src/config.py` beside the switch.

## Design in one paragraph

Four components, fused by weighted sum: a coarse-category hard filter parsed from
the opening message; an exact-phrase inverted index over product feature strings;
BM25 over the full product text, and a purchase-likelihood prior derived from how
the session targets were sampled. Dialogue state accumulates constraints across
turns and, on an intent override, **down-weights** the earlier ones rather than
erasing them; erasing was the original behaviour and it cost 0.0514 paired
(`override=erase` in the ablation table), because this shopper never repeats a
requirement, so an erased slot is gone for the rest of the session. The
clarification policy asks one question per turn while still returning a full
ranked list, because the contract permits both and a question costs nothing.

## Model policy, cost and fallback

`submission_rules.md` asks entrants to disclose "model choice, approximate cost,
token usage, latency, and any fallback behavior", to say whether the system
requires network access, and to describe the offline fallback if there is one.
All of it, in one place.

**Model** `google/gemma-4-31b-it`, called over the OpenRouter
`/chat/completions` endpoint with `urllib.request`. The model id is read from
`HUNCH_MODEL` and the key from `OPENROUTER_API_KEY`; both are environment
variables and neither has a default in this repository. `INTERNAL_LLM_BASE_URL`
switches the whole thing to any other OpenAI-compatible endpoint.

**Where it is used, and where it is deliberately not.** One place: writing the
`message` field. The ranking, the retraction detector, the clarification policy
and the confidence gate are all deterministic and all measured
(`eval/ablation.py`). Two attempts to give a model a job that could earn points
were built and priced: the cross-encoder reranker (`src/rerank.py`), which ships
**off** because at the shipped operating point it costs 0.0119 with a CI that
excludes zero, and the constraint translator (`src/normalise.py`), which ships
**off** because its interval crosses zero in both conditions. Their numbers are in `src/config.py` next to the switches.

`message` is the one field the protocol accepts and does not score: the
simulator reads `ask_attribute` and "uses this field instead of guessing from
prose". So this cannot win a point, and the ablation table is the evidence
rather than the claim:

| arm | TechnicalScore | paired delta | 95% CI |
|---|---|---|---|
| full (model writes every message) | 0.963303 |   |   |
| `-llm_message` (deterministic explanation) | 0.963303 | +0.0000 | [+0.0000, +0.0000] |
| `-explain` (one fixed sentence per attribute) | 0.963303 | +0.0000 | [+0.0000, +0.0000] |

That top row is a live run: 200 sessions with the model actually writing every
message scores bit-for-bit what the offline run scores.

**Cost, tokens and latency.** Metered with a live key over the 200 public
sessions (`eval/record.py`), at the point where the agent used **2.55** turns per
session:

| | total | per session |
|---|---|---|
| calls | 510 | 2.55 (one per turn) |
| prompt tokens | 105,871 | 529 |
| completion tokens | 18,288 | 91 |
| model latency, live | 1,035 s | 5.2 s |
| model latency, replayed from cache | 0 s | 0 s |
| cost at list price | **$0.0158** | $0.000079 |

The shipped agent now converges in **2.285** turns, so it makes **457** calls
over the same 200 sessions rather than 510: about **10% less** of everything in
that table, or roughly **$0.014**. We have left the metered figures as metered
rather than scaling them and presenting the product as a measurement; per-session
cost is unchanged at $0.000079, because the model is called once per turn
whatever the turn count.

Extrapolated to an 800-session private set that is **$0.063**. The prompt is the
compressed session state: aisle, accumulated requirements, the leading item's
title, which of those requirements it literally carries, and whether the
confidence gate fired: never the transcript, which is why the bill is flat in
the number of turns.

**Network access is not required.** With no key in the environment the client
never opens a socket: it replays `cache/llm/`, and anything not recorded there
returns `None`. Verified three ways:

- `python eval/run_eval.py` with no key and no cache directory at all →
  `0.963303`, session records bit-identical to the run with the model on
- `python eval/record.py` a second time → every call served from cache, 0 s of
  model time (510 of them when it was metered, 457 at the shipped turn count)
- `python eval/llm_smoke.py` → 48 assertions covering no key, cache-only mode, a
  503 and its retry, an upstream 504 wrapped in an HTTP 200 body, four shapes of
  malformed response, an arbitrary exception, and the per-session call cap

**The fallback chain**, in order, each layer taking over silently when the one
above it produces nothing:

1. the model
2. `policy.explain_for()`: a deterministic explanation built from the same
   state: what we are going on, which requirement the leading product literally
   lists, and whether we are showing one item on purpose
3. `policy.phrase_for()`: the fixed prompt for the attribute

The whole chain sits inside one `try/except` and the last layer takes no
argument that can fail, so there is no input for which `message` is not a
string. That matters more than the wording: nothing written here can win a
point, but an exception raised here would still lose the turn.

**Bounds, enforced in code rather than assumed.** One request times out at 8 s;
one logical call including its single retry is capped at 12 s and will not start
a retry with less than 0.5 s left, because the rules say a timeout may be scored
as a miss. Live calls per session are capped by `llm_max_calls_per_session`.
`temperature` is 0, without which a cached replay and a live call would not be
the same experiment.

## The optional reranking layer

`src/rerank.py` blends a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`,
22M parameters) into the final ordering. **It is off by default, after being
switched on and then off again** -- and the second reversal was caused by a
change to a different setting entirely, not by anything about this layer.
Everything below is here so the switch, and the reason it is set the way it is,
can be inspected.

**What it is worth, measured in the live pipeline** (`eval/rerank_price.py`,
paired bootstrap on the same 200 sessions, blend weight chosen on the training
half of an offline replay and never refitted here):

| condition | what the shopper says | paired delta, all 200 | holdout 60 |
|---|---|---|---|
| `original` | the simulator's own sentences | **-0.0075** CI[-0.0182, +0.0026] | -0.0059 CI[-0.0264, +0.0148] |
| `synonym` | the same requirement in other words | **+0.0343** CI[+0.0208, +0.0481] | **+0.0323** CI[+0.0089, +0.0570] |

⚠️ **Both rows above were measured at `w_prior = 0.9`.** Re-priced at the shipped
2.5 they become **−0.0119** CI[−0.0226, −0.0021] (now significant) and **+0.0084**
CI[−0.0037, +0.0210] (no longer significant). A stronger prior already breaks the
ties the cross-encoder was breaking, which is why the layer ships off. Nothing in
`rerank.py` changed between those two measurements.

Read those two rows together. Under the simulator's own wording the model has no
job: the target is usually the one product that literally owns the feature string
the shopper quoted, so the exact-phrase channel is already right and the CI says
the model neither helps nor measurably hurts. Under `synonym` -- where that
channel goes dark and the failure is one of *ordering*, not retrieval, since
HitRate barely moves -- it is worth +0.03 and the interval clears zero on the
holdout alone.

**Why it still ships off.** `submission_rules.md` says official scoring "may
disable network access" and reserves the right to run entries under capped CPU,
memory and wall-clock. A dependency the organizer cannot install scores the whole
entry at zero; leaving it out gives up at most +0.03 in a condition we invented
ourselves. **That reading was wrong about the downside, and it was wrong because
we had asserted the failure path instead of running it.** The layer cannot cost
the entry: on an interpreter with neither `torch` nor `transformers`,
`use_rerank=True` scores the lexical number / HR 1.000 -- identical to
`use_rerank=False` to every digit, with no exception escaping and no wall-clock
cost. With the downside pinned at zero only the upside varied, and for a while
the default was on for that reason. Then `w_prior` moved (see `src/config.py`)
and the upside went with it: the original-wording cost became a significant
−0.0119 and the `synonym` gain stopped clearing zero, so the layer ships off
again. The premise that was wrong -- "a missing dependency zeroes the entry" --
is still wrong, and that is why the switch is a switch rather than a deletion.

**It is already off**, which is also the state to want if a grader reports a
resource cap that a lazily-loaded MiniLM would breach. Nothing needs doing; the
explicit form is:

```python
agent = Agent("data/catalog.jsonl", DEFAULT.ablate(use_rerank=False))
```

**How to switch it on** (the same call the eval tools make):

```python
from agent import Agent
from src.config import DEFAULT

agent = Agent("data/catalog.jsonl", DEFAULT.ablate(use_rerank=True))
```

or, in any of the eval tools that take config overrides:

```bash
python eval/robustness.py --tag rr --set use_rerank=true
python eval/exposure.py --set use_rerank=true       # the condition it is for
python eval/rerank_price.py                         # both conditions, paired
```

**What it needs when on.** `torch` and `transformers`, plus a *locally cached*
snapshot of the model (`rerank_model_dir` points at one explicitly if the cache
is elsewhere). **The 88 MB snapshot is not in this repository**, and
`HF_HUB_OFFLINE` is set before the import, so the layer never downloads it:
on a machine without those weights the switch being on changes nothing.
Measured on all 200 sessions, both ways:

| environment | score | HR@10 | MRR | per session |
|---|---|---|---|---|
| no `torch`: what a clean scoring machine sees | **0.963303** | 1.000 | 0.9633 | 25 ms |
| `torch` + cached snapshot, switch forced on | 0.951434 | 1.000 | 0.9264 | 346 ms |

**0.963303 is the number to reproduce**, and it is the standard-library path.
At `w_prior = 0.9` the model cost 0.0075 under the simulator's own wording (CI
crossing zero) and earned +0.0343 in the `synonym` condition, which is why it
once shipped present and on rather than absent. At the shipped 2.5 those are
−0.0119 (significant) and +0.0084 (not), which is why it now ships present and
off. HitRate is 1.000 either way.

**What it does when those are missing.** Nothing, silently, and the lexical order
goes out unchanged. `Reranker.order` returns `None` for every failure there is --
no torch, no snapshot, a model that throws mid-batch -- and latches itself off so
the next 600 turns do not retry a missing import. Switching `use_rerank` on with
no torch installed reproduces the default score bit for bit (0.963303), which is
the test we ran rather than a claim we are making.

**Offline behaviour.** `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` are set before
the import and the weights are resolved by filesystem path, so the layer never
reaches for the network even when it is on. An air-gapped machine behaves exactly
like one with the cable pulled: the model loads from the local cache, or the
layer disables itself.

## Reproducing the numbers

From the repository root, not this directory: see [../README.md](../README.md).
