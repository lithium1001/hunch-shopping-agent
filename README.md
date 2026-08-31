# Conversational Shopping Copilot

A multi-turn shopping agent for the **TikTok TechJam 2026 Conversational
E-Commerce Search** challenge. A shopper opens with something vague: *"I'm
looking for pants"*, and the agent narrows 50,000 products down by asking, one
turn at a time, trying to put the right product first as early as possible.

```
TechnicalScore  0.963303        HR@10  1.000        MRR  0.963345
MTTC  2.29 turns                misses 0 / 200      ~25 ms per session
zero third-party dependencies   runs offline with no API key
```

Verified with the organizer's own CLI (`python -m evaluator.local_evaluator`)
from a clean directory, not only through our harness.

The interesting result is not the score. It is that **clarification is the
largest single lever in the system**: switching it off costs `−0.1576`, half
again as much as the next component, and everything else in the design follows
from that.

That sentence used to be stronger, and the story of how it weakened is in
[METHOD.md §3.1](METHOD.md). For most of this project we wrote *"asking
outprices the entire retrieval stack"*, on numbers that supported it: `−0.2460`
against four channels summing to `0.2272`. Re-weighting one prior moved both
figures and reversed that particular comparison. The design did not change: it
was chosen against the biggest single lever, and it still is, but the slogan
did, so we retired it.

📄 **[METHOD.md](METHOD.md)**: the full report: every design decision with its
paired-bootstrap confidence interval, a 36-arm ablation table, three falsified
ideas, one working layer we measured and shipped switched off, one default we
reversed by measuring its failure path, and seven limitations.

---

## Setup

**Python 3.10+.** Also verified bit-identical on 3.9.13.

**There are no dependencies to install.** `submission/requirements.txt` is empty
by design: including on the LLM path, where the client is `urllib.request` from
the standard library.

```bash
git clone <this repo>
cd <this repo>
```

**Neither the catalog nor the organizer's kit is in this repository.** The
catalog is a 58 MB frozen artifact distributed under the attribution terms of
the Amazon Reviews 2023 dataset (McAuley Lab, UCSD), and the submission rules
ask entrants not to ship copied organizer files. Download the
[participant kit](https://github.com/TechJam2026/techjam-conversational-search)
and unpack it **whole** under `official_starter_kit/`, so that all three of
these resolve from the repository root:

```
official_starter_kit/evaluator/local_evaluator.py
official_starter_kit/starter/agent.py
official_starter_kit/data/catalog.jsonl
```

All three matter: the evaluator imports the kit's own starter agent at module
load, so copying out just `evaluator/` and `data/` is not enough. Extra
directory levels inside `official_starter_kit/` are fine, because the release
zip and the GitHub archive nest differently and the harness searches for
whichever directory holds `evaluator/`.

Verify you have the same artifact we scored against:

```bash
sha256sum official_starter_kit/data/catalog.jsonl
# da979b05a68af864cb0dcf9ee6a81c010c7e66a57978ad286c7a2e005fc69a67
```

50,000 lines, 60,546,327 bytes.

The catalog is never written to: the competition rules make it strictly
read-only, and nothing in `submission/` opens it for anything but reading.

### Configuration

Everything is optional. **With no environment variables set, the agent runs
fully offline and never opens a socket.**

| variable | default | what it does |
|---|---|---|
| `OPENROUTER_API_KEY` | unset | Enables live model calls for the `message` field. Unset = replay from the shipped cache, then fall back to a deterministic explanation |
| `HUNCH_MODEL` | `google/gemma-4-31b-it` | Which model writes the shopper-facing sentence |
| `LLM_CACHE_DIR` | `submission/cache/llm` | Recorded responses, so the model path replays bit-for-bit with the network unplugged |

The key is read from the environment and from nowhere else: never from a
committed file.

---

## Run

```bash
# score the agent on the 200 public sessions
python eval/run_eval.py
```

```json
{
  "sample_count": 200,
  "hit_rate_at_10": 1.0,
  "mrr": 0.963345,
  "mttc": 2.285,
  "efficiency": 0.8715,
  "recommended_technical_score": 0.963303,
  "reported_token_usage": {
    "prompt_tokens": 55164, "completion_tokens": 9469, "total_tokens": 64633
  },
  "scenario_metrics": { "buying": {...}, "browsing": {...},
                        "boundary": {...}, "intent_override": {...} },
  "timing_seconds": { "index_build": ..., "per_session_ms": ~25 }
}
```

Using the agent directly:

```python
from agent import Agent

agent = Agent("data/catalog.jsonl")      # builds the indexes once, see below
agent.reset(session_id, user_profile)

agent.respond(session_id, "I'm looking for pants", turn=1, top_k=10)
```

An actual first turn, offline, with no key set: note that it returns **one**
product rather than ten, and says why:

```json
{
  "message": "Going on Pants, this is my single best guess. It lists “Pants”
              itself, which is what tips it. The runner-up is close behind, so
              I'd rather check with you than pad out a list I'm not sure of.
              Could you tell me a bit more about what matters most for this one?",
  "ask_attribute": "other",
  "recommendations": [{"parent_asin": "B078WMH6YB"}],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0}
}
```

That is the confidence gate firing (§ *How it works*), and the zeros are a real
count of a run that called nothing: not a hard-coded field.

The token counts above are what the shipped `cache/llm/` replays; the timings are
for this machine and will move. Everything else is bit-identical everywhere, and
with the cache removed entirely the score is unchanged and `reported_token_usage`
is all zeros.

`respond` never raises and never returns a malformed dict. The evaluator scores
an exception as a miss, so degrading to a valid turn is strictly better than
crashing.

---

## Scoring it the way the organizer does

`eval/run_eval.py` is our harness. It calls the organizer's `evaluate()`, so it
agrees with the official CLI to every digit, but the CLI is the path that
actually gets scored, and it is worth running before you believe anything.

Copy this agent into the participant kit under the name the evaluator imports:

```bash
# from a directory that is NOT the kit and NOT this repo
mkdir scoring && cd scoring
cp -r <kit>/evaluator <kit>/data .
mkdir starter
cp <repo>/submission/agent.py     starter/agent.py
cp -r <repo>/submission/src       starter/src
cp -r <repo>/submission/cache     starter/cache      # optional: offline LLM replay

python -m evaluator.local_evaluator \
    --catalog data/catalog.jsonl \
    --dataset data/public_set.jsonl \
    --output result.json
```

```
recommended_technical_score  0.963303
hit_rate_at_10               1.0
mrr                          0.963345
mttc                         2.285
```

> ⚠️ **Run it from its own directory.** `python -m` puts the current directory
> first on the path, so if you run this inside the kit its own `starter/` shadows
> yours and you will score the weak baseline without being told.

**Another dataset (which is how the private set gets scored) is the same
command with two paths changed:**

```bash
python -m evaluator.local_evaluator \
    --catalog  path/to/other_catalog.jsonl \
    --dataset  path/to/other_sessions.jsonl \
    --output   result.json
```

Nothing in `submission/` is fitted to the 200 public sessions: the indexes are
built from whatever catalog is passed in, the session file is only ever read by
the evaluator, and there is no public-set file, id list or cached ranking in the
package: `grep -r "public_" submission/` returns nothing.

The one thing that *is* keyed to seen text is `cache/llm/`: 639 recorded model
responses, addressed by the hash of the request. On unseen sessions those miss
and the `message` field falls back to a deterministic sentence. That field is not
scored (the protocol reads `ask_attribute`, not prose), so a cold cache costs
nothing but latency: measured at **+0.0000, CI [0, 0]**.

**What it needs, and what it does without.** Python 3.10+ (verified
bit-identical on 3.9.13) and the standard library. No key, no network, no GPU. If
`OPENROUTER_API_KEY` is absent the model layer replays `cache/llm/` and falls
back to a deterministic sentence for anything not recorded there, without opening
a socket. Each session is ~25 ms. The one-off index build parses the 60 MB
catalog and is dominated by disk: 7 s on a warm SSD, 30 s on a cold one, once
per process either way.

---

## How it works

```
customer utterance
    │
    ├─▶ UNDERSTANDING      ground the sentence in the catalog, not in the
    │                      simulator's phrasing: match against 1,115 real
    │                      category names and 225,670 real feature strings.
    │                      Constraints accumulate across turns; changing your
    │                      mind down-weights them to 0.5 rather than clearing
    │
    ├─▶ RETRIEVAL          four channels, weighted sum (not intersection):
    │                      category filter · idf-weighted exact phrase (w=3.0)
    │                      · BM25 (w=1.0) · purchase-likelihood prior (w=2.5)
    │                      → also yields a confidence margin
    │
    ├─▶ DISPLAY DECISION   low margin and early in the session? show 1 product
    │                      instead of 10. A hit is scored at the rank it lands
    │                      on, so showing a list you don't believe in spends
    │                      something you can't get back
    │
    ├─▶ CLARIFICATION      ask_attribute = "other", every turn
    │
    └─▶ MESSAGE            LLM → deterministic explanation → fixed phrase
```

Two model layers sit in the repository **switched off**, with their prices
published rather than asserted. The cross-encoder reranker had its default
reversed twice: on, then off again when an unrelated prior was re-weighted and
it turned from free (`−0.0075`, CI crossing zero) into a measurable loss
(`−0.0119`, CI excluding zero) without a line of it changing. The LLM constraint
normalisation layer translates correctly and prices negative. See
[METHOD.md §7](METHOD.md).

---

## Reproducing every number

Every figure in [METHOD.md](METHOD.md) has a command.

```bash
python eval/run_eval.py          # headline score, per-scenario, timing, tokens
python eval/ablation.py          # 36 arms, paired bootstrap 95% CIs
python eval/robustness.py        # five paraphrasings of the customer
python eval/exposure.py          # carrier rewording vs. constraint rewording
python eval/baseline_gap.py      # vs. a four-line patch to the official starter
python eval/exclusion_rescue.py  # what the missed-override insurance buys
python eval/rerank_price.py      # the reranker, priced in both conditions
python eval/normalise_price.py   # the LLM normalisation layer, priced
python eval/context.py           # dynamic context construction, four strategies
python eval/llm_smoke.py         # 48 assertions on the fallback chain
python eval/record.py            # live API run: real tokens, cost, latency
python eval/failures.py          # the miss list (currently empty)
```

Two disciplines are worth naming, because they changed our conclusions more than
once:

- **Nothing counts unless it is a paired bootstrap CI on the same sessions.**
  The noise floor here is `±0.0268`; several changes that looked like gains were
  not.
- **Every change is reported in two conditions**: the original wording and four
  paraphrases. A change that only wins on the public set's phrasing counts as
  not having won.

**Determinism.** Three `PYTHONHASHSEED` values × two interpreters × a venv with
nothing installed all produce `0.963303`, bit-identical, and so does the
organizer's CLI run from a directory containing nothing but the official kit and
this agent.

**One number that is environment-dependent, stated so it cannot surprise anyone.**
The optional reranker is **off** by default, so `0.963303` at ~25 ms is what a
clean checkout produces everywhere. Switched on, on a machine that has both
`torch` and a local snapshot of the model, the public set scores `0.951434` at
346 ms per session instead; which is why it is off. **`0.963303` is the figure
to reproduce.**

---

## Model, cost, and offline behaviour

*(The competition rules ask entrants to disclose model choice, cost, token usage,
latency and fallback behaviour.)*

| | |
|---|---|
| Model | `google/gemma-4-31b-it` (OpenRouter) |
| Used for | **the `message` field only**: the one field the protocol does not score |
| Effect on score | `+0.0000`, CI `[+0.0000, +0.0000]` |
| Tokens | live metering: 105,871 prompt + 18,288 completion per 200 sessions. The shipped offline replay reports 55,164 + 9,469 |
| Cost | **$0.0158 per 200 sessions** ($0.000079 each): metered at 2.55 turns/session; now 2.285, so ≈457 calls and ≈$0.014 |
| Latency | 5.2 s per session live · 0 s replaying from cache |
| **Network required** | **No.** No key, no socket, no third-party package |

The protocol states that the simulator reads `ask_attribute` and *"uses this
field instead of guessing from prose"*. So `message` is the one place a language
model can do what language models are for at a downside of exactly zero, and
the `-llm_message` ablation arm reading `+0.0000` is the evidence for that,
rather than a claim in a README.

The fallback chain is three deep inside a single `try/except`: the model, then a
deterministic explanation built from the same state, then a fixed phrase that
takes no argument that can fail. Every failure mode: missing key, DNS, timeout,
HTTP 500, non-JSON body, an upstream error wrapped in a 200: returns `None` and
the caller proceeds as if the module were not there.

---

## Layout

```
submission/            everything the organizer scores
  agent.py             the Agent class: contract guard only
  requirements.txt     empty, by design
  src/
    config.py          every weight and ablation switch, in one place
    catalog.py         loads the frozen catalog, builds the in-memory indexes
    understand.py      reads slots by grounding utterances in the catalog
    state.py           per-session constraint state, accumulation and override
    retrieval.py       BM25 + exact phrase + popularity prior, fused
    policy.py          clarification strategy and display decision
    value.py           expected information gain per attribute, from the
                       catalog schema; it selects `other` on its own
    pipeline.py        wires the above into one turn
    narrate.py         the LLM writes `message` (on)
    normalise.py       LLM constraint translation (off, priced)
    rerank.py          cross-encoder layer (off, never imported while off)
    llm.py             stdlib HTTP client: one deadline, disk cache, fails open
  cache/llm/           recorded responses, so the model path replays offline

eval/                  the evaluation harness: every number in METHOD.md
demo/                  interactive console for walkthroughs (see below)
results/               recorded runs the report cites

METHOD.md              the full report
```

---

## The console

**`demo/` is not part of the submission.** Scoring never goes through it and it
adds no dependency to `submission/`. It exists so the system can be explained and
recorded rather than asserted.

```bash
python demo/serve.py          # http://127.0.0.1:8420
```

Standard library only, like everything else here. It builds the same indexes the
agent does, so the first request waits for the one-off index build. It needs the
50,000-product catalog
on disk, which is why it runs locally and is not a hosted URL: the static
walkthrough page below is the shareable artefact.

**Two ways in:**

| mode | who is the customer |
|---|---|
| **Official session** | the organizer's simulated shopper, driven by the real evaluator loop and stopped by the real stopping rule. Pick any of the 200 public sessions |
| **Free play** | you are. Search the catalog, pick a target, then describe it in your own words without naming it. The same stopping rule applies: the session ends the turn your target enters the ten, at the rank it entered |

The middle column is the point of the thing. For every turn it shows the whole
call chain; what was understood from the sentence, how the candidate pool
narrowed, what each of the four channels scored, whether the confidence gate
fired and why, which question was chosen and why. There is a switch for
`ask=other` against `ask=value` so the clarification policy can be compared live.

**Free play is where the benchmark's blind spot shows.** Category parsing is
200/200 on the official openers and 0/3 on hand-written human ones, because real
people do not open by naming a product type. When the aisle is unknown the agent
asks with clickable category options instead of a free-text question: a path
that never fires on the official set.

### The static walkthrough page

```bash
python demo/build.py --pages     # writes demo/index.html and docs/index.html
```

One self-contained HTML file with all 200 sessions inlined: no server, no
network, no build step. `docs/index.html` is what GitHub Pages serves. Deployment
options are in [demo/DEPLOY.md](demo/DEPLOY.md).

---

## Limitations

Named here because they are real; the full list is in
[METHOD.md §8](METHOD.md).

- **The largest known hole is constraint rewording.** When the shopper expresses
  the *same requirement in different words*: *pants → trousers*, *leather →
  cowhide*: the score drops `−0.0404`, down from `−0.0747` before the prior
  was re-weighted. The failure is in ranking, not retrieval:
  the pool still contains the target, it just stops being first. The one layer
  layer that used to close about half of it (the cross-encoder reranker) no
  longer does at this operating point, and ships off.
- **Category parsing assumes a shopper who names a product type.** On
  hand-written human openers it parses 0/3 where it parses 200/200 on the
  benchmark: an exposure that is real for real users and invisible here.
- **The popularity prior exploits how sessions were sampled.** Defensible on its
  own terms, but it would behave differently against a differently-drawn
  population.
- **Every dialogue-policy conclusion rests on one simulator's reply policy.**

---

## Contributors

**Solo entry**; one participant, responsible for the agent, the evaluation
harness, the demo console and the report. See
[METHOD.md § Team contributions](METHOD.md) for the detail the submission rules
ask for.

---

## Acknowledgements

Product catalog and evaluation harness: **TikTok TechJam 2026**, derived from the
**Amazon Reviews 2023** dataset (McAuley Lab, UC San Diego). The catalog is used
under the organizer's participant terms and is not redistributed here.
