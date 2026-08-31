# Ask Before You Rank: Clarification Policy and Confidence-Gated Display in a Multi-Turn Shopping Agent

**TikTok TechJam 2026: Conversational E-Commerce Search**

TechnicalScore **0.963303** · HR@10 **1.000** · MRR **0.963345** · MTTC **2.29** ·
0 misses in 200 sessions · zero third-party dependencies · ~25 ms per session.

---

## 1. Introduction

### 1.1 The task, and the one thing the scoring formula tells you

A simulated shopper opens with something vague (*"I'm looking for pants"*) and the
agent has up to 10 turns to surface the right product out of 50,000, asking
clarifying questions along the way. The official formula
(`evaluator/local_evaluator.py:279`):

```
TechnicalScore = 0.50 · HR@10  +  0.30 · MRR  +  0.20 · Efficiency
Efficiency     = clip((11 − MTTC) / 10, 0, 1)        MTTC = mean turn of first hit
```

Three properties fall out of it, and all three changed our design:

| Property of the metric | What it forces |
|---|---|
| **MRR is scored at the hit turn only.** The session ends the moment the target appears in the list; the rank is then locked | Putting a product on screen is an **irreversible spend**. A hit at position 7 is not "a hit"; it is permanently 1/7 |
| **Turns are cheap.** One extra turn costs `0.20 × (1/10) / 200 = 0.0001`. Lifting one session from rank 3 to rank 1 gains `0.30 × (2/3) / 200 = 0.0010` | **The exchange rate is 10:1 in favour of spending turns to buy rank.** And we use 2.29 of the 10-turn budget |
| **HR@10 is half the score, and we are already at 1.000** | Every remaining point is in MRR and turn count. **Any change that costs HR is not worth taking**, however much MRR it buys |

The second property is the counter-intuitive one. In a normal recommender,
showing a few more candidates is free insurance. Under this protocol it is not.

### 1.2 Contributions

1. **A clarification-first architecture, and the discovery that our own
   headline for it was operating-point dependent.** Switching off clarification
   costs **0.1576**: still the largest single component, 1.5× the next one. At
   the operating point we shipped for most of the project it cost **0.2460**
   against a retrieval stack summing to 0.2272, and we said "asking outprices
   the entire retrieval stack". Re-weighting one prior reversed that specific
   comparison. The finding survived; the slogan did not. (§3.1)
2. **Confidence-gated display ("deferred display").** The agent estimates its own
   certainty and shows **1 product instead of 10** when it is not confident.
   Worth **+0.0824**, and we report the failure arm where pushing it further
   breaks HR. (§3.2)
3. **Belief decay instead of erasure**, applied twice: to constraints on intent
   override, and to the shown/rejected set. The intuitive implementation (erase)
   costs **−0.0514**; with a missed retraction, un-decayed exclusion costs
   HitRate **0.100 against 1.000**. (§3.3, §3.4)
4. **Grounding in the catalog rather than the simulator**, which costs
   **+0.0046** to switch off (CI crosses 0; it used to be a measurable loss and
   is no longer) and bought a cross-wording spread of **0.0053**. (§3.5)
5. **A constraint-level exposure instrument** (`eval/exposure.py`) that did not
   exist before, which showed that our own five paraphrase arms were only
   testing the *carrier sentence* and never the requirement itself, and which
   then reversed our verdict on semantic reranking. (§6.1, §7.1)
6. **Measured-but-not-shipped results as first-class output.** Three ideas were
   falsified, one working layer is shipped switched off, and one default was
   reversed by measuring the failure path instead of assuming it: each with a
   price and a stated reason. (§7)

---

## 2. System architecture

Built once per process (7-30 s, disk-bound), shared across all sessions; the catalog is never
mutated.

```
customer utterance
    │
    ├─▶ ① UNDERSTANDING            understand.py / state.py
    │      category grounding    match the sentence against 1,115 real catalog
    │                            category names: not a regex over an opener
    │      constraint grounding  longest span of a clause that is genuinely a
    │                            product feature string somewhere in the catalog
    │      override detection    discourse markers ("actually", "instead"),
    │                            not the simulator's literal prefixes
    │      accumulation          constraints persist across turns; on override
    │                            old ones are down-weighted to 0.5, not cleared
    │
    ├─▶ ② RETRIEVAL               retrieval.py: four channels, weighted SUM
    │      category hard filter  50,000 → median 184 candidates (p75 385, max 1,354)
    │      exact-phrase channel  w=3.0, idf-weighted over 225,670 feature strings
    │      BM25                  w=1.0, full product text
    │      purchase-likelihood   w=2.5
    │      └ also yields margin = score(rank1) − score(rank2)
    │
    ├─▶ ③ LLM CONSTRAINT NORMALISATION   normalise.py: OFF (priced, §7.2)
    ├─▶ ④ CROSS-ENCODER RERANK          rerank.py: OFF (priced, §7.1)
    │
    ├─▶ ⑤ DISPLAY DECISION        policy.py
    │      margin small AND turn ≤ 3  →  show 1 product
    │      otherwise                  →  show 10
    │      already-shown products decay to the tail rather than being deleted
    │
    ├─▶ ⑥ CLARIFICATION           ask_attribute = "other", every turn
    │
    └─▶ ⑦ MESSAGE                 narrate.py → LLM → explain_for() → phrase_for()
```

`agent.py` wraps the whole thing: `respond` never raises and never returns a
malformed dict, because the evaluator scores an exception as a miss. **This is a
contract measure, not a scoring measure**: under fault injection it actually
reads 0.0023 *lower* than the unguarded path.

**Why weighted sum and not intersection.** The simulator puts synthesised
constraints in the shopper's mouth (`"color: black"`, `"budget around $29.99"`).
Intersecting on all accumulated constraints empties the candidate set on
**139 of 200 sessions**. Soft weighting keeps the signal without the cliff.

**Why the phrase channel is weighted 3.0.** What the shopper says is a verbatim
slice of the target's own `features`/`details` text. The phrase index has
225,670 keys, of which **202,824 belong to exactly one product**: hitting a
sole-owner string is almost a naming. IDF weighting makes boilerplate like
"Imported" worthless.

**Why there is a popularity prior.** Targets are drawn 5-core leave-last-out, so
their `rating_number` has median **6,846** against a catalog median of **12**.
This is a property of how the sessions were constructed, and we model it as a
purchase-likelihood prior.

> **It is a property of the pipeline, not a memorisation of the public targets.**
> The organizer's webinar (slide 5) publishes the construction: 2,524,981
> leave-last-out records → 10,187 catalog-joined → 1,406 candidate targets →
> 200 public + 800 private, and slide 6 states the release was verified at **0
> public/private user overlap and 0 target overlap**. So the private targets are
> 800 products this prior has never seen, drawn by the same selection rule that
> makes the public ones popular. The prior transfers because the *sampler* is
> shared; it would not transfer to a differently-drawn population, which is
> Limitation 3.

---

## 3. Design decisions, each with its price

Every Δ below is a **paired bootstrap 95% CI** over the same 200 sessions
(`python eval/ablation.py`, `results/ablation_v10.json`), not a point estimate.
**Noise floor: ±0.0268.** Full 36-arm table in Appendix A.

### 3.1 Treat it as a dialogue problem, not a retrieval problem

Ask a clarifying question every turn, and always ask `ask_attribute="other"`.

The simulator yields **2 constraints** when asked `"other"` and **1** (sometimes
0) when asked a specific attribute. Asking is also free: the response contract
carries a question *and* a full ranked list, so we never trade a recommendation
slot for a question.

| arm | Δ | 95% CI |
|---|---|---|
| `ask=none` (never ask) | **−0.1576** | [−0.1938, −0.1250] |
| `ask=ladder` (walk the attribute ladder) | **−0.0568** | [−0.0719, −0.0437] |
| four retrieval channels, priced individually and summed | −0.2047 | ⚠️ ablations are not additive; order-of-magnitude only |

`other` was hand-set from this measurement. To show that it is derivable rather
than assumed, `src/value.py` estimates expected information gain per attribute
from the catalog's own key-value `details` schema (never from the simulator) 
and **selects `other` on its own** (`ask=value` arm: **+0.0000, CI [0, 0]**).

#### The version of this claim we had to retract

For most of this project the top row read **−0.2460** and the bottom **−0.2272**,
and we wrote the obvious sentence: *one question outprices the entire retrieval
stack.* It opened the report, the deck and the demo page.

Then we re-weighted the popularity prior (`w_prior`, §3.6) and re-ran the same
table. Nothing changed sign. But the two numbers we had been comparing moved in
opposite directions, and the comparison reversed:

| | `w_prior = 0.9` | `w_prior = 2.5` (shipped) |
|---|---|---|
| cost of never asking | **0.2460** | 0.1576 |
| four channels, summed | 0.2272 | **0.2047** |
| | asking wins | the stack wins |

**What survives is the finding; what died is the slogan.** Clarification is still
the single most valuable component in the system, by 1.5× over the next one
(BM25 at 0.1070); it is *"more than any one thing we retrieve with"*, not *"more
than all of them together"*. The design it justified does not change, because
that design was chosen against the largest single lever and it still is.

Two things are worth taking from this beyond the correction itself. First, the
sum-of-channels figure was always flagged in the table above as non-additive and
order-of-magnitude only, and we leaned on it anyway, because it made a better
sentence. A caveat you print and then ignore is not a caveat. Second, this is
the **third** conclusion in this project that turned out to depend on where the
other knobs were sitting: dual-track routing had to be falsified at two operating
points before we believed it (§7), the reranker's verdict reversed when the
*condition* changed (§7.1), and now our headline. The habit that catches all
three is the same one: before believing a comparison, move something else and
run it again.

### 3.2 Confidence-gated display: the largest single gain

**+0.0824.** Compute `margin`; if it is small **and** we are within the first 3
turns, show only the top 1.

A list we do not believe in is not free: its positions 4–10 trade *next turn's
possible rank 1* for *this turn's certain rank 7*, at an exchange rate of 10:1.

**The signal is real:** `margin` discriminates "is top-1 the target" at
**AUC 0.845** (0.828–0.857 across the five wordings). Two intuitive alternatives
were falsified: candidate-pool size **AUC 0.533**, top-1 phrase share **0.476**.
both coin flips.

All three knobs were swept **on the train split only** (140/60 stratified):

| knob | train sweep | chosen | why |
|---|---|---|---|
| `defer_margin` | 0→0.8812, 3→0.9133, 6→0.9198, **11→0.9262**, 25→0.9255, 40→0.9255 | 11 | flat above 11; take the least-intervention end |
| `defer_top_n` | **1→0.9452**, 2→0.9383, 3→0.9262, 5→0.9045, 7→0.8881 | 1 | monotone, no interior optimum to hide in |
| `defer_max_turn` | 1→0.9144, 2→0.9452, **3→0.9513**, 5→0.9505, 10→0.9348 | 3 | see the failure arm below |

| arm | Δ | 95% CI | reading |
|---|---|---|---|
| `-defer` (always show 10) | **−0.0824** | [−0.0963, −0.0675] | what the component is worth |
| `defer=top3` (show 3 when unsure) | −0.0316 | [−0.0407, −0.0219] | the defensible compromise still gives up 2/3 of it |
| `defer=every_turn` | −0.0112 | [−0.0252, **+0.0006**] | ⚠️ **push further and it breaks**: MRR *rises* to 0.9707, but HR@10 falls 1.000 → 0.980: sessions run out of turns |

> The three sweeps above were run at `w_prior = 0.9`. Re-priced at the shipped
> operating point every arm keeps its sign and its significance, and the
> component is worth **more** than it was (−0.0668 → −0.0824): a stronger prior
> makes the leader easier to be wrong about early, which is exactly when the
> gate declines to fill the list.

> **Honesty requirement.** The motivation for this design is the *metric
> structure* (MRR scored at hit turn; turns weighted 0.20). The product
> rationale, "when a person is unsure they say *I think it's this one, check?*", 
> only became true afterwards. We do not present it the other way round.

### 3.3 Changing your mind means decay, not erasure

On override, previously accumulated constraints are down-weighted to **0.5**;
the category is kept.

The simulator **states each constraint exactly once and never repeats it**
(verified: 0/170 repetitions in buying/browsing/boundary). Clearing state
pretends the shopper never spoke, and that information is unrecoverable for the
rest of the session. "I changed my mind" means *those requirements now matter
less*, not *those requirements were never said*.

| arm | Δ | 95% CI |
|---|---|---|
| `override=erase` (clear: the intuitive implementation) | **−0.0514** | [−0.0775, −0.0284] |
| `override=erase-cat` (clear the category too) | **−0.0626** | [−0.0916, −0.0369] |

**0.5 is not an argmax.** Sweeping 0.5–1.0 on train moves the score by less than
0.0001; only *erasure* is distinguishable (−0.043). We take the most conservative
end of a flat region (a literal "discount") rather than paying for a reading.

**The policy the organizer's webinar asks for, priced.** Slide 7 of the Track 4
webinar defines the two agents by exactly this decision: *"Weak Agent: appends
contradictory words. Strong Agent: **replaces** black → white and running →
casual, then reranks."* Read literally, decaying to 0.5 leaves "black" in the
query and is the behaviour that slide calls weak, and the `override=erase` row
above cannot answer for us: it wipes *everything*, so it says nothing about a
targeted replacement that drops only the contradicted attribute and leaves the
rest at full confidence. We had never run that policy. `eval/override_mode.py`
runs it, and first asks whether the contradiction it repairs exists here at all:

| | measured on the 30 public override sessions |
|---|---|
| old and new value name the same attribute | **5 / 30** (the evaluator's `classify_constraint` and ours agree) |
| the *withdrawn* preference is still literally true of the target | **28 / 30** verbatim in the target's own text |
| the replacement is true of the target | **30 / 30** |

`behavior_for()` builds the retraction from a single intent card:
`old_value = soft_preferences[-1]`, `new_value = hard_constraints[0]`, so both
halves describe the same product. **The retraction is a change of emphasis, not
a contradiction**, and replacing therefore deletes evidence that is still
correct. The measurement follows the structure:

| policy | override sessions (n=30) | all 200 |
|---|---|---|
| **decay 0.5 (shipped)** | 0.9233 · HR **1.000** | 0.963303 · HR **1.000** |
| `targeted` (the webinar's strong agent) | 0.9247 · HR 1.000 · +0.0014 [−0.0136, +0.0177] | 0.9635 · HR 1.000 · +0.0002 [−0.0024, +0.0027] |
| `erase` | 0.5907 · HR 0.733 · −0.3326 [−0.4578, −0.2123] | 0.9119 · HR 0.960 · −0.0514 [−0.0775, −0.0284] |

**`targeted` is a tie, and we should say so plainly rather than claim a win.**
Both intervals cross zero. At the earlier operating point it also broke HitRate
(1.000 → 0.967) and we ruled it out on that; at the shipped one it does not, so
that argument is gone and only the structural one remains: the contradiction it
repairs does not occur here, and replacing deletes evidence that is still true of
the target in 28 of 30 sessions. We keep decay because of the mechanism, not
because of the score. The arm stays in `config.py` as
`override_mode="targeted"`.

A structural fact that saved us time: in **28 of 30** `intent_override` sessions
the target is already in the top-10 *before* the override turn. Optimising the
pre-override ranking is worth zero. The `intent_override` bucket's MTTC of 3.83
is a floor imposed by the rule that *"Intent Override cannot score before the
changed intent appears"*, not a weakness.

### 3.4 The same principle, applied a second time: the exclusion set

"Shown ⇒ the shopper passed on it ⇒ push it to the tail" holds in general. It
has exactly one exception, and the exception is fatal: **when the shopper changes
their mind, every earlier rejection is void**: the new target has probably
already been shown under the old requirements. We detect overrides and clear the
exclusion set, and we are 30/30 on the public set.

**But that is 30 sessions and the private set has 800.** So we switched detection
off and measured what a missed override looks like *from the ranker's side*
(`eval/exclusion_rescue.py`):

| `exclude_recovery` | **missed override** (what the insurance buys) | **synonym arm** (what it costs) |
|---|---|---|
| 0.0 (binary, permanent) | **0.1338 · HR@10 0.167** | 0.8799 · HR 0.985 |
| 0.05 | 0.6162 · HR 0.733 ← not rescued | 0.8799 · HR 0.985 (bit-identical) |
| **0.1 (shipped)** | **0.8138 · HR@10 1.000** | **0.8799 · HR 0.985 (bit-identical)** |
| 0.2 | 0.8738 · HR 1.000 | 0.8762 · **HR 0.980** ← loses a session |

> Both columns are the dose sweep as it was run when the dose was chosen, at
> `w_prior = 0.9`: `eval/results/exclusion_rescue_low.json` for the left column
> and `eval/results/exposure_rec*.json` for the right. `results/exclusion_rescue_v10.json`
> re-runs the left column at the shipped operating point on a coarser grid
> (0.0 → 0.0740 · HR 0.100, 0.1 → 0.8638 · HR 1.000, 0.25 → 0.8935, 0.5 → 0.9085).
> The shape is the same and so is the choice: 0 collapses, 0.1 restores HitRate.

A missed override does not cost a rank; it costs **25 of 30 sessions outright**.
So exclusion decays per turn: last turn's shown items are still fully suppressed
(the shopper *just* declined them), and older ones earn their score back.

> ⚠️ **We set the dose wrong once, and that belongs in the report.** We first
> picked **0.2** as "the largest dose we can still afford": all five wordings
> read +0.0000, apparently free. But the five wordings change only the carrier
> sentence; under *constraint-level* rewording, 0.2 costs an HR point. At **0.1**
> the rescue is complete and both conditions are bit-identical. **Insurance must
> be dosed at the smallest amount that closes the failure, not the largest the
> budget allows**: the latter treats *the conditions you happen to have tested*
> as the whole budget.

This layer **cannot gain a point on the public set** and never will: the public
set never triggers what it insures against. It is written up as insurance, not
as a gain.

### 3.5 Read the catalog, not the simulator: buying robustness at a price

Category, constraint and override parsing are **all** grounded in the product
catalog rather than in the simulator's sentence templates.

**This decision costs something on the public wording**, and the ablation says
so: every arm that puts a template back reads positive. Only the narrowest of
them still clears the noise at the shipped operating point (see the note below):

| arm | Δ | 95% CI |
|---|---|---|
| `-understanding` (all three back to templates) | **+0.0046** | [−0.0011, +0.0107] ⚠️ crosses 0 |
| `-ground_slots` | +0.0048 | [−0.0008, +0.0105] ⚠️ crosses 0 |
| `-ground_cat` | +0.0026 | [+0.0002, +0.0059] |

We pay it because the private set's 800 sessions will not use the public set's
phrasing. The template override detector matched **30/30** on the original
wording and **0/30** under *any* rewording. Reading discourse markers instead:
**30/30 under all five wordings.**

The diagnosis that forced this rewrite is worth stating plainly. Rewording the
customer *without changing a single constraint* took the score from 0.847 to
0.765, and that was not degradation but collapse: categories parsed
**200/200 → 0/200**, constraints **1.63 → 0.00**. There was no understanding in
that layer, only a phrasebook.

> ⚠️ **This number went around a loop four times and all four belong in the
> report**: +0.0201 significant → (after adding the turn-survival analysis)
> +0.0088, CI crossing 0 → +0.0060, significant again → and at the shipped
> `w_prior = 2.5` (§3.6) **+0.0046, CI crossing 0 once more**. The price we
> said we were paying for reading the catalog instead of the simulator is,
> at this operating point, no longer distinguishable from noise. We keep the
> decision on the mechanism (§3.6), not on this row.

> **A component whose price a standard ablation cannot see is not a component you
> can delete.** The unit normaliser `-surface_canon` reads **+0.0001** in the
> table above, and **+0.0167** on the surface arm of `eval/exposure.py`.

### 3.6 The weight nobody had swept

Every component in this system was ablated. Not every *number* in it was, and
the difference cost us 0.0128 for most of the project.

`w_prior` weights the purchase-likelihood prior against the lexical channels. It
was set to **0.9** early, beside a docstring that justified having a prior at all
rather than having that much of one, and it stayed at 0.9 while catalog
grounding, the confidence gate and exclusion decay were all built and tuned
around it. Nothing in the ablation table could see it: every arm switched a
component **off**, and this one was never off.

**How it surfaced is the part worth reporting, because it was an accident.** We
built a dense-retrieval channel (§7.5) to fill in the one route the brief names
that we lacked. It read **+0.0538** on the `synonym` exposure, which would have
been the best result in the project. Before shipping it we ran the control arm:
the same code path, the same min-max renormalisation of the lexical score, and
the vector weight set to zero. The control read **+0.0514**
(`results/dense_control_synonym.json`: +0.051413 at weight 0 against +0.053773
at weight 1). The vector was worth
+0.0024, and what had actually moved the number was the *balance* between an
unbounded lexical sum and a prior in [0, 1]: a balance that had been drifting
with the condition instead of being a decision we made.

Swept properly afterwards (`eval/sweep.py`, **training half only**, all five
wordings), 2.5 / 3.0 / 4.0 sit within 0.002 of each other and 0.9 sits
0.013–0.024 below all of them. We took **2.5**, the conservative end of the
plateau, on the same principle used for `override_decay` and `defer_max_turn`: a
larger `w_prior` leans harder on a sampling artefact, and at 8.0 HitRate breaks
(0.980).

| | 0.9 | 2.5 | paired Δ |
|---|---|---|---|
| train (140) | 0.951309 | 0.964520 | +0.0132 |
| **holdout (60)**, opened once | 0.948722 | **0.960464** | **+0.0117** [+0.0018, +0.0256] |
| all 200 | 0.950533 | **0.963303** | **+0.0128** [+0.0052, +0.0209] |

A train/holdout gap of 0.0015 is well inside the ±0.0268 noise floor, so this is
a stale hyper-parameter rather than a knob fitted to the public set. HitRate
stays 1.000 in all five wordings, cross-wording spread falls **0.0206 → 0.0053**,
and the `synonym` exposure (our largest known hole) nearly halves,
**−0.0747 → −0.0404**, with its own HitRate rising 0.985 → 0.995.

**Three published conclusions changed with it**, none of them by changing sign:

| | at 0.9 | at 2.5 |
|---|---|---|
| "asking outprices the whole retrieval stack" (§3.1) | true | **false**; asking is still the largest single component, at 1.5× the next |
| `ask=when_unsure` is significantly negative (§7.4) | −0.0028, CI excludes 0 | **+0.0000**: no longer distinguishable |
| catalog grounding costs a measurable 0.0060 (§3.5) | CI excludes 0 | **+0.0046, CI crosses 0**: the price we said we were paying is no longer visible |

We report the sweep, both operating points, and the claim we withdrew. The
uncomfortable version of the lesson: **an un-swept parameter is more dangerous
than a swept one, because nothing in a component-ablation table can point at
it.**

### 3.7 Model layers ship in the repository, with the default set by the failure path

See §7.1 and §7.2 for the prices and the reasoning. The short version: a
the cross-encoder reranker and the LLM normalisation layer both ship **off**,
and the reranker's default was reversed twice on the way there: the second time
by a change to a different knob entirely (§3.6). Re-priced at the shipped
`w_prior = 2.5` it costs **−0.0119 (CI excludes 0)** under the simulator's own
wording and returns **+0.0084 (CI crosses 0)** where lexical evidence fails: a
stronger prior already breaks the ties the model was being asked to break. We
hand over both switches and every number from every operating point.

---

## 4. Models, cost, latency, and fallback behaviour

*(The rules name architecture, models, cost and limitations explicitly, and ask
for "model choice, approximate cost, token usage, latency, and any fallback
behavior".)*

### 4.0 What the benchmark's construction allows a model to be worth

Before saying where our model is, it is worth saying what the ceiling is, and
the ceiling is a property of the evaluator, not of our choices.
`eval/simulator_ceiling.py` reads the organizer's `intent_card()` and
`classify_constraint()` over the 200 public targets. Three findings, each one
closing off a place a language model would normally earn its keep:

**1. The shopper is quoting the answer.** **754 of 800 disclosed constraints
(94.2%) appear verbatim** (character for character) inside the target
product's own searchable text. When the customer says
`"what matters is: 100% Polyester"`, the string `100% Polyester` is printed in
the target's `features`. There is nothing to disambiguate, so lexical evidence
is near-perfect before any model is introduced. This single fact predicts two of
our negative results in advance: a full cross-encoder rerank costs **-0.1120
MRR** (§7.1) and the LLM normaliser's interval **crosses zero with a negative
point estimate** (§7.2). Both translate correctly; neither has anything to
translate.

**2. Three of the nine askable attributes cannot be answered at all.**
`customer_reply` matches on
`attribute == "other" or classify_constraint(value) == attribute`, and
`classify_constraint` returns only six labels: `color`, `feature`, `material`,
`size`, `style`, `use_case`.

| attribute | sessions whose pool holds one | asking it yields nothing in |
|---|---:|---:|
| `feature` | 192/200 | 4% |
| `material` | 153/200 | 24% |
| `color` | 51/200 | 74% |
| `style` | 18/200 | 91% |
| `size` | 9/200 | 96% |
| `use_case` | 4/200 | 98% |
| **`category`** | **0/200** | **100%**: structurally impossible |
| **`budget`** | **0/200** | **100%**: structurally impossible |
| **`brand`** | **0/200** | **100%**: structurally impossible |

`category` is dead because `classify_constraint` has no such return value;
`budget` is dead because `intent_card` appends `"budget around $X"` last and the
`[:4]` truncation almost always cuts it. This table **is** the reason
`ask_strategy="other"` beats the attribute ladder by 0.0568 (§Appendix A): the
ladder's questions come back empty 77% of the time, `other`'s 12%.

**3. There is a hard cap on what questioning can extract.** The constraint pool
is **exactly four items in 200 of 200 sessions**, hard and soft never overlap,
and each reply discloses at most two. **Two `other` turns exhaust the customer.**

Read together, the three say one thing: on this benchmark the information a
model would supply is either **already present verbatim** or **not obtainable by
asking**. That is a statement about the simulator rather than a complaint about
it, and it is the justification for spending the budget on the metric's
structure (confidence-gated display, +0.0824) instead of on the semantic layer.

It does **not** say language models are useless here; it bounds *where* they
can pay. The one place with a genuinely zero downside is §4.1.

### 4.1 Where the model is, and why only there

| | |
|---|---|
| Model | `google/gemma-4-31b-it` via OpenRouter `/chat/completions` |
| Used for | **the `message` field only** |
| Effect on score | **+0.0000, CI [+0.0000, +0.0000]** (`-llm_message` and `-explain` arms) |
| Live run, 200 sessions, real API | **bit-identical to the offline path** (metered at the previous operating point, where both paths read 0.950533; the shipped one reads 0.963303 either way) |

The protocol states that the simulator reads `ask_attribute` and *"uses this
field instead of guessing from prose"*; `message` is type-checked and then
ignored. So this is the one component where a language model does what language
models are for (writing a sentence a person reads) at a downside of exactly
zero. The `-llm_message` arm reading +0.0000 is **evidence** for that claim; a
sentence in a README would not be.

The prompt is compressed state (aisle, accumulated requirements, the leading
product's title, which requirements it literally carries, whether the confidence
gate fired): **not the transcript**.

### 4.2 Cost, tokens, latency

| | measured |
|---|---|
| Calls | **510 per 200 sessions** = 2.55 per session (one per turn) |
| Tokens | **105,871 prompt + 18,288 completion** (529 + 91 per session) |
| Cost (list price) | **$0.0158 / 200 sessions** = $0.000079 per session → **$0.063** extrapolated to 800 |
| Latency, live | **5.2 s per session** (~2.2 s per round trip) |
| Latency, cached replay | **0 s of model time**; 5.2 s wall for the whole 200-session run |
| Index build / per session | **7-30 s** once, disk-bound / **~25 ms** (standard-library path) |
| Per session with the reranker live | **346 ms**, and 0.951434 instead of 0.963303: see the note below |

> **Read the first three rows as metered, not as current.** They were metered with
> a live key when the agent used 2.55 turns per session. It now uses 2.285, so the
> same 200 sessions cost 457 calls rather than 510: about 10% less of every total
> in those rows, ≈$0.014. Per-session cost is unchanged, because the model is
> called once per turn regardless. We leave the metered figures as metered rather
> than scaling them and presenting the product as a measurement.
>
> **What `python eval/run_eval.py` prints is a different number, and neither is
> wrong.** The shipped run replays `submission/cache/llm/` rather than calling out,
> so `reported_token_usage` sums only the recorded requests it can match:
> **55,164 prompt + 9,469 completion**. Delete the cache and it reports zeros, and
> the score is 0.963303 in all three cases.

> **What the reranker's default actually buys, stated exactly.** `use_rerank` is
> `False`. When it is switched on the layer resolves its weights from a local
> snapshot only (`HF_HUB_OFFLINE=1`, no download, `rerank_model_dir` empty by
> default) and the 88 MB cross-encoder is **not in this repository**, so it fires
> only on a machine that already has both `torch` and that snapshot cached (ours)
> and self-disables everywhere else. Measured on both, all 200 sessions:
>
> | environment | score | HR@10 | MRR | per session |
> |---|---|---|---|---|
> | shipped default, no `torch` needed | **0.963303** | 1.000 | 0.9633 | 25 ms |
> | switch forced on, `torch` + cached snapshot | 0.951434 | 1.000 | 0.9264 | 346 ms |
>
> **The headline 0.963303 is the standard-library number**, and it is the one to
> reproduce. At the shipped `w_prior = 2.5` the layer costs **0.0119 with a CI
> that excludes zero** under the simulator's own wording (§7.1), which is why the
> default was reversed back to off. It stays in the repository, switchable in one
> flag, with every number from both operating points. HitRate is 1.000 either way.

> **A correction we made while writing this report.** The evaluator accumulates
> `usage` across turns (`total_prompt_tokens += usage["prompt_tokens"]`), while we
> were returning the *session-cumulative* counter each turn, so a 3-turn session
> reported `3·c1 + 2·c2 + c3`. The harness printed **245,279** tokens where
> **124,159** were spent. The contract's own example shows a single response's
> counts, so `usage` now reports the **per-turn delta** and the harness total
> matches the metered total exactly. The score is unaffected (`usage` does not
> enter the formula) and is bit-identical before and after.

### 4.3 Network policy and the fallback chain

**The submission requires no network access and no API key.** With no key set,
nothing opens a socket.

- **No third-party dependency of any kind, including on the LLM path**: the
  client is `urllib.request` from the standard library. An `openai` or `httpx`
  that will not install would turn a working entry into a zero.
- **Responses are cached on disk and the cache ships with the submission**
  (`submission/cache/llm/`), so the model path replays bit-for-bit on a grader's
  machine with the network unplugged.
- **Three-layer fallback, all inside one `try/except`:**
  `narrator (LLM)` → `explain_for()` (deterministic, built from the same state)
  → `phrase_for()` (fixed string, takes no argument that can fail). There is no
  input for which the message field returns anything but a string.
- Every failure mode returns `None` and the caller proceeds as if the module did
  not exist: missing key, DNS failure, timeout, HTTP 500, non-JSON body, an
  upstream error wrapped in a 200. One hard deadline per call and a per-session
  call cap, both enforced client-side.
- Verified by `python eval/llm_smoke.py` (**48 assertions**) and by
  `LLM_CACHE_DIR=/nonexistent python eval/run_eval.py`.

**Fail-open is measured, not asserted:** on an interpreter with no `torch`
installed, turning the reranker *on* and running all 200 sessions gives
**0.963303, bit-identical** to leaving it off.

---

## 5. Results

### 5.1 Headline

| | value | reproduce |
|---|---|---|
| **TechnicalScore** | **0.963303** CI [0.9546, 0.9711] | `python eval/run_eval.py` |
| ├ HR@10 | **1.000** → 0.5000 of 0.50 | " |
| ├ MRR | **0.963345** → 0.2890 of 0.30 | " |
| └ MTTC → Efficiency | **2.29** → **0.8715** → 0.1743 of 0.20 | " |
| misses | **0 / 200** | `python eval/failures.py` |
| train / holdout | 0.9645 / 0.9605 (gap 0.0041, below the noise floor) | `python eval/report.py` |
| third-party dependencies | **none**: `requirements.txt` is empty |   |
| determinism | 3 × `PYTHONHASHSEED` × 2 interpreters × bare venv, all bit-identical | Appendix B |

Per scenario (all HR@10 = 1.000):

| scenario | n | MRR | MTTC |
|---|---|---|---|
| buying | 80 | 0.9780 | 1.84 |
| browsing | 80 | 0.9588 | 2.19 |
| boundary | 10 | 1.0000 | 2.40 |
| intent_override | 30 | 0.9242 | 3.70 ← structural floor, §3.3 |

### 5.2 What our code is actually worth

The official weak baseline scores **0.10671**. **We do not report a multiple
against it, because that number is inflated**. A four-line patch to the starter
ask `"other"`, and keep the conversation history: reaches **0.7504**.

| arm | score | note |
|---|---|---|
| official starter, as shipped | 0.1067 | |
| `+ ask` (one line: `ask_attribute="other"`) | 0.4970 | |
| `+ ask + accumulate` (three more lines) | **0.7504** | **this is the honest baseline** |
| our code, every switch off | 0.3284 | |
| **our submission** | **0.9633** | |

Against the patched starter, across all five wordings (`eval/baseline_gap.py`):

| wording | patched starter | ours | paired Δ | 95% CI |
|---|---|---|---|---|
| original | 0.7504 | 0.9633 | **+0.2129** | [+0.1729, +0.2503] |
| light | 0.7473 | 0.9598 | **+0.2125** | [+0.1700, +0.2515] |
| plain | 0.7521 | 0.9621 | **+0.2099** | [+0.1703, +0.2527] |
| terse | 0.7618 | 0.9618 | **+0.2000** | [+0.1600, +0.2398] |
| chatty | 0.6168 | 0.9580 | **+0.3412** | [+0.2873, +0.3922] |

**All five CIs exclude zero.** The honest decomposition: *asking + accumulating
state* is worth about **+0.64**, our retrieval stack about **+0.10**, and
confidence-gated display about **+0.08**.

### 5.3 Robustness across wordings

`python eval/robustness.py`: five paraphrases of the customer's carrier
sentences. `terse` and `chatty` were written **before** the extractor and opened
for the first time after it was finished.

| wording | score | HR@10 | MRR |
|---|---|---|---|
| original | 0.963303 | 1.000 | 0.9633 |
| light | 0.959760 | 1.000 | 0.9495 |
| plain | 0.962081 | 1.000 | 0.9609 |
| terse | 0.961781 | 1.000 | 0.9576 |
| **chatty (worst)** | **0.958025** | **1.000** | 0.9504 |

**Spread 0.0053, HR@10 = 1.000 in all five.** Before the catalog-grounding
rewrite of §3.5 the spread was **0.1435**.

---

## 6. How we know these numbers are real

This is the part we would defend hardest. It is not *what we built*, it is *how
we know it works*.

| discipline | what we actually do | what it caught |
|---|---|---|
| **Noise floor** | bootstrapped at **±0.0268**; any point-estimate movement smaller than this is not a result | mistaking resampling noise for a gain |
| **Paired testing** | every change is compared to its baseline on the **same sessions**, and only the CI is read | "the point estimate went up 0.01" |
| **train/holdout** | 140/60 stratified; knobs swept on train only, holdout opened once per candidate version | one free parameter manufactured **+0.0113 in-sample → +0.0067 on holdout** |
| **Two conditions, always** | every change is reported twice: original wording, and four paraphrases. **A change that only wins on the original wording counts as not having won** | overfitting to public-set phrasing |
| **Held-out wordings** | `terse`/`chatty` written before the extractor, opened after | the self-certification problem in "we are paraphrase-robust" |
| **Constraint-level exposure** | our own `eval/exposure.py` splits a paraphrase into *carrier* and *requirement* | **the five wordings only ever tested the wrapping paper**; the real hole (−0.0747 when found, −0.0404 today) had never been measured |
| **Everything is switchable** | 36 ablation arms. **A component that cannot be switched off cannot be priced, and cannot honestly go in a report** | "we added A, B and C" with no idea which mattered |
| **Determinism** | 3 hash seeds × 2 interpreters × a dependency-free venv, all bit-identical | a tie-break that iterated a `set` produced two different scores from one config |
| **Official CLI cross-check** | copied into the official `starter/` and run with the official command | "our harness differs from theirs" |

### 6.1 The instrument that changed our mind

`eval/exposure.py` did not exist until late. Building it revealed that the five
paraphrase arms we had been trusting all day **rewrite the carrier sentence and
leave the requirement verbatim**, so the exact-phrase channel survives all five,
and the actual exposure had never been under test.

| arm | score | HR@10 | MRR | paired Δ vs `light` |
|---|---|---|---|---|
| `light` (carrier only) | 0.9598 | 1.000 | 0.9495 |   |
| `surface` (units/format rewritten) | 0.9597 | 1.000 | 0.9495 | **−0.0001** [−0.0003, 0.0000] ← closed |
| **`synonym`** (requirement itself reworded: *pants→trousers*, *leather→cowhide*) | **0.9194** | **0.995** | **0.8379** | **−0.0404** [−0.0551, −0.0278] ← **still open, and now half the size** |

The *shape* of that loss is the diagnosis: HR barely moves (1.000 → 0.995) while
MRR collapses (0.9495 → 0.8379). **Nothing is lost from the pool; the right
product stops being first.** It is a ranking failure, not a retrieval failure.

And the mechanism is not the obvious one. Constraint extraction does not go quiet
under rewording; it goes **wrong**: constraints per session *rises* from 3.38 to
3.81, because "cowhide" is itself a real feature string owned by real products,
just not this shopper's. The phrase channel fires at full strength on the wrong
evidence. **A thesaurus bolted onto the extractor would not see this, because the
extractor believes it succeeded.**

---

## 7. Measured, and deliberately not shipped

We consider this section more valuable than the 0.9633.

### 7.1 Cross-encoder reranking: priced four times, judged four times, shipped off

| stage | measurement | verdict |
|---|---|---|
| First measurement, original wording | full rerank of the ten: **−0.1120 MRR** | ruled out |
| **Realising the condition was wrong** | on the original wording the target *owns* the quoted feature string verbatim: the lexical evidence is already perfect. **We had sent a repairman to a machine that was not broken** | re-open |
| Replay on the `synonym` arm | **+0.0898 MRR**, **+0.0300 TechnicalScore** on holdout, blend weight picked on train | reversed |
| **In the real pipeline, paired**: the number to cite | original **−0.0075** CI [−0.0182, +0.0026] (**crosses 0**) · **synonym +0.0343** CI [+0.0208, +0.0481], holdout **+0.0323** CI [+0.0089, +0.0570] | real |
| **Third judgement: the default itself** | the "a missing dependency zeroes the entry" premise was never tested. It is false: the layer fails open, and on an interpreter without `torch` the switch *on* scores the lexical number bit-identically | shipped on |
| **Fourth, and we did not touch the layer** | re-priced after `w_prior` moved (§3.6): original **−0.0119** CI [−0.0226, −0.0021] (**now significant**), synonym **+0.0084** CI [−0.0037, +0.0210] (**no longer significant**). A stronger prior already breaks the ties the cross-encoder was breaking, so the model now mostly overrides a better-informed order | **shipped off** |

**Why the default moved.** `submission_rules.md` says official scoring *"may disable
network access"* and reserves CPU/memory/timeout limits. Locally the model costs
460 ms/session and 2.5 GB of `torch`. We first read that as an asymmetric bet --
the downside of a dependency that will not install is losing the entry, the
upside at most +0.03 **in a condition we invented ourselves** -- and shipped it
off. That reading was wrong about the downside. The layer fails open by
construction, and we measured it rather than asserting it: on a machine with
neither `torch` nor `transformers`, `use_rerank=True` scores 0.963303 / HR 1.000
/ MRR 0.963345, identical to `use_rerank=False` to every digit. A default that
cannot lose and can win is not a bet, so for a while the default was `True`.
**That is no longer the shipped default.** Re-pricing at `w_prior = 2.5` (§3.6)
turned the original-wording cost from free into a measurable −0.0119 and the
`synonym` gain into noise, so the layer ships **off**. What did not change is
the fail-open path: a missing dependency still costs nothing either way. The
switch, the code and every number from both operating points remain in the
repository.

⚠️ **We also decline to bank that +0.0343 as an expected private-set gain.** The
private set runs the *same* `intent_card()` code, so its constraints remain
verbatim slices of the target's own feature text. When that +0.0343 was the
reason to ship the layer, it was shipped as insurance and completeness rather
than as points; at the shipped operating point it is +0.0084 with a CI that
crosses zero, which is not a reason to ship it at all.

### 7.2 LLM constraint normalisation: translates correctly, still negative

Give the model the shopper's words and ask it to say them in the catalog's
vocabulary, gated on low margin. **The translations were correct.** The prices
were not:

| condition | Δ | 95% CI |
|---|---|---|
| original | −0.0016 | [−0.0043, +0.0003] crosses 0 |
| synonym | −0.0003 | crosses 0 |

The ceiling was known in advance and it is small: a perfect normaliser turns the
`synonym` arm back into the `light` arm and no further: **exactly +0.0747** when
the layer was measured, and **+0.0404** at the shipped operating point, in a
condition we constructed. We re-tuned the gate three times before accepting the
result. **The problem was not that it did the job badly; it is that it did a job
this task does not need.** Shipped off, priced, kept in the repository.

### 7.3 Dynamic context construction: a monotone net loss

The brief names *"dynamic context construction"* as an innovation direction, so we
built it and measured four strategies. **None is positive, and the point
estimates are monotone in how much they drop** (the mildest, `ctx=slots+cat`,
now crosses zero; the two that drop more do not):

| strategy | Δ | 95% CI |
|---|---|---|
| `ctx=slots+cat` | −0.0037 | [−0.0087, +0.0006] ⚠️ crosses 0 |
| `ctx=recent2` | −0.0036 | [−0.0080, −0.0006] |
| `ctx=slots` | −0.0135 | [−0.0212, −0.0070] |

The reason is mechanical rather than incidental: **the shopper never repeats
themselves** (0/170 repetitions outside `intent_override`), so the history
contains no redundancy to compress. Every compression is a strict information
loss. We keep the full history and say so. This is a direct negative result on
the applicability of context-distraction mitigation to this task.

### 7.4 Three falsified ideas

| idea | measurement | verdict |
|---|---|---|
| **Dual-track routing** (explorer vs. buyer, separate ranking weights) | the classifier is real and stable across all five wordings, but wired to ranking it is worth **+0.0000**; `route=prior0.6` = −0.0037, CI crosses 0 | **Falsified.** For *ranking*, both customer types want the same thing |
| **Conditional asking** (stop asking once the list converges) | at `w_prior = 0.9`: **−0.0028**, CI [−0.0060, −0.0003], significantly negative. At the shipped 2.5: **+0.0000**, CI [−0.0003, +0.0003] | **Was falsified with a protocol-level explanation**: not asking means the shopper says nothing that turn, so the turn is wasted. At the new operating point the list converges sooner and the arm becomes a tie. We keep asking every turn: the mechanism still holds and the arm has never been positive |
| **Safe personalisation** from `preference_tags` | `-profile` = **+0.0016**, CI crosses 0: switching it off reads slightly *higher* | **Our implementation is mildly negative.** The brief lists *"safe profile use"* in scope, so the tags are read (`use_profile_tags=True`), but the measurement says they buy nothing and we claim nothing for them. Safety is structural rather than promised: only `preference_tags` is read, and no profile field reaches an LLM prompt |

Plus a methodological negative: the two signals that "obviously" predict
confidence (pool size and top-1 phrase share) have **AUC 0.533** and **0.476**.
Coin flips. Only `margin` (0.845) is real.

---

## 8. Limitations

1. **The `synonym` exposure is still open: −0.0404, down from −0.0747.** The one
   layer that could (§7.2) was measured and did not pay. This is the largest known
   hole in the system.
2. **Overfitting to the public set is unquantified.** The train/holdout gap of
   0.0041 is a *lower* bound; the private set has 800 non-overlapping targets and
   users. We have bounded the phrasing risk (spread 0.0053) but not the target
   distribution risk.
3. **The purchase-likelihood prior exploits a property of how sessions were
   sampled** (5-core leave-last-out). It is defensible as a popularity prior on
   its own terms, and it is worth −0.0394 to remove, but it would behave
   differently against a differently-sampled population.
4. **Parts of the implementation still sit close to the official evaluator.**
   `catalog.py:clean_constraint` and `catalog.py:coarse_category` reproduce the
   evaluator's data-cleaning functions bit-for-bit. We keep them because they
   replicate *cleaning rules*, not answers, but we name them here rather than let
   a reader find them. The simulator's literal phrase markers are also still in
   `state.py`, **switched off by default** and retained only as priceable
   ablation arms (§3.5).
5. **Category parsing assumes a shopper who names a product type.** On three
   hand-written human openers it parsed 0/3, leaving the pool at 50,000 instead of
   ~184. We added an option-bearing question for the empty-category case; it fires
   **0/200 times on the official set** and 3/3 on the human ones. The exposure is
   real for real users and invisible to this benchmark.
6. **`ask_attribute="other"` is optimal against *this* simulator's reply policy.**
   `value.py` re-derives it from the catalog rather than from the simulator, which
   is evidence that it is not purely an artefact, but the policy has only ever
   been validated against one responder.
7. **The extracted constraint slots contribute nothing to BM25.** Deleting them
   from the query bag is bit-identical (`-slots_in_bag`, +0.0000 CI [0,0]); their
   entire value is in the phrase channel. The state layer is doing less work in
   the ranking than its size suggests.

---

## 9. Conclusions and further work

The metric's shape decided the architecture. Because MRR is scored once, at the
hit turn, and turns are cheap, the dominant lever in this task is not ranking
quality; it is **deciding what to ask, and when to be willing to speak**.
Clarification is the largest single component in the system, and knowing when to
show one product instead of ten is the second. For most of this project we put
the first of those more strongly than the numbers now support; §3.1 records the
sentence we withdrew and why.

The second theme is that most of our measurements were of things we then did not
ship. One working layer sits in the repository switched off, three ideas were
falsified, one default was reversed only after we stopped asserting its failure
path and measured it, and one instrument we had to build ourselves showed that a
whole day of robustness testing had been measuring the wrong thing.

**Further work, in priority order:**

1. **Close the `synonym` exposure without a model dependency.** The reranker
   closes about half of it, but only where `torch` happens to be installed; an
   offline lexical-expansion approach grounded in the catalog's own
   co-occurrence structure has not been tried.
2. **Real-user category parsing** (Limitation 5): the one exposure that is
   invisible to this benchmark and certain to matter in production.
3. **A second responder model.** Every dialogue-policy conclusion here rests on
   one simulator's reply policy.

---

## Team contributions

**Solo entry.** One participant, responsible for every part of the work reported
here: problem analysis, architecture, all of `submission/`, the evaluation
harness and 36-arm ablation framework in `eval/`, the interactive console in
`demo/`, and this report.

Development tools: VS Code, Claude Code, Git, Python 3.11.9 for day-to-day work
with every result re-verified bit-identically on Python 3.9.13 (the reranker
experiments run only on 3.9, which is where `torch` is installed). Claude Code
was used as a coding assistant throughout; every number in this report comes
from a script in `eval/` that can be re-run, and the reproduction commands are
listed in Appendix B.

---

## Appendix A: full ablation table

`python eval/ablation.py` → `results/ablation_v10.json`. Paired bootstrap, 200
sessions, 95% CI. Noise floor ±0.0268. **CIs that cross zero are marked.**

Measured at the shipped operating point (`w_prior = 2.5`). The same table at the
previous one (`w_prior = 0.9`, `results/ablation_v9.json`) is worth reading
beside it: no arm changes sign, but three change *significance*, and §3.1
explains why that matters more than any single row.

| arm | score | Δ | HR@10 | MRR | MTTC | 95% CI |
|---|---|---|---|---|---|---|
| **full (submission)** | **0.963303** |   | 1.000 | 0.9633 | 2.29 |   |
| `ask=none` | 0.805740 | −0.1576 | 0.920 | 0.6718 | 3.79 | [−0.1938, −0.1250] |
| `-bm25` | 0.856345 | −0.1070 | 0.925 | 0.8035 | 3.36 | [−0.1391, −0.0751] |
| `-defer` | 0.880942 | −0.0824 | 1.000 | 0.6475 | 1.67 | [−0.0963, −0.0675] |
| `override=erase-cat` | 0.900727 | −0.0626 | 0.950 | 0.8901 | 3.06 | [−0.0916, −0.0369] |
| `ask=ladder` | 0.906552 | −0.0568 | 0.995 | 0.8465 | 3.25 | [−0.0719, −0.0437] |
| `override=erase` | 0.911920 | −0.0514 | 0.960 | 0.9077 | 3.02 | [−0.0775, −0.0284] |
| `-prior` | 0.923868 | −0.0394 | 0.995 | 0.8782 | 2.85 | [−0.0533, −0.0268] |
| `-phrase` | 0.927200 | −0.0361 | 0.975 | 0.9063 | 2.61 | [−0.0588, −0.0181] |
| `defer=top3` | 0.931718 | −0.0316 | 1.000 | 0.8367 | 1.97 | [−0.0407, −0.0219] |
| `-category` | 0.941081 | −0.0222 | 0.990 | 0.9266 | 2.60 | [−0.0337, −0.0123] |
| `-exclude_shown` | 0.941627 | −0.0217 | 0.980 | 0.9361 | 2.46 | [−0.0358, −0.0096] |
| `phrase_in_pool` | 0.946845 | −0.0165 | 0.980 | 0.9478 | 2.38 | [−0.0365, −0.0005] |
| `ctx=slots` | 0.949758 | −0.0135 | 1.000 | 0.9372 | 2.57 | [−0.0212, −0.0070] |
| `defer=every_turn` | 0.952114 | −0.0112 | 0.980 | 0.9707 | 2.46 | [−0.0252, +0.0006] ⚠️ crosses 0 |
| `+query_tf_belief` | 0.953481 | −0.0098 | 1.000 | 0.9276 | 2.24 | [−0.0178, −0.0023] |
| `route=prior0.6` | 0.958988 | −0.0043 | 1.000 | 0.9553 | 2.38 | [−0.0086, +0.0001] ⚠️ crosses 0 |
| `ctx=slots+cat` | 0.959573 | −0.0037 | 1.000 | 0.9539 | 2.33 | [−0.0087, +0.0006] ⚠️ crosses 0 |
| `ctx=recent2` | 0.959668 | −0.0036 | 1.000 | 0.9552 | 2.35 | [−0.0080, −0.0006] |
| `+query_tf` | 0.960306 | −0.0030 | 1.000 | 0.9507 | 2.25 | [−0.0088, +0.0017] ⚠️ crosses 0 |
| `-cue_override` | 0.962204 | −0.0011 | 1.000 | 0.9600 | 2.29 | [−0.0033, +0.0000] ⚠️ crosses 0 |
| `ask=when_unsure` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [−0.0003, +0.0003] ⚠️ crosses 0 |
| `ask=value` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-fallback` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-routing` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-exclude_recovery` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-slots_in_bag` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-llm_message` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-explain` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-rerank` | 0.963303 | +0.0000 | 1.000 | 0.9633 | 2.29 | [+0.0000, +0.0000] ⚠️ crosses 0 |
| `-surface_canon` | 0.963403 | +0.0001 | 1.000 | 0.9633 | 2.28 | [+0.0000, +0.0003] ⚠️ crosses 0 |
| `+llm_normalise` | 0.963714 | +0.0004 | 1.000 | 0.9647 | 2.29 | [+0.0000, +0.0010] ⚠️ crosses 0 |
| `+both_slots` | 0.964888 | +0.0016 | 1.000 | 0.9673 | 2.27 | [−0.0002, +0.0044] ⚠️ crosses 0 |
| `-profile` | 0.964950 | +0.0016 | 1.000 | 0.9698 | 2.30 | [−0.0007, +0.0046] ⚠️ crosses 0 |
| `-ground_cat` | 0.965854 | +0.0026 | 1.000 | 0.9708 | 2.27 | [+0.0002, +0.0059] |
| `-understanding` | 0.967878 | +0.0046 | 1.000 | 0.9746 | 2.23 | [−0.0011, +0.0107] ⚠️ crosses 0 |
| `-ground_slots` | 0.968129 | +0.0048 | 1.000 | 0.9764 | 2.24 | [−0.0008, +0.0105] ⚠️ crosses 0 |

## Appendix B: reproducing every number

```bash
# headline score, per-scenario breakdown, timing, token usage
python eval/run_eval.py

# 36-arm ablation with paired bootstrap CIs   -> results/ablation_v10.json
python eval/ablation.py --output results/ablation_v10.json

# five wordings                               -> results/robust_v10.json
python eval/robustness.py --tag v10 --holdout

# constraint-level exposure (carrier vs requirement)
python eval/exposure.py

# what the four-line patched starter scores, and our paired gap against it
python eval/baseline_gap.py

# missed-override insurance: what exclusion decay buys and costs
python eval/exclusion_rescue.py

# the retraction policy the organizer's webinar asks for, and why we decline it
python eval/override_mode.py

# the reranker, priced in the real pipeline in both conditions
python eval/rerank_price.py

# the LLM normalisation layer, priced in both conditions
python eval/normalise_price.py

# dynamic context construction, four strategies
python eval/context.py

# LLM fallback chain: 48 assertions, no network, no key
python eval/llm_smoke.py

# live API run + cached replay, with real token/cost/latency accounting
python eval/record.py

# offline determinism, no cache directory at all
LLM_CACHE_DIR=/nonexistent python eval/run_eval.py

# miss list
python eval/failures.py
```

**Determinism check run before submission:**

```bash
for seed in 0 1 42; do PYTHONHASHSEED=$seed python eval/run_eval.py; done
# plus: a second interpreter, and a venv with no packages installed
# all runs: 0.963303, bit-identical
```
