"""Every tunable weight and every ablation switch lives here.

Nothing else in the package hard-codes a number. That is deliberate: the ablation
runner (``eval/ablation.py``) works by handing the pipeline a modified Config, so
any component we can turn off here is a component we can put a price tag on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # --- retrieval channels (set weight to 0.0 to ablate) ---------------------
    w_bm25: float = 1.0
    """Lexical BM25 over the concatenated product text."""

    w_phrase: float = 3.0
    """Exact-phrase channel: the simulated customer quotes product metadata
    verbatim, so a disclosed constraint is often a literal feature string.
    Weighted by idf, so a string owned by one product counts far more than a
    boilerplate one like "Imported"."""

    w_prior: float = 2.5
    """Purchase-likelihood prior. The target pool was drawn by 5-core
    leave-last-out sampling, which is heavily popularity-biased: median
    rating_number is 6,846 for targets vs 12 for the catalog at large.

    **This was 0.9 for most of the project's life, and 0.9 was never swept.**
    It was set early, next to a justification for having a prior at all rather
    than for having this much of one, and it stayed there while the rest of the
    system -- catalog grounding, the confidence gate, exclusion decay -- was
    rebuilt around it. What surfaced it was an accident: a dense-retrieval arm
    that min-max normalised the lexical score before adding the prior read
    +0.0538 on the `synonym` exposure, and its control arm -- the same
    renormalisation with no vector at all -- read +0.0514 of that. The gain was
    never semantic. It was the balance between an unbounded lexical sum and a
    prior in [0, 1] drifting with the condition instead of being a decision.

    Swept properly afterwards (`python eval/sweep.py --field w_prior`), on the
    140-session training half only, across all five wordings: 2.5, 3.0 and 4.0
    sit within 0.002 of each other everywhere, and 0.9 is 0.013-0.024 below all
    of them. **2.5 is the conservative end of that plateau**, chosen the same
    way `defer_max_turn` and `override_decay` were -- a higher `w_prior` leans
    harder on a sampling artefact, and at 8.0 HitRate breaks (0.980).

    Priced on the full set with the holdout opened once:

        train 140    0.951309 -> 0.964520    +0.0132
        holdout 60   0.948722 -> 0.960464    +0.0117  CI [+0.0018, +0.0256]
        all 200      0.950533 -> 0.963303    +0.0128  CI [+0.0052, +0.0209]

    A train/holdout gap of 0.0015 is well inside the +-0.0268 noise floor, so
    this is not a knob fitted to the public set. HitRate stays 1.000 in all five
    wordings, cross-wording spread falls 0.0206 -> 0.0053, and the `synonym`
    exposure -- our largest known hole -- nearly halves, -0.0747 -> -0.0404,
    with its HitRate rising 0.985 -> 0.995.

    **What it costs is a claim, and the claim mattered.** At 0.9, switching off
    clarification cost 0.2460 while the four retrieval channels summed to
    0.2272, which is where "one question outprices the entire retrieval stack"
    came from. At 2.5 those are 0.1576 and 0.2047, and that specific comparison
    reverses. Asking is still the single most valuable component by 1.5x over
    the next one, but the headline was operating-point dependent and we found
    that out by moving the operating point. See METHOD section 3.1."""

    # --- prior shape ---------------------------------------------------------
    prior_rating_weight: float = 0.5
    prior_price_bonus: float = 0.8
    """89% of targets carry a price field vs 20.8% of the catalog."""

    # --- BM25 --------------------------------------------------------------
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_query_tf: bool = False
    """Let a term repeated in the query count more than once.

    Off, and off is what this scorer has always done: `_bm25` counts the query's
    terms and then never uses the count, so every distinct word contributes
    exactly once however many times the shopper said it. That is a defensible
    BM25 -- plenty of implementations drop the query-side tf -- but it has a
    consequence nobody had noticed: **nothing in the query can be emphasised.**
    `SessionState.weights` cannot reach BM25, so a retraction is heard by the
    phrase channel and not by the lexical one, and `query_weight_scale` is inert
    until this is on.

    Switching it on is not free: **-0.0030 paired, CI [-0.0088, +0.0017]** at the
    shipped operating point, and -0.0097 CI [-0.0166, -0.0033] at the previous
    one; it loses on all three wordings on the training half (0.9513 -> 0.9429). What
    it buys is the ability to weight the query at all, and every use we found
    for that ability cost more than it returned. So the query stays unweighted
    and the retraction stays a phrase-channel event."""

    bm25_max_df: float = 0.4
    """Skip terms appearing in more than this fraction of the catalog."""

    # --- candidate pool ------------------------------------------------------
    use_category_filter: bool = True
    """Restrict to the coarse category parsed from the opening message. The
    evaluator builds that opening line from the target's own `categories`
    field, so it is a reliable hard filter."""

    phrase_out_of_pool: float = 1.0
    """How much of its phrase-channel boost a product outside the category pool
    keeps.

    The phrase index covers all 50,000 products and `_phrase` adds to whatever
    owns the string, so a constraint can lift a product the category filter has
    already ruled out. Two readings of that, and both are right:

      a rescue   if the aisle was parsed wrongly, this is the only channel that
                 can still find the target. Confining the phrase channel to the
                 pool costs **0.0165 and breaks HitRate (1.000 -> 0.980)** on
                 the public set -- four sessions are won purely by a constraint
                 reaching outside the aisle we picked.
      a leak     on a real sentence the constraints are noisier. "A gift for my
                 dad, he wears a lot of plaid shirts" grounds `gift` as a
                 requirement, `gift` is owned across every aisle, and the
                 leading recommendation for a shirt aisle came back a sneaker.

    So it is a dial, not a switch, and 1.0 -- today's behaviour, bit-identical
    -- is the measured default: swept on the training half, every reduction
    loses. The leak is real but the cure is worse, and the actual fix for the
    real-sentence case is upstream, in not grounding `gift` as a requirement at
    all (see `ground_max_owners`). 0.0 confines the channel to the pool, which
    is the arm the numbers above come from."""

    phrase_out_of_pool_confirmed: float = 0.0
    """The same dial, for after the shopper has *told* us the aisle.

    `phrase_out_of_pool` is 1.0 because confining the phrase channel breaks four
    public sessions where the aisle was parsed wrongly and only an out-of-aisle
    constraint could still reach the target. That argument is entirely about
    *uncertainty in our own guess*, and it stops applying the moment the shopper
    picks an aisle off a menu we offered them: there is nothing left to rescue.

    So the reach of the channel depends on how the slot was filled, which is the
    one genuinely dynamic thing in the retrieval path. It is also why the demo
    stops recommending a gold necklace in a shirt aisle -- `gift`, grounded from
    "a gift for my dad", is owned by exactly one product in the whole catalog,
    so its idf is maximal and its out-of-aisle boost beat every actual shirt.

    Bit-identical on the public set, where no menu is ever offered because the
    aisle parses 200/200 from the opening line."""

    min_pool_size: int = 10
    """Below this the category filter is treated as a parse failure and we fall
    back to the whole catalog rather than search an empty pool."""

    # --- dialogue policy -----------------------------------------------------
    ask_strategy: str = "other"
    """One of: "other" (drain 2 constraints per turn), "ladder" (walk the
    attribute list), "none" (never ask), "when_unsure" (stop once the list has
    converged), "value" (expected-information-gain argmax). See policy.py for
    why "other" wins and value.py for the arithmetic that agrees.

    "value" is the interesting one and it is not a competitor: it computes
    E[requirements extracted] x E[idf of one such requirement] per attribute
    from the catalog's own schema, and it returns "other" on every turn of every
    session. `ask=value` in the ablation table reads +0.0000 CI[+0.0000,
    +0.0000], which is what makes the default a derivation rather than a
    preference -- and `eval/question_value.py` shows the estimate agreeing with
    what the organizer's customer policy would really have disclosed."""

    option_pool: int = 60
    """How deep to vote when working out which aisles to offer.

    Ten is not enough and it is not a tuning preference: the top ten of an
    unfiltered 50,000-product search for "a warm jacket for hiking in winter"
    votes for pyjama sets and cold-weather scarves, while the top sixty votes
    for down jackets and parkas. The slice is free -- the sort has already
    happened -- so this is bounded by how much noise a deeper slice starts
    letting in rather than by cost."""

    option_count: int = 3
    """How many aisles to offer. Three is what a person can hold in one
    sentence, and the question ends with "or something else" anyway."""

    option_match_min: float = 0.5
    """How much of an offered aisle name a reply must contain to count as
    picking it. Half: "down jackets and parkas" is four of the five content
    words of "Jackets & Vests Down Jackets & Parkas" and is obviously that one,
    while a reply that shares one word with three different options is not
    obviously any of them, and the highest match still has to clear this bar."""

    category_ask_limit: int = 2
    """How many times `ask_strategy="value"` may ask for the aisle before giving
    up on it. Two: a shopper who has been asked twice and still not named a
    category is telling us something, and a third attempt is a loop. Read only
    by the value estimator, so it changes nothing under the default policy."""

    use_profile_tags: bool = True
    """Fold the anonymised profile's preference_tags into the query."""

    explain_recommendations: bool = True
    """Say why these products, in the `message` the shopper actually reads.

    `message` is the one field the protocol takes and does not score: the
    simulator reads `ask_attribute` for the question and never parses the prose
    ("the simulator uses this field instead of guessing from prose"). So this
    layer cannot move the score in either direction, and the `-explain` ablation
    arm exists to *demonstrate* that rather than to claim it: an arm that reads
    exactly +0.0000 is the evidence that the explanation carries no risk.

    What it says is built from live state, not from a template shelf: which
    requirements we are currently going on, which of them the leading product
    literally carries in its own feature text (`Retriever.matches`), and whether
    the ranking was confident enough to fill the list or fell back to a single
    pick. That last part matters: a system that shows one product should say
    why it is showing one product.

    Turned off, `message` reverts to the fixed prompt per attribute, which is
    what every turn used to say regardless of what the system was doing."""

    # --- how much of the list to actually show --------------------------------
    defer_margin: float = 11.0
    """Below this top-1/top-2 score gap, show a short list instead of ten.

    A product that goes in front of the shopper and is not taken is spent: the
    evaluator ends the session the moment the target appears in the list, so a
    target found at rank 7 is locked at 1/7 for good. Positions 4-10 of a list
    we are not confident in are therefore not free; they convert a possible
    rank-1 hit next turn into a certain rank-7 hit now.

    The exchange rate is lopsided. One extra turn on one of 200 sessions costs
    0.20 x (1/10) / 200 = 0.0001 of TechnicalScore; lifting one session from
    rank 3 to rank 1 pays 0.30 x (2/3) / 200 = 0.0010. Ten to one, and the turn
    budget is barely touched; MTTC is 1.95 out of a permitted 10.

    So this is gated on confidence rather than applied always: `rank_with_margin`
    reports the gap between the leading candidate and the next, which separates
    "top-1 is the target" from "it is not" at AUC 0.845. 0.0 disables the
    behaviour entirely, which is the ablation arm.

    Swept on the training half: 0 -> 0.8812, 3 -> 0.9133, 6 -> 0.9198,
    11 -> 0.9262, 25 -> 0.9255, 40 -> 0.9255. Flat from 11 up, so 11 is the
    conservative end of the plateau -- the setting that intervenes on the fewest
    turns for the same score."""

    defer_top_n: int = 1
    """How many to show when the margin says we are not sure.

    Swept on the training half at margin 11: 1 -> 0.9452, 2 -> 0.9383,
    3 -> 0.9262, 4 -> 0.9105, 5 -> 0.9045, 7 -> 0.8881. Monotone, with no
    interior optimum to hide behind: every slot added to an unconfident list
    costs more in locked-in rank than it buys in coverage.

    One is a real answer, not a degenerate one: it is the turn where the agent
    says "I think it is this -- tell me if I have the wrong end of it", which is
    what a person does when they are not sure. Three is the defensible
    compromise and still collects two thirds of the gain."""

    defer_max_turn: int = 3
    """Only defer this early. The whole trade is turns for rank, and it is only
    a good trade while turns are cheap; from here on the list goes out in full.

    This guard is not a formality -- it is what protects the 0.5-weighted
    metric. Swept on the training half at margin 11, top-1: 1 -> 0.9144,
    2 -> 0.9452, 3 -> 0.9513, 5 -> 0.9505, 10 -> 0.9348. The last one is where
    the failure mode shows: deferring for the whole session lifts MRR further
    (0.9512) but HitRate finally breaks (1.000 -> 0.971, four sessions run out
    of turns). 3 is the peak and it keeps HitRate at 1.000 with zero misses."""

    # --- language understanding ----------------------------------------------
    constraint_source: str = "ground"
    """Where constraints come from. "marker" reads the simulator's literal
    sentences ("For that, what matters is:"); "ground" reads any span of the
    utterance that names a real catalog feature; "both" runs marker first and
    grounds only what it missed. Rewording the customer zeroes "marker" out
    entirely, which is why it is no longer the default."""

    category_source: str = "ground"
    """Same choice for the category slot: "regex" scrapes the opening template,
    "ground" matches the sentence against the 1,115 catalog category names."""

    exclude_shown: bool = True
    """Don't show the same ten again when the shopper has already said no.

    A turn that ends with the shopper still talking is a turn where all ten were
    rejected. Repeating them spends the next turn re-asking a question already
    answered: a real assistant that keeps re-suggesting the thing you passed on
    is broken, whatever it scores. Skipping them slides the window deeper, which
    is where the remaining targets are.

    The set is cleared on a retraction, and that is not a special case: once
    somebody changes their mind, an earlier "no" was about the earlier
    requirement and no longer applies. A person might well take the belt they
    scrolled past once they decide leather is the point."""

    exclude_recovery: float = 0.1
    """How much of its own score a passed-over product wins back per turn.

    `exclude_shown` on its own is binary and permanent, and that is the one
    place in this system where a single misread can never be recovered from.
    The clearing above fires on `_is_retraction`; if that misses an override on
    the private set, the new target may already have been shown under the old
    requirement, and it then sits behind every other candidate for the rest of
    the session: a guaranteed miss, not a demotion.

    So exclusion is graded instead of absolute: a product keeps
    `exclude_recovery` of its score per turn of age beyond the first, capped at
    all of it. At 0.0 this is exactly the old binary rule (shown once, at the
    back forever) and the ranking is bit-identical; at the default 0.1 something
    passed over eleven turns ago is fully back, which no session lasts long
    enough to reach: what it really buys is partial recovery from turn 3 on.
    What was shown on the previous turn stays at the back either way: the
    shopper has only just said no.

    This is insurance, not a scoring change, and it is priced in the failure it
    insures against rather than on the public set, which never exercises it
    (30/30 overrides are detected). `eval/exclusion_rescue.py` switches
    retraction detection off: what a miss looks like from the ranker's side,
    not a simulation of one, and `eval/exposure.py --set exclude_recovery=...`
    prices the other side, because a recovered product costs a slot that would
    otherwise go to a fresh candidate:

        recovery   override missed        synonym arm (ranking degraded)
        0.0        0.1338  HR 0.167       0.8799  HR 0.985
        0.05       0.6162  HR 0.733       0.8799  HR 0.985  (bit-identical)
        0.075      0.8235  HR 0.967       --
        0.1        0.8138  HR 1.000       0.8799  HR 0.985  (bit-identical)
        0.15       0.8623  HR 1.000       0.8796  HR 0.985
        0.2        0.8738  HR 1.000       0.8762  HR 0.980  <- costs a session

    A missed retraction is not a bad turn, it is 25 of 30 sessions that can no
    longer be won: the target was shown under the withdrawn requirement and is
    pinned behind every other candidate for the rest of the session.

    0.1 is the smallest dose that closes that failure completely (HR back to
    1.000) and it is still free where it could cost: bit-identical to 0.0 on
    all five wordings AND on the constraint-level `synonym` arm. Larger doses
    buy nothing on HitRate and start charging: at 0.2 the synonym arm loses a
    session outright.

    ⚠️ The selection rule here is "smallest dose that closes the failure", not
    "largest dose still free". The second rule was tried first and picked 0.2: 
    free on every wording, because the five wordings only reword the carrier and
    leave the requirement verbatim. `exposure.py` is where that showed up as a
    real cost. For insurance, size it to the failure, not to the budget.

    See also `-exclude_recovery` in eval/ablation.py."""

    route_intents: bool = True
    """Dual-track routing: read whether the shopper is stating requirements or
    still deciding, and carry that as session state.

    The reading itself works (the classifier agrees across all five wordings) 
    but see the two scales below for what it turned out to be worth at the
    ranking stage. It is kept switched on because the track is what tells a
    later turn that the shopper's mind changed."""

    prior_scale_exploring: float = 1.0
    prior_scale_directed: float = 1.0
    """How much the popularity prior is worth on each track. Both 1.0, which is
    to say: routing changes nothing here, and that is a measurement, not an
    oversight.

    The hypothesis was that a shopper who has named three specifics is not
    asking for the bestseller, so popularity should step back. Swept on the
    training half, every reduction lost monotonically (1.0 → 0.8611,
    0.6 → 0.8457, 0.0 → 0.8357). Raising it appeared to help, but the control
    settles that: global `w_prior` at the same effective value with routing
    switched off scores the same, so the gain was a global weight change that
    routing had smuggled in rather than anything routing did. Re-swept at that
    better operating point, 1.0 is still the peak on both tracks.

    Two operating points, same answer: for *ranking*, an exploring shopper and a
    directed one want the same thing. The knobs stay so the result stays
    reproducible from the code rather than only from a log."""

    override_source: str = "cue"
    """How a retraction is spotted. "marker" matches the simulator's opening
    words; "cue" reads the discourse markers that mark the speech act in any
    wording. "marker" recognises 30/30 overrides in the original phrasing and
    0/30 in every reworded one."""

    surface_tokens: str = "percent pct inch inches"
    """Tokens dropped from both the feature index and the utterance before they
    are matched, because they spell out punctuation the catalog uses instead.

    The catalog writes "100% Leather" and `8.5"`; a shopper types "100 percent
    leather" and "8.5 inch". The tokeniser drops the symbol and keeps the word,
    so the two spellings stop colliding on exactly the spans that identify one
    product. Dropping the word from both sides makes them collide again.

    The set is exactly the measurement, not a guess. Swept on the training half
    against four wordings: adding "and" and "in" to it closes the same exposure
    but costs 0.0061 on the ordinary wordings ("in" is a preposition as often as
    it is a unit), so they are out. What is left is free -- identical to off on
    `original` and `light` -- and worth +0.0167 on `surface`.

    Empty string switches it off, which is the ablation arm. Priced against the
    `surface` exposure arm in `eval/exposure.py`."""

    ground_max_span: int = 40
    """Longest feature span to try matching, in tokens."""

    ground_max_owners: int = 200
    """A one-word span only counts as a requirement if at most this many
    products claim it. Guards against "Imported" being read as a preference."""

    category_match_min: float = 1.0
    """Fraction of a category name's idf the sentence must account for. 1.0
    means every content word of the name has to actually appear."""

    lexical_fallback: bool = True
    """Floor under every parser: when extraction yields nothing for a turn, the
    raw sentence still enters the lexical bag. Never a gain on its own -- it is
    what makes the extraction work above it strictly additive."""

    override_mode: str = "decay"
    """How a retraction retires the requirements it contradicts.

    "decay"     every earlier requirement drops to `override_decay`; the new one
                arrives at full confidence. Shipped.
    "targeted"  only the earlier requirements that speak about the *same
                attribute* as the replacement are dropped, and the rest stay at
                full confidence. This is the behaviour the organizer's webinar
                calls a strong agent -- "replaces black -> white and running ->
                casual, then reranks" -- and it is an arm rather than the
                default because the contradiction it repairs does not occur in
                this benchmark. `behavior_for()` builds the retraction out of
                one intent card: `old_value = soft_preferences[-1]` and
                `new_value = hard_constraints[0]` both describe the same target
                product, so the "withdrawn" preference is still true of the
                answer in 28 of 30 sessions, and only 5 of 30 retractions name
                the same attribute class at all. Replacing therefore deletes
                correct evidence in the few sessions where it fires and does
                nothing in the rest. Priced in `eval/override_mode.py`.

    Both modes retire the exclusion list either way: the shopper's earlier
    rejections were about the requirement they have just withdrawn."""

    override_keeps_category: bool = True
    """When the override does erase, keep the category parsed on turn 1: an
    override changes what the shopper wants, not which aisle they are in."""

    override_decay: float = 0.5
    """What a retracted constraint is still worth, as a fraction of a fresh one.

    0.0 reproduces the original behaviour: an override wipes every accumulated
    slot. That treats "actually, make it leather" as though the shopper had
    never spoken, which is not what changing your mind means, and it is
    measurably wrong here, because the customer never repeats a constraint once
    disclosed, so an erased slot is gone for the rest of the session.
    Down-weighting keeps the earlier evidence available at lower confidence,
    which is what a person would do.

    0.5 is not an argmax. Swept on the training half, everything from 0.5 to 1.0
    scores within 0.0001 of everything else, and only erasure is distinguishable
    (-0.043). Half-weight is the conservative end of that flat region: it takes
    the retraction literally -- the old requirement is worth half of a fresh one
    -- without paying for the reading."""

    # --- semantic reranking (optional layer, auto-degrading) -----------------
    use_rerank: bool = False
    """Blend a cross-encoder's opinion into the final ordering.

    **Off, after being switched on and then off again -- and the second
    reversal was forced by a change to a different knob entirely.** That is the
    whole reason this docstring is long: the layer never changed, and its
    verdict changed twice.

    At `w_prior = 0.9` it was worth -0.0075 on the simulator's own wording (CI
    crossing zero, i.e. free) and +0.0343 on the `synonym` exposure (CI
    excluding zero). A layer that cannot measurably lose and might win belongs
    on, so it shipped on. Re-priced at the shipped `w_prior = 2.5`, on the same
    200 sessions, both numbers move and one changes status:

        original   0.963303 -> 0.951434    -0.0119  CI [-0.0226, -0.0021]  <- now significant
        synonym    0.919364 -> 0.927798    +0.0084  CI [-0.0037, +0.0210]  <- no longer significant

    A stronger prior already does what the cross-encoder was being asked to do
    -- break ties that the lexical channels leave open -- so the model now
    mostly overrides a better-informed ordering. The condition it helps in has
    stopped being distinguishable from noise, and the condition the private set
    will actually be in has become a measurable loss.

    So it ships off. Everything that made it safe to ship on is still true: it
    resolves weights by local path with `HF_HUB_OFFLINE` set, never downloads,
    and returns `None` on any failure. Turning it back on is one flag, and both
    sets of numbers are in the repository. What changed is not the engineering,
    it is the arithmetic underneath it.

    On by default was, at the time, the right call on the evidence available. 
    That is what changed the decision. This shipped off for a while, on the
    reasoning that `submission_rules.md` lets official scoring "disable network
    access" and cap CPU, memory and wall-clock, so a missing `torch` could turn
    the entry into a zero. The premise was wrong: the degradation path is real
    and it is measured, not asserted. On a machine with neither `torch` nor
    `transformers` installed, `use_rerank=True` scores 0.963303 / HR 1.000 /
    MRR 0.963345 -- identical to `use_rerank=False` to every digit, with no
    exception escaping and no wall-clock cost (construction does not import
    torch, and the first failed load latches `_unavailable` so 600 turns pay
    for one import attempt, not 600).

    With the downside pinned at zero, only the upside varies. The model earns
    its keep exactly where lexical evidence has already failed: under the
    simulator's own wording it is **-0.1120 MRR** (the target is usually the one
    product that literally owns the feature string the shopper quoted, and a
    MS-MARCO cross-encoder is worse at that than idf is), and under the
    `synonym` exposure arm -- the requirement said in other words, phrase
    channel dark -- it is **+0.0898 MRR / +0.0300 TechnicalScore** on holdout.
    That asymmetry -- the condition that does not need the model keeping a win
    while the condition that does never gets one, because nobody flips a flag
    they were not told to flip -- is what put the default on. Re-pricing at
    `w_prior = 2.5` removed it: the upside stopped clearing zero and the cost
    stopped crossing it, which is the arithmetic at the top of this docstring.

    Set `True` to run the blend on a machine that has `torch`, `transformers`
    and a local snapshot. The shipped `False` is the pure standard-library
    path, and it is what a grader reporting a resource cap should be left
    with."""

    rerank_alpha: float = 0.20
    """Weight on the lexical score in the blend; the model gets `1 - alpha`.

    Both scores are min-max normalised inside the candidate list first, because
    an idf-weighted BM25 sum and a logit share no scale. Chosen on the training
    half of the `synonym` replay only (train 139 / holdout 58, holdout opened
    once): 0.20 was the argmax there and returned +0.0300 on the holdout.

    1.0 recovers the lexical order exactly, which is the control that says the
    wiring is faithful. 0.0 is full replacement, which is the configuration that
    lost by 0.1120 -- if this ever ships it ships as a blend, not a swap."""

    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    """Which cross-encoder to load, as a Hugging Face repo id. Resolved against
    the local cache only; nothing here is ever downloaded."""

    rerank_model_dir: str = ""
    """Explicit filesystem path to a model snapshot, for the case where the
    cache is somewhere non-standard. Empty means "look in the HF cache"."""

    rerank_max_chars: int = 1200
    """How much product text the model reads per candidate. The tokeniser
    truncates at 320 word-pieces anyway; this just keeps the string building
    cheap."""

    # --- context construction ------------------------------------------------
    query_strategy: str = "all"
    """Which part of the accumulated state the lexical channel actually reads.

    The brief names "dynamic context construction" as an innovation direction,
    and the honest reading of what this system did was the opposite of it:
    everything the shopper had ever said went into one bag and the retriever
    sorted it out. That is the textbook context-distraction failure -- by turn
    four the span that identifies the target is one of thirty, and BM25 weights
    them all by idf rather than by relevance to the current turn.

    Four policies, priced against each other on the training half:

        all                   every utterance then every slot (the original)
        constraints_only      the extracted slots alone
        constraints+category  the aisle first, then the slots
        recent_k              the last `query_recent_k` turns, plus all slots

    `state.query()` keeps the bag-of-words floor under all four, so a policy that
    selects nothing degrades to the raw sentences instead of to an empty query.
    See `eval/context.py` for the sweep and the paired intervals."""

    query_recent_k: int = 2
    """How many recent turns `recent_k` keeps. Only read by that policy."""

    query_belief_min: float = 0.0
    """Belief below which a slot drops out of the word bag altogether.

    The other half of the question `query_weight_scale` asks, for the case where
    repetition cannot express what we mean: 0.5 is not a number a bag of words
    can hold, so the only move below one copy is none.

    Setting it turned out to prove something larger than it was built for. At
    0.6 -- every retracted slot removed from BM25 -- the result is **+0.0000,
    CI [+0.0000, +0.0000]**. At **1.1, which removes every slot there is**, it is
    still bit-identical.

    So: **the extracted constraints contribute nothing whatsoever to the lexical
    channel.** BM25 runs entirely on the shopper's raw sentences, and the slots
    earn their keep in the exact-phrase channel alone -- which makes sense the
    moment it is said out loud, because a slot is a *span of a sentence we
    already have*, and a bag of words that ignores query-side term frequency
    cannot count the same word twice.

    Three things follow, and they are why this knob is kept rather than deleted:
    it is why `query_weight_scale` is inert; it is why a retraction cannot reach
    BM25 at all without `bm25_query_tf`, which costs 0.0097 paired; and it is
    why `ctx=slots` loses 0.0135 -- that arm does not compress the lexical
    channel, it empties it."""

    query_weight_scale: int = 1
    """Resolution of belief in the word bag, as a repetition count.

    Overrides have been a decay rather than an erasure since v5, and the phrase
    channel honours that through `SessionState.weights`. BM25 does not, because
    it reads a string and a bag of words cannot hold a 0.5 -- so a retraction
    was heard by exactly one of the two retrieval channels.

    Repeating a slot is how a bag expresses a weight. 1 is one copy of each,
    which is the string this has always produced and is bit-identical; 2 gives a
    fully believed slot two copies against a retracted slot's one.

    It does not work, and the way it fails is the interesting part. Swept on the
    training half with `bm25_query_tf` on: 1 -> 0.9429, 2 -> 0.9373, 3 -> 0.9306,
    4 -> 0.9229, 6 -> 0.9102. Monotone down. Per scenario the mechanism is doing
    exactly what it was built to do -- `intent_override` MRR goes 0.9151 ->
    0.9167, the one bucket a retraction exists in -- and every other bucket pays
    for it, because emphasising the slots emphasises them on every turn of every
    session, not only after somebody changes their mind.

    Kept off, and kept in the file, because "the retraction is heard by one of
    our two channels and we could not make the other one hear it for less than
    0.0097" is a finding. See `query_belief_min` for why the channel cannot hear
    it: the slots are not in it to begin with."""

    # --- optional LLM layer (off by default) ---------------------------------
    llm_model: str = "google/gemma-4-31b-it"
    """Which model the optional layer calls, overridable by `HUNCH_MODEL`.

    Named here rather than only in the environment so the disclosure the rules
    ask for ("model choice, approximate cost, token usage, latency, and any
    fallback behavior") has one place to be read out of, including on a machine
    where nothing is configured and nothing will be called."""

    llm_timeout: float = 8.0
    """Wall clock for a single HTTP request, in seconds."""

    llm_budget_seconds: float = 12.0
    """Wall clock for one logical call including retries.

    Two numbers rather than one because a retry has to fit inside the budget the
    caller was promised, not restart it. "Timeouts may count as a miss" is the
    rule this exists to respect: the layer gives up early rather than let a slow
    endpoint spend a session."""

    llm_retries: int = 1
    """Extra attempts on a transient failure. One, because the second attempt is
    where the win is (a 429 or a wrapped 504 usually clears) and the third is
    where the wall clock goes."""

    llm_min_interval: float = 0.0
    """Seconds between calls. Free tiers rate-limit; `HUNCH_MIN_INTERVAL`
    overrides. 0.0 by default because a cached replay makes no calls at all."""

    llm_max_calls_per_session: int = 4
    """Hard ceiling on live calls per session.

    The gate below (`llm_margin`) is what decides *whether* to call; this is what
    bounds the cost when the gate is wrong. A budget that depends on a heuristic
    firing rarely is not a budget."""

    use_llm_normalise: bool = False
    """Ask the model what the shopper's words mean in the catalog's vocabulary.

    Off, and off is the measurement rather than an unfinished switch. The layer
    works in the sense that matters least: its translations are right. Asked
    what a shopper meant, it returns "surgical grade" -> `Stainless steel case`,
    "poly" -> `100% Polyester`, "cowhide" -> `100% Leather`, and it never
    invents a string, because it picks numbers off a list of features the aisle
    literally carries. It is right and it does not pay.

    Priced in both conditions (`eval/normalise_price.py`), after three
    corrections to the gate and two ways of applying the answer:

        gate                     apply    original            synonym
        margin only              phrase   --                  -0.0132 *
        + turn grounded nothing  phrase   -0.0053             -0.0073
        + turn stated something  phrase   -0.0033 *           -0.0031
        + turn stated something  query    -0.0016             -0.0003

    Each correction was a real defect found by reading what it did rather than
    what it scored -- translating requirements that were never mistranslated,
    then answering browsing openers with `Department: Women`, then committing a
    session to `95% Cotton, 5% Spandex` when the shopper said "cotton". The last
    row is a layer that has stopped doing harm. It is not a layer that pays:
    both intervals cross zero and both point estimates are negative.

    The ceiling explains why, and it was known before any of this ran. A
    *perfect* normaliser turns `eval/exposure.py`'s `synonym` arm back into its
    `light` arm, so the whole layer was ever competing for +0.0747 -- in a
    condition we invented ourselves, on a private set whose constraints are
    generated by the same `intent_card()` code and are therefore still verbatim
    slices of the target's own feature text.

    So it ships as `rerank` does: implemented, priced, switched off, and written
    down. `eval/normalise_price.py --arms original,synonym` reproduces the last
    row from the cached responses with no key and no network."""

    use_llm_message: bool = True
    """Let the model write the sentence the shopper reads.

    On, and it is the only LLM layer that is. The reason is the protocol rather
    than a preference: the simulator reads `ask_attribute` and "uses this field
    instead of guessing from prose", so `message` is checked for type and never
    parsed. A component that cannot move the score cannot lose it either, and
    the `-explain` ablation arm reading exactly +0.0000 is the evidence for that
    rather than the claim.

    What it buys is everything the rules ask us to disclose and we previously
    had no answer to -- model choice, token usage, latency, fallback behaviour --
    plus the innovation direction "transparent recommendation explanations",
    answered by a system that says what it is going on, which requirement the
    leading product literally carries, and why it is showing one item instead of
    ten.

    Three layers deep, each falling back: the model, then the deterministic
    `policy.explain_for` built from the same state, then the fixed per-attribute
    prompt. With no key and no cached response the first layer returns `None`
    and the shopper reads the deterministic explanation, which is why the
    offline run and the online run differ in wording and not in behaviour."""

    llm_message_tokens: int = 90
    """Completion ceiling for one message. Two sentences."""

    llm_message_chars: int = 320
    """Hard cap on what leaves the system, whatever the model returned."""

    llm_margin: float = 11.0
    """Call the model only below this top-1/top-2 gap.

    The same statistic `defer_margin` spends turns on, at AUC 0.845 for "is the
    leading candidate the right one" -- so the model is called exactly where the
    lexical stack has already reported that it is unsure. Sharing the value with
    `defer_margin` is not a coincidence to be tidied away later: the two rules
    are answering the same question about the same turn."""

    llm_require_ungrounded: bool = True
    """Only call when the turn landed nothing on the catalog.

    Added after the first measurement, which is worth recording because it was a
    good result read the wrong way round. The model's translations were
    correct -- "surgical grade" -> `Stainless steel case`, "poly" ->
    `100% Polyester`, "cowhide" -> `100% Leather` -- and the score still fell
    0.0132 (paired CI excluding zero). The reason is that a margin-only gate
    fires on turns where nothing needed translating: "it really has to have
    nylon" grounds perfectly well on its own, and answering it with
    `90% Nylon, 10% Spandex` adds a requirement the shopper never stated and the
    target may not carry.

    So the gate now asks a question about the turn rather than only about the
    ranking: did any of this sentence reach the catalog? A turn that grounded
    nothing is a turn the deterministic reader could not read, which is the only
    turn a language model is being brought in for. False restores the
    margin-only gate as an ablation arm."""

    llm_require_stated: bool = True
    """Only call on a turn that actually asserts a requirement.

    The second correction to the gate, and it came from reading what the layer
    did rather than what it scored. With the ungrounded gate alone, most calls
    landed on browsing openers -- "I'm after Women Dresses, just having a look
    around for now" grounds nothing because there is nothing in it to ground --
    and the model answered them the only way it could, with aisle boilerplate
    (`Department: Women`, `Suggested Users: Mens`). Noise, injected at 0.7
    belief, on the turn where the ranking has least other evidence.

    The test reuses the intent classifier from `understand.py`, which is the
    first job that component has ever had where it changes an outcome: routing
    was priced at exactly 0.0 for ranking and its scales left at 1.0 as the
    record of that. Its docstring already describes this case -- "a requirement
    written in vocabulary the catalog lacks... an unknown brand is still a
    demand". False restores the previous gate as an ablation arm."""

    llm_max_turn: int = 4
    """Stop calling after this turn. A requirement that has been misread for
    four turns is not going to be rescued by a fifth reading of the same
    sentence, and the token budget is better spent on sessions that are still
    early enough to fix."""

    llm_max_tokens: int = 24
    """Ceiling on the completion. The answer is "2, 7" or "NONE"; anything
    longer is a model ignoring the instruction, and truncating it costs nothing
    because `_read_numbers` reads the digits it did produce."""

    llm_max_terms: int = 2
    """How many catalog terms one call may add. Two, because the shopper is
    describing one requirement in other words -- a third pick is the model
    padding its answer, and each added term dilutes the phrase channel."""

    llm_apply: str = "query"
    """Where a translated term lands: the phrase channel or the word bag.

    "phrase" files it as a constraint, which is the strong reading -- the
    exact-phrase channel scores it at `w_phrase` x idf and an idf-heavy string
    can decide the ranking on its own. "query" puts it in the bag of words
    instead, where BM25 scores it per token and it lifts everything that shares
    a word.

    The strong reading was tried first and it is the wrong shape for what the
    model returns. Asked what "cotton" means here, the catalog's honest answer
    is a specific string -- `95% Cotton, 5% Spandex` -- and filing that as a
    requirement commits the session to a composition the shopper never named and
    the target may not have. The soft reading keeps the translation and drops
    the over-specification: `cotton` lifts every cotton product a little, which
    is what the shopper actually said."""

    llm_term_weight: float = 0.7
    """Belief attached to an inferred term, against 1.0 for one the shopper
    actually said. Below 1.0 because this is our reading rather than their
    words; well above 0 because a reading we do not act on is not a reading."""

    vocab_shortlist: int = 40
    """How many catalog terms the model chooses between.

    This is the token bill: forty short feature strings is roughly 300 prompt
    tokens, and the answer is under ten. Longer lists buy recall on rarer
    requirements and cost linearly; this is the point where the aisle's common
    vocabulary is covered."""

    vocab_max_chars: int = 40
    """Longest feature string offered as a term. A 180-character blob is not a
    word anybody means."""

    vocab_max_share: float = 0.4
    """Drop terms carried by more than this share of the aisle. A string most of
    the aisle has distinguishes nobody in it, and the phrase channel discounts
    it by idf anyway -- offering it would spend a slot that cannot pay."""

    llm_cache_dir: str = "cache/llm"
    """Where recorded responses live, relative to `submission/`.

    Ships with the entry. It is what makes the LLM path replayable with the
    network unplugged, which is the difference between "we have a fallback" and
    "here is the same score twice"."""

    def ablate(self, **changes: object) -> "Config":
        """Return a copy with fields overridden: used by the ablation runner."""
        return replace(self, **changes)


DEFAULT = Config()
