# Screenshots for the report

Four slots, all filled. `\shot{label}{file}{caption}` draws the image if the file
is here and a dashed placeholder box with the filename in it if not, so the
document compiles either way and nothing here blocks a build.

**Console captures span both columns** (`\shotwide`, a `figure*`). At one column
of a two-column page a 2500 px screenshot renders its UI labels at roughly one
point, which is not a figure, it is a texture. Full width gets them to about six.
If you re-take any of these, narrow the browser window to around 1400 px first
rather than capturing a full desktop: the crop is what buys legibility, not the
export resolution.

Start the console first:

```bash
python demo/serve.py        # http://127.0.0.1:8420
```

---

### `simulated_customer.png` — `fig:chain`, the whole call chain

**Simulated customer** mode, any session, a turn partway in. The capture wants
all three columns: the session list, the middle column end to end (understanding,
pool, the channel scores, the display decision, the chosen question), and the
transcript with `ask_attribute` under each reply.

This is the figure that carries §2. If only one screenshot gets taken, take this
one. The confidence gate is the amber banner in the same frame, which is why the
gate does not get a slot of its own.

### `real_customer_category_selection.png` — `fig:coldstart`, the blind spot

**Hunt a target** mode. Open with a sentence a person would actually type that
does not name a catalog aisle. The capture wants the category slot reading
`(still unknown)`, the pool sitting at 50,000, and the clickable aisle options in
the assistant panel.

### `real_customer_found.png` — `fig:found`, the same session resolving

The continuation: aisle picked from the options, the target described in the
person's own words, found at rank 1. Wants the pool reduction and the
`Found at rank N on turn M` line both visible.

### `walkthrough_static.png` — `fig:walkthrough`, the static page

```bash
python demo/build.py --pages     # writes demo/index.html and docs/index.html
```

Open `docs/index.html` and capture a session walkthrough. An `intent_override`
session is the one worth taking: it shows the retraction being detected, the
earlier requirements kept at `×0.50` instead of deleted, and the rejected items
made eligible again, which is §3.3 and §3.4 in one frame.

---

### Not in the report

`real_customer_score.png` — the score breakdown for a hand-run free-play session.
Not a report figure, but it is the one image that says out loud that a handful of
sessions run by hand bounce around the published 0.9633 rather than replacing it,
so it is worth having in the Devpost gallery.

**Also worth having for the gallery**, which Devpost takes separately from the
report: the terminal running the organizer's own CLI to `0.963303`, and the
free-play storefront mid session.
