# Publishing the demo

> `demo/` exists for explaining and recording the system. The brief lists UI/UX
> as out of scope, so **none of this is scored** and the evaluator never runs
> through it. Nothing here is inside `submission/`, and nothing here adds a
> dependency to it.

There are two artefacts, and they are not interchangeable.

| | What it is | How to run it | Can it be a URL? |
|---|---|---|---|
| `docs/index.html` | **Static walkthrough.** All 200 sessions inlined into one self-contained file. No server, no network, no build step | `python demo/build.py --pages` | **Yes**, see A below |
| `console.html` + `serve.py` | **Interactive console.** Actually runs the agent | `python demo/serve.py` | **Yes, in a container**, see B below |

Record the video with the console. Hand out the static page as the link that
always works.

---

## Generating the static page

```bash
python eval/probe.py         # -> results/traces.json   (the walkthrough data)
python eval/report.py        # -> results/report.json   (the evidence panels)
python demo/build.py --pages # -> demo/index.html and docs/index.html
```

`build.py` reads `results/` and the catalog, and writes only the two HTML files.
It works with partial data: a panel with nothing behind it renders empty
rather than failing the build.

---

## A. Static page on GitHub Pages

The repository already keeps the generated file at `docs/index.html`, which is
what Pages serves.

1. Settings → Pages → Source: *Deploy from a branch*
2. Branch `main`, folder `/docs`
3. The URL appears in a minute or two

Re-run `python demo/build.py --pages` and commit whenever the numbers change.
Nothing else to configure: the file has no external requests except a font link,
and it degrades to system fonts without one.

---

## B. Interactive console on Hugging Face Spaces

Measured, so the tier can be chosen rather than guessed:

| | |
|---|---|
| Resident memory with the catalog indexed | **~420 MB** (RSS closer to 500 MB) |
| Cold start | ~7 s to build the indexes |
| `catalog.jsonl` | 60.5 MB expanded, 19.2 MB gzipped |
| Dependencies | **none** |

Hugging Face's free CPU tier has room for that. A 512 MB container does not, so
Render's free tier will be killed mid-build. Check current limits before
committing to a platform; these numbers move.

**Neither the catalog nor the organizer's kit is in this repository.** The kit is
excluded because the rules forbid shipping copied organizer-only files, and the
catalog because the kit itself gitignores it and `DATA_ATTRIBUTION.md` asks
entrants to follow the source dataset's terms. Both are public artefacts of the
organizer's, so `demo/Dockerfile` fetches both at build time instead.

```bash
docker build -f demo/Dockerfile \
  --build-arg CATALOG_URL=<direct link to catalog.jsonl.gz in the participant-kit release> \
  -t hunch .
docker run -p 7860:7860 -e OPENROUTER_API_KEY=... hunch
```

On Spaces: create a Space with **SDK: Docker**, point it at the repository, and
set `CATALOG_URL` as a build argument. `OPENROUTER_API_KEY` goes in Secrets if
you want the hosted console to write its messages with a live model; without it
the console still runs and falls back to deterministic wording.

**Why Docker rather than Streamlit or Gradio.** The console is already a
standard-library HTTP server, so a container runs exactly what runs locally, with
no framework in between and no dependency added to anything. Rewriting the
storefront as framework widgets would cost the layout and gain nothing the
container does not already provide.

⚠️ **Spaces sleeps when idle**, so the first judge to open it waits through a
cold start. Say so next to the link, or lead with the static page.

---

## C. Static page without GitHub Pages

If Pages is not an option, the file is self-contained, so anything works:

```bash
# a local static server, no dependencies
python -m http.server 8000 --directory docs

# a temporary public URL, no account needed
cloudflared tunnel --url http://localhost:8000
```

Or attach `docs/index.html` directly. It opens by double-clicking.

---

## What to show

The console's middle column is the point of the whole thing: for each turn it
renders what was understood, how the pool narrowed, what each channel scored,
whether the confidence gate fired, and why the question is the one it asks.

Two entry points are worth showing in sequence:

1. **An official session**, driven by the organizer's simulated shopper through
   the real evaluator loop and stopped by the real stopping rule.
2. **Free play**, where a person picks a target and describes it in their own
   words. This is where the benchmark's blind spot shows: a human opener names
   no aisle, so the agent asks with clickable category options rather than
   guessing one.
