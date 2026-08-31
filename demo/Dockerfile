# Hosted console -- for a public "Try it out" URL on Hugging Face Spaces
# (SDK: docker) or anything else that runs a container.
#
#   docker build -f demo/Dockerfile --build-arg CATALOG_URL=<release url> -t copilot .
#   docker run -p 7860:7860 -e OPENROUTER_API_KEY=... copilot
#
# Why Docker rather than a Streamlit app: the console is already a
# standard-library HTTP server, so a container runs the exact thing that runs
# locally, with no framework in between and no third-party dependency added to
# anything. Rewriting the storefront as Streamlit widgets would cost the layout
# and gain nothing the container does not already give.
#
# Sizing, measured rather than guessed:
#   index build     ~7 s, once at startup
#   resident memory ~484 MB with the catalog indexed
#   catalog         60.5 MB expanded, 19.2 MB gzipped
#
# That memory figure is why the free tier matters. Hugging Face Spaces' free CPU
# tier has room for it; a 512 MB container does not. Check the current limits of
# whatever you deploy to before assuming -- these numbers move.

FROM python:3.11-slim

# Neither the catalog nor the organizer's kit is in this repository. The kit is
# excluded because the submission rules forbid shipping copied organizer-only
# files; the catalog because the kit itself gitignores `data/catalog.jsonl` and
# DATA_ATTRIBUTION.md asks entrants to follow the source dataset's terms rather
# than redistribute it. Both are public artefacts of the organizer's, so both are
# fetched at build time -- the catalog from the release whose checksum they
# publish.
ARG CATALOG_URL=""
ENV CATALOG_URL=${CATALOG_URL}

# The evaluator, the public sessions and the customer policy all live in the
# organizer's kit, which is NOT in this repository either: the submission rules
# forbid shipping copied organizer-only files. Both it and the catalog are
# public artefacts of theirs, so both are fetched here rather than vendored.
ARG KIT_URL="https://github.com/TechJam2026/techjam-conversational-search/archive/refs/heads/main.tar.gz"
ENV KIT_URL=${KIT_URL}
# Verified against the live archive: it unpacks to a single top-level
# `techjam-conversational-search-main/`, carrying `evaluator/` and
# `data/public_set.jsonl` but not the catalog. The checkout in the
# development workspace nests that directory twice because it came from a
# zip inside a zip -- do not copy that path here.
ENV KIT=/app/official_starter_kit/techjam-conversational-search-main

WORKDIR /app
COPY submission/ /app/submission/
COPY eval/ /app/eval/
COPY demo/ /app/demo/

RUN set -eu; \
    mkdir -p /app/official_starter_kit; \
    python -c "import io,os,tarfile,urllib.request; \
raw=urllib.request.urlopen(os.environ['KIT_URL']).read(); \
tarfile.open(fileobj=io.BytesIO(raw)).extractall('/app/official_starter_kit')"; \
    test -f "$KIT/evaluator/local_evaluator.py" || { \
      echo 'kit layout differs from the expected path; set KIT' >&2; \
      find /app/official_starter_kit -maxdepth 3 -name evaluator -type d >&2; \
      exit 1; }; \
    test -f "$KIT/data/public_set.jsonl" || { \
      echo 'public_set.jsonl missing; official-session mode needs it' >&2; \
      exit 1; }; \
    mkdir -p "$KIT/data"

RUN set -eu; \
    if [ ! -f "$KIT/data/catalog.jsonl" ]; then \
      if [ -n "$CATALOG_URL" ]; then \
        python -c "import gzip,os,shutil,urllib.request; \
urllib.request.urlretrieve(os.environ['CATALOG_URL'],'/tmp/c.gz'); \
shutil.copyfileobj(gzip.open('/tmp/c.gz','rb'), open(os.environ['KIT']+'/data/catalog.jsonl','wb')); \
os.remove('/tmp/c.gz')" ; \
      else \
        echo "CATALOG_URL not set and no catalog baked in -- build will fail at runtime" >&2 ; \
        exit 1 ; \
      fi ; \
    fi

# No pip install line, and that is the point: `submission/` and the console both
# run on the standard library alone.

# 7860 is what Hugging Face Spaces expects; override with --port anywhere else.
EXPOSE 7860
CMD ["python", "demo/serve.py", "--host", "0.0.0.0", "--port", "7860"]
