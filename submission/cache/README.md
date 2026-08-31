# Recorded model responses

Every reply the optional LLM layers produced on the 200 public sessions, keyed
by a SHA-256 of the exact request (model, messages, `max_tokens`, `temperature`)
and sharded by the first two characters of that digest.

It ships with the entry for one reason: **the LLM path has to be reproducible by
somebody who does not have our key.** With no key in the environment
`src/llm.py` never opens a socket — it reads this directory, and anything not in
it returns `None`, at which point the deterministic explanation in `policy.py`
writes the message instead. So the same command produces the same output on a
machine with a key, a machine without one, and a machine with no network at all.

Regenerate with `python eval/record.py` from the repository root. Deleting this
directory is safe and changes no score: `python eval/run_eval.py` returns
`0.963303` with it, without it, and with the model called live.
