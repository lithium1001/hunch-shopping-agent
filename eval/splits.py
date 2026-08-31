"""Deterministic 140/60 train/holdout split of the 200 public sessions.

Why this exists: the public set is 200 sessions and the private set is 800 with
zero target overlap. Every weight in `config.py` was chosen by looking at all
200, so the headline 0.8467 is an in-sample number. From here on, tuning reads
`train` only and `holdout` is opened once per candidate version: otherwise the
holdout stops being a holdout.

Stratified by scenario so both halves keep the 80/80/30/10 mix; the intent
override bucket is 15% of the set and the only weak one, so an unstratified
split could easily hand one half 60% of it.

    python eval/splits.py
"""

from __future__ import annotations

import random

SEED = 20260829
TRAIN_FRACTION = 0.7


def _assign(samples: list[dict]) -> tuple[set[str], set[str]]:
    groups: dict[str, list[dict]] = {}
    for sample in samples:
        groups.setdefault(str(sample["scenario_type"]), []).append(sample)

    train_ids: set[str] = set()
    holdout_ids: set[str] = set()
    for scenario in sorted(groups):
        # Sort before shuffling so the split does not depend on file order, and
        # seed per scenario so adding a scenario cannot reshuffle the others.
        ordered = sorted(groups[scenario], key=lambda s: str(s["sample_id"]))
        random.Random(f"{SEED}\0{scenario}").shuffle(ordered)
        cut = round(len(ordered) * TRAIN_FRACTION)
        train_ids.update(str(s["sample_id"]) for s in ordered[:cut])
        holdout_ids.update(str(s["sample_id"]) for s in ordered[cut:])
    return train_ids, holdout_ids


def split_ids(samples: list[dict]) -> tuple[set[str], set[str]]:
    return _assign(samples)


def partition(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split samples, preserving the original ordering inside each half."""
    train_ids, _ = _assign(samples)
    train = [s for s in samples if str(s["sample_id"]) in train_ids]
    holdout = [s for s in samples if str(s["sample_id"]) not in train_ids]
    return train, holdout


def select(sessions: list[dict], ids: set[str]) -> list[dict]:
    """Slice per-session result records by sample_id.

    This is how the holdout is scored in practice: run the 200 once, then cut
    the records. Same numbers as re-running on 60 samples, at no extra cost,
    because each session is evaluated independently of the others.
    """
    return [s for s in sessions if str(s["sample_id"]) in ids]


def main() -> None:
    import harness

    samples = harness.load_public_set()
    train_ids, holdout_ids = split_ids(samples)

    counts: dict[str, list[int]] = {}
    for sample in samples:
        row = counts.setdefault(str(sample["scenario_type"]), [0, 0])
        row[0 if str(sample["sample_id"]) in train_ids else 1] += 1

    print(f"seed={SEED}  train_fraction={TRAIN_FRACTION}")
    print(f"{'scenario':<18}{'train':>7}{'holdout':>9}{'total':>7}")
    print("-" * 41)
    for scenario in sorted(counts):
        train_n, holdout_n = counts[scenario]
        print(f"{scenario:<18}{train_n:>7}{holdout_n:>9}{train_n + holdout_n:>7}")
    print("-" * 41)
    print(f"{'ALL':<18}{len(train_ids):>7}{len(holdout_ids):>9}{len(samples):>7}")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    main()
