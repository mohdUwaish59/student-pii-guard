"""
Create reproducible train / val / eval_real splits.

Strategy:
  eval_real  — a held-out slice carved from *real* records only.
               Never touched by synthetic data. This is what final
               numbers are reported against (CLAUDE.md §1).
  train      — remaining real + all synthetic, shuffled.
  val        — a fraction of the combined pool, shuffled.

A JSON manifest of document IDs is written to disk so the exact split
can be reproduced without re-running this script.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def create_splits(
    real: list[dict],
    synthetic: list[dict],
    eval_fraction: float = 0.10,
    val_fraction: float = 0.10,
    seed: int = 42,
    manifest_path: str | Path | None = None,
) -> dict[str, list[dict]]:
    """
    Returns {"train": [...], "val": [...], "eval_real": [...]}.

    eval_real is always real-only and is excluded from train/val entirely.
    Caller is responsible for having already tagged records with merge.tag_source.
    """
    rng = random.Random(seed)

    real_shuffled = real.copy()
    rng.shuffle(real_shuffled)

    n_eval = max(1, round(len(real_shuffled) * eval_fraction))
    eval_real = real_shuffled[:n_eval]
    real_pool = real_shuffled[n_eval:]

    combined = real_pool + synthetic
    rng.shuffle(combined)

    n_val = max(1, round(len(combined) * val_fraction))
    val = combined[:n_val]
    train = combined[n_val:]

    if manifest_path is not None:
        manifest = {
            "seed": seed,
            "eval_fraction": eval_fraction,
            "val_fraction": val_fraction,
            "n_eval_real": len(eval_real),
            "n_val": len(val),
            "n_train": len(train),
            "eval_real_ids": [r["document"] for r in eval_real],
            "val_ids": [r["document"] for r in val],
            "train_ids": [r["document"] for r in train],
        }
        Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"train": train, "val": val, "eval_real": eval_real}
