"""
Tag and merge real PIILO records with synthetic augmentation records.

Each record gets a "source" field ("real" | "synthetic") so the two
populations can always be separated for analysis or ablation.
"""

from __future__ import annotations


def tag_source(records: list[dict], source: str) -> list[dict]:
    """Add source field to each record in-place; returns the same list."""
    for rec in records:
        rec["source"] = source
    return records


def merge_datasets(real: list[dict], synthetic: list[dict]) -> list[dict]:
    """
    Tag both lists with their source and concatenate them.
    Mutates the input lists (adds "source" key to each record).
    """
    tag_source(real, "real")
    tag_source(synthetic, "synthetic")
    return real + synthetic
