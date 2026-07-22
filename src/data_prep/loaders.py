"""
Load PIILO-format datasets and convert BIO token labels to character-level spans.

PIILO record schema:
  {
    "document": int,
    "full_text": str,
    "tokens": list[str],
    "trailing_whitespace": list[bool],
    "labels": list[str]   # BIO: "O" | "B-<TYPE>" | "I-<TYPE>"
  }

CLAUDE.md §1: these functions must never print or return raw record text in
any logging path that could be pasted into a shared channel. Return aggregates only.
"""

from __future__ import annotations

import ast
import csv
import json
from collections import Counter
from pathlib import Path


def load_json(path: str | Path) -> list[dict]:
    """Load a PIILO-format JSON file (list of records)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tokens_to_text(tokens: list[str], trailing_whitespace: list[bool]) -> str:
    """Reconstruct full text from token list + per-token whitespace flags."""
    parts: list[str] = []
    for token, ws in zip(tokens, trailing_whitespace):
        parts.append(token)
        if ws:
            parts.append(" ")
    return "".join(parts)


def bio_to_spans(
    tokens: list[str],
    trailing_whitespace: list[bool],
    labels: list[str],
) -> list[dict]:
    """
    Convert BIO token labels to character-level spans.

    Each span: {"type": str, "start": int, "end": int, "text": str}
    where start/end are byte-identical character offsets into
    tokens_to_text(tokens, trailing_whitespace).

    Core invariant (verified by test_bio_roundtrip.py):
        full_text[span["start"]:span["end"]] == span["text"]
    """
    spans: list[dict] = []
    current: dict | None = None
    char_idx = 0

    for token, ws, label in zip(tokens, trailing_whitespace, labels):
        token_end = char_idx + len(token)

        if label.startswith("B-"):
            if current is not None:
                spans.append(current)
            current = {
                "type": label[2:],
                "start": char_idx,
                "end": token_end,
                "text": token,
            }
        elif label.startswith("I-") and current is not None:
            gap = " " * (char_idx - current["end"])  # whitespace between tokens
            current["text"] += gap + token
            current["end"] = token_end
        else:
            if current is not None:
                spans.append(current)
                current = None

        char_idx = token_end + (1 if ws else 0)

    if current is not None:
        spans.append(current)

    return spans


def load_synthetic_csv(path: str | Path) -> list[dict]:
    """
    Load the alejopaullier synthetic augmentation CSV and normalise it to
    the PIILO record schema (document, full_text, tokens, trailing_whitespace, labels).

    The CSV stores list columns as stringified Python literals, e.g.
      tokens = "['My', 'name', ...]"
    so we parse them with ast.literal_eval.  Extra metadata columns are dropped.
    """
    records: list[dict] = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            records.append({
                "document": row["document"],
                "full_text": row["text"],
                "tokens": ast.literal_eval(row["tokens"]),
                "trailing_whitespace": ast.literal_eval(row["trailing_whitespace"]),
                "labels": ast.literal_eval(row["labels"]),
            })
    return records


def label_distribution(records: list[dict]) -> dict[str, int]:
    """
    Count positive PII entity instances per type across all records.

    Returns aggregate counts only — never exposes raw text.
    Keys: entity type names + "_total_tokens" + "_positive_docs".
    """
    counts: Counter = Counter()
    positive_docs = 0
    total_tokens = 0

    for rec in records:
        labels = rec.get("labels", [])
        total_tokens += len(labels)
        doc_has_pii = False
        for label in labels:
            if label.startswith("B-"):
                counts[label[2:]] += 1
                doc_has_pii = True
        if doc_has_pii:
            positive_docs += 1

    result = dict(counts)
    result["_total_tokens"] = total_tokens
    result["_positive_docs"] = positive_docs
    return result
