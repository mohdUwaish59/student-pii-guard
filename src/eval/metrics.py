"""
Evaluation metrics for PII detection.

Primary metric: token-level micro F-beta (beta=5), matching the official
Kaggle PIILO competition definition — recall-weighted because a missed PII
span is far more damaging than a false alarm.

Secondary: per entity-type F-beta breakdown.

All result-saving functions write JSON to results/ (aggregates only — no raw
text or examples, per CLAUDE.md §1).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Span ↔ BIO conversion
# ---------------------------------------------------------------------------

def spans_to_bio(
    tokens: list[str],
    trailing_whitespace: list[bool],
    pred_spans: list[dict],
) -> list[str]:
    """
    Convert character-level predicted spans to per-token BIO labels,
    aligned with the PIILO token offsets.

    Overlapping spans: the first span encountered wins per token.
    This is the inverse of loaders.bio_to_spans and must satisfy:
        bio_to_spans(tokens, trailing_whitespace, spans_to_bio(..., spans))
        ≈ spans  (up to tokenisation granularity)
    """
    # build token character ranges
    ranges: list[tuple[int, int]] = []
    char_idx = 0
    for tok, ws in zip(tokens, trailing_whitespace):
        end = char_idx + len(tok)
        ranges.append((char_idx, end))
        char_idx = end + (1 if ws else 0)

    labels = ["O"] * len(tokens)
    for span in pred_spans:
        first_in_span = True
        for i, (t_start, t_end) in enumerate(ranges):
            if t_start < span["end"] and t_end > span["start"]:
                if labels[i] == "O":  # first span wins on overlap
                    prefix = "B" if first_in_span else "I"
                    labels[i] = f"{prefix}-{span['type']}"
                first_in_span = False
    return labels


# ---------------------------------------------------------------------------
# Token-level micro F-beta (competition metric)
# ---------------------------------------------------------------------------

def compute_fbeta(
    pred_seqs: list[list[str]],
    gold_seqs: list[list[str]],
    beta: float = 5,
) -> dict:
    """
    Token-level micro F-beta matching the Kaggle PIILO competition metric.

    Only tokens where at least one of (pred, gold) is non-O are counted.
    A token is a TP only when pred == gold (same BIO prefix AND same type).
    """
    tp = fp = fn = 0
    for pred, gold in zip(pred_seqs, gold_seqs):
        for p, g in zip(pred, gold):
            if p != "O" and g != "O":
                if p == g:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif p != "O":
                fp += 1
            elif g != "O":
                fn += 1

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall    = tp / (tp + fn) if tp + fn > 0 else 0.0
    denom     = beta**2 * precision + recall
    f_beta    = (1 + beta**2) * precision * recall / denom if denom > 0 else 0.0

    return {
        "f_beta": round(f_beta, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_per_type(
    pred_seqs: list[list[str]],
    gold_seqs: list[list[str]],
    beta: float = 5,
) -> dict[str, dict]:
    """
    Per entity-type F-beta breakdown (type only, B/I prefix ignored for matching).
    """
    tp_t: dict[str, int] = defaultdict(int)
    fp_t: dict[str, int] = defaultdict(int)
    fn_t: dict[str, int] = defaultdict(int)

    for pred, gold in zip(pred_seqs, gold_seqs):
        for p, g in zip(pred, gold):
            pt = p[2:] if p != "O" else "O"
            gt = g[2:] if g != "O" else "O"

            if pt != "O" and gt != "O":
                if pt == gt:
                    tp_t[pt] += 1
                else:
                    fp_t[pt] += 1
                    fn_t[gt] += 1
            elif pt != "O":
                fp_t[pt] += 1
            elif gt != "O":
                fn_t[gt] += 1

    all_types = sorted(set(list(tp_t) + list(fp_t) + list(fn_t)))
    results = {}
    for t in all_types:
        tp, fp, fn = tp_t[t], fp_t[t], fn_t[t]
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        d = beta**2 * p + r
        f = (1 + beta**2) * p * r / d if d > 0 else 0.0
        results[t] = {
            "f_beta": round(f, 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
    return results


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_results(
    system_name: str,
    n_eval_docs: int,
    overall: dict,
    per_type: dict,
    out_dir: str | Path = "results",
) -> Path:
    """
    Save evaluation results to results/<system_name>.json.
    Aggregated metrics only — never writes raw text (CLAUDE.md §1).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    payload = {
        "system": system_name,
        "n_eval_docs": n_eval_docs,
        "overall": overall,
        "per_type": per_type,
    }
    path = out_dir / f"{system_name.lower().replace(' ', '_')}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
