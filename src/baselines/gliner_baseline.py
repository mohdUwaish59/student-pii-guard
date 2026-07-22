"""
GLiNER zero-shot NER baseline for PIILO PII detection.

GLiNER (Generalist and Lightweight Model for Named Entity Recognition) performs
zero-shot NER by conditioning on entity type descriptions rather than fixed
label sets. This makes it a strong "no fine-tuning" reference point.

Context-length fix: GLiNER's internal tokeniser hard-caps at 384 of its OWN
subword tokens — not PIILO whitespace tokens. GLiNER also prepends all entity
label strings to the input (~35-40 subword tokens overhead), leaving only ~344
subword tokens for actual text. Empirically: 150 PIILO tokens -> 387-414 total
GLiNER tokens (still over cap). 100 PIILO tokens -> ~260-280 -> safe.

Sliding window: CHUNK_TOKENS=100, OVERLAP_TOKENS=15, step=85.
Per chunk: reconstruct text, run GLiNER, shift offsets to document level,
deduplicate. About 9 chunks per average essay.
"""

from __future__ import annotations

from gliner import GLiNER

from src.data_prep.loaders import tokens_to_text
from src.eval.metrics import compute_fbeta, compute_per_type, spans_to_bio, save_results

# ---------------------------------------------------------------------------
# Label mapping: descriptive strings → PIILO type
# Descriptive labels tend to outperform raw type names in zero-shot NER.
# ---------------------------------------------------------------------------

GLINER_LABEL_MAP: dict[str, str] = {
    "student name":   "NAME_STUDENT",
    "email address":  "EMAIL",
    "username":       "USERNAME",
    "ID number":      "ID_NUM",
    "phone number":   "PHONE_NUM",
    "personal URL":   "URL_PERSONAL",
    "street address": "STREET_ADDRESS",
}

_GLINER_LABELS = list(GLINER_LABEL_MAP.keys())

DEFAULT_MODEL = "urchade/gliner_multi-v2.1"

# GLiNER's hard limit is 384 of its OWN subword tokens, not PIILO whitespace tokens.
# GLiNER prepends all 7 entity label strings (~35-40 subword tokens overhead) before
# the text, so the effective text budget is ~344 subword tokens.
# Empirically: 150 PIILO tokens → 387-414 total GLiNER tokens (still over cap).
# 100 PIILO tokens → ~260-280 total → safe margin. Use 100 with 15-token overlap.
CHUNK_TOKENS   = 100
OVERLAP_TOKENS = 15


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_model(model_name: str = DEFAULT_MODEL) -> GLiNER:
    """Load GLiNER model. Downloads on first call (~400 MB)."""
    return GLiNER.from_pretrained(model_name)


# ---------------------------------------------------------------------------
# Sliding-window inference
# ---------------------------------------------------------------------------

def _char_offsets(tokens: list[str], trailing_whitespace: list[bool]) -> list[int]:
    """Return the start character offset of each PIILO token in the full text."""
    offsets: list[int] = []
    idx = 0
    for tok, ws in zip(tokens, trailing_whitespace):
        offsets.append(idx)
        idx += len(tok) + (1 if ws else 0)
    return offsets


def _deduplicate(spans: list[dict]) -> list[dict]:
    """
    Remove exact-duplicate and overlapping spans from a sorted span list.
    When two spans overlap (from adjacent window overlap regions), keep the
    first one encountered (lowest start offset).
    """
    seen: set[tuple] = set()
    result: list[dict] = []
    for span in sorted(spans, key=lambda s: s["start"]):
        key = (span["type"], span["start"], span["end"])
        if key in seen:
            continue
        # drop spans fully contained in the last kept span (overlap artifact)
        if result and span["start"] < result[-1]["end"] and span["type"] == result[-1]["type"]:
            seen.add(key)
            continue
        seen.add(key)
        result.append(span)
    return result


def analyze_record(
    record: dict,
    model: GLiNER,
    threshold: float = 0.5,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict]:
    """
    Run GLiNER on one PIILO record using a sliding window and return
    document-level predicted spans: [{"type", "start", "end"}, ...].
    """
    tokens = record["tokens"]
    ws     = record["trailing_whitespace"]
    offsets = _char_offsets(tokens, ws)

    all_spans: list[dict] = []
    step = chunk_tokens - overlap_tokens
    i = 0

    while i < len(tokens):
        end = min(i + chunk_tokens, len(tokens))
        chunk_text = tokens_to_text(tokens[i:end], ws[i:end])
        chunk_char_start = offsets[i]

        entities = model.predict_entities(chunk_text, _GLINER_LABELS, threshold=threshold)
        for ent in entities:
            piilo_type = GLINER_LABEL_MAP.get(ent["label"])
            if piilo_type:
                all_spans.append({
                    "type":  piilo_type,
                    "start": chunk_char_start + ent["start"],
                    "end":   chunk_char_start + ent["end"],
                })

        if end == len(tokens):
            break
        i += step

    return _deduplicate(all_spans)


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate(
    eval_records: list[dict],
    model_name: str = DEFAULT_MODEL,
    threshold: float = 0.5,
    results_dir: str = "results",
) -> dict:
    """
    Run GLiNER on all eval records (with sliding-window chunking) and compute
    F-beta metrics. Saves JSON to results/. Returns {"overall", "per_type"}.
    """
    print(f"[GLiNER] Loading {model_name} ...")
    model = build_model(model_name)
    print(f"[GLiNER] Sliding window: chunk={CHUNK_TOKENS} tokens, overlap={OVERLAP_TOKENS}")

    pred_seqs: list[list[str]] = []
    gold_seqs: list[list[str]] = []

    for i, rec in enumerate(eval_records):
        if i % 100 == 0:
            print(f"  [{i}/{len(eval_records)}] processing ...")
        pred_spans = analyze_record(rec, model, threshold=threshold)
        pred_bio   = spans_to_bio(rec["tokens"], rec["trailing_whitespace"], pred_spans)
        pred_seqs.append(pred_bio)
        gold_seqs.append(rec["labels"])

    overall  = compute_fbeta(pred_seqs, gold_seqs)
    per_type = compute_per_type(pred_seqs, gold_seqs)

    system_name = f"gliner_{model_name.split('/')[-1]}"
    save_results(system_name, len(eval_records), overall, per_type, results_dir)

    print(f"[GLiNER] n={len(eval_records)}  "
          f"F5={overall['f_beta']:.4f}  "
          f"P={overall['precision']:.4f}  "
          f"R={overall['recall']:.4f}")
    for t, m in sorted(per_type.items()):
        print(f"  {t:<20} F5={m['f_beta']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

    return {"overall": overall, "per_type": per_type}
