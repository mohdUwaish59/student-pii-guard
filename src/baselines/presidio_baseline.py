"""
Presidio baseline for PIILO PII detection.

Presidio is a rule-based + spaCy NER pipeline (Microsoft). It serves as the
industry-standard "no fine-tuning" reference. A public notebook on this exact
task scored ~0.778 entity F-beta — the number we aim to beat with our
fine-tuned models and contextualise in the write-up.

Entity type mapping: Presidio uses its own ontology; we map it to PIILO's 7
types. USERNAME has no Presidio equivalent — it will always be 0 recall.
LOCATION in Presidio is broader than STREET_ADDRESS (includes cities/countries),
which is expected to produce false positives.
"""

from __future__ import annotations

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from src.eval.metrics import compute_fbeta, compute_per_type, spans_to_bio, save_results

# ---------------------------------------------------------------------------
# Presidio → PIILO entity type mapping
# ---------------------------------------------------------------------------

PRESIDIO_TO_PIILO: dict[str, str] = {
    "PERSON":            "NAME_STUDENT",
    "EMAIL_ADDRESS":     "EMAIL",
    "PHONE_NUMBER":      "PHONE_NUM",
    "URL":               "URL_PERSONAL",
    "LOCATION":          "STREET_ADDRESS",  # over-broad but best available mapping
    # ID-like types — Presidio has many
    "US_SSN":            "ID_NUM",
    "US_DRIVER_LICENSE": "ID_NUM",
    "US_PASSPORT":       "ID_NUM",
    "US_ITIN":           "ID_NUM",
    "US_BANK_NUMBER":    "ID_NUM",
    "CREDIT_CARD":       "ID_NUM",
    "IBAN_CODE":         "ID_NUM",
    "MEDICAL_LICENSE":   "ID_NUM",
    "IN_PAN":            "ID_NUM",
    "AU_TFN":            "ID_NUM",
    "SG_NRIC_FIN":       "ID_NUM",
    # USERNAME: no mapping — Presidio has no recognizer for this type
}

_REQUESTED_ENTITIES = list(PRESIDIO_TO_PIILO.keys())


# ---------------------------------------------------------------------------
# Analyzer setup
# ---------------------------------------------------------------------------

def build_analyzer() -> AnalyzerEngine:
    """Build a Presidio AnalyzerEngine using en_core_web_lg."""
    config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    }
    provider = NlpEngineProvider(nlp_configuration=config)
    nlp_engine = provider.create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])


# ---------------------------------------------------------------------------
# Per-record inference
# ---------------------------------------------------------------------------

def analyze_record(record: dict, analyzer: AnalyzerEngine) -> list[dict]:
    """
    Run Presidio on one PIILO record and return predicted spans.
    Returns list of {"type": str, "start": int, "end": int}.
    """
    results = analyzer.analyze(
        text=record["full_text"],
        language="en",
        entities=_REQUESTED_ENTITIES,
    )
    spans = []
    for r in results:
        piilo_type = PRESIDIO_TO_PIILO.get(r.entity_type)
        if piilo_type:
            spans.append({"type": piilo_type, "start": r.start, "end": r.end})
    return spans


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate(
    eval_records: list[dict],
    results_dir: str = "results",
) -> dict:
    """
    Run Presidio on all eval records and compute F-beta metrics.
    Prints aggregate summary; saves JSON to results/.
    Returns {"overall": ..., "per_type": ...}.
    """
    analyzer = build_analyzer()

    pred_seqs: list[list[str]] = []
    gold_seqs: list[list[str]] = []

    for rec in eval_records:
        pred_spans = analyze_record(rec, analyzer)
        pred_bio = spans_to_bio(rec["tokens"], rec["trailing_whitespace"], pred_spans)
        pred_seqs.append(pred_bio)
        gold_seqs.append(rec["labels"])

    overall  = compute_fbeta(pred_seqs, gold_seqs)
    per_type = compute_per_type(pred_seqs, gold_seqs)

    save_results("presidio", len(eval_records), overall, per_type, results_dir)

    print(f"[Presidio] n={len(eval_records)}  "
          f"F5={overall['f_beta']:.4f}  "
          f"P={overall['precision']:.4f}  "
          f"R={overall['recall']:.4f}")
    for t, m in sorted(per_type.items()):
        print(f"  {t:<20} F5={m['f_beta']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

    return {"overall": overall, "per_type": per_type}
