# Prep Status & Decisions

## Current phase: 2 complete — ready for Phase 3 (DeBERTa-v3-large encoder fine-tune)

## Key decisions logged

### Data-use decision (supersedes any earlier synthetic-only plan)
Using real, licensed PIILO data (The Learning Agency Lab, CC BY 4.0) as the backbone, supplemented by schema-matched synthetic augmentation datasets from the Kaggle community to address class imbalance. See spec Section 0 for full rationale.

### Label distribution (Phase 1 finding — the imbalance problem, documented)

| Split | Docs | Positive docs | NAME_STUDENT | EMAIL | USERNAME | PHONE_NUM | URL_PERSONAL | STREET_ADDRESS | ID_NUM |
|---|---|---|---|---|---|---|---|---|---|
| Real only | 6,807 | 945 (13.9%) | 1,365 | 39 | 6 | 6 | 110 | 2 | 78 |
| Synthetic only | 4,434 | 4,425 (99.8%) | 11,104 | 3,794 | 718 | 2,419 | 620 | 3,543 | 0 |
| Combined | 11,241 | 5,370 (47.8%) | 12,469 | 3,833 | 724 | 2,425 | 730 | 3,545 | 78 |

Note: `ID_NUM` is absent from the synthetic dataset — the real data is the only source for this type.
The synthetic data is stored as CSV (`pii_dataset.csv`), not JSON; `load_synthetic_csv` normalises it to the PIILO schema.

### Responsible-handling commitments
- Raw data is gitignored; pulled at runtime via `scripts/download_data.sh`.
- No real student PII appears in any committed file.
- Attribution to The Learning Agency Lab required in all public-facing write-ups.
- Held-out real eval split stays untouched by any synthetic augmentation.

## Phase log

| Phase | Status | Notes |
|-------|--------|-------|
| 0 — Setup | complete | `.gitignore`, `pyproject.toml`, folder skeleton, README stub |
| 1 — Data prep | complete | `loaders.py` (incl. `load_synthetic_csv`), `merge.py`, `splits.py`, `label_map.yaml`, `download_data.sh`; 23/23 BIO round-trip tests pass (incl. 4 ID_NUM generator tests); data downloaded and verified |
| 2 — Baselines | complete | Presidio F5=0.683 (P=0.13, R=0.82); GLiNER F5=0.214 (P=0.04, R=0.26). GLiNER required sliding window (chunk=100 PIILO tokens) to avoid subword truncation at 384. Both saved to `results/`. See §7.1 of Methodology_and_Results.md for full per-type breakdown. |
| 3 — Encoder FT | not started | |
| 4 — Generative QLoRA | not started | |
| 5 — Eval harness | not started | |
| 6 — Redaction + DPO | not started | |
| 7 — Serve | not started | |
| 8 — README + write-up | not started | |
