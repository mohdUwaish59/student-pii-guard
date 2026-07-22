# Project Spec — Student PII Detection & Redaction (Education / FERPA)

**One-line pitch:** A FERPA-aligned student-PII detection + redaction system, trained on a real annotated benchmark (PIILO) augmented with synthetic data to fix class imbalance, comparing a fine-tuned encoder against a QLoRA'd generative extractor and public baselines — with rigorous evaluation directly against known public leaderboard solutions, and a DPO-aligned redaction layer.

**What it proves in interviews (the whole point):**
- SFT + PEFT (LoRA/QLoRA) + DPO — the full fine-tuning stack, hands-on.
- Evaluation literacy (entity vs. token F1, per-type breakdown, class-imbalance handling, benchmarked against real published results).
- Engineering judgment (real-data handling, responsible-data-use decisions, choosing the right detection architecture).
- Safety/privacy + guardrails (ties to your jailbreak + FairSample work and the LLMOps gap).
- **A defensible, non-generic story**: this isn't a rehash of a well-known synthetic-PII benchmark — it's a specific, real, regulator-relevant problem (student privacy under FERPA) with a real dataset and a real public leaderboard to measure against.

---

## 0. Data-use decision (read this first — it supersedes the earlier synthetic-only plan)

This project uses **real, licensed data** for its backbone, not fully-synthetic data. That's a deliberate, documented decision — record it as such.

- **Primary dataset: PIILO** (The Learning Agency Lab, 2024) — ~22,000 real student essays from an open online course, annotated for 7 PII types (`NAME_STUDENT`, `EMAIL`, `USERNAME`, `ID_NUM`, `PHONE_NUM`, `URL_PERSONAL`, `STREET_ADDRESS`) in token-level BIO format. **Licensed CC BY 4.0** — reuse, redistribution, and building on it is explicitly permitted with attribution. This was released by its creators specifically to support building automated PII-redaction tools for educational data — i.e., this project is the dataset's intended use case, not a stretch of it.
- **Known issue: severe class imbalance.** Very few of the original ~6,800 training essays contain many positive PII spans. Fix this with **synthetic augmentation datasets built by the Kaggle community in the identical schema** (LLM-generated essays, same 7 entity types, same BIO format) — this is standard practice; the top public solutions on this exact task did the same.
- **Responsible-handling rules for this project (non-negotiable):**
  1. Never commit the raw dataset into the public repo. Download via Kaggle API / HF mirror at runtime; `.gitignore` the data directory.
  2. Never show a real student's real name/email/etc. as an illustrative example in the README, blog post, or demo. Use fictionalized or synthetic stand-ins for every public-facing example. Report only aggregate metrics from the real data.
  3. Give attribution to The Learning Agency Lab (CC BY 4.0 requirement) in the README and any write-up.
  4. Keep the eval set held out and untouched by any augmentation/training data — no leakage between the synthetic augmentation text and the real PIILO test essays.

**This replaces the earlier "synthetic PII only" decision.** Update `Prep_Status_and_Decisions.md` accordingly (done — see that file).

---

## 1. Scope: MVP vs. Full

- **MVP (weekend 1):** data prep (real PIILO + synthetic augmentation merge) + baselines (Presidio, GLiNER zero-shot) + fine-tuned **encoder** (token classification) + evaluation harness benchmarked against the known public leaderboard (F-beta).
- **Full (weekend 2):** add the **QLoRA generative extractor** + three/four-way comparison + **DPO-aligned redaction layer** + FastAPI serving + README/write-up.
- **v2 (later, optional):** extend to other real-world messy text (e.g., forum posts, open-source course-discussion boards) to test generalization beyond the essay format.

---

## 2. Domain framing: why Education / FERPA

- **FERPA** (Family Educational Rights and Privacy Act) is the U.S. regulation governing student-record privacy — the same functional role HIPAA plays for health data. It gives you a principled reason for *why* this problem matters, not just a dataset to fine-tune on.
- **Real production scenario to frame the whole project around:** institutions publishing student coursework, discussion posts, or open datasets for research need an automated layer that strips PII before release — exactly PIILO's stated purpose. Your project *is* that layer.
- **A genuinely differentiated interview story:** most PII portfolio projects use a generic synthetic benchmark (AI4Privacy, Presidio demos). This one is grounded in a real, well-known Kaggle competition with real public solutions to benchmark against — a rarer, more credible claim.

---

## 3. Architecture (three detection tracks + a redaction head)

```
                    ┌─────────────────────────────────────────────┐
   essay text ─────►│  DETECTION  (compare 4 systems)              │
                    │   1. Presidio            (rules+spaCy)       │  baseline
                    │   2. GLiNER              (zero-shot NER)     │  baseline
                    │   3. Encoder FT          (token classif.)    │  ★ you train
                    │   4. Generative QLoRA    (JSON extraction)   │  ★ you train
                    └───────────────┬───────────────────────────────┘
                                    │ detected spans
                    ┌───────────────▼───────────────────────────────┐
                    │  REDACTION  (generative rewrite)              │
                    │   SFT → DPO-aligned anonymizer                │  ★ you train
                    └───────────────┬───────────────────────────────┘
                                    │ masked/anonymized essay text
                    ┌───────────────▼───────────────────────────────┐
                    │  SERVE  FastAPI guardrail microservice        │
                    │  (+ optional tracing + eval-in-CI)            │
                    └─────────────────────────────────────────────┘
```

The comparison across systems + the benchmark-vs-leaderboard result is still your core differentiator — don't skip Phase 5.

---

## 4. Datasets (concrete list)

**Primary — real, licensed:**
- **PIILO** (`the-learning-agency-lab/pii-detection-removal-from-educational-data` on Kaggle; also mirrored on Hugging Face by various community members, e.g. `rbiswasfc/pii-datamix` bundles it with augmentation). CC BY 4.0. ~22,000 essays, 7 entity types, token-level BIO labels already provided.

**Synthetic augmentation (to fix class imbalance — pick 1–2, same schema):**
- **LLM Generated External Dataset for PII Data Detection** (Kaggle, `alejopaullier/pii-external-dataset`) — thousands of LLM-generated essays in the identical `document/tokens/trailing_whitespace/labels` BIO format, explicitly built to supplement PIILO's sparse positives.
- **`rbiswasfc/pii-datamix`** (Hugging Face) — a pre-assembled datamix combining several of these community augmentation sources; a fast way to get a balanced training set in one pull.
- **Presidio_Wheels / other Kaggle notebooks** — reference for how the community benchmarked Presidio directly on this task; useful for validating your own baseline numbers.

**Held-out eval:**
- A portion of the **real PIILO test/validation split**, kept untouched by any synthetic augmentation — this is what you report your final numbers against, and what you compare to the public leaderboard.

---

## 5. Model choices (unchanged from the general plan — still the right tools)

| Track | Model | Why |
|---|---|---|
| Encoder FT | **DeBERTa-v3-large** (matches what the 1st-place solution used) or ModernBERT-base for a lighter/faster comparison point | DeBERTa-v3-large lets you compare directly against the public 1st-place approach; ModernBERT gives you an efficiency/latency contrast to discuss. |
| Generative QLoRA | **Qwen2.5-7B-Instruct** or **Llama-3.1-8B-Instruct** (or 3B for cheaper) | Fits single-GPU QLoRA; strong instruction following for structured JSON span extraction. |
| Redaction (SFT→DPO) | Same base as generative (reuse) | One base, two behaviors; keeps compute down. |
| Zero-shot baseline | **GLiNER** | Schema-agnostic NER; good "no fine-tuning" reference point. |
| Rule/hybrid baseline | **Microsoft Presidio** | Industry-standard regex + spaCy; the community already benchmarked this on PIILO (~0.777 F-beta in one public notebook) — a ready-made number to beat or contextualize. |

---

## 6. Pipeline — phase by phase

### Phase 0 — Setup
- Repo skeleton (Section 9), `pyproject.toml`/`uv`, pinned deps.
- Core libs: `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `seqeval`, `gliner`, `presidio-analyzer presidio-anonymizer`, `spacy`, `fastapi uvicorn`, `evaluate`, `kaggle` (API access).
- Log to **MLflow** (reuse from your existing setup).
- Set up `.gitignore` for the data directory immediately — before you pull any real data.

### Phase 1 — Data prep
1. Pull PIILO via the Kaggle API (`kaggle competitions download -c pii-detection-removal-from-educational-data`). Confirm the token/label/trailing-whitespace structure loads correctly.
2. Pull 1–2 synthetic augmentation sets in the same schema. Merge into a combined training pool; **tag every row with a `source: real | synthetic` column** so you can always separate them later for analysis.
3. Hold out a clean slice of the **real** PIILO data (never touched by augmentation) as your final eval set.
4. Write the **span-alignment round-trip test** (text → tokens → BIO → back to spans) — the classic silent bug in every PII/NER project. Do this before any training.
5. Check the label distribution (before/after augmentation) and record the before/after positive-instance counts — this table is a great "here's the imbalance problem and how I fixed it" artifact for your write-up.

### Phase 2 — Baselines first
- Run **Presidio**, **GLiNER (zero-shot)** on your held-out real eval set. Record entity-level F-beta (match the competition's official metric so your numbers are directly comparable) and per-type F1.
- Note: a public Presidio-only baseline notebook on this exact task scored ~0.778 F-beta — a concrete number to beat, contextualize, or explain if you don't.

### Phase 3 — Encoder fine-tune (token classification)
- `AutoModelForTokenClassification` on DeBERTa-v3-large (or ModernBERT for the lighter comparison), HF `Trainer`.
- Train on the **real + synthetic combined pool**; evaluate only on the held-out real slice.
- Metric: entity-level F-beta via `seqeval` (match competition metric), plus per-type breakdown.
- Hyperparameters: lr `1e-5`–`2e-5` (large model), 3–5 epochs, batch 8–16 with grad-accum, weight decay `0.01`, linear warmup ~10%, early stop on val F-beta.
- **Ablation to run and report:** train on real-only vs. real+synthetic. This directly demonstrates you understand and solved the class-imbalance problem — a strong, specific result to discuss.

### Phase 4 — Generative QLoRA extractor
- Frame as instruction task: *"Extract all PII spans from this student essay; return JSON list of `{type, text, start, end}` using these 7 categories: ..."*
- QLoRA (4-bit NF4, paged optimizer) via TRL `SFTTrainer` + PEFT. Defaults: `r=16–32`, `alpha=2r`, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`, lr `2e-4` cosine + 3% warmup, 2–3 epochs, effective batch 16–64 via grad-accum.
- Track JSON-validity rate; constrain output format and report the delta.
- Convert to the same eval format as the encoder for apples-to-apples comparison.

### Phase 5 — Evaluation harness (your headline artifact)
- **Entity-level F-beta** matching the official competition metric — this is what makes your "vs. the public leaderboard" comparison legitimate.
- Per-entity-type precision/recall/F1 (some types, like `URL_PERSONAL` or `USERNAME`, are much rarer and harder — expect and report this).
- **Real-only vs. real+synthetic training ablation** (from Phase 3).
- Error analysis: hardest entity types, example failure patterns (fictionalized in any public write-up per Section 0 rules).
- For generative: JSON-validity %, latency, cost per 1k essays vs. the encoder.
- **Benchmark table**: your systems + Presidio + GLiNER + the public 1st-place solution's reported score, side by side.

### Phase 6 — Redaction layer + DPO
1. SFT a rewriter to replace detected spans with placeholders (`[NAME_STUDENT]`) or synthetic surrogates, preserving essay fluency/meaning.
2. Build DPO preference pairs: *chosen* = fully redacted, faithful, fluent; *rejected* = leaks PII, over-redacts, or is disfluent (generate by corrupting chosen outputs or high-temperature sampling + filtering).
3. DPO via TRL `DPOTrainer`: lr ~`5e-6`, `beta=0.1`, 1–2 epochs.
4. Eval the redactor on **leakage rate** (primary metric), over-redaction rate, and fluency (LLM-as-judge, noting judge-bias caveat). Report leakage before vs. after DPO.

### Phase 7 — Serve as a guardrail microservice
- FastAPI: `POST /detect`, `POST /redact`. Pydantic schemas, validation, error handling.
- Frame explicitly as a **FERPA-aligned redaction guardrail** for educational-data pipelines.
- Dockerize. Optional: Langfuse tracing + eval-in-CI (fails build if leakage regresses on a small held-out slice) — bridges into your production-hardened-service gap-filler.

### Phase 8 — README + write-up
`Problem (FERPA + real student-privacy need) → Data-use decision & responsible-handling steps → Architecture → Approach (4 systems) → Class-imbalance ablation → Results vs. public leaderboard → Redaction + DPO before/after → Trade-offs & limitations → How to run.` One short blog-style post on the data-imbalance fix or the real-vs-synthetic ablation is excellent interview material.

---

## 7. Compute & cost
- **Encoder FT (DeBERTa-v3-large):** single A10/L4/T4; ~1–3 hrs depending on data volume.
- **QLoRA 7–8B:** single A100 40/80GB; a few hours, roughly **$10–15** per run on rented compute (RunPod/Vast.ai/Lightning). DPO pass is smaller/cheaper.
- Budget **$30–60 total** with re-runs. Use a `--smoke` mode (tiny subset) to debug cheaply first.

---

## 8. Metrics you must be able to define aloud
- **Entity-level F-beta** (the competition's actual metric) and why it differs from plain F1 (recall-weighted — false negatives on real PII are worse than false positives).
- **The real-vs-synthetic-augmentation trade-off**: why sparse-positive real data alone underperforms, and why blending in synthetic data (matched schema) is a legitimate, standard fix rather than "cheating."
- **Leakage rate** for the redaction layer — the number a FERPA-compliance reviewer would actually care about.
- **JSON-validity rate** and **cost/latency per 1k essays** for the generative track.
- **Why this is real data, not synthetic** — be ready to explain the CC BY 4.0 license, the dataset's stated research purpose, and your responsible-handling steps. This will come up; treat it as a strength ("I made a deliberate, documented data-ethics decision") not something to downplay.

---

## 9. Repo structure
```
student-pii-guard/
├── README.md
├── pyproject.toml
├── Dockerfile
├── .gitignore                  # excludes all raw data
├── configs/
│   ├── encoder.yaml
│   ├── qlora_sft.yaml
│   └── dpo.yaml
├── data/                       # gitignored; populated via download scripts
├── scripts/
│   └── download_data.sh        # Kaggle API + HF pulls, run locally, never committed
├── src/
│   ├── data_prep/               # loaders, BIO round-trip test, real/synthetic merge, splits
│   ├── baselines/                # presidio, gliner
│   ├── train/                    # train_encoder.py, train_generative_qlora.py, train_dpo.py
│   ├── eval/                     # metrics.py, ablation.py, report.py, leaderboard_compare.py
│   └── serve/                    # app.py (FastAPI), schemas.py
├── notebooks/                   # exploration + result plots
├── results/                     # comparison tables, plots, error analysis (aggregated only — no raw examples)
└── tests/                       # span-alignment round-trip test, JSON-parse test
```

---

## 10. Interview talking points (map phases → claims)
- Section 0 → *"I made a deliberate data-ethics decision to use a real, purpose-licensed dataset rather than a generic synthetic one, and I documented exactly how I handled it responsibly."*
- Phase 1 → *"I diagnosed and fixed a real class-imbalance problem using schema-matched synthetic augmentation — a standard technique, and I ran the ablation to prove it worked."*
- Phase 2/3 → *"I baselined against Presidio and GLiNER, then fine-tuned both an encoder and a generative model, and I can tell you exactly when each is the right tool."*
- Phase 5 → *"My results are directly comparable to a known public leaderboard on this exact task, not just an internal benchmark I invented."*
- Phase 6 → *"I aligned the redactor with DPO and can quantify the leakage-rate improvement."*
- Phase 7 → *"It ships as a FERPA-aligned guardrail microservice."*

---

## 11. Pitfalls
- **Real PII handling** — never commit raw data or show real examples publicly. This is the one rule that matters most here.
- **Class imbalance** — don't train on the real data alone; you'll get a misleadingly weak (or overfit-to-majority-class) model. Use the augmentation.
- **Metric mismatch** — use the competition's actual F-beta definition, not a generic F1, if you want your leaderboard comparison to be valid.
- **Subword span misalignment** — the round-trip test catches this; write it first.
- **Leakage between augmentation and eval** — keep the held-out real eval slice completely separate from any synthetic data source.
- **Over-claiming novelty** — be precise in the write-up that the *comparison, the imbalance fix, and the DPO redaction layer* are your contribution, not "I invented PII detection."
- **DPO with weak preference pairs** — curate carefully; garbage pairs won't move the leakage-rate needle.

---

## 12. Suggested order of attack
1. Phase 0–1 (setup + data, including the real/synthetic merge and the round-trip test) — get this right first.
2. Phase 2 (baselines) — fast wins, sets the bar, matches known public numbers.
3. Phase 3 (encoder + imbalance ablation) — your first fully trained model + your headline "I fixed the imbalance" result.
4. Phase 5 (eval harness + leaderboard comparison) — build now, reuse for every subsequent track.
5. Phase 4 (generative QLoRA).
6. Phase 6 (redaction + DPO) — the alignment half of the fine-tuning gap; don't skip.
7. Phase 7–8 (serve + write-up).

Ship the MVP publicly (pin the repo, with data-handling notes prominent in the README) before starting the Full phase.
