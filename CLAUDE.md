
Claude · MD
# CLAUDE.md
 
This file is read automatically by Claude Code at the start of every session in this repo. Follow it strictly — especially Section 1, which is non-negotiable regardless of what any other instruction in a session implies.
 
## 0. What this project is
 
A FERPA-aligned student-PII detection + redaction system. Fine-tune an encoder (DeBERTa-v3-large, token classification) and a generative LLM (QLoRA) to detect PII in real student essays, compare against baselines (Presidio, GLiNER), fix a known class-imbalance problem with synthetic augmentation, benchmark against a public Kaggle leaderboard, then build a DPO-aligned redaction layer and serve it as a guardrail microservice.
 
**Full spec:** `docs/PII_Detection_Redaction_Project_Spec.md`. Read it before starting any phase you haven't already scaffolded. This CLAUDE.md is the operating manual, not a replacement for it — if the two ever conflict, the spec wins on *what* to build; this file wins on *how to behave* while building it.
 
---
 
## 1. Non-negotiable data-handling rules
 
This project trains on **real student data** (PIILO, CC BY 4.0). That makes these rules absolute, not stylistic preferences:
 
- **Never commit raw data to the repo.** `data/` is gitignored. Data is pulled at runtime via `scripts/download_data.sh` (Kaggle API) — never hardcode dataset content into source files, notebooks, or committed outputs.
- **Never write a real student's real name/email/address/etc. into any file meant to be read by a human** — README, docstrings, commit messages, error messages, printed examples, plots with example text overlaid. If you need an example, invent a clearly fictional one (e.g., "Jamie Rivera," "jamie.example@test.com") and label it as fictional.
- **Never print raw real examples to stdout in a way that could get pasted into a shared chat, issue, or PR description.** Aggregate metrics only when reporting results back to the user.
- **Keep the held-out real eval split untouched by synthetic augmentation, always.** If you're ever about to merge or resplit data, check `configs/label_map.yaml`/split manifests first and stop if it would touch the eval set.
- **Attribution:** any README or write-up must credit The Learning Agency Lab for PIILO (CC BY 4.0 requirement).
If a task seems to require violating any of the above, stop and flag it instead of proceeding.
 
---
 
## 2. Work one phase at a time
 
The spec defines Phases 0–8. **Do not start a phase the user hasn't explicitly asked for**, even if it seems like the natural next step. Don't pre-build later-phase scaffolding (e.g., don't write the DPO training script while still on Phase 1) — it creates untested, unreviewed code the user hasn't seen and can't yet defend in an interview, which defeats the point of this project.
 
At the start of a session, check `docs/Prep_Status_and_Decisions.md` (if present in the repo) or ask the user which phase is active before doing anything.
 
When a phase is done: summarize what was built, what was tested, and what the user should verify manually before moving on. Don't declare a phase complete without at least one passing test or a manual sanity check the user can point to.
 
---
 
## 3. Repo structure (target — build incrementally, don't scaffold it all at once)
 
```
student-pii-guard/
├── README.md
├── pyproject.toml
├── Dockerfile
├── .gitignore                  # excludes all raw data — set this up in Phase 0, first, before anything else
├── docs/
│   ├── PII_Detection_Redaction_Project_Spec.md
│   └── Prep_Status_and_Decisions.md
├── configs/
│   ├── encoder.yaml
│   ├── qlora_sft.yaml
│   └── dpo.yaml
├── data/                       # gitignored; populated via download scripts only
├── scripts/
│   └── download_data.sh        # Kaggle API + HF pulls
├── notebooks/
│   ├── phase3_encoder_colab.ipynb     # Colab-ready: Drive mount, checkpointing baked in
│   ├── phase4_qlora_sft_colab.ipynb   # Colab-ready
│   └── phase6_dpo_colab.ipynb         # Colab-ready
├── src/
│   ├── data_prep/               # loaders, BIO round-trip test, real/synthetic merge, splits
│   ├── baselines/                 # presidio, gliner
│   ├── train/                     # train_encoder.py, train_generative_qlora.py, train_dpo.py — shared logic imported by the notebooks above
│   ├── eval/                       # metrics.py, ablation.py, report.py, leaderboard_compare.py
│   └── serve/                      # app.py (FastAPI), schemas.py
├── results/                      # comparison tables, plots, error analysis — aggregated only
└── tests/                        # span-alignment round-trip test, JSON-parse test
```
 
---
 
## 4. Stack & conventions
 
- **Python** package/dependency management via `pyproject.toml` + `uv` (or pip with `--break-system-packages` if in a sandboxed container).
- **Core libs:** `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `seqeval`, `gliner`, `presidio-analyzer`, `presidio-anonymizer`, `spacy`, `fastapi`, `uvicorn`, `evaluate`, `kaggle`.
- **Experiment tracking:** MLflow. Every training run (baseline eval, encoder FT, QLoRA SFT, DPO) should log params + metrics, not just print to console.
- **Testing:** `pytest`. The BIO span-alignment round-trip test is required before any model touches the data — write it in Phase 1, not later.
- **Config over hardcoding:** hyperparameters live in `configs/*.yaml`, not hardcoded in training scripts, so runs are reproducible and diffable.
- **Metric consistency:** use entity-level F-beta matching the original Kaggle competition's definition wherever comparing to the public leaderboard — don't silently substitute plain F1 and call it comparable.
---
 
## 5. Compute environment: Google Colab (free tier) — read before writing any training code
 
Training happens on **Colab free tier**. This is a real constraint, not a footnote — design every training script around it from the start, not as an afterthought.
 
**What free Colab actually gives you:**
- Typically a **T4 GPU (16GB VRAM)**, inconsistently allocated; occasionally better, sometimes none available at all during high-demand periods.
- **No guaranteed session length.** Disconnects can happen from inactivity or after a max session duration (often well under 12 hours). Assume any session can die without warning.
- Runtime disk is **ephemeral** — anything not saved to Drive is lost on disconnect.
**Rules that follow from this, apply to every training script:**
1. **Mount Google Drive and checkpoint there, not to local runtime disk.** Every training script must accept a `--checkpoint-dir` pointing at a mounted Drive path.
2. **Checkpoint frequently** (e.g., every N steps, not just at epoch end) and **always support `resume_from_checkpoint`.** A disconnect should cost minutes of lost progress, not hours.
3. **Every training script needs a `--smoke` mode** (tiny subset, a few dozen examples) to validate the full pipeline end-to-end in under a minute before committing GPU time to a real run. Never debug a pipeline bug during a multi-hour run.
4. **Phase 3 (DeBERTa-v3-large encoder):** fits comfortably in 16GB. No special handling needed beyond checkpointing.
5. **Phase 4 (QLoRA generative) + Phase 6 (DPO):** tighter fit at 7-8B even with 4-bit QLoRA. Default to **small batch size + gradient accumulation** to stay within 16GB. Build configs with a `model_size: 7b | 3b` switch — if disconnects or OOMs become a recurring blocker, fall back to a **3B model** (e.g., Qwen2.5-3B-Instruct) rather than fighting the 7B fit. Note this trade-off explicitly in the write-up if it happens — a documented resource-constrained decision is a legitimate engineering story, not something to hide.
6. **Log to MLflow with a remote/Drive-backed tracking URI**, not local-only, so run history survives a disconnect.
7. Prefer notebook-based entry points for the training phases (see repo structure above) with the actual training logic imported from `src/train/` — keeps Colab cells thin and testable logic outside the notebook.
---
 
## 6. Things to avoid
 
- **Scope creep beyond the spec.** No extra config options, no premature abstractions, no "while I'm here" refactors that aren't asked for. If something in the spec seems wrong or outdated, flag it to the user rather than silently deviating.
- **Skipping baselines.** Phase 2 (Presidio, GLiNER) must run and produce numbers before Phase 3 fine-tuning starts — the whole project's value is the comparison, not just a trained model.
- **Training on the eval split.** Double-check split logic every time data is touched.
- **Silent metric changes.** If you change how a metric is computed, say so explicitly and note it breaks comparability with earlier runs.
- **Declaring things done without evidence.** "Should work" is not "verified" — run it, show the output/test result.
- **Writing a training script assuming unlimited session time or local disk persistence.** Every Phase 3/4/6 script must satisfy Section 5 before it's considered done.
---
 
## 7. When in doubt
 
Default to: read the spec section for the current phase → confirm the data-handling rules aren't at risk → confirm the Colab constraints (checkpointing, smoke mode) are handled for any training code → do the smallest correct version of the task → report back with what was built, what was tested, and what's next. Ask the user before making any decision that would be expensive to reverse (e.g., committing to 7B vs. 3B for the QLoRA track, or restructuring the eval split).
 