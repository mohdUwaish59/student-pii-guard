"""
Phase 3 — DeBERTa-v3-large encoder fine-tune for PIILO token classification.

Imported by notebooks/phase3_encoder_colab.ipynb; can also run as a script.
Colab constraints (CLAUDE.md §5):
  --checkpoint-dir : all checkpoints written here (must be Drive-backed)
  --smoke          : 64 train / 16 val, max_steps=5 — full pipeline in <1 min
  --resume         : resume from latest checkpoint after a disconnect
  --real-only      : train on real PIILO only (ablation arm, no synthetic)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data_prep.loaders import load_json, load_synthetic_csv
from src.data_prep.merge import tag_source
from src.data_prep.splits import create_splits
from src.eval.metrics import compute_fbeta, compute_per_type, save_results

PIILO_TRAIN = ROOT / "data" / "raw" / "piilo" / "train.json"
SYNTH_CSV   = ROOT / "data" / "raw" / "synthetic" / "pii_dataset.csv"
ID_NUM_JSON = ROOT / "data" / "raw" / "synthetic" / "id_num_synthetic.json"
MANIFEST    = ROOT / "data" / "splits_manifest.json"


# ---------------------------------------------------------------------------
# Tokenisation + label alignment
# ---------------------------------------------------------------------------

def _build_hf_dataset(
    records: list[dict],
    tokenizer,
    label2id: dict,
    max_length: int,
) -> Dataset:
    """Tokenise PIILO records and align BIO labels to subword tokens.

    First subword of each whitespace token → its BIO label.
    Continuation subwords and special tokens → -100 (ignored by loss).
    """
    tokenized = tokenizer(
        [r["tokens"] for r in records],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    aligned_labels = []
    for i, rec in enumerate(records):
        word_ids = tokenized.word_ids(batch_index=i)
        row, prev = [], None
        for wid in word_ids:
            if wid is None:
                row.append(-100)                         # [CLS] / [SEP]
            elif wid != prev:
                row.append(label2id[rec["labels"][wid]]) # first subword
            else:
                row.append(-100)                         # continuation
            prev = wid
        aligned_labels.append(row)

    tokenized["labels"] = aligned_labels
    return Dataset.from_dict(tokenized)


# ---------------------------------------------------------------------------
# Metrics callback
# ---------------------------------------------------------------------------

def _make_compute_metrics(id2label: dict):
    def compute_metrics(eval_pred):
        logits, label_ids = eval_pred
        predictions = logits.argmax(-1)
        pred_seqs, gold_seqs = [], []
        for pred_row, gold_row in zip(predictions, label_ids):
            p, g = [], []
            for pi, gi in zip(pred_row, gold_row):
                if gi == -100:
                    continue
                p.append(id2label[pi])
                g.append(id2label[gi])
            pred_seqs.append(p)
            gold_seqs.append(g)
        m = compute_fbeta(pred_seqs, gold_seqs)
        return {"f_beta": m["f_beta"], "precision": m["precision"], "recall": m["recall"]}
    return compute_metrics


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_splits(real_only: bool, smoke: bool):
    real = load_json(PIILO_TRAIN)
    tag_source(real, "real")

    if real_only:
        synth    = []
        manifest = None   # don't overwrite the combined-split manifest
    else:
        synth = load_synthetic_csv(SYNTH_CSV) + load_json(ID_NUM_JSON)
        tag_source(synth, "synthetic")
        manifest = MANIFEST

    splits = create_splits(
        real=real,
        synthetic=synth,
        eval_fraction=0.10,
        val_fraction=0.10,
        seed=42,
        manifest_path=manifest,
    )

    train_recs = splits["train"]
    val_recs   = splits["val"]
    eval_recs  = splits["eval_real"]

    if smoke:
        train_recs = train_recs[:64]
        val_recs   = val_recs[:16]
        eval_recs  = eval_recs[:16]

    return train_recs, val_recs, eval_recs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",         default=str(ROOT / "configs" / "encoder.yaml"))
    ap.add_argument("--checkpoint-dir", required=True,
                    help="Drive-backed directory for checkpoints")
    ap.add_argument("--smoke",          action="store_true",
                    help="64 train / 16 val, max_steps=5 — sanity-check only")
    ap.add_argument("--resume",         action="store_true",
                    help="Resume from latest checkpoint in --checkpoint-dir")
    ap.add_argument("--real-only",      action="store_true",
                    help="Train on real PIILO only (ablation arm)")
    ap.add_argument("--results-dir",    default=str(ROOT / "results"))
    ap.add_argument("--mlflow-uri",     default=None,
                    help="MLflow tracking URI (default: MLFLOW_TRACKING_URI env or mlruns/)")
    args = ap.parse_args()

    cfg  = yaml.safe_load(Path(args.config).read_text())
    tcfg = cfg["training"]

    if args.mlflow_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "pii-encoder-ft")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    # Label maps — authoritative source: configs/label_map.yaml
    lmap     = yaml.safe_load((ROOT / "configs" / "label_map.yaml").read_text())
    id2label = {int(k): v for k, v in lmap["id2label"].items()}
    label2id = lmap["label2id"]
    num_labels = lmap["num_labels"]

    run_tag  = "real_only" if args.real_only else "real+synth"
    run_name = f"encoder_{run_tag}{'_smoke' if args.smoke else ''}"
    print(f"\n=== {run_name} ===")

    # Data
    print("Loading data ...")
    train_recs, val_recs, eval_recs = _load_splits(args.real_only, args.smoke)
    print(f"  train={len(train_recs)}  val={len(val_recs)}  eval={len(eval_recs)}")

    # Tokeniser + datasets
    model_name = cfg["model_name"]
    max_length = cfg.get("max_length", 512)
    print(f"Loading tokeniser: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = _build_hf_dataset(train_recs, tokenizer, label2id, max_length)
    val_ds   = _build_hf_dataset(val_recs,   tokenizer, label2id, max_length)
    eval_ds  = _build_hf_dataset(eval_recs,  tokenizer, label2id, max_length)

    # Model
    print(f"Loading model: {model_name}")
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # TrainingArguments — eval_strategy == save_strategy required for load_best_model_at_end
    ckpt_dir   = Path(args.checkpoint_dir) / run_name
    eval_strat = tcfg.get("eval_strategy", "steps")
    extra      = {"max_steps": 5} if args.smoke else {}

    train_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=tcfg["learning_rate"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        weight_decay=tcfg["weight_decay"],
        warmup_ratio=tcfg["warmup_ratio"],
        eval_strategy=eval_strat,
        eval_steps=tcfg["eval_steps"],
        save_strategy=eval_strat,
        save_steps=tcfg["eval_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="f_beta",
        greater_is_better=True,
        fp16=cfg.get("fp16", True),
        dataloader_num_workers=cfg.get("dataloader_num_workers", 0),
        report_to="mlflow",
        run_name=run_name,
        **extra,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_make_compute_metrics(id2label),
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=tcfg.get("early_stopping_patience", 3)
        )],
    )

    resume_ckpt = str(ckpt_dir) if (args.resume and ckpt_dir.exists()) else None
    trainer.train(resume_from_checkpoint=resume_ckpt)

    if args.smoke:
        print("\n[smoke] Pipeline OK. Re-run without --smoke for a real training run.")
        return

    # Eval on held-out real eval set
    print("\nEvaluating on held-out real eval set ...")
    pred_out  = trainer.predict(eval_ds)
    logits    = pred_out.predictions
    label_ids = pred_out.label_ids

    pred_seqs, gold_seqs = [], []
    for pred_row, gold_row in zip(logits.argmax(-1), label_ids):
        p, g = [], []
        for pi, gi in zip(pred_row, gold_row):
            if gi == -100:
                continue
            p.append(id2label[pi])
            g.append(id2label[gi])
        pred_seqs.append(p)
        gold_seqs.append(g)

    overall  = compute_fbeta(pred_seqs, gold_seqs)
    per_type = compute_per_type(pred_seqs, gold_seqs)

    system_name = f"deberta_v3_large_{run_tag}"
    save_results(system_name, len(eval_recs), overall, per_type, args.results_dir)

    print(f"\n[{system_name}]  n={len(eval_recs)}"
          f"  F5={overall['f_beta']:.4f}  P={overall['precision']:.4f}  R={overall['recall']:.4f}")
    for etype, m in sorted(per_type.items()):
        print(f"  {etype:<20}  F5={m['f_beta']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")


if __name__ == "__main__":
    main()
