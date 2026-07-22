"""
Run Phase 2 baselines (Presidio + GLiNER) on the held-out real eval split.

Usage:
    python scripts/run_baselines.py [--presidio] [--gliner] [--eval-n N]

    --presidio      run Presidio baseline (default: both)
    --gliner        run GLiNER baseline   (default: both)
    --eval-n N      only use first N eval docs (smoke-test, default: all)
    --results-dir   where to write JSON results (default: results/)
    --manifest      path to existing split manifest; skip re-splitting if present
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_prep.loaders import load_json, load_synthetic_csv
from src.data_prep.merge import tag_source
from src.data_prep.splits import create_splits

MANIFEST = ROOT / "data" / "splits_manifest.json"
PIILO_TRAIN = ROOT / "data" / "raw" / "piilo" / "train.json"
SYNTH_CSV   = ROOT / "data" / "raw" / "synthetic" / "pii_dataset.csv"
ID_NUM_JSON = ROOT / "data" / "raw" / "synthetic" / "id_num_synthetic.json"


def load_eval_split(manifest_path: Path) -> list[dict]:
    """
    Load or create the eval split. Always returns real-data-only eval records.
    Writes a manifest on first call so the split is reproducible.
    """
    if manifest_path.exists():
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_ids = set(str(i) for i in manifest["eval_real_ids"])
        real = load_json(PIILO_TRAIN)
        eval_records = [r for r in real if str(r["document"]) in eval_ids]
        print(f"Loaded eval split from manifest: {len(eval_records)} real docs")
        return eval_records

    # First run — create splits and save manifest
    print("No manifest found — creating splits ...")
    real  = load_json(PIILO_TRAIN)
    synth = load_synthetic_csv(SYNTH_CSV)
    synth += load_json(ID_NUM_JSON)
    tag_source(real, "real")
    tag_source(synth, "synthetic")

    splits = create_splits(
        real=real,
        synthetic=synth,
        eval_fraction=0.10,
        val_fraction=0.10,
        seed=42,
        manifest_path=manifest_path,
    )
    eval_records = splits["eval_real"]
    print(f"Created splits — eval_real: {len(eval_records)}  "
          f"train: {len(splits['train'])}  val: {len(splits['val'])}")
    print(f"Manifest saved to {manifest_path}")
    return eval_records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--presidio",    action="store_true")
    p.add_argument("--gliner",      action="store_true")
    p.add_argument("--eval-n",      type=int, default=None,
                   help="Use only first N eval docs (smoke test)")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--manifest",    default=str(MANIFEST))
    args = p.parse_args()

    run_all = not args.presidio and not args.gliner
    run_presidio = args.presidio or run_all
    run_gliner   = args.gliner   or run_all

    eval_records = load_eval_split(Path(args.manifest))
    if args.eval_n:
        eval_records = eval_records[: args.eval_n]
        print(f"Smoke-test mode: using {len(eval_records)} eval docs")

    if run_presidio:
        print("\n=== Presidio baseline ===")
        from src.baselines.presidio_baseline import evaluate as presidio_eval
        presidio_eval(eval_records, results_dir=args.results_dir)

    if run_gliner:
        print("\n=== GLiNER baseline ===")
        from src.baselines.gliner_baseline import evaluate as gliner_eval
        gliner_eval(eval_records, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
