"""Freeze the evaluation labels and splits -> configs/<EVAL_VERSION>.json

Run once, after label cleaning is final and BEFORE any system (E0...) is evaluated. The
manifest is committed; `tests/test_eval_freeze.py` fails if later code changes the labels or
the split membership. Changing them afterwards requires a new version (bump `EVAL_VERSION` in
`lawrag/data/res.py`, e.g. to eval_v3, then run this script) and rerunning every experiment.

Usage: python scripts/freeze_eval.py [--force]
"""

import argparse
import json
import re
import sys

from lawrag.config import SEED
from lawrag.data.res import EVAL_MANIFEST, EVAL_VERSION, eval_fingerprint, load_res, make_splits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = ap.parse_args()
    if EVAL_MANIFEST.exists() and not args.force:
        sys.exit(f"{EVAL_MANIFEST} already exists; labels are frozen. Use a new version instead of --force.")
    df = load_res()
    splits = make_splits(df)
    if "covered" not in splits:
        sys.exit("Corpus not found: covered splits cannot be frozen. Unzip Dataset.zip into data/raw/.")
    manifest = {"version": EVAL_VERSION, "seed": SEED, **eval_fingerprint(df, splits)}
    text = json.dumps(manifest, ensure_ascii=False, indent=1)
    text = re.sub(r"\[\s*([\d,\s]+?)\s*\]", lambda m: "[" + ", ".join(m.group(1).split(",")).replace("\n", "").replace("  ", "").strip() + "]", text)
    EVAL_MANIFEST.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {EVAL_MANIFEST}: " + ", ".join(f"{k}={len(v)}" for k, v in manifest["splits"].items()))
