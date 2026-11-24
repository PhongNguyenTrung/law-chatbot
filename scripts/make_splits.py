"""Create fixed evaluation splits of the RES dataset -> data/processed/res_<split>.csv

* dev (100) / test (200): disjoint random splits, seed 42.
* covered      : questions whose cited document is verifiably in the corpus, minus `test`
                 (retrieval tuning set).
* covered_test : covered questions that are in `test` (frozen, final report only).

This is the only script that writes the split files; `scripts/eda.py` only reads them.

Usage: python scripts/make_splits.py [--n-dev 100] [--n-test 200]
"""

import argparse

from lawrag.data.res import save_splits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=200)
    args = ap.parse_args()
    for name, path in save_splits(n_dev=args.n_dev, n_test=args.n_test).items():
        print(f"{name}: {path}")
