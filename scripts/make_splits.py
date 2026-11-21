"""Create fixed dev/test splits of the RES dataset -> data/processed/res_{dev,test}.csv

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
