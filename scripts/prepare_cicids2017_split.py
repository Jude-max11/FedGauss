#!/usr/bin/env python
"""Duplicate-group-disjoint re-split of CICIDS2017.

The released CICIDS2017 CSV variant has no flow identifiers (no Flow ID, Source/
Destination IP, or Timestamp columns), so flow-disjointness cannot be enforced on
the five-tuple. This script uses the finest available proxy: rows with an
identical full feature vector form a duplicate group, and the re-split assigns
whole groups to one side (stratified greedy allocation, fixed seed).

Standard-split overlap being removed: 13.4% of test rows have an exact
training-side feature duplicate (28.6% among attack rows).

Usage:
    python scripts/prepare_cicids2017_split.py            # write fd CSVs (or verify)
    python scripts/prepare_cicids2017_split.py --verify-only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def feature_hash(frame: pd.DataFrame, features: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(frame[features].fillna(-9e99), index=False)


def build_split(train_csv: Path, test_csv: Path, seed: int, test_size: float):
    tr = pd.read_csv(train_csv)
    te = pd.read_csv(test_csv)
    both = pd.concat([tr, te], ignore_index=True)
    features = [c for c in both.columns if c != "Label"]
    both["gid"] = feature_hash(both, features).values

    grouped = both.groupby("gid", sort=False)
    info = pd.DataFrame({"label": grouped["Label"].first(), "size": grouped.size()})

    rng = np.random.default_rng(seed)
    test_gids: set = set()
    achieved = {}
    for label, count in both["Label"].value_counts().items():
        target = test_size * count
        groups = info[info["label"] == label]
        gids = groups.index.to_numpy().copy()
        rng.shuffle(gids)
        filled = 0
        for gid in gids:
            if filled >= target:
                break
            test_gids.add(gid)
            filled += int(groups.loc[gid, "size"])
        achieved[label] = (filled, count, filled / count)

    mask = both["gid"].isin(test_gids)
    return both, features, mask, achieved


def verify_disjoint(both: pd.DataFrame, features: list[str], mask: pd.Series) -> int:
    train_hashes = set(feature_hash(both[~mask], features))
    test_hashes = feature_hash(both[mask], features)
    return int(test_hashes.isin(train_hashes).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=ROOT / "data/CICIDS2017_train.csv")
    ap.add_argument("--test", type=Path, default=ROOT / "data/CICIDS2017_test.csv")
    ap.add_argument("--out-train", type=Path, default=ROOT / "data/CICIDS2017_train_fd.csv")
    ap.add_argument("--out-test", type=Path, default=ROOT / "data/CICIDS2017_test_fd.csv")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--verify-only", action="store_true",
                    help="rebuild in memory and compare against the existing fd CSVs")
    args = ap.parse_args()

    both, features, mask, achieved = build_split(args.train, args.test, args.seed, args.test_size)
    for label, (filled, count, frac) in achieved.items():
        assert abs(frac - args.test_size) < 1e-4, f"{label}: test fraction {frac}"
    cross = verify_disjoint(both, features, mask)
    assert cross == 0, f"{cross} cross-side duplicate rows remain"

    test_fd = both[mask].drop(columns="gid")
    train_fd = both[~mask].drop(columns="gid")
    print(f"fd train {len(train_fd)} rows, fd test {len(test_fd)} rows")
    for label, (filled, count, frac) in achieved.items():
        print(f"  {label}: test {filled}/{count} = {frac:.4f}")
    print(f"  cross-side duplicate rows: {cross}")

    if args.verify_only:
        for out, rebuilt in ((args.out_train, train_fd), (args.out_test, test_fd)):
            existing = pd.read_csv(out)
            assert existing.equals(rebuilt.reset_index(drop=True)), f"{out} not reproduced"
            print(f"  verified identical to existing {out.name}")
        return

    train_fd.to_csv(args.out_train, index=False)
    test_fd.to_csv(args.out_test, index=False)
    print(f"written {args.out_train} / {args.out_test}")


if __name__ == "__main__":
    main()
