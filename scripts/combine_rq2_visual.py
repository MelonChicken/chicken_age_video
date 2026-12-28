#!/usr/bin/env python3
"""Combine per-video RQ2 visual feature caches into one aligned npz.

Output: analysis/rq2_visual_features.npz with E3, E4, E5 [N,5,512] and
E6 [N,4,512] float16, aligned to analysis/rq2_anchors.parquet row order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=Path, default=ROOT / "analysis" / "rq2_anchors.parquet")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "analysis" / "rq2_visual_cache")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis" / "rq2_visual_features.npz")
    args = parser.parse_args()

    anchors = pd.read_parquet(args.anchors)
    n = len(anchors)
    E3 = np.zeros((n, 5, 512), dtype=np.float16)
    E4 = np.zeros((n, 5, 512), dtype=np.float16)
    E5 = np.zeros((n, 5, 512), dtype=np.float16)
    E6 = np.zeros((n, 4, 512), dtype=np.float16)
    covered = np.zeros(n, dtype=bool)
    stems = sorted(anchors["stem"].unique())
    for stem in stems:
        p = args.cache_dir / f"{stem}.npz"
        if not p.exists():
            raise SystemExit(f"Missing cache: {p}")
        z = np.load(p)
        rows = z["anchor_row"].astype(int)
        E3[rows] = z["E3"]
        E4[rows] = z["E4"]
        E5[rows] = z["E5"]
        E6[rows] = z["E6"]
        covered[rows] = True
        print("combined", stem, len(rows), flush=True)
    if not covered.all():
        raise SystemExit(f"Uncovered anchors: {(~covered).sum()}")
    # nonzero sanity: features should not be all zero
    for name, arr in [("E3", E3), ("E4", E4), ("E5", E5), ("E6", E6)]:
        mean_abs = float(np.abs(arr.astype(np.float32)).mean())
        if mean_abs == 0:
            raise SystemExit(f"{name} is all zero")
        print(name, arr.shape, "mean_abs", mean_abs)
    np.savez(args.out, E3=E3, E4=E4, E5=E5, E6=E6)
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
