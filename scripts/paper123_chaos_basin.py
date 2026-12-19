#!/usr/bin/env python3
"""With the partition of C7, C5a or C5b fixed, how many random starting states reach the chaotic state?
(paper123, Sec. V), 2026-12-14.

For one case and one (eps, eps K), sample s draws the cluster centroids uniformly (x in [-2, 2], y in [-0.6, 1.4], as
in the first survey of the reduced system, supplementary Sec. S4 A) from PCG64 seeded with (case number, s); the
reduced system of the fixed partition is then run and classified exactly as in scripts/paper123_chaos_map.py (transient
2000, measurement 5000 time units). One job = --n samples starting at --first.

  python3 scripts/paper123_chaos_basin.py --case C7 --eps 0.25 --q -0.99 --first 0 --n 25
      -> analysis/paper123_chaos_basin/<case>_e<eps>_q<q>_s<first>.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper123_chaos_map as cm  # noqa: E402

OUT = cm.ROOT / "analysis/paper123_chaos_basin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(cm.CASES), required=True)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    a.transient, a.length = 2000., 5000.
    part, _, _, _ = cm.start(a.case)
    m = part.m
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
    rows = []
    for s in range(a.first, a.first + a.n):
        rng = np.random.default_rng([list(cm.CASES).index(a.case), s])
        v = np.r_[rng.uniform(-2, 2, m), rng.uniform(-.6, 1.4, m)]
        _, r = cm.one(part, v, a.q, a.eps, a, opt)
        rows.append(dict(r, sample=s))
        print(a.case, a.eps, a.q, s, r["cls"], round(r["lyap"], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.case}_e{a.eps:g}_q{a.q:g}_s{a.first}.json").write_text(json.dumps(dict(
        case=a.case, eps=a.eps, q=a.q, sizes=part.sizes.tolist(), first=a.first, n=a.n, rows=rows)))


if __name__ == "__main__":
    main()
