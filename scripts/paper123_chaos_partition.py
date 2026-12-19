#!/usr/bin/env python3
"""Does the chaos of C7, C5a and C5b survive when one element is moved between clusters? (paper123, Sec. V), 2026-12-14.

For an example (scripts/paper123_chaos_map.py: C7, C5a, C5b) and a move "i>j" (one element from cluster i to cluster j,
clusters numbered as in the saved state of the example; moves that would empty a cluster are not allowed), the reduced
system of the new partition is started from the saved centroids of the example at every eps K of
centre + step * k, |k| <= half-width / step, at the eps of the example, and classified as in paper123_chaos_map.py
(transient 2000, measurement 5000). --move none gives the example's own partition on the same grid.

  python3 scripts/paper123_chaos_partition.py --case C7 --move 0>1
      -> analysis/paper123_chaos_partition/<case>_m<i>to<j>.json
  python3 scripts/paper123_chaos_partition.py --list     (all allowed moves of the three examples)
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper123_chaos_map as cm  # noqa: E402
from eps_three_cluster import Partition  # noqa: E402

OUT = cm.ROOT / "analysis/paper123_chaos_partition"


def moves(case):
    part, _, _, _ = cm.start(case)
    s = part.sizes
    return [f"{i}>{j}" for i in range(len(s)) for j in range(len(s)) if i != j and s[i] > 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(cm.CASES))
    ap.add_argument("--move", default="none")
    ap.add_argument("--half-width", type=float, default=.06)
    ap.add_argument("--step", type=float, default=.003)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for c in cm.CASES:
            for mv in ["none"] + moves(c):
                print(c, mv)
        return
    a.transient, a.length = 2000., 5000.
    part, v0, centre, e = cm.start(a.case)
    sizes = part.sizes.copy()
    if a.move != "none":
        i, j = map(int, a.move.split(">"))
        assert sizes[i] > 1
        sizes[i] -= 1
        sizes[j] += 1
    part = Partition(sizes)
    n = int(round(a.half_width / a.step))
    qs = centre + a.step * np.arange(n, -n - 1, -1)
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
    rows = [cm.one(part, v0, q, e, a, opt)[1] for q in qs]
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.case}_m{a.move.replace('>', 'to')}"
    (OUT / f"{name}.json").write_text(json.dumps(dict(case=a.case, move=a.move, sizes=sizes.tolist(), eps=e,
                                                      step=a.step, rows=rows)))
    ch = [r["q"] for r in rows if r["cls"] == "chaotic_stable"]
    print(name, sizes.tolist(), "chaotic_stable", len(ch), (min(ch), max(ch)) if ch else None, flush=True)


if __name__ == "__main__":
    main()
