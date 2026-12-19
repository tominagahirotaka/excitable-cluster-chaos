#!/usr/bin/env python3
"""Follow the chaotic states C7, C5a and C5b through the (eps, eps K) plane with the partition fixed (paper123, Sec. V),
2026-12-15.

paper123_chaos_map.py started every grid point from the saved state of the example; away from the example's eps most
runs merged, so that map shows reachability from one state rather than the extent of the chaos. Here the chaotic state
is continued instead. Starting at the example's (eps_0, eps K_0) from its saved centroids, eps is stepped by --deps in
one direction (--dir +1 or -1). At each eps the state carried from the previous eps is run at the centre q_c of the
window; from there eps K is stepped up to q_c + --half and down to q_c - --half (step --dq), each run starting from the
final state of the previous one. Every run: transient --transient, then --length time units, classified as in
paper123_chaos_map.one (merged / periodic / chaotic_stable / chaotic_unstable / other). The next centre is the middle
of the chaotic_stable values of eps K (unchanged if none), and the state carried on is the final state at the eps K
closest to that centre that is chaotic_stable (else the centre run). The walk stops after --misses consecutive eps
without chaotic_stable or at --steps.

  python3 scripts/paper123_chaos_track.py --case C7 --dir 1
      -> analysis/paper123_chaos_track/<case>_d<+1|-1>.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper123_chaos_map as cm  # noqa: E402

OUT = cm.ROOT / "analysis/paper123_chaos_track"
START = {"C7": -0.99, "C5a": -1.20, "C5b": -0.804}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(cm.CASES), required=True)
    ap.add_argument("--dir", type=int, choices=[1, -1], required=True)
    ap.add_argument("--deps", type=float, default=.002)
    ap.add_argument("--dq", type=float, default=.002)
    ap.add_argument("--half", type=float, default=.02)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--misses", type=int, default=2)
    ap.add_argument("--transient", type=float, default=500.)
    ap.add_argument("--length", type=float, default=2000.)
    a = ap.parse_args()
    part, v, _, e0 = cm.start(a.case)
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
    qc = START[a.case]
    cols, miss = [], 0
    for k in range(a.steps + 1):
        e = round(e0 + a.dir * k * a.deps, 6)
        vc, rc = cm.one(part, v, qc, e, a, opt)
        rows = [dict(rc, branch="centre")]
        states = {round(qc, 6): vc}
        n = int(round(a.half / a.dq))
        for sgn in (1, -1):
            w = vc
            for j in range(1, n + 1):
                q = round(qc + sgn * j * a.dq, 6)
                w, r = cm.one(part, w, q, e, a, opt)
                rows.append(dict(r, branch="up" if sgn > 0 else "down"))
                states[q] = w
        ch = sorted(r["q"] for r in rows if r["cls"] == "chaotic_stable")
        cols.append(dict(eps=e, centre=qc, rows=rows, chaotic_stable=ch))
        print(a.case, e, "centre", round(qc, 4), "chaotic_stable", len(ch), (ch[0], ch[-1]) if ch else None, flush=True)
        if ch:
            miss = 0
            qmid = (ch[0] + ch[-1]) / 2
            qbest = min(ch, key=lambda q: abs(q - qmid))
            v, qc = states[round(qbest, 6)], round(qbest, 6)
        else:
            miss += 1
            v = vc
            if miss >= a.misses:
                break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.case}_d{a.dir:+d}.json").write_text(json.dumps(dict(case=a.case, dir=a.dir, eps0=e0, deps=a.deps,
                                                                      dq=a.dq, half=a.half, columns=cols)))


if __name__ == "__main__":
    main()
