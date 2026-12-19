#!/usr/bin/env python3
"""Noiseless reorganization at N = 100: long runs with several thresholds and the largest Lyapunov exponent
(paper123, Sec. VI), 2026-12-15.

Run i of analysis/paper123_n100_switch/rerun.json is continued from its final state without noise (RK4, h = 0.005) for
--tmax time units. Every 10 time units the cluster labels at thresholds 1e-2, 1e-3 and 1e-4 are recorded. The largest
Lyapunov exponent of the full system is estimated from a second copy started at distance 1e-8 (random direction,
generator seed 30000 + i) and renormalized every 5 time units; its running mean is stored every 1000 time units.

  python3 scripts/paper123_n100_det.py 18 [--tmax 100000]
      -> analysis/paper123_n100_switch/det_<i>.npz
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper123_n100_switch"
B, G = .7, .5
D0 = 1e-8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=int)
    ap.add_argument("--tmax", type=int, default=100000)
    ap.add_argument("--src", default="analysis/paper123_n100_switch",
                    help="directory of rerun.json (2026-12-15: also analysis/paper123_nz0_100_switch)")
    a = ap.parse_args()
    src = ROOT / a.src
    r = json.loads((src / "rerun.json").read_text())[a.index]
    e, K = r["eps"], r["K"]
    z = np.asarray(r["final_state"], float)
    n = z.size // 2
    g = np.random.default_rng(30000 + a.index).standard_normal(z.size)
    w = z + D0 * g / np.linalg.norm(g)

    def f(v):
        x, y = v[:n], v[n:]
        return np.r_[(x - x ** 3 / 3 - y) / e + K * (x.mean() - x), e * (x + B - G * y)]

    def rk(v, h):
        k1 = f(v)
        k2 = f(v + h / 2 * k1)
        k3 = f(v + h / 2 * k2)
        k4 = f(v + h * k3)
        return v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def lab(v, th):
        dd = np.maximum(abs(v[:n, None] - v[None, :n]), abs(v[n:, None] - v[None, n:]))
        return connected_components(dd < th, directed=False)[1]

    h = .005
    nrec = a.tmax // 10
    L = {th: np.zeros((nrec, n), np.int16) for th in (1e-2, 1e-3, 1e-4)}
    lsum, lyap = 0., []
    for u in range(a.tmax):
        for _ in range(200):
            z, w = rk(z, h), rk(w, h)
        if (u + 1) % 5 == 0:
            dv = w - z
            nd = np.linalg.norm(dv)
            lsum += np.log(nd / D0)
            w = z + D0 * dv / nd
        if (u + 1) % 10 == 0:
            k = (u + 1) // 10 - 1
            for th in L:
                L[th][k] = lab(z, th)
        if (u + 1) % 1000 == 0:
            lyap.append([u + 1, lsum / (u + 1)])
    np.savez_compressed(src / f"det_{a.index}.npz", labels_1e2=L[1e-2], labels_1e3=L[1e-3], labels_1e4=L[1e-4],
                        lyap=np.array(lyap), final=z, eps=e, K=K, seed=r["seed"])
    print(a.index, e, round(e * K, 3), "lyap", round(lsum / a.tmax, 6), flush=True)


if __name__ == "__main__":
    main()
