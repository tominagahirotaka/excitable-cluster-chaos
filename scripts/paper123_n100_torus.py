#!/usr/bin/env python3
"""Lyapunov spectrum of the "flat" states of the N = 100 census (candidates for quasiperiodic motion), 2026-12-16.

Run --index of analysis/paper123_n100_census (class "flat": no return within 200 crossings, |lambda_max| <= 1e-3): the
reduced system of its partition is continued from the stored end state together with the full tangent matrix
(Partition.jac), orthonormalized by QR every 5 time units, for --tmax time units (DOP853, rtol 1e-10). The running means of
all exponents are stored every 1000 time units, and the upward x_1 = 0 section points are stored. A 2-torus has two zero
exponents, a periodic orbit one.

  python3 scripts/paper123_n100_torus.py --index 812 [--tmax 50000] -> analysis/paper123_n100_census/torus_<index>.npz
"""
from pathlib import Path
import argparse
import glob
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper123_paths import ensemble  # noqa: E402

D = ROOT / "analysis/paper123_n100_census"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--tmax", type=float, default=50000.)
    ap.add_argument("--rtol", type=float, default=1e-10)
    ap.add_argument("--det", help="instead of a census run: a det_*.npz of paper123_n100_det.py; the clusters at 1e-6 of"
                    " its final state give the partition and the start (2026-12-16, for C6)")
    ap.add_argument("--transient", type=float, default=0.)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.det:
        from scipy.sparse.csgraph import connected_components
        z = np.load(a.det)
        zf, e, K, N = z["final"], float(z["eps"]), float(z["K"]), len(z["final"]) // 2
        dd = np.maximum(abs(zf[:N, None] - zf[None, :N]), abs(zf[N:, None] - zf[None, N:]))
        m, lab = connected_components(dd < 1e-6, directed=False)
        sizes = np.bincount(lab)
        u = np.r_[[zf[:N][lab == c].mean() for c in range(m)], [zf[N:][lab == c].mean() for c in range(m)]]
    else:
        r = [x for f in glob.glob(str(D / "c*_*.json")) for x in json.loads(Path(f).read_text()) if x["index"] == a.index][0]
        rows = json.loads(ensemble("nz0_100").read_text())
        sizes = np.asarray(rows[a.index]["centroids"], float)[:, 2].astype(int)  # cluster order of the stored state
        e, K = r["eps"], r["epsK"] / r["eps"]
        u = np.asarray(r["state"], float)
    part = Partition(sizes)
    n = part.n
    if a.transient > 0:
        u = solve_ivp(lambda _t, v: part.rhs(v, K, e), (0, a.transient), u, method="DOP853", rtol=a.rtol,
                      atol=a.rtol * 1e-2, max_step=.05).y[:, -1]
    W = np.eye(n)

    def f(_t, w):
        return np.r_[part.rhs(w[:n], K, e), (part.jac(w[:n], K, e) @ w[n:].reshape(n, n)).ravel()]

    def sec(_t, w):
        return w[0]
    sec.direction = 1
    lsum = np.zeros(n)
    t, hist, secs = 0., [], []
    while t < a.tmax - 1e-9:
        s = solve_ivp(f, (t, t + 5.), np.r_[u, W.ravel()], method="DOP853", rtol=a.rtol, atol=a.rtol * 1e-2,
                      max_step=.05, events=sec)
        secs += [y[:n] for y in s.y_events[0]]
        u = s.y[:n, -1]
        q, rr = np.linalg.qr(s.y[n:, -1].reshape(n, n))
        W = q * np.sign(np.diag(rr))
        lsum += np.log(np.abs(np.diag(rr)))
        t += 5.
        if round(t) % 1000 == 0:
            hist.append(np.r_[t, lsum / t])
    np.savez_compressed(D / f"torus_{a.index}{a.tag}.npz", hist=np.array(hist), sections=np.array(secs), sizes=sizes, eps=e,
                        K=K, end=u)
    print(a.index, e, round(e * K, 3), sorted(sizes.tolist(), reverse=True), "exponents x 1e4",
          np.round(lsum / t * 1e4, 2).tolist()[:4], flush=True)


if __name__ == "__main__":
    main()
