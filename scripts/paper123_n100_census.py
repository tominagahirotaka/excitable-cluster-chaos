#!/usr/bin/env python3
"""Census of the reduced dynamics of the noiseless N = 100 ensemble (paper123), 2026-12-15.

For runs --first ... --first + --n - 1 of analysis/eps_cluster_ensemble/runs_nz0_100.json (noiseless, 40 000 time units,
final clusters at threshold 1e-4 with their centroids), the reduced system of the final partition
(eps_three_cluster.Partition) is started from the centroids, run for a transient of 3000 time units and then for 8000 with
the two-trajectory largest exponent, the internal exponent of every cluster and the upward x_1 = 0 returns
(chaos_check.two_traj, DOP853 rtol 1e-10). Classes: "merged" (two clusters closer than 1e-4 at the end); "periodic" (the
last 50 returns repeat after L <= 60 returns within 1e-6); "long" (repeat after 60 < L <= 200 returns within 1e-6);
"chaotic" (no repeat and lambda_max > 1e-3); "flat" (no repeat and |lambda_max| <= 1e-3: candidates for quasiperiodic
motion or very long periods); "other". The largest internal exponent over the clusters of at least two elements is
stored.

  python3 scripts/paper123_n100_census.py --first 0 --n 50 -> analysis/paper123_n100_census/c_<first>.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402
import chaos_check  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper123_paths import ensemble  # noqa: E402

OUT = ROOT / "analysis/paper123_n100_census"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=50, help="only seeds 5001 .. 5000 + seeds (2026-12-16: 20 in the first pass)")
    ap.add_argument("--seed-min", type=int, default=5001, help="2026-12-16: 5021 in the second pass")
    ap.add_argument("--transient", type=float, default=3000.)
    ap.add_argument("--length", type=float, default=8000.)
    a = ap.parse_args()
    rows = json.loads(ensemble("nz0_100").read_text())
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
    out = []
    for i in range(a.first, min(a.first + a.n, len(rows))):
        r = rows[i]
        if r["seed"] > 5000 + a.seeds or r["seed"] < a.seed_min:
            continue
        e, K = r["eps"], r["K"]
        c = np.asarray(r["centroids"], float)
        sizes = c[:, 2].astype(int)
        res = dict(index=i, eps=e, epsK=e * K, seed=r["seed"], sizes=sorted(sizes.tolist(), reverse=True))
        if len(sizes) < 2 or len(sizes) > 50:
            res["cls"] = "rest" if len(sizes) == 1 else "unclustered"
            out.append(res)
            continue
        part = Partition(sizes)
        m = part.m
        v = np.r_[c[:, 0], c[:, 1]]
        v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, a.transient), v, **opt).y[:, -1]
        vend, lam, intl, tr, X = chaos_check.two_traj(part, v, K, e, a.length, opt, internal=True, returns=True)
        dmin = min(float(np.max(abs(vend[[p, p + m]] - vend[[q, q + m]]))) for p in range(m) for q in range(p))
        lag = None
        for L in range(1, 201):
            if len(X) > L + 50 and max(np.max(abs(X[k] - X[k - L])) for k in range(len(X) - 50, len(X))) < 1e-6:
                lag = L
                break
        big = sizes > 1
        imax = float(intl[big].max()) if big.any() else None
        if dmin < 1e-4:
            cls = "merged"
        elif lag is not None:
            cls = "periodic" if lag <= 60 else "long"
        elif lam > 1e-3:
            cls = "chaotic"
        elif abs(lam) <= 1e-3:
            cls = "flat"
        else:
            cls = "other"
        res.update(cls=cls, lyap=float(lam), lag=lag, internal_max=imax, returns=len(tr), min_cluster_distance=dmin,
                   state=vend.tolist())
        out.append(res)
        print(i, e, round(e * K, 3), res["sizes"][:6], cls, round(lam, 5), lag, None if imax is None else round(imax, 4),
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (f"c_{a.first}.json" if a.seed_min == 5001 else f"c{a.seed_min}_{a.first}.json")).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
