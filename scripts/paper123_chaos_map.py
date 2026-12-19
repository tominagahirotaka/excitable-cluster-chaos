#!/usr/bin/env python3
"""Where in (eps, eps K) is the chaos of C7, C5a and C5b found, with the partition fixed? (paper123, Sec. V), 2026-12-14.

The bifurcation diagrams of Fig. 5 scan eps K at one eps. Here the reduced system of each partition is scanned on a grid
of (eps, eps K) around the example. One job = one column eps:
  * "saved": at every eps K of the column, start from the saved centroids of the example (as chaos_check.py scan);
  * "sweep": start from the saved centroids at the weakest repulsion of the column and step toward stronger repulsion,
    each run from the final state of the previous one, then back (as the continuation of Fig. 5).
Each run: transient --transient, then --length time units with the two-trajectory largest exponent and the internal
exponents (chaos_check.two_traj, DOP853 rtol 1e-10, atol 1e-12, max step 0.05) and the upward x_1 = 0 returns.
Classification (Sec. II of the manuscript): "merged" if two clusters are closer than 1e-4 (maximum norm) at the end;
"periodic" if the last 50 returns repeat after L <= 60 returns within 1e-6; "chaotic" if not periodic and
lambda_max > 1e-3, split by the sign of the largest internal exponent of the clusters with at least two elements
("chaotic_stable" / "chaotic_unstable"); otherwise "other".

Examples (starting states as in the manuscript): C7 = entry 95 of analysis/many_cluster_check/selected.json
(28:20:17:12:11:7:5, eps 0.25, eps K -1.0); C5a = entry 133 of analysis/low_cluster_check/perturb_selected.json
(34:32:20:13:1, eps 0.35, eps K -1.2); C5b = entry 143 of analysis/reduced_chaos_census_runs.json (11:24:29:31:5,
eps 0.375, eps K -0.8).

  python3 scripts/paper123_chaos_map.py --case C7 --eps 0.25 --mode saved
      -> analysis/paper123_chaos_map/<case>_e<eps>_<mode>.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402
import chaos_check  # noqa: E402

OUT = ROOT / "analysis/paper123_chaos_map"
CASES = {"C7": ("analysis/many_cluster_check/selected.json", 95, -0.99),
         "C5a": ("analysis/low_cluster_check/perturb_selected.json", 133, -1.20),
         "C5b": ("analysis/reduced_chaos_census_runs.json", 143, -0.804)}


def start(case):
    src, idx, centre = CASES[case]
    path = ROOT / src
    if not path.is_file() and case in ("C7", "C5a"):
        # The v1.0.0 chaos archive includes the identical E1 final states.
        origins = ROOT / "analysis/paper2_figs/example_origins.json"
        r = json.loads(origins.read_text())["examples"][case]
    else:
        r = json.loads(path.read_text())[idx]
    if "final_state" in r:
        z = np.asarray(r["final_state"], float)
        n = z.size // 2
        d = np.maximum(abs(z[:n, None] - z[None, :n]), abs(z[n:, None] - z[None, n:]))
        m, lab = connected_components(d < 1e-4, directed=False)
        v = np.r_[[z[:n][lab == c].mean() for c in range(m)], [z[n:][lab == c].mean() for c in range(m)]]
        sizes = np.bincount(lab)
    else:
        c = np.asarray(r["centroids"], float)
        sizes = c[:, 2].astype(int)
        v = np.r_[c[:, 0], c[:, 1]]
    return Partition(sizes), v, centre, float(r["eps"])


def one(part, v, q, e, a, opt):
    K = q / e
    v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, a.transient), v, **opt).y[:, -1]
    vend, lam, intl, tr, X = chaos_check.two_traj(part, v, K, e, a.length, opt, internal=True, returns=True)
    m = part.m
    dmin = min(float(np.max(abs(vend[[i, i + m]] - vend[[j, j + m]]))) for i in range(m) for j in range(i))
    lag = None
    for L in range(1, 61):
        if len(X) > L + 50 and max(np.max(abs(X[k] - X[k - L])) for k in range(len(X) - 50, len(X))) < 1e-6:
            lag = L
            break
    big = part.sizes > 1
    imax = float(intl[big].max())
    if dmin < 1e-4:
        cls = "merged"
    elif lag is not None:
        cls = "periodic"
    elif lam > 1e-3:
        cls = "chaotic_stable" if imax < 0 else "chaotic_unstable"
    else:
        cls = "other"
    return vend, dict(q=round(q, 6), lyap=float(lam), internal_max=imax, lag=lag, min_cluster_distance=dmin,
                      returns=len(tr), cls=cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--mode", choices=["saved", "sweep"], required=True)
    ap.add_argument("--half-width", type=float, default=.15)
    ap.add_argument("--step", type=float, default=.004)
    ap.add_argument("--transient", type=float, default=2000.)
    ap.add_argument("--length", type=float, default=5000.)
    a = ap.parse_args()
    part, v0, centre, e0 = start(a.case)
    n = int(round(a.half_width / a.step))
    qs = centre + a.step * np.arange(n, -n - 1, -1)  # weakest repulsion first
    opt = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
    rows = []
    if a.mode == "saved":
        for q in qs:
            rows.append(dict(one(part, v0, q, a.eps, a, opt)[1], direction="saved"))
    else:
        v = v0
        for d, seq in (("down", qs), ("up", qs[::-1][1:])):
            for q in seq:
                v, r = one(part, v, q, a.eps, a, opt)
                rows.append(dict(r, direction=d))
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(case=a.case, eps=a.eps, eps_example=e0, sizes=part.sizes.tolist(), mode=a.mode, step=a.step,
               transient=a.transient, length=a.length, rows=rows)
    (OUT / f"{a.case}_e{a.eps:g}_{a.mode}.json").write_text(json.dumps(res))
    ch = [r["q"] for r in rows if r["cls"] == "chaotic_stable"]
    print(a.case, a.eps, a.mode, "chaotic_stable", len(ch), (min(ch), max(ch)) if ch else None, flush=True)


if __name__ == "__main__":
    main()
