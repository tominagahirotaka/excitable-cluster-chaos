#!/usr/bin/env python3
"""QR Lyapunov spectrum of C5b (paper123, Table IV and supplementary Sec. S4 C), 2026-12-13.

C7 and C5a have QR spectra from scripts/chaos_check.py verify (analysis/chaos_check/verify_{95,low133}_r1e-1{1,2}.json);
C5b had only two-trajectory estimates. Here the same procedure is applied to C5b: the reduced system of the partition
11:24:29:31:5 (eps = 0.375) at eps K = --q (default -0.8), started from the centroids of entry 143 of
analysis/reduced_chaos_census_runs.json after a transient of 5000 (as scripts/chaos_candidate_check.py) and a further
2000 (as chaos_check.verify); then the variational spectrum with QR every 5 time units over --length (estimates at
quarters), DOP853 with rtol --rtol, atol rtol/100, max step --max-step; and the two-trajectory largest exponent with
the same tolerances (chaos_check.two_traj).

  python3 scripts/paper123_c5b_qr.py --rtol 1e-11      -> analysis/chaos_check/verify_c5b143_r1e-11.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, default=-.8)
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--max-step", type=float, default=.02)
    ap.add_argument("--length", type=float, default=2e5)
    a = ap.parse_args()
    r = json.loads((ROOT / "analysis/reduced_chaos_census_runs.json").read_text())[143]
    c = np.asarray(r["centroids"], float)
    part = Partition(c[:, 2].astype(int).tolist())
    e = r["eps"]
    K = a.q / e
    assert part.sizes.tolist() == [11, 24, 29, 31, 5] and abs(e - .375) < 1e-12
    opt = dict(method="DOP853", rtol=a.rtol, atol=a.rtol / 100, max_step=a.max_step)
    v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 7000), np.r_[c[:, 0], c[:, 1]], **opt).y[:, -1]
    n = part.n

    def f(_t, u):
        return np.r_[part.rhs(u[:n], K, e), (part.jac(u[:n], K, e) @ u[n:].reshape(n, n)).ravel()]
    Q, lsum, t, est = np.eye(n), np.zeros(n), 0., []
    w = v.copy()
    DT = chaos_check.DT
    while t < a.length - 1e-9:
        u = solve_ivp(f, (t, t + DT), np.r_[w, Q.ravel()], **opt).y[:, -1]
        w = u[:n]
        Q, R = np.linalg.qr(u[n:].reshape(n, n))
        lsum += np.log(abs(np.diag(R)))
        t += DT
        if abs(t % (a.length / 4)) < 1e-6:
            est.append(dict(t=t, lyap=sorted((lsum / t).tolist(), reverse=True)))
    _, l2, _, _, _ = chaos_check.two_traj(part, v, K, e, a.length, opt)
    lam = est[-1]["lyap"]
    ky = 2 + (lam[0] + lam[1]) / abs(lam[2]) if lam[0] + lam[1] > 0 > lam[2] else None
    res = dict(case="C5b", run=143, q=a.q, eps=e, sizes=part.sizes.tolist(), rtol=a.rtol, max_step=a.max_step,
               length=a.length, qr=est, two_trajectory=float(l2), kaplan_yorke=ky)
    out = ROOT / f"analysis/chaos_check/verify_c5b143_r{a.rtol:g}.json"
    out.write_text(json.dumps(res))
    print("C5b", a.rtol, "QR", np.round(lam[:4], 6).tolist(), "D_KY", ky, "two-traj", round(l2, 6), flush=True)


if __name__ == "__main__":
    main()
