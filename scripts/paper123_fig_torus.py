#!/usr/bin/env python3
"""Figure of the quasiperiodic cluster states (paper123, Sec. VII), 2026-12-16.

(a), (b) Upward x_1 = 0 crossings of the reduced system of the seven-cluster states 3326 and 3376 of the noiseless N = 100
census (analysis/paper123_n100_census/torus_<i>_long.npz, 200 000 time units), projected on the two leading principal
axes of the second half: all crossings of the second half in grey, and every 13th (3326) or 16th (3376) crossing over the
first 50 000 time units coloured by time (about one slow turn). (c) Magnitudes of the two exponents closest to zero against the averaging time for 3326, 3376
(same files) and run 88 (five-group offset system, analysis/paper123_run88_po/lyapunov.npz), with a line proportional to
1/t; the third exponent is drawn for reference.

  python3 scripts/paper123_fig_torus.py -> analysis/paper123_figs/fig_torus.{pdf,png}
  python3 scripts/paper123_fig_torus.py --slide -> paper123/Presentation/figures_slide/slide_torus.{pdf,png}
      (larger type, shorter panel titles; 2026-12-16)
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper123_n100_census"
OUT = ROOT / "analysis/paper123_figs"


def section(ax, i, lag, label):
    S = np.load(D / f"torus_{i}_long.npz")["sections"]
    n = len(S)
    X = S - S[n // 2:].mean(0)
    vt = np.linalg.svd(X[n // 2:], full_matrices=False)[2]
    Y = X @ vt[:2].T
    ax.plot(Y[n // 2:, 0], Y[n // 2:, 1], ".", ms=1.2, color="0.75", rasterized=True)
    Z = Y[::lag]
    t = np.arange(len(Z)) * lag * 2e5 / n
    k = t <= 5e4
    sc = ax.scatter(Z[k, 0], Z[k, 1], c=t[k] / 1e3, s=4, cmap="viridis", zorder=3, rasterized=True)
    ax.set_xlabel("first principal axis")
    ax.set_ylabel("second principal axis")
    ax.set_title(label)
    return sc


def main():
    slide = "--slide" in sys.argv
    plt.rcParams.update({"font.size": 11 if slide else 8})
    fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.6) if slide else (7.0, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    section(ax[0], 3326, 13, r"(a) $\varepsilon K=-1.35$, every 13th" if slide else r"(a) $\varepsilon K=-1.35$, every 13th crossing")
    sc = section(ax[1], 3376, 16, r"(b) $\varepsilon K=-1.4$, every 16th" if slide else r"(b) $\varepsilon K=-1.4$, every 16th crossing")
    cb = fig.colorbar(sc, ax=ax[1], fraction=0.05, pad=0.02)
    cb.set_label(r"$t/10^3$")
    a = ax[2]
    for i, c in ((3326, "C0"), (3376, "C1")):
        h = np.load(D / f"torus_{i}_long.npz")["hist"]
        l = np.sort(h[:, 1:], axis=1)[:, ::-1]
        a.loglog(h[:, 0], abs(l[:, 0]), "-", color=c, lw=1, label=f"{i}" + r": $|\lambda_1|$, $|\lambda_2|$")
        a.loglog(h[:, 0], abs(l[:, 1]), "--", color=c, lw=1)
        a.loglog(h[:, 0], abs(l[:, 2]), ":", color=c, lw=1)
    h = np.load(ROOT / "analysis/paper123_run88_po/lyapunov.npz")["hist"]
    l = np.sort(h[:, 1:], axis=1)[:, ::-1]
    a.loglog(h[:, 0], abs(l[:, 0]), "-", color="C2", lw=1, label=r"run 88: $|\lambda_1|$, $|\lambda_2|$")
    a.loglog(h[:, 0], abs(l[:, 1]), "--", color="C2", lw=1)
    a.loglog(h[:, 0], abs(l[:, 2]), ":", color="C2", lw=1)
    t = np.array([2e3, 2e5])
    a.loglog(t, 0.1 / t * 2.0, "k-", lw=0.6)
    a.text(3e3, 0.2 / 3e3 * 0.4, r"$\propto 1/t$")
    a.set_xlabel("averaging time $t$")
    a.set_ylabel("|exponent|")
    a.set_title(r"(c) exponents; dotted: $|\lambda_3|$")
    a.legend(fontsize=9 if slide else 6, loc="lower left", frameon=False)
    fig.tight_layout()
    out, name = (ROOT / "paper123/Presentation/figures_slide", "slide_torus") if slide else (OUT, "fig_torus")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
