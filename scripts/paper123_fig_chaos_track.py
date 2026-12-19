#!/usr/bin/env python3
"""Figure: the chaotic states C7, C5a and C5b followed through the (eps, eps K) plane with the partition fixed
(paper123, Sec. V), 2026-12-15.

Reads analysis/paper123_chaos_track/<case>_d{+1,-1}.json (scripts/paper123_chaos_track.py). Every computed point is
drawn at its (-eps K, eps) with its class: chaotic with internally stable clusters (filled), chaotic with a positive
internal exponent (cross), periodic (small grey dot), merged or other (open grey). The cross marks the example.

  python3 scripts/paper123_fig_chaos_track.py -> analysis/paper123_figs/chaos_track.pdf (and .png)
"""
from pathlib import Path
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/paper123_figs"
INK, INK2, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
EX = {"C7": (.25, -1.0), "C5a": (.35, -1.2), "C5b": (.375, -.8)}
STYLE = {"chaotic_stable": dict(marker="o", s=14, c=BLUE, zorder=4, label="chaotic, clusters internally stable"),
         "chaotic_unstable": dict(marker="x", s=14, c=ORANGE, linewidths=.9, zorder=3,
                                  label="chaotic, a cluster internally unstable"),
         "periodic": dict(marker=".", s=6, c="#9a9893", zorder=2, label="periodic"),
         "merged": dict(marker="o", s=8, facecolors="none", edgecolors="#c9c7c1", linewidths=.5, zorder=1,
                        label="clusters merged or other"),
         "other": dict(marker="o", s=8, facecolors="none", edgecolors="#c9c7c1", linewidths=.5, zorder=1)}


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.linewidth": .6})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
    seen = set()
    for a, case in zip(axs, ("C7", "C5a", "C5b")):
        for f in sorted(glob.glob(str(ROOT / f"analysis/paper123_chaos_track/{case}_d*.json"))):
            for col in json.loads(Path(f).read_text())["columns"]:
                for r in col["rows"]:
                    st = dict(STYLE[r["cls"]])
                    lab = st.pop("label", None)
                    if lab in seen:
                        lab = None
                    elif lab:
                        seen.add(lab)
                    a.scatter(-r["q"], col["eps"], label=lab, **st)
        e, q = EX[case]
        a.scatter(-q, e, marker="+", s=60, c=INK, linewidths=1.2, zorder=6)
        a.set_title(case, loc="left", fontsize=8.5)
        a.set_xlabel(r"$-\varepsilon K$")
        a.tick_params(length=2, labelsize=7)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    axs[0].set_ylabel(r"$\varepsilon$")
    fig.legend(loc="outside lower center", ncol=4, frameon=False, fontsize=6.5, markerscale=1.4)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "chaos_track.pdf")
    fig.savefig(OUT / "chaos_track.png", dpi=200)


if __name__ == "__main__":
    main()
