#!/usr/bin/env python3
"""Full-system starts for chaos candidates of the N = 100 census (paper123), 2026-12-16.

For the given census indices (analysis/paper123_n100_census/c*_*.json), the N = 100 state is built with every element at
the end state of its cluster in the reduced system (clusters in the order of the centroids of runs_nz0_100.json, elements
assigned in that order) and displaced by independent Gaussian deviations of standard deviation 1e-6 in x and y (generator
seed 40000 + index). The list is written as analysis/paper123_n100_censusfull/rerun.json, so that
scripts/paper123_n100_det.py <k> --src analysis/paper123_n100_censusfull continues entry k without noise.

  python3 scripts/paper123_census_full_setup.py 31 36 380 3841
"""
from pathlib import Path
import glob
import json
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper123_paths import ensemble  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/paper123_n100_census"
OUT = ROOT / "analysis/paper123_n100_censusfull"


def main(idx):
    cen = {x["index"]: x for f in glob.glob(str(D / "c*_*.json")) for x in json.loads(Path(f).read_text())}
    rows = json.loads(ensemble("nz0_100").read_text())
    out = []
    for i in idx:
        r = cen[i]
        sizes = np.asarray(rows[i]["centroids"], float)[:, 2].astype(int)
        m = len(sizes)
        s = np.asarray(r["state"], float)
        x = np.repeat(s[:m], sizes)
        y = np.repeat(s[m:], sizes)
        g = np.random.default_rng(40000 + i).standard_normal(2 * x.size) * 1e-6
        out.append(dict(index=i, eps=r["eps"], K=r["epsK"] / r["eps"], seed=r["seed"], sizes=sizes.tolist(),
                        final_state=(np.r_[x, y] + g).tolist()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rerun.json").write_text(json.dumps(out))
    print([(k, o["index"], o["sizes"]) for k, o in enumerate(out)])


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
