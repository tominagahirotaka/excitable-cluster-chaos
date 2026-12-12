#!/usr/bin/env python3
"""C5a beyond the end of its chaotic range (paper123, supplement Table S14), 2026-12-13: do the 26 initial states counted
as "2" (only the return times two returns apart agreed) end on period-two orbits? Code from the Astra recheck 02
(paper123/AstraComment/2026-12-13_revision_recheck_02_ja.md, appendix), unchanged except that the result is also written to
analysis/paper123_figs/s14_period2_check.json. From the stored final state x_final of each unsettled record of
analysis/chaos_check/life_3444_q*.json, the reduced system is integrated (DOP853, rtol 2e-12, atol 2e-14, max step 0.09)
and the first four upward crossings of X_1 = 0 are recorded: d1 = smallest distance between successive section states,
d2 = largest distance between section states two returns apart (maximum norm).

  python3 scripts/paper123_s14_period2_check.py  (run from ExcitableOscillation/)
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

def section(time, state):
    return state[0]

section.direction = 1

def return_distances(initial, fractions, epsilon, coupling):
    def rhs(time, state):
        x, y = np.split(state, 2)
        dx = (x - x**3 / 3 - y) / epsilon + coupling * (fractions @ x - x)
        dy = epsilon * (x + 0.7 - 0.5 * y)
        return np.concatenate((dx, dy))

    run = solve_ivp(rhs, (0, 105), initial, method="DOP853", events=section,
                    rtol=2e-12, atol=2e-14, max_step=0.09)
    crossings = run.y_events[0][run.t_events[0] > 1e-6]
    assert run.success and len(crossings) >= 4
    points = np.vstack((initial, crossings[:4]))
    one_return = np.abs(points[1:] - points[:-1]).max(axis=1)
    two_returns = np.abs(points[2:] - points[:-2]).max(axis=1)
    return one_return.min(), two_returns.max()

folder = Path("analysis/chaos_check")
out = []
for path in sorted(folder.glob("life_3444_q*.json")):
    data = json.loads(path.read_text())
    sizes = np.array(json.loads((folder / data["src"]).read_text())["sizes"])
    epsilon = data["eps"]
    coupling = data["q"] / epsilon
    distances = [return_distances(row["x_final"], sizes / sizes.sum(), epsilon, coupling)
                 for row in data["runs"] if not row["settled"]]
    single, double = np.array(distances).T
    print(data["q"], len(distances), single.min(), double.max())
    out.append(dict(q=data["q"], n=len(distances), min_d1=float(single.min()), max_d2=float(double.max())))
Path("analysis/paper123_figs").mkdir(parents=True, exist_ok=True)
Path("analysis/paper123_figs/s14_period2_check.json").write_text(json.dumps(out, indent=1))
