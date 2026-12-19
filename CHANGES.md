# Changes

## 1.2.0 (2026-12)

- Added `scripts/paper123_c5b_qr.py` (QR spectrum of C5b; start: entry 143 of `analysis/reduced_chaos_census_runs.json`).
- Added `scripts/paper123_chaos_track.py` (tracks in eps with a window of +-0.02 in eps K), `paper123_chaos_map.py`, `paper123_chaos_partition.py` (one element moved; use `--move '0>1'` with quotes), `paper123_chaos_basin.py` (random centroids) and `paper123_fig_chaos_track.py` (Fig. S6). Starting states: C7 = entry 95 of `many_cluster_check/selected.json`, C5a = entry 133 of `low_cluster_check/perturb_selected.json` (low_index 3444), C5b = entry 143 of `reduced_chaos_census_runs.json` (indices from 0).
- Added `scripts/paper123_n100_census.py` (reduced systems of the final states of the noiseless ensemble; run with `--seeds 20 --transient 2000 --length 5000` and `--seeds 50 --seed-min 5021 --transient 2000 --length 5000`), `paper123_n100_torus.py` (QR spectra and section points), `paper123_census_full_setup.py` and `paper123_n100_det.py` (full-system checks), `paper123_variational_check.py` (separate fixed-step check of internal and collective exponents) and `paper123_fig_torus.py` (Fig. 11; reads `analysis/paper123_run88_po/lyapunov.npz`, included here).
- Added `scripts/paper123_paths.py`; replaced `scripts/eps_cluster_ensemble.py` (version that wrote the noiseless ensemble; default host list `local:4`).


## 1.1.0 (2026-12)

- Added `scripts/paper123_s14_period2_check.py`: for the C5a initial states beyond the end of the chaotic range that were
  counted only by the agreement of return times two returns apart (7, 3 and 16 of 100 at eps K = -1.2129, -1.2133,
  -1.2145), the reduced system is continued from the stored final state `x_final` of
  `analysis/chaos_check/life_3444_q*.json` and the distances between section states one and two returns apart are
  recorded -> `analysis/paper123_figs/s14_period2_check.json`. All 26 end on period-two orbits.
- Files of v1.0.0 are unchanged.
