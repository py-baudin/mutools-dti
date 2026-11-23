# Phase 6 — RPBM and ROI

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
0. Baseline `dti_rpbm` (moved from phase 0): `DATA_ROOT\parity\run_old_rpbm.py -d path=baseline
   dti-rpbm <ID>` (env `mutools`, old-code worktree on `PYTHONPATH`; sets `np.random.seed(0)` then runs the CLI).
   Expected ~75 min (see below); run in the background. Add to `make_baseline.md`.
1. `rpbm.py`: stage logic moved from `toolbox/dti.py`; dict outputs; `seed` (B7); `difftimes` as a real list
   parameter (from protocol params by default); dictionary as `.npz`.
2. `pipeline.roi`: reference = b-min, readout 1, first protocol.
3. Tests: `rpbm_calc_dt` limits (t→0: 1, t→∞: 1/(1+ζ)); dictionary match on a noise-free curve.
4. Parity `dti_rpbm`, `roi_dti`.

## Decisions and measurements

- 2026-11-23 (user): `dti_rpbm` baseline moved here from phase 0. Prepared: `DATA_ROOT\parity\run_old_rpbm.py`.
  Old code facts: default `fit_method='dictionary'`, no `RPBM_dict` in `batch.yml` → dictionary generated
  each run (`rand(1000,500)` τ, then ζ, from the legacy global RNG), then per valid voxel (flat C order)
  `randn(4,1000,500)` noise + 500 argmin matches; single-threaded, so one global seed is enough. Cost
  estimate (env `mutools`): `rpbm_calc_dt` 0.79 ms × 2M calls ≈ 26 min; `randn` 73 ms/voxel × ~27.6k
  mask voxels ≈ 35–45 min. New code must draw in the same order (legacy `RandomState(0)`) for parity.
