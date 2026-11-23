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
- 2026-11-23: step 0 started: old `dti-rpbm` baseline running in the background (env `mutools`, old-code
  worktree, `run_old_rpbm.py`, log `baseline_logs\dti-rpbm.log`). User: if RPBM is too slow, defer it to
  after the refactor.
- 2026-11-23: step 1 done. `rpbm.py`: `rpbm_calc_dt` unchanged (numerically wrong for t < 1e-5,
  cancellation; never used there: t = time / tau > 0.1); `Dictionary` dataclass (`save`/`load` `.npz`, keys
  `difftimes, tau, zeta, signal`; old files with `RD_signal` load); `make_dictionary(difftimes, rng)`;
  `match_robust` vectorized over the sub-dictionaries (same sums and argmin as the per-n loop);
  `rpbm_params` element-wise (vectorized over voxels after the per-voxel matching); `fit_rpbm(RD, D0, uD0,
  mask, difftimes, method, dictionary, seed)`: legacy `RandomState(seed)` (an int or a `RandomState`),
  dictionary drawn first, then per-voxel noise in flat C order (D6); the 16 maps as two dicts, clip limits in
  `CLIP`. Old `D0_err` branch (`C[0][0] == C[0][1]`) was always true → `uD0` directly. PARITY kept:
  `a_corr_err = 6.29 / SV_err`. Per-voxel `randn(4, 1000, 500)` (~73 ms/voxel) kept for parity: speed-up
  needs a different noise stream (post-parity).
- 2026-11-23: `pipeline.rpbm(tensor_maps, mixtimes, mask, difftimes, ...)`: protocols sorted by mixing
  time; `difftimes` default = mixing time + `DIFFTIME_OFFSET` (16.3 ms: the metadata has no diffusion-time
  field; same values as the old default list); D0 = nanmean of e1 of the protocols after the first; mask =
  `<first protocol>_ro<first readout>_mask` of `dti_denoised`, holes filled per slice; QC option ported.
  Old output names. Maps get the RD geometry (old: none, `getattr(vol, "meta", {})` on a mutools Volume
  always gave `{}`). Program `dti-rpbm` (new `--seed`; `QC` bool; `fit_method` choice). Not ported: a
  `--save-dict` option (the dictionary generated inside the fit is not returned; add if needed).
- 2026-11-23: step 2 done. `pipeline.roi(series_list)`: |b-min image| of the first readout of the smallest
  mixing time (old: file `dwi_ste_tm100_ro01_idir01`); `dti-roi` program (labels: `--labels`, auto from the
  `roi_dti` index, or `--no-labels`).
- 2026-11-23: step 3 done. `tests/test_rpbm.py`: 7 tests (calc_dt long-time limit, short-time sqrt(t)
  scaling, monotonic; noise-free dictionary match; dictionary save/load incl. old format; `fit_rpbm` vs a
  copy of the old per-voxel loop with the global RNG: bit-identical float32 maps; `pipeline.rpbm` (19
  maps, geometry, non-finite voxel skipped, seed reproducible, difftimes mismatch raises) and
  `pipeline.roi`). 52 unit tests pass.
- 2026-11-23: parity `roi_dti` (from baseline `dti_denoised` copied into `new\`; reference `work\roi_dti`,
  older code, May 2025; `--labels labels_legs.txt`): `vol` max rel diff 3.6e-13, same geometry; `roi`
  empty uint8 (the `work\` one is the user's drawn segmentation, uint16); `labels.txt` same entries, only
  "Clear Label" VIS/MSH flags `0 0` (as in the shipped file) instead of `1 1` (old mutools writer). Note:
  `--index` sets the output target name, not the label index.
- 2026-11-23: **parity `dti_rpbm`** (step 4): new `dti-rpbm --seed 0` (102 min, dictionary generated) from the
  baseline `dti_fit` / `dti_denoised` copied into `new\<ID>\` vs baseline (old code, seed 0): all 16 RPBM
  maps and the 3 masks **identical** (max abs diff 0, same NaN masks), `metadata.yml` equal. Only difference:
  geometry: old (1, 1, 1) spacing, zero origin (B1); new spacing (2, 2, 9) and origin of the RD maps, as
  decided above. Report `DATA_ROOT\parity\baseline_logs\cmp_rpbm.md`.
