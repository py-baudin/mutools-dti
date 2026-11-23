# Phase 3 — Denoise

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `denoise.py`: port `foreground_mask`, `noise_estimation`, `lpca_denoising` and their helpers; same
   numerics. Patch stage vectorized (decision below), no per-patch Python loop.
2. `pipeline.denoise(series)`: per protocol × readout, b-min image first; outputs denoised series + `_mask`,
   `_sigma2`, `_mSNR_b0`, `_mSNR_b400` (names kept, D7) + overview images.
3. Tests: σ recovered on synthetic Gaussian/Rician noise (±10 %); LPCA reduces the error on a phantom;
   vectorized patch stage vs a small loop reference (in the test file) on dummy data, rtol 1e-12.
4. Parity `dti_denoised`.

## Decisions and measurements

- 2026-11-23 (user): the LPCA patch stage is ported vectorized (exception to overview §8 "no performance work
  before parity", since the code is rewritten anyway): zero-padded sliding windows (out-of-bounds = 0, divisor
  = true voxel count), one batched `eigh`, masked forward/backward projection, merge over patch offsets in
  reverse order (each voxel sums its contributions in the old patch order). Prototype on tm100/ro01
  (env `mutools-dti`): max rel diff 7e-16 vs `mutools.noise.lpca`, 0 voxels > 1e-9; loop part 2.6 s →
  1.6 s per group (compute ~0.75 s, of which `eigh` 0.23 s; merge not yet optimized, target ~1 s).
  Risk: discontinuous steps (`ds > tau`, Rician `digitize` bins) may flip rare voxels; the parity check
  shows them. Not done: process parallelism over groups (bit-identical but not worth the complexity once
  vectorized); `rician_correction` stopping rule (would change results at 1e-5).
- 2026-11-23, profile of the old `dti_denoise` (env `mutools`, cProfile, 120 s): patch loops ~92 s,
  `rician_correction` ~17 s (Bessel `_khi`), overviews ~3 s. Without profiler ~3.7 s per group, ~90 s for
  24 groups, vs 4 min 25 for the whole stage: ~170 s outside the computation (machines/handler/writing),
  measured in the Phase 0 denoise baseline.
- 2026-11-23: env `mutools-dti` (Pillow unpinned) breaks the old `imageutils.volumes_overview`
  (`Image.fromarray(..., mode="L")` on int8): to handle in `plot.py` (Phase 1).
