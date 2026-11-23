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
- 2026-11-23: step 1 done. `denoise.py`: `foreground_mask`, `noise_estimation(volumes, spacing=...)` (spacing
  explicit instead of `getattr(volumes[0], "spacing")`), `compute_pca`, `rician_correction`,
  `lpca_denoising`, vectorized `lpca_patches` (design above). Same numerics; `noise_estimation` output
  bit-identical to `mutools.noise.lpca`. Memory: ~300 MB of patch arrays per group (96x96x9, 7 images).
- 2026-11-23: step 2 done. `pipeline.denoise(series_list, coeff)`: per protocol and readout
  (`DwiSeries.groupby("readout")`, b-min image first via `bmin()`), names `<protocol>_ro<readout>_<map>`
  (D23, no name parsing); returns denoised series, maps, overview images. Program `dti-denoise` (`--coeff`);
  saturation masks not written in `dti_denoised` (old layout).
- 2026-11-23: handler, two PARITY rules of the old `mutools.io` found while running the stage:
  (1) reading: `nan_as` only on float data, with `isclose(v, -1)`; complex data unchanged. tomio's reader
  turned 162 complex `dwi` voxels into NaN (magnitude 1, phase pi: real part exactly -1), which made `eigh`
  fail; a complex NaN thus comes back as -1+0j, as before. (2) writing: ±inf written as -1 too
  (`mSNR_b0 = |S| / sqrt(sigma2)` where sigma2 = 0).
- 2026-11-23: step 3 done. `tests/test_denoise.py`: 6 tests (sigma recovered within 10 % for Gaussian and
  Rician noise; foreground mask; vectorized patch stage vs a per-patch loop reference, rtol 1e-12; LPCA
  reduces the RMS error by > 40 % on a phantom, real and complex).
- 2026-11-23: step 4, parity `dti_denoised` (input: baseline `dwi`): **289/313** pass at rtol 1e-9; all
  image/sigma2/mSNR volumes max rel diff ≤ 2.5e-15, `metadata.yml` equal (`--extra-keys protocol,satmask`).
  **Deviation accepted**: the 24 `_mask` volumes have identical values but the old ones were written without
  geometry (spacing 1, origin 0: `foreground_mask` returned a plain array, same bug class as B1); the new
  ones have the image geometry. PNG files present with the same names (contents not compared).
  Wall time 6 min 14 s, but the machine was ~7x slower than at the Phase 0 measurement: same-process
  comparison on one group: noise estimation old 2.9-5.1 s = new; patch stage old 18-28 s, new 4.5-4.8 s.
- Phase 3 done: 32 unit tests pass.

