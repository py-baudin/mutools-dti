# Phase 3 — Denoise

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `denoise.py`: port `foreground_mask`, `noise_estimation`, `lpca_denoising` and their helpers; same
   numerics.
2. `pipeline.denoise(series)`: per protocol × readout, b-min image first; outputs denoised series + `_mask`,
   `_sigma2`, `_mSNR_b0`, `_mSNR_b400` (names kept, D7) + overview images.
3. Tests: σ recovered on synthetic Gaussian/Rician noise (±10 %); LPCA reduces the error on a phantom.
4. Parity `dti_denoised`.

## Decisions and measurements

(none yet)
