# Phase 5 — Tensor fit

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `tensor.py`: `tensor_calc` (LSQ init + global CG, as now), `dti_metrics`.
2. `pipeline.fit_tensor(series)`: input = DOFS water maps (`_wmap_weighted_mean` by default) or any
   magnitude series (no DOFS); one fit per protocol; b-matrices from the table (readout 1).
3. Tests: noise-free synthetic tensor recovered (1e-6); FA = 0 for isotropic, FA/MD/RD of a known prolate
   tensor; negative-eigenvalue voxels flagged.
4. Parity `dti_fit`.

## Decisions and measurements

(none yet)
