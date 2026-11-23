# Phase 6 — RPBM and ROI

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `rpbm.py`: stage logic moved from `toolbox/dti.py`; dict outputs; `seed` (B7); `difftimes` as a real list
   parameter (from protocol params by default); dictionary as `.npz`.
2. `pipeline.roi`: reference = b-min, readout 1, first protocol.
3. Tests: `rpbm_calc_dt` limits (t→0: 1, t→∞: 1/(1+ζ)); dictionary match on a noise-free curve.
4. Parity `dti_rpbm`, `roi_dti`.

## Decisions and measurements

(none yet)
