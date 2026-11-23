# Phase 11 — Cleanup and release

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
0. Delete `legacy/` (D22).
1. Final pass for code left unused by the refactor.
2. A single README (user, 2026-11-23): install, programs and switches, and a succinct description of each
   part of the pipeline (parse, denoise, DOFS, registration, tensor, RPBM/ROI: inputs, method in a few lines
   with its reference, outputs, voxels it excludes and their labels); CHANGELOG; version decided by the user.
3. (moved to phase 10a, 2026-11-23: per-voxel tensor solver (B8), RPBM vectorization)
4. `grep -r mutools src tests pyproject.toml` is empty.
5. CLI refactor (moved here from phase 7, user 2026-11-23): program set and options reviewed, `dti-process`
   with the switches of `pipeline.run` (overview §3.3; one machine with several outputs if machines allows it
   by then, else a MetaMachine); then `dti-process --no-register` on dataset 1 vs the `~noreg` baseline
   (phase 7 step 2, done meanwhile with the step programs) and on the mouse data (phase 9 step 4).

## Decisions and measurements

(none yet)
