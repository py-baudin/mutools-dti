# Phase 8 — Post-parity fixes

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
One commit per fix with a before/after table on dataset 1 (median FA/MD/RD in the mask/ROI): B1–B6, D9
rename, target `dwi` → `dti_parsed` (D2 exception; folder/target only, image names `dwi_ste_...` unchanged;
`--input` choices and docs follow). Decide D18 (4D on-disk format). Regenerate the new-code reference after each accepted change.

## Decisions and measurements

(none yet)
