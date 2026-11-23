# Phase 8 — Post-parity fixes

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
One commit per fix with a before/after table on dataset 1 (median FA/MD/RD in the mask/ROI): B1–B6, D9
rename, target `dwi` → `dti_parsed` (D2 exception; folder/target only, image names `dwi_ste_...` unchanged;
`--input` choices and docs follow). Decide D18 (4D on-disk format).
NaN on disk (D14, user 2026-11-23): stop coding NaN as -1 (ambiguous: a real -1 is read as NaN, and complex
data was never decoded, see the Phase 3 handler notes); write the invalid (NaN) voxels as a separate mask
file instead, decided together with D18 (one mask per volume, per protocol, or per output). Handler only
(`toolbox/handlers.py`: `NAN_AS`, `load_volume`/`save_volume`), plus a reader for old outputs if they still
need to be read; `compare_outputs.py` gets the new convention. Regenerate the new-code reference after each accepted change.

## Decisions and measurements

(none yet)
