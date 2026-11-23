# Phase 2 — Parse (Siemens AIM DICOM)

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. Local `dicom_loader`/`dicom_filter` (same parameters: `path`, `series`, `study`, `match`), dicomstack 2.
2. `readers/siemens_aim.py` → `list[DwiSeries]`. Check dicomstack 2 (T3): rescaling applied by default (the
   phase formula `pi * v / 4096` assumes rescaled values), slice order, dtype, private fields `[Bmatrix]`,
   `[DiffusionGradientDirection]`, `has_field`, `single`, `unique`, `startswith` queries.
3. `bmatrix.py` + tests.
4. Parity `dwi`.

## Decisions and measurements

(none yet)
