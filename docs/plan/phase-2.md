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

- 2026-11-23: step 1 done. `toolbox/dicom.py`: `dicom_loader` (`path`), `dicom_filter` (`series`, `study`,
  `match` with `prefix:`/`suffix:`), same parameters and checks; `series` passed as a list (dicomstack 2:
  list value = accepted values).
- 2026-11-23: step 2 done. `readers/siemens_aim.py` (`read(stack) -> list[DwiSeries]`, one per mixing time,
  sorted; rows sorted by (readout, idir) instead of the `SequenceName` string order); `readers/read_dwi(stack,
  source="auto"|"aim")`; program `dti-parse` (`--source`, D11; the old `--which` dropped: only `STE` was
  implemented). Row fields = old ones (D23) + `satmask` on saturated images. T3 (dicomstack 2.0): the
  baseline was made with the same dicomstack commit (`854c380`), so the same calls give the same values:
  `as_volume()` rescales by default (phase formula `pi * v / 4096` on rescaled values) and sorts slices by
  position, float64; `has_field("RescaleSlope")` tells magnitude from phase; `single("[Bmatrix]")`,
  `unique("[DiffusionGradientDirection]")`, `startswith`, `is_in` work as used. Geometry from `DicomVolume`
  (`spacing`, `origin`, `transform`: same convention as tomio) identical to the baseline.
- 2026-11-23: step 3 done. `bmatrix.py`: `siemens_to_rows`/`rows_to_siemens`, `to_matrix`, `inv_bmatrix`
  (PARITY: `np.linalg.eig` as the old code: it fixes the sign of `diffusion_direction`), `from_bvec` (b g gᵀ,
  for Phase 9). `tests/test_bmatrix.py`: 5 tests.
- 2026-11-23: step 4, parity `dwi` passed. `dti-parse` (env `mutools-dti`, 20 s, as the baseline) into
  `DATA_ROOT\new\`; `compare_outputs.py baseline/<ID>/dwi new/<ID>/dwi --extra-keys protocol,satmask`:
  **182/182 pass**; all 181 volumes bit-identical (max abs diff 0, geometry equal), `metadata.yml` equal
  except the 168 `protocol` + 13 `satmask` keys (D23; option `--extra-keys` added to `compare_outputs.py`).
- Phase 2 done: 26 unit tests pass.
