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

- 2026-11-23: step 1 done. `tensor.py`: `tensor_calc(volumes, bmatrices, mask, return_lsq, tol)` ported as
  is (log-linear LSQ init + one global CG, B8 kept with a PARITY comment); the CG `disp` output replaced by a
  log line (D16); shape check of the b-matrices now raises (the old `assert ndir, 6 == ...` was a no-op).
  `eigenvalues(D)` split out; `dti_metrics` returns the maps and the valid-voxel mask (B5 kept, PARITY).
  `fill_volume` replaces `fillvolume`. Not ported: `save_stats`, `dti_stats` (D4), `inv_bmatrix` /
  `rearrange_bmatrix` (in `bmatrix.py`), the commented old `tensor_calc`.
- 2026-11-23: step 2 done. `pipeline.fit_tensor(series_list, return_lsq)`: one fit per series (sorted by
  `mixtime`), images = directions, b-matrices from the rows (`bmatrix`, Siemens order → rows), mask = b-min
  image > 0 (the old code took the `idir01` file by name: it is the b-min image, b≈27). Old output names;
  `_tensor` and `_invalid_voxels` kept as plain arrays (B1/B5, PARITY). `pipeline.dofs_series(rows, maps,
  suffix)` rebuilds the water series from the stored DOFS maps with the naming of `pipeline.dofs`
  (`DOFS_DIR_NAME`, shared): the `dti_dofs` target holds rows without images, so the program cannot use
  `data_to_series`. `handlers.data_rows` (rows with link fields, legacy completion) and
  `catalog.constant_fields` factored out. Program `dti-tensor` (`--avg`, `--testing` now a bool): writes the
  maps and the input rows unchanged (as the old code).
- 2026-11-23: step 3 done. `tests/test_tensor.py`: 6 tests (noise-free recovery LSQ 1e-12 / CG 1e-6; mask
  and non-positive signal; FA = 0 isotropic; FA/MD/e1–3/RD of a prolate tensor, clipping, no scaling;
  negative-eigenvalue voxels NaN and not valid; `dofs_series` + `fit_tensor` on synthetic data).
- 2026-11-23: step 4, parity `dti_fit` (input: baseline `dti_dofs`, copied into `new\`): **45/45** pass at
  `rtol=1e-9` (criterion was p99 rel < 1e-4), `metadata.yml` equal. Wall time 32 s (baseline 17 s).
- Phase 5 done: 45 unit tests pass.
