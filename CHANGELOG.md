# Changelog

## Unreleased (2.0.dev0)

Rewrite of the package (refactor plan: `docs/plan/`). The old package is kept read-only in `legacy/` until
the rewrite reaches parity.

### Added
- `DwiSeries` (`series.py`): the images of one diffusion protocol (4d signal), their acquisition table
  (`NanoDB`), protocol params and saturation masks.
- `catalog.py`: `NanoDB` (order-preserving filters, `groupby`, `unique`, `first`, `single`), `Formatter`.
- `toolbox/handlers.py`: tomio-based machines handler; `series_to_data` / `data_to_series`. Files are linked by
  explicit `metadata.yml` fields (`protocol`, `satmask`), never by parsing file names.
- `plot.py`: overview images, checkerboard, intensity profiles.
- Label files shipped in `toolbox/label_files/` (`toolbox/labels.py`).
- Unit tests in `tests/` (synthetic data only).
- `dti-parse --source auto|aim`; readers in `readers/` (Siemens AIM STE); `bmatrix.py`.
- `dti-denoise` on `DwiSeries` (`denoise.py`: port of the LPCA of `mutools.noise.lpca`, patch stage
  vectorized: ~5x faster, same results to 1e-15).
- `dti-dofs` on `DwiSeries` (`fatwater/`: fat model, dual-echo, DOFS); fwqpbo through a temporary adapter
  (`fatwater/fwqpbo.py`, extra `fwqpbo`).
- `dti-tensor` on `DwiSeries` (`tensor.py`: `tensor_calc`, `eigenvalues`, `dti_metrics`;
  `pipeline.dofs_series`, `pipeline.fit_tensor`). `--testing` is now a boolean (`--testing True` still works).

### Changed
- Packaging: `pyproject.toml` only; dependencies `tomio>=0.2`, `dicomstack>=2.0`, `machines`, numpy, scipy,
  matplotlib, pillow, pyyaml. `mutools` is only needed by the temporary extra `fwqpbo`.
- `Formatter` accepts formats with literal text after the last field.

### Fixed
- `dti_denoised/*_mask` and `dti_dofs/nanmask` volumes are written with the image geometry (were spacing 1,
  origin 0).

### Removed
- `dti-parse --which` (only STE was implemented).
- Unused code (not ported): `b0corr`, `snrcalc`, `quantize_matrices`, tensor stats, commented SE/noise parsers,
  `simple-ivim`.
