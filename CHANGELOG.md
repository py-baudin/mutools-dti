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
- AIM reader: row field `echo_time` from the protocol of the series (`[CSASeriesHeaderInfo]`,
  `sWipMemBlock.alFree[14..19]`: 1.1, 3.3, 5.5, 7.8, 10.0, 12.2 ms) instead of the constants 1.11 ... 12.19 ms;
  `ideal.echo_spacing` accepts 5 % deviation from uniform spacing (was 2 %).
- `dti-denoise` on `DwiSeries` (`denoise.py`: port of the LPCA of `mutools.noise.lpca`, patch stage
  vectorized: ~5x faster, same results to 1e-15).
- `dti-dofs` on `DwiSeries` (`fatwater/`: fat model, dual-echo, DOFS).
- `dti-dofs --echoes all|pairs` (default `all`): per-direction water/fat from the 6 echoes in one weighted
  least-squares fit with the b0 fat frequency offset `ws` (`dualecho.dual_echo` for 2 or more echoes, weights;
  `dofs.echo_weighted_ls`: flagged echoes excluded, unflagged motion dropouts and late echoes down-weighted; a
  direction is invalid below 3 valid echoes). The version 1 echo pairs at 74 Hz: `--echoes pairs`.
- `fatwater/ideal.py` (`dti-dofs --method ideal`, default): b0 water/fat/B0/R2* separation written from scratch,
  replaces mutools' fwqpbo: water- and fat-dominant candidates, B0-smoothness selection with a global flip
  test, VARPRO fit of B0, R2* and a water-fat frequency offset `ws` (option `ws="candidates"|"fixed"|"off"`,
  default `candidates`: ws estimated per voxel from the magnitudes in the candidate stage, B0 smoothed as
  b0 + ff ws; ~ +20 Hz on the AIM data), water/fat from the complex fit. New DOFS output
  `<protocol>_b0_ws` (Hz). Checked against the bdixon3pt PDFF of 10 FKRP visits: per-muscle agreement as good as
  fwqpbo, better in fat-replaced muscle.
- `dti-tensor` on `DwiSeries` (`tensor.py`: `tensor_calc`, `eigenvalues`, `dti_metrics`;
  `pipeline.dofs_series`, `pipeline.fit_tensor`). `--testing` is now a boolean (`--testing True` still works).
- `dti-rpbm` (`rpbm.py`: `Dictionary`, `make_dictionary`, `match_robust`, `rpbm_params`, `fit_rpbm`;
  `pipeline.rpbm`): `--seed` (reproducible runs; B7), `--difftimes` default = mixing time + 16.3 ms,
  `--fit-method dictionary|lsq`, `--RPBM-dict` dictionary `.npz` (old files still load).
- `dti-tensor --mask positive|otsu`: fitted voxels of the b-min image, `otsu` for images with a positive noise
  background (ParaVision magnitude); `tensor.otsu_threshold`; `pipeline.run(tensor_params=...)`.
- `dti-roi` on `DwiSeries` (`pipeline.roi`).
- `pipeline.run`: chains the stages with switches (`denoise`, `register` (default on), `dofs`, `tensor`,
  `rpbm`); DOFS skipped for single-readout protocols (tensor then fitted on the first-readout magnitude).
- `dti-register` on `DwiSeries` with `tomio.elastix` (`registration.py`, `pipeline.register`): in-plane, onto
  the b-min image of the first readout and mixing time. New defaults: rigid, mutual information in a
  foreground mask, one transformation per protocol estimated on the summed magnitudes (`--preset
  old|rigid|affine|bspline`, `--shot protocol|none|<field>`, `--config FILE`; old behaviour: `--preset old
  --shot none`). Complex images resampled as magnitude and phase (unreliable DW phase). Denoise maps warped
  with their readout's b-min transformation; cause codes warped, voxels without data flagged `outside_fov`
  (new cause 3, later causes renumbered).
- `dti-regmaskSNR` on `DwiSeries` (`pipeline.snr_maps`): mean SNR map named `<protocol>_mSNR_b0_mean` (was
  `mSNR_b0_tm<mixtime>`); `--input dti_registered|dti_denoised`.
- Upstream target choice on the step programs: `dti-dofs --input dti_registered|dti_denoised|dti_parsed`,
  `dti-tensor --input dti_dofs|dti_registered|dti_denoised|dti_parsed`, `dti-rpbm --mask dti_denoised|dti_parsed`. Use
  `--branch` for a non-default chain (the output target does not record the choice).
- Authors in `pyproject.toml` and LICENSE: Pierre-Yves Baudin and Susanne S. Rauh.
- `README.md` (description, usage example) and `docs/pipeline.md` (methods of each stage, references,
  differences with version 1).

### Changed
- Target `dwi` (output of `dti-parse`, `dti-parse-bruker`) renamed `dti_parsed`: rename the `dwi` folders of
  existing outputs to `dti_parsed` (contents unchanged; image names `dwi_ste_...` kept).
- Packaging: `pyproject.toml` only; dependencies `tomio>=0.2`, `dicomstack>=2.0`, `machines`, numpy, scipy,
  matplotlib, pillow, pyyaml. No dependency on `mutools` (extra `fwqpbo` removed, phase 10b).
- `Formatter` accepts formats with literal text after the last field.
- Tensor fit (`tensor.tensor_calc`): independent per-voxel Levenberg-Marquardt, vectorized, instead of one
  conjugate-gradient minimization over all voxels (B8): the old fit did not converge on low-signal data
  (mouse, ParaVision); dataset 1 `dti_fit` unchanged to 1e-11.
- Invalid voxels (rule D24: flagged by the stage that detects them, excluded by every later stage):
  `invalid.py` cause codes; `DwiSeries.invalid` (uint8 per image voxel) replaces `satmask`; outputs with
  images write `<protocol>_invalid.mha` (4D) and `labels_invalid.txt` instead of the per-image
  `saturation_mask_*` files and the `satmask` row fields (old outputs still read). Denoising leaves invalid
  voxels out of the noise estimation and the LPCA patches and flags the background; DOFS flags twitches,
  its foreground, clipped and undefined pair values, skips invalid echoes in the b0 fit and invalid pairs in
  the averaging (a water value of 0 is now a value, not "missing"); the tensor fit uses only voxels with all
  images valid and positive (`dti_fit/<protocol>_invalid`, NaN metrics elsewhere); RPBM uses the tensor
  codes (`RPBM_invalid`).

- On-disk format 2 (`format.yml`): images written as one 4D volume per protocol (`<protocol>.mha`), NaN
  written as NaN (no longer -1). Outputs of the old layout are still read.
- Tensor fit: cause `bad_signal` for a negative, zero or non-finite signal in any image (a zero signal is
  fitted only by an infinite diffusivity: the fit diverged; phase 10a E6, replaces the phase 8 choice of
  fitting zeros); new cause `not_converged` (fit stopped by the iteration limit; the voxel stays in `_mask`,
  metrics NaN). Cause codes from `negative_eigenvalue` on shifted by one (12, RPBM 13, 14): re-run
  `dti-tensor` before `dti-rpbm` on older outputs.
- DOFS pair averaging (phase 10a, B6): weights (S_p / max_q S_q)^4 from the pair water maps smoothed over
  their valid voxels (σ 3 mm), max over the valid pairs (was: the ratio to a per-voxel 99th percentile over
  the pairs, NaN where one pair was invalid, then smoothed). The weighted mean is defined wherever one pair
  is valid; cause `weights` (code 8) removed, code 8 now unused (later codes unchanged).

### Fixed (phase 8)
- Voxels left in the tensor mask but not fitted (a non-positive direction) were written with FA 1, MD 0 and
  counted as valid (B9).
- R2* median filter: the NaNs outside the b0 fit mask spread into its edge voxels (masked median now).
- `dti_fit/<protocol>_invalid_voxels` renamed `<protocol>_valid_voxels` (it holds the valid voxels: B5, D9).

### Fixed
- `dti_denoised/*_mask` and `dti_dofs/nanmask` volumes are written with the image geometry (were spacing 1,
  origin 0).
- `dti_rpbm` maps are written with the image geometry (the old code looked up a missing `meta` attribute and
  wrote them without geometry).
- `dti_fit` FA: 0 instead of NaN for (near-)isotropic tensors, where rounding made `1 - I2/I4` slightly
  negative.

### Removed
- `dti-parse --which` (only STE was implemented).
- Unused code (not ported): `b0corr`, `snrcalc`, `quantize_matrices`, tensor stats, commented SE/noise parsers,
  `simple-ivim`.
