# Plan: mutools-dti refactor — index and status

Read this file first, then only the file of the phase being worked on. Context, design (data model,
switches), parity method, unit-test list and global decisions D1–D22: [overview.md](overview.md) (grep the
section you need).

Branch: `refactor`. Status values: `todo` · `in progress` · `done (date)` · `blocked (on what)` ·
`dropped (why)`. At the end of a step: its status line here and its decisions in the phase file, in the same
commit; the commit message names the step.

## Next (2026-11-27)
- Phase 10b reopened (2026-11-27): FKRP review vs bdixon3pt PDFF, ideal revised (complex fit + fat frequency
  offset `ws`); open items in the phase 10b list. Dataset 1 not rerun with the revised ideal (reference
  `p10b-ideal` is from the magnitude-stage version). Then phase 11 (cleanup and release).
- Phase 10 done (2026-11-24): registration on by default, rigid per protocol (D26), chosen downstream in the muscle ROI; next phase 10a. Scripts: `DATA_ROOT\parity\compare_registration.py`, `run_phase10.sh`, `compare_downstream.py`.
- Tag `v2.0.dev1` on 42d3ebe (local, not pushed). `dti-process` moved to phase 11 (CLI refactor).
- tomio on branch `main` (branch `bruker` merged into it, 2026-11-27; the `mutools-dti` env uses tomio
  editable).

## Phase 0 — [Setup and baseline](phase-0.md)
- Questions to the user: done (2026-11-23), decisions D1–D21 in overview §7
- Old `dti-dofs` determinism check: done (2026-11-23), deterministic
- Conda env `mutools-dti`: done (2026-11-23)
- `DATA_ROOT\parity\compare_outputs.py`: done (2026-11-23)
- Baseline `dwi`, `dti_denoised`: done (2026-11-23)
- Baseline `dti_dofs`, `dti_fit` (from `work/` `dti_registered`): done (2026-11-23)
- Baseline `dti_rpbm` (seed 0): dropped (moved to phase 6, user)
- Baseline `~noreg` (`dti_dofs`, `dti_fit`): done (2026-11-23)
- `make_baseline.md` (commands, pip freeze, timings): done (2026-11-23)

## Phase 1 — [Skeleton and foundations](phase-1.md)
- New `src/`, old code moved to `legacy/` (D22; covers D4, D5): done (2026-11-23)
- `pyproject.toml` (extras `fwqpbo`, `test`), `setup.cfg` removed: done (2026-11-23)
- `catalog.py` (NanoDB order-preserving, Formatter) + tests: done (2026-11-23)
- `series.py` (`DwiSeries`) + tests: done (2026-11-23)
- tomio T1 fix (+ test in tomio), T2 checked: done (2026-11-23)
- `toolbox/handlers.py` (DwiSeries ↔ files) + round-trip test: done (2026-11-23)
- `plot.py`: done (2026-11-23)
- `toolbox/labels.py`: done (2026-11-23)
- machines mechanism for `--input` (D8): done (2026-11-23)
- `CHANGELOG.md`: done (2026-11-23)

## Phase 2 — [Parse, Siemens AIM](phase-2.md)
- Local `dicom_loader` / `dicom_filter`: done (2026-11-23)
- `readers/siemens_aim.py` (+ dicomstack checks T3): done (2026-11-23)
- `bmatrix.py` + tests: done (2026-11-23)
- Parity `dwi`: done (2026-11-23)

## Phase 3 — [Denoise](phase-3.md)
- `denoise.py` + tests: done (2026-11-23)
- `pipeline.denoise`: done (2026-11-23)
- Parity `dti_denoised`: done (2026-11-23)

## Phase 4 — [DOFS](phase-4.md)
- `fatwater/fatmodel.py`, `fatwater/dualecho.py` + tests: done (2026-11-23)
- `fatwater/fwqpbo.py` adapter (temporary): done (2026-11-23)
- `fatwater/dofs.py` + tests: done (2026-11-23)
- `pipeline.dofs`: done (2026-11-23)
- Parity `dti_dofs`: done (2026-11-23)

## Phase 5 — [Tensor](phase-5.md)
- `tensor.py` + tests: done (2026-11-23)
- `pipeline.fit_tensor`: done (2026-11-23)
- Parity `dti_fit`: done (2026-11-23)

## Phase 6 — [RPBM and ROI](phase-6.md)
- Baseline `dti_rpbm` (old code, seed 0; moved from phase 0): done (2026-11-23), 1 h 30 min
- `rpbm.py` (seed) + tests: done (2026-11-23)
- `pipeline.roi`: done (2026-11-23)
- Parity `dti_rpbm`, `roi_dti`: done (2026-11-23); `dti_rpbm` values identical, geometry added (B1)

## Phase 7 — [Switches, end-to-end parity without registration](phase-7.md)
- `pipeline.run` (switches) + smoke test: done (2026-11-23)
- `dti-process`: moved to phase 11 (CLI refactor, user, 2026-11-23)
- `--input` on step programs: done (2026-11-23)
- End-to-end `--no-register` vs `~noreg` baseline: done with the step programs (2026-11-23); `dti-process` run in phase 11
- `--no-denoise`, `--no-dofs` runs checked: done with the step programs (2026-11-23)
- Parity reached: done (2026-11-23), all steps without registration; tag `v2.0.dev1` (local)

## Phase 8 — [Post-parity fixes](phase-8.md)
- B1 geometry: done (2026-11-23), values identical, geometry only
- B2 mask overwrite: done (2026-11-23), only 6 `_ffmap` maps change
- B3 R2* double filter: done (2026-11-23), FA +0.001, wmean +1 to 5 %
- B4 in-place NaNs: done (2026-11-23), tm100 only; +2718 voxels in the tm100 tensor mask (old accidental exclusion; twitch rule decided in the audit)
- B5/D9 `valid_voxels`: done (2026-11-24), rename only
- B6 weighted-mean normalisation: moved to phase 10a (DOFS weighted averaging revised, user)
- Masked voxels: audit of every exclusion along the chain (cause, why): done (2026-11-24), table in phase-8.md; found B9; rule D24 (user)
- B9 unfitted voxels left in the tensor mask (FA 1, MD 0, valid): done (2026-11-24) with S5
- Invalid-voxel flow D24 (user, 2026-11-24), steps in phase-8.md:
  - S1 data model (`invalid.py`, `DwiSeries.invalid`, handlers): done (2026-11-24), values unchanged
  - S2 parse, S3 denoise: done (2026-11-24); tensor mask ~ denoise foreground (−14k voxels), FA +0.002 on the common mask
  - S4 DOFS, S5 tensor (B9), S6 RPBM: done (2026-11-24), one commit; + R2* filter NaN spread fixed
  - Zero signals fitted in the tensor (user): done (2026-11-24); 579 of 3462 voxels recovered, most others negative eigenvalue
  - S7 D14 NaN no longer -1: done (2026-11-24) with D18
- Target `dwi` renamed `dti_parsed` (D2): done (2026-11-24), values identical
- D18 on-disk format decided: done (2026-11-24), format 2: 4D images per protocol (user), `format.yml`; values identical
- D14 NaN as -1 replaced by a separate mask file: replaced by S1/S7 (cause-code volumes)

## Phase 9 — [Dataset 2, mouse](phase-9.md)
- Input format and scan subset: done (2026-11-23): ParaVision via a tomio Bruker module, scans 21/23/22, `--scans`/`--match` selector
- tomio Bruker module, generic (any JCAMP-DX header, any `2dseq` → `tomio.Volume`) + tests in tomio: done (2026-11-23), tomio branch `bruker`; + `tomio.siemens` CSA reader (user addon)
- Module checked on all scans of the study vs their DICOM export (`check_bruker.py`): done (2026-11-23), 30 ok, 2 skip (6, 17)
- Reader + dummy-data test: done (2026-11-23), `dti-parse-bruker`
- Run on the subset (`dti-denoise` + `dti-tensor --input dti_denoised --mask otsu`; `dti-process` blocked): done (2026-11-23); needed the per-voxel tensor fit (B8, moved from 10a) and an Otsu mask
- Sanity checks + results note: done (2026-11-23), overview PNG checked by the user

## Phase 10 — [Registration with tomio](phase-10.md)
- `registration.py`, `dti-register`: done (2026-11-24), old settings, D25 (`outside_fov` cause)
- `dti-regmaskSNR` rewritten: done (2026-11-24), `pipeline.snr_maps`
- Rigid settings compared (old ones may not be optimal, user): done (2026-11-24), candidate mi + foreground mask (downstream check pending)
- Downstream check (DOFS + tensor, muscle ROI): done (2026-11-24); per-image registration adds jitter; grouped transformations (`--shot`): rigid per protocol best
- Non-rigid step after the best rigid one (user): done (2026-11-24), affine / B-spline per image and per protocol: no clear gain over rigid per protocol
- Default settings and `register=True` (D20): done (2026-11-24), D26: preset `rigid`, `shot=protocol` (user)

## Phase 10a — [Rationalization and improvements](phase-10a.md)
- Analysis (clarity, efficiency, genericity; both datasets), findings table, user picks: done (2026-11-25), reference `ref10a`; all items except RPBM (E4, E5, D1)
- Accepted items implemented (one commit each, before/after checks; plan in phase-10a.md step 2):
  - C3 stale text: done (2026-11-25), text only
  - C2 drop reading old outputs: done (2026-11-25), identical; folders without `format.yml` refused
  - C4 dualecho zeros: done (2026-11-25), identical
  - C5 `inv_bmatrix` `eigh`: done (2026-11-25), identical except the sign of some `diffusion_direction`
  - C1 split `pipeline.dofs`, `fit_tensor` names: done (2026-11-25), identical
  - G2 protocol order, `reference_group`: done (2026-11-25), identical
  - G3 DOFS pairs by readout order: done (2026-11-25), identical
  - G1 protocol params from the readers (AIM field strength from `ImagingFrequency`, user): done (2026-11-25), 2.89 → 2.895 T: small DOFS/tensor change (FA ±0.0004), new reference `p10a-G1`
  - E3 registration resample (phasor as two real volumes): done (2026-11-26), resample ~9× faster; field-of-view edge ring only (phase was 0 there), medians identical, new reference `p10a-E3`
  - E2 LPCA patches chunked + threads: done (2026-11-26), identical; LPCA 3× faster, peak memory 7.7 → 2.4 GB
  - E1 Rician correction per-voxel convergence: done (2026-11-26), 16× faster; rounding-level change (FA ±3e-5), new reference `p10a-E1`
  - E6 tensor non-convergence: done (2026-11-26), zero signals → `bad_signal`, new cause `not_converged` (user: both); 108–176 fewer valid voxels per protocol (dataset 1), FA ±0.0003; new reference `p10a-E6`
- DOFS weighted averaging revised (incl. B6; user 2026-11-23): done (2026-11-27); Führes-style weights,
  swap rule dropped after review (user: it added fat to the water in fatty voxels); FA −0.0009 to +0.0029;
  new reference `p10a-B6b`

## Phase 10b — [Replace fwqpbo](phase-10b.md)
- Method chosen with the user (new, not `~ndixon`): done (2026-11-27), D27: fwsifs-style candidates and
  selection + VARPRO/IDEAL fit (PCLS, single R2*, B0 penalty, no unwrap), `fatwater/ideal.py`
- Implemented, validated vs fwqpbo: done (2026-11-27); magnitude fits (per-echo phase errors in the data),
  b0 ff in muscles 0.047 → 0.003, FA per muscle ±0.0006; reference candidate `p10b-ideal`
- `mutools` dependency removed: done (2026-11-27), extra and adapter removed; reference `p10b-ideal`
- Review on FKRP vs bdixon3pt PDFF: done (2026-11-27); magnitude stage dropped, fat frequency offset `ws`
  (default `candidates`), AIM echo times from the protocol; FKRP rerun `work_ws`, report `report_ws`
- Per-direction DOFS with ws: done (2026-11-27); all 6 echoes, weighted least squares, default
  `--echoes all` (fixed pairs ill-conditioned at the measured fat frequency); FKRP `work_wsw`, `report_wsw`
- Per-echo phase errors: todo (not now, user)
- `docs/pipeline.md` (methods and differences with version 1, user): done (2026-11-27); references to confirm

## Phase 11 — [Cleanup and release](phase-11.md)
- `legacy/` deleted (D22): todo
- Final unused-code pass: todo
- Single README with a succinct description of each part of the pipeline (user, 2026-11-23), CHANGELOG (version decided by the user): todo
- `grep mutools` clean: todo
- CLI refactor, incl. `dti-process` (moved from phase 7; multi-output machines): todo
