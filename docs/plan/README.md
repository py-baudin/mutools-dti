# Plan: mutools-dti refactor â€” index and status

Read this file first, then only the file of the phase being worked on. Context, design (data model,
switches), parity method, unit-test list and global decisions D1â€“D22: [overview.md](overview.md) (grep the
section you need).

Branch: `refactor`. Status values: `todo` Â· `in progress` Â· `done (date)` Â· `blocked (on what)` Â·
`dropped (why)`. At the end of a step: its status line here and its decisions in the phase file, in the same
commit; the commit message names the step.

## Next (2026-11-24)
- Phase 8 in progress (user, 2026-11-23); then phase 10. Masked-voxel audit done; rule D24 (invalid voxels masked early, mask used downstream): steps S1â€“S7. Before/after method: phase-8.md (`run_phase8.sh`).
- Tag `v2.0.dev1` on 42d3ebe (local, not pushed). `dti-process` moved to phase 11 (CLI refactor).
- tomio must stay on branch `bruker` (the `mutools-dti` env uses tomio editable).

## Phase 0 â€” [Setup and baseline](phase-0.md)
- Questions to the user: done (2026-11-23), decisions D1â€“D21 in overview Â§7
- Old `dti-dofs` determinism check: done (2026-11-23), deterministic
- Conda env `mutools-dti`: done (2026-11-23)
- `DATA_ROOT\parity\compare_outputs.py`: done (2026-11-23)
- Baseline `dwi`, `dti_denoised`: done (2026-11-23)
- Baseline `dti_dofs`, `dti_fit` (from `work/` `dti_registered`): done (2026-11-23)
- Baseline `dti_rpbm` (seed 0): dropped (moved to phase 6, user)
- Baseline `~noreg` (`dti_dofs`, `dti_fit`): done (2026-11-23)
- `make_baseline.md` (commands, pip freeze, timings): done (2026-11-23)

## Phase 1 â€” [Skeleton and foundations](phase-1.md)
- New `src/`, old code moved to `legacy/` (D22; covers D4, D5): done (2026-11-23)
- `pyproject.toml` (extras `fwqpbo`, `test`), `setup.cfg` removed: done (2026-11-23)
- `catalog.py` (NanoDB order-preserving, Formatter) + tests: done (2026-11-23)
- `series.py` (`DwiSeries`) + tests: done (2026-11-23)
- tomio T1 fix (+ test in tomio), T2 checked: done (2026-11-23)
- `toolbox/handlers.py` (DwiSeries â†” files) + round-trip test: done (2026-11-23)
- `plot.py`: done (2026-11-23)
- `toolbox/labels.py`: done (2026-11-23)
- machines mechanism for `--input` (D8): done (2026-11-23)
- `CHANGELOG.md`: done (2026-11-23)

## Phase 2 â€” [Parse, Siemens AIM](phase-2.md)
- Local `dicom_loader` / `dicom_filter`: done (2026-11-23)
- `readers/siemens_aim.py` (+ dicomstack checks T3): done (2026-11-23)
- `bmatrix.py` + tests: done (2026-11-23)
- Parity `dwi`: done (2026-11-23)

## Phase 3 â€” [Denoise](phase-3.md)
- `denoise.py` + tests: done (2026-11-23)
- `pipeline.denoise`: done (2026-11-23)
- Parity `dti_denoised`: done (2026-11-23)

## Phase 4 â€” [DOFS](phase-4.md)
- `fatwater/fatmodel.py`, `fatwater/dualecho.py` + tests: done (2026-11-23)
- `fatwater/fwqpbo.py` adapter (temporary): done (2026-11-23)
- `fatwater/dofs.py` + tests: done (2026-11-23)
- `pipeline.dofs`: done (2026-11-23)
- Parity `dti_dofs`: done (2026-11-23)

## Phase 5 â€” [Tensor](phase-5.md)
- `tensor.py` + tests: done (2026-11-23)
- `pipeline.fit_tensor`: done (2026-11-23)
- Parity `dti_fit`: done (2026-11-23)

## Phase 6 â€” [RPBM and ROI](phase-6.md)
- Baseline `dti_rpbm` (old code, seed 0; moved from phase 0): done (2026-11-23), 1 h 30 min
- `rpbm.py` (seed) + tests: done (2026-11-23)
- `pipeline.roi`: done (2026-11-23)
- Parity `dti_rpbm`, `roi_dti`: done (2026-11-23); `dti_rpbm` values identical, geometry added (B1)

## Phase 7 â€” [Switches, end-to-end parity without registration](phase-7.md)
- `pipeline.run` (switches) + smoke test: done (2026-11-23)
- `dti-process`: moved to phase 11 (CLI refactor, user, 2026-11-23)
- `--input` on step programs: done (2026-11-23)
- End-to-end `--no-register` vs `~noreg` baseline: done with the step programs (2026-11-23); `dti-process` run in phase 11
- `--no-denoise`, `--no-dofs` runs checked: done with the step programs (2026-11-23)
- Parity reached: done (2026-11-23), all steps without registration; tag `v2.0.dev1` (local)

## Phase 8 â€” [Post-parity fixes](phase-8.md)
- B1 geometry: done (2026-11-23), values identical, geometry only
- B2 mask overwrite: done (2026-11-23), only 6 `_ffmap` maps change
- B3 R2* double filter: done (2026-11-23), FA +0.001, wmean +1 to 5 %
- B4 in-place NaNs: done (2026-11-23), tm100 only; +2718 voxels in the tm100 tensor mask (old accidental exclusion; twitch rule decided in the audit)
- B5/D9 `valid_voxels`: done (2026-11-24), rename only
- B6 weighted-mean normalisation: moved to phase 10a (DOFS weighted averaging revised, user)
- Masked voxels: audit of every exclusion along the chain (cause, why): done (2026-11-24), table in phase-8.md; found B9; rule D24 (user)
- B9 unfitted voxels left in the tensor mask (FA 1, MD 0, valid): todo (fixed by S5)
- Invalid-voxel flow D24 (user, 2026-11-24), steps in phase-8.md:
  - S1 data model (`invalid.py`, `DwiSeries.invalid`, handlers): done (2026-11-24), values unchanged
  - S2 parse, S3 denoise: done (2026-11-24); tensor mask ~ denoise foreground (−14k voxels), FA +0.002 on the common mask
  - S4 DOFS: todo
  - S5 tensor (B9), S6 RPBM: todo
  - S7 D14 NaN no longer -1: todo
- Target `dwi` renamed `dti_parsed` (D2): todo
- D18 on-disk format decided: todo
- D14 NaN as -1 replaced by a separate mask file: replaced by S1/S7 (cause-code volumes)

## Phase 9 â€” [Dataset 2, mouse](phase-9.md)
- Input format and scan subset: done (2026-11-23): ParaVision via a tomio Bruker module, scans 21/23/22, `--scans`/`--match` selector
- tomio Bruker module, generic (any JCAMP-DX header, any `2dseq` â†’ `tomio.Volume`) + tests in tomio: done (2026-11-23), tomio branch `bruker`; + `tomio.siemens` CSA reader (user addon)
- Module checked on all scans of the study vs their DICOM export (`check_bruker.py`): done (2026-11-23), 30 ok, 2 skip (6, 17)
- Reader + dummy-data test: done (2026-11-23), `dti-parse-bruker`
- Run on the subset (`dti-denoise` + `dti-tensor --input dti_denoised --mask otsu`; `dti-process` blocked): done (2026-11-23); needed the per-voxel tensor fit (B8, moved from 10a) and an Otsu mask
- Sanity checks + results note: done (2026-11-23), overview PNG checked by the user

## Phase 10 â€” [Registration with tomio](phase-10.md)
- `registration.py`, `dti-register`: todo
- `dti-regmaskSNR` rewritten: todo
- Validation vs old registration; `register=True` default: todo

## Phase 10a â€” [Rationalization and improvements](phase-10a.md)
- Analysis (clarity, efficiency, genericity; both datasets), findings table, user picks: todo
- Accepted items implemented (one commit each, before/after checks): todo
- DOFS weighted averaging revised (incl. B6; user 2026-11-23): todo

## Phase 10b â€” [Replace fwqpbo](phase-10b.md)
- Method chosen with the user (new, not `~ndixon`): todo
- Implemented, validated vs fwqpbo: todo
- `mutools` dependency removed: todo

## Phase 11 â€” [Cleanup and release](phase-11.md)
- `legacy/` deleted (D22): todo
- Final unused-code pass: todo
- Single README with a succinct description of each part of the pipeline (user, 2026-11-23), CHANGELOG (version decided by the user): todo
- `grep mutools` clean: todo
- CLI refactor, incl. `dti-process` (moved from phase 7; multi-output machines): todo
