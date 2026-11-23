# Plan: mutools-dti refactor — index and status

Read this file first, then only the file of the phase being worked on. Context, design (data model,
switches), parity method, unit-test list and global decisions D1–D22: [overview.md](overview.md) (grep the
section you need).

Branch: `refactor`. Status values: `todo` · `in progress` · `done (date)` · `blocked (on what)` ·
`dropped (why)`. At the end of a step: its status line here and its decisions in the phase file, in the same
commit; the commit message names the step.

## Next (2026-11-23)
- Phase 9: user to check the overview PNG (`DATA_ROOT\parity\baseline_logs\mou004_dti_overview.png`), then
  phase 9 done (commit with the status lines). `dti-process` run when it exists (phase 7, blocked).
- Running: new `dti-rpbm --seed 0` (phase 6 step 4) from the baseline `dti_fit` / `dti_denoised` copied into
  `new\<ID>\`, log `parity\baseline_logs\dti-rpbm_new.log`, started ~18:30 (~90 min, slower while other
  runs share the CPU). Then `compare_outputs.py baseline/<ID>/dti_rpbm new/<ID>/dti_rpbm`, then phase 7
  "Parity reached" (ask about tag `v2.0.dev1`). Note: the rpbm parity uses the baseline `dti_fit` (old CG);
  the new per-voxel fit gives the same `dti_fit` to 1e-11 (`dti_fit~lm`).
- `dti-process` blocked on multi-output machines (phase 7).
- tomio must stay on branch `bruker` (the `mutools-dti` env uses tomio editable).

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
- Parity `dti_rpbm`, `roi_dti`: `roi_dti` done (2026-11-23); `dti_rpbm` waits for the baseline

## Phase 7 — [Switches, end-to-end parity without registration](phase-7.md)
- `pipeline.run` (switches) + smoke test: done (2026-11-23)
- `dti-process`: blocked (on multi-output machines, user)
- `--input` on step programs: done (2026-11-23)
- End-to-end `--no-register` vs `~noreg` baseline: done with the step programs (2026-11-23); rerun with `dti-process` when it exists
- `--no-denoise`, `--no-dofs` runs checked: done with the step programs (2026-11-23)
- Parity reached: todo (waits for the `dti_rpbm` parity, phase 6; tag `v2.0.dev1` to ask)

## Phase 8 — [Post-parity fixes](phase-8.md)
- B1 geometry: todo
- B2 mask overwrite: todo
- B3 R2* double filter: todo
- B4 in-place NaNs: todo
- B5/D9 `valid_voxels`: todo
- B6 weighted-mean normalisation: todo
- Target `dwi` renamed `dti_parsed` (D2): todo
- D18 on-disk format decided: todo
- D14 NaN as -1 replaced by a separate mask file: todo

## Phase 9 — [Dataset 2, mouse](phase-9.md)
- Input format and scan subset: done (2026-11-23): ParaVision via a tomio Bruker module, scans 21/23/22, `--scans`/`--match` selector
- tomio Bruker module, generic (any JCAMP-DX header, any `2dseq` → `tomio.Volume`) + tests in tomio: done (2026-11-23), tomio branch `bruker`; + `tomio.siemens` CSA reader (user addon)
- Module checked on all scans of the study vs their DICOM export (`check_bruker.py`): done (2026-11-23), 30 ok, 2 skip (6, 17)
- Reader + dummy-data test: done (2026-11-23), `dti-parse-bruker`
- Run on the subset (`dti-denoise` + `dti-tensor --input dti_denoised --mask otsu`; `dti-process` blocked): done (2026-11-23); needed the per-voxel tensor fit (B8, moved from 10a) and an Otsu mask
- Sanity checks + results note: done (2026-11-23), overview PNG to check by the user

## Phase 10 — [Registration with tomio](phase-10.md)
- `registration.py`, `dti-register`: todo
- `dti-regmaskSNR` rewritten: todo
- Validation vs old registration; `register=True` default: todo

## Phase 10a — [Rationalization and improvements](phase-10a.md)
- Analysis (clarity, efficiency, genericity; both datasets), findings table, user picks: todo
- Accepted items implemented (one commit each, before/after checks): todo

## Phase 10b — [Replace fwqpbo](phase-10b.md)
- Method chosen with the user (new, not `~ndixon`): todo
- Implemented, validated vs fwqpbo: todo
- `mutools` dependency removed: todo

## Phase 11 — [Cleanup and release](phase-11.md)
- `legacy/` deleted (D22): todo
- Final unused-code pass: todo
- Short user README, CHANGELOG (version decided by the user): todo
- `grep mutools` clean: todo
