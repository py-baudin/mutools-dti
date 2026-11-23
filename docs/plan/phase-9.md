# Phase 9 — Dataset 2 (mouse)

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. Input decision at that time: user's DICOM export (→ `readers/dicom_dwi.py`, dicomstack fixes if needed)
   **or** a Bruker ParaVision I/O module in tomio (`method`/`visu_pars` JCAMP-DX, `2dseq` with per-frame
   slopes, geometry, diffusion parameters) used by a thin reader here.
2. Scan subset from the user; SE/STE type and Δ as parameters when not in the files.
3. Unit test on a dummy series (synthetic DICOM written with pydicom, or a synthetic ParaVision folder).
4. Run `dti-process --no-dofs --no-register` (DOFS auto-skipped anyway: single readout).
5. Sanity checks (no reference): b-values match the protocol; MD/RD plausible for mouse muscle (~1–2 µm²/ms
   at short Δ), RD decreasing with Δ for STE series; FA 0.1–0.6 in muscle; no NaN/-1 blow-up in the mask;
   overview PNG checked by the user. RPBM not run (D12). Results note in this file.

## Decisions and measurements

- 2026-11-23: data provided: `DATA_ROOT\data\mou004.20261118\DICOM\20261118_090141_test_mrf_vivo2_1_1\`
  (a folder with the same study name is also at `DATA_ROOT\data\20261118_090141_test_mrf_vivo2_1_1\`,
  not compared; to clarify with the user). It is a full
  ParaVision study: per scan `method`, `acqp`, `fid`, `pdata/1/{2dseq, visu_pars, reco}` **and** a DICOM
  export `pdata/1/dicom/*.dcm` (one 2D image per file, MR Image Storage). Diffusion scans (`Bruker:DtiEpi`,
  96×96, 0.167 mm in-plane, 5 slices, TR 3000 ms, 14 images = 2 A0 + 6 directions × b 500/1000):

  | scan | name | mode (`PVM_DiffPrepMode`) | Δ / δ (ms) | slice (mm) | effective b of the A0 (s/mm²) |
  |---|---|---|---|---|---|
  | 20 | DtiEpi_SpinEcho_ref_5slices_2mm | spin echo | 10.47 / 5 | 2 | 4.2 |
  | 21 | DtiEpi_SpinEcho_ref_5slices_1mm | spin echo | 10.47 / 5 | 1 | 4.7 |
  | 23 | DtiEpi_TD40_5slices | stimulated echo (TM in `PVM_DwTm`) | 40 / 3 | 1 | 16.3 |
  | 22 | DtiEpi_TD150_5slices | stimulated echo (TM 139.2) | 150 / 3 | 1 | 74.9 |
  | 24–27 | DtiEpi_TD40_..._TEspoil_* | stimulated echo, 3 A0 images, no diffusion directions | 40 / 3 | 1 | 15.3 |

  Likely subset (to confirm with the user): 21, 23, 22 (same 1 mm slices, Δ = 10.5 / 40 / 150 as in the
  plan); 24–27 are spoiler tests, not DTI.
- 2026-11-23: **the DICOM export has no diffusion information**: no `DiffusionBValue`, no gradient
  orientation, no b-matrix, no private elements; per-file `RescaleSlope`. b-values, directions, effective
  b-matrices (`PVM_DwBMat`, includes the imaging and spoiler terms: the A0 images have b up to 75 s/mm²),
  Δ, δ, TM and SE/STE are only in the ParaVision `method` file. Consequence for step 1: the reader needs
  `method` in any case. Options: (a) DICOM pixels (dicomstack) + `method` parsed for the diffusion table;
  (b) ParaVision only (`2dseq` + `visu_pars` + `method`), as a tomio Bruker module used by a thin reader.
  Leaning (b): one source, no DICOM ↔ `method` frame matching. User decides at the start of the phase. Use
  `PVM_DwBMat` for the tensor fit (not b·g·gᵀ: the effective b of the A0 is not 0).
- 2026-11-23 (user): decisions.
  1. Subset: scans 21, 23, 22 (Δ 10.5 / 40 / 150 ms, 1 mm slices). Add a scan selector on the input
     program, like `--series` / `--match` of `dicom_filter` (`toolbox/dicom.py`): `--scans N [N ...]`
     (ParaVision scan numbers, i.e. `E<N>`) and `--match` (substring of the scan name `ACQ_scan_name`, same
     `prefix:` / `suffix:` forms). Default: every diffusion scan of the study (`method` has `PVM_DwBMat`
     and at least one diffusion direction; this drops 24–27).
  2. Input format (b): ParaVision only (`2dseq` + `visu_pars` + `method`), through a Bruker module in tomio
     (separate repo, own tests) and a thin reader `readers/bruker.py` → `DwiSeries` (one per scan;
     `type` SE/STE from `PVM_DiffPrepMode`, `difftime` = Δ, `mixtime` from `PVM_DwTm` for STE, `bmatrix`
     from `PVM_DwBMat`, one readout, `idir` = order of the diffusion experiments). The DICOM export is not
     used. D11 (`dti-parse --source ... bruker`) adapted: the DICOM loader does not apply, so the ParaVision
     path gets its own loader/filter machines feeding the same `dwi` target (program name settled at
     implementation, e.g. `dti-parse` with `--source bruker` choosing the chain, or `dti-parse-bruker`).
  3. `DATA_ROOT\data\20261118_090141_test_mrf_vivo2_1_1\` is the same study as the one in
     `mou004.20261118\DICOM\`: use the `mou004.20261118` path (machines index `mou004.20261118`).
