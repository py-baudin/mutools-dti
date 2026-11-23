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
  2b. (user) The tomio Bruker module must be **generic**, not DTI-specific: at minimum, read any header
     file (JCAMP-DX: `method`, `acqp`, `visu_pars`, `reco`, ... → dicts with typed values and arrays) and give
     a `tomio.Volume` for any image file (`2dseq`), with geometry. DTI knowledge (b-matrices, SE/STE) stays
     in `readers/bruker.py` here. Validated on **all the scans of the study**, not only the DTI ones.
     Survey of the study (2026-11-23, `visu_pars`), the cases the module must handle:

     | scans | method | core dim / size | word type | frame groups (`VisuFGOrderDesc`) |
     |---|---|---|---|---|
     | 2, 4 | FLASH localizer | 2D 192² | 16-bit int | 15 slices (`FG_SLICE`; 3 orientations: per-frame orientation) |
     | 5 | FieldMap | 3D 64³ | 32-bit int | none |
     | 6 | STEAM (spectroscopy) | 1D 2048 | 16-bit int | none: not an image → clear error or plain array, no DICOM export |
     | 8, 14, 38 | RAREVTR | 2D 64² | 16-bit int | 7 `FG_MOVIE` (TR series) |
     | 9, 39 | MSME | 2D 128² | 16-bit int | 64 `FG_ECHO` × 6 `FG_SLICE` (echo fastest) |
     | 10, 11 | MRF (user method) | 3D 128²×32, 192²×32 | 16-bit int | 2–3 `FG_CYCLE` |
     | 12, 13 | MRF (user method) | 3D 128²×16 | 16-bit int | none |
     | 16, 18, 19, 35, 36 | CEST RARE (user method) | 2D 64² | 16-bit int | 23–31 `FG_CYCLE` |
     | 17 | CEST RARE | — | — | no reconstruction (`pdata/` empty): reported, not a crash |
     | 20–27 | DtiEpi | 2D 96² | 16-bit int | 5 `FG_SLICE` × 14 (or 3) `FG_DIFFUSION` |
     | 28, 30–33 | FLASH single slice | 2D 128² | 16-bit int | none |

     Requirements from this: word types and byte order (`VisuCoreWordType`, `VisuCoreByteOrder`); per-frame
     slope/offset (`VisuCoreDataSlope`, `VisuCoreDataOffs`) → float values; frame groups → extra axes in
     `VisuFGOrderDesc` order (slices stacked into the 3rd spatial axis when they are parallel and evenly
     spaced; otherwise one volume per slice package / orientation); geometry from `VisuCoreExtent`,
     `VisuCorePosition`, `VisuCoreOrientation` (+ slice gap/thickness), in the same patient frame as the
     DICOM reader; complex frame types (`VisuCoreFrameType`) supported even if absent here.
     **Check on every scan**: `tomio` volume vs the scan's DICOM export (`pdata/1/dicom`, read with
     dicomstack): same shape after grouping, pixel values × rescale equal (rel 1e-6), same spacing, origin
     and orientation; scan 6 (no DICOM) and 17 (no `2dseq`) handled explicitly. Tests in tomio use small
     synthetic ParaVision folders (no real data in the repo); the whole-study check is a script outside the
     repos (`DATA_ROOT\parity\check_bruker.py`), results table in this file.
  3. `DATA_ROOT\data\20261118_090141_test_mrf_vivo2_1_1\` is the same study as the one in
     `mou004.20261118\DICOM\`: use the `mou004.20261118` path (machines index `mou004.20261118`).
- 2026-11-23: **tomio Bruker module done** (tomio branch `bruker`, off `elastix-next` to keep its fixes; user).
  `tomio.bruker`: `read_params` (any JCAMP-DX file → dict: int/float/str, tuples for structs, numpy arrays
  shaped as declared, lists of str / tuples; `@n*(v)` compression), `list_scans` (number, name without
  " (E<n>)", method, path, recos), `read` / `read_stacks` (2dseq → `Volume` (x, y, z, *frame groups)),
  `read_frames` (raw frames, any frame type), `frame_groups` (name, size, comment, dependent params per
  element, e.g. `VisuAcqDiffusionBMatrix` for `FG_DIFFUSION`). Findings that fixed the design:
  - geometry: ParaVision's DICOM export has ImagePositionPatient = `VisuCorePosition` and
    ImageOrientationPatient = rows 0–1 of `VisuCoreOrientation`, in LPS: copied as is (origin = first voxel
    centre, transform = orientation rows, z direction from consecutive slice positions);
  - `VisuCoreTransposition` (= 1 for 10 of the 15 localizer frames) needs no handling: the DICOM pixels equal
    the stored frames and the orientation already describes them;
  - per-frame geometry via `VisuGroupDepVals` (owner group of `VisuCorePosition` = the slice group); slices
    stacked when one orientation and evenly spaced along the normal, else per `VisuCoreSlicePacksSlices`
    package, else per slice; `read` raises if more than one stack (localizers 2/4: 3 stacks, `read_stacks`);
  - the DICOM export of the 32-bit field map (scan 5) is truncated to 16 bits (differences < 1 DICOM
    RescaleSlope): the check allows one quantization step when the DICOM has fewer bits than the 2dseq.
  - for the reader: `PVM_DwBMat` (method) and `VisuAcqDiffusionBMatrix` (visu_pars) differ in the sign of
    the xz/yz terms (different frames): to settle in `readers/bruker.py` (which frame the tensor fit needs).
  Tests in tomio: `test/test_bruker.py` (synthetic folders: parser, 2D slices × echoes with per-frame slopes,
  3D × cycles big-endian int32, single slice, 2 orientations, uneven slices, `FG_COMPLEX`, spectroscopy, no
  2dseq, wrong size, `list_scans`), 473 tomio tests pass.
- 2026-11-23: **whole-study check** `DATA_ROOT\parity\check_bruker.py STUDY` (pydicom per file rather than
  dicomstack: each DICOM file located in the tomio volumes from its own geometry, values compared per frame,
  every frame covered once): **all 30 imaged scans ok** (max rel diff ≤ 1.5e-10; scan 5 within one DICOM
  step), scan 6 (STEAM, spectroscopic, no DICOM) and 17 (no 2dseq) reported as `skip` with a clear error.

  | scans | volumes | result |
  |---|---|---|
  | 2, 4 | 3 × (192, 192, 5) | ok (3 stacks) |
  | 5 | (64, 64, 64) | ok (16-bit DICOM, ≤ 1 step) |
  | 8, 14, 38 | (64, 64, 1, 7) | ok |
  | 9, 39 | (128, 128, 6, 64) | ok |
  | 10, 11 | (128, 128, 32, 2), (192, 192, 32, 3) | ok |
  | 12, 13 | (128, 128, 16) | ok |
  | 16, 18, 19, 35, 36 | (64, 64, 1, 23–31) | ok |
  | 20–23 / 24–27 | (96, 96, 5, 14) / (96, 96, 5, 3) | ok |
  | 28, 30–33 | (128, 128, 1) | ok |
  | 6 / 17 | — | skip: spectroscopic / no reconstruction |
- 2026-11-23 (user, addon): `tomio.siemens`: `read_csa` (SV10 CSA image/series header → {name: value}) and
  `read_ascconv` (MrPhoenixProtocol → flat dict), replacing `mutools.io.io_csa` / `parse_CSA`. Checked on 60
  random files of dataset 1: 120 CSA headers, 10 800 elements equal to nibabel's `csareader` (strings
  stripped); ASCCONV consistent with `mutools.io.io_csa` (+ hexadecimal values as int, full quoted strings).
- 2026-11-23: **reader done**: `readers/bruker.py` + program `dti-parse-bruker` (D11 adapted: own chain
  `bruker_loader` → `dti_parse_bruker`, same `dwi` target; the DICOM loader of `dti-parse` cannot take a
  ParaVision folder). Options `--path` (study folder), `--scans 21,23,22` (machines: comma-separated, not
  space-separated: spaces are read as extra IDs), `--match` (scan name, `prefix:` / `suffix:`). Default
  selection: `method` has `PVM_DwBMat` **and** a nominal b > 0 (`PVM_DwBvalEach`): scans 24–27 have one
  "direction" with b = 0, so the plan's "at least one direction" was not enough. Explicit `--scans` on a
  non-diffusion / unreconstructed scan raises.
  - **b-matrix frame settled**: `VisuAcqDiffusionBMatrix` (visu_pars) = `PVM_DwBMatPat` (method) = subject
    frame, the frame of `VisuCoreOrientation` / `VisuCorePosition`, i.e. the LPS geometry of the tomio volume
    and of the Siemens `[Bmatrix]` → used. `PVM_DwBMat` = gradient (read/phase/slice) frame, here z-mirrored
    (Foot_Supine). Scalar maps (MD, FA, RD, AD) are invariant to the choice; e1–e3 directions are not.
  - Series: one per scan, name `dwi_<se|ste>_scan<N>`, images `..._idir<NN>` (idir = position in
    `FG_DIFFUSION`, A0 first), sorted by (type, Δ, scan). Params: `type`, `difftime` (Δ, `PVM_DwGradSep`),
    `graddur` (δ, `PVM_DwGradDur`), `scan`, `mixtime` (`PVM_DwTm`, STE only; absent for SE). Rows: + `readout`
    1, `bmatrix` (Siemens order, s/mm²), `bvalue` = trace (= `PVM_DwEffBval`, A0: 4.7 / 16.3 / 74.9),
    `bvalue_nominal` (0 for A0, then 500/1000 per direction), `diffusion_direction` (`inv_bmatrix`), `bruker`
    (scan name, frame comment, method).
  - Tests: `tests/test_reader_bruker.py` (synthetic study: 2 DTI scans, a b = 0 scan, an unreconstructed
    scan, a localizer; selection rules, fields, values, geometry, handler round trip, tensor fit on a signal
    simulated from the effective b-matrices recovers MD within 2e-4). 61 unit tests pass.
  - Real data (`-d path=new dti-parse-bruker mou004.20261118 --path data/mou004.20261118/DICOM/<study>
    --scans 21,23,22`): 2 s, `new\mou004.20261118\dwi` = 42 volumes (96, 96, 5) + `metadata.yml`.
  - Dependency: needs tomio with `tomio.bruker` (branch `bruker`, not released; `tomio>=0.2` in pyproject
    unchanged until a tomio release, D15).
- 2026-11-23: **run on the subset** (step 4; `dti-process` blocked, step programs instead):
  `-d path=new dti-denoise mou004.20261118` (57 s), then `dti-tensor mou004.20261118 --input dti_denoised
  --mask otsu` (3 s). Two problems found and fixed (user: "do the vectorized fit and the Otsu mask"):
  - **B8 bites**: the global CG tensor fit (kept for parity) did not converge: on scan 21, 8 052 tissue
    voxels, cost 15.1761 → 15.1758 in 1 000 iterations, scipy default `maxiter` = 200 × 7 × voxels (~11 M):
    endless run. Replaced by a per-voxel Levenberg-Marquardt, vectorized over voxels (`tensor._fit_lm`:
    batched 7×7 solves, Marquardt scaling, per-voxel stop on relative cost decrease < 1e-10, `maxiter`
    100). Moved here from phase 10a (the `dti_fit` parity was already passed). Dataset 1 rerun
    (`dti_fit~lm`, 9.5 s) vs baseline: 41/45 pass `--p99 1e-4`, maps (MD, FA, RD, e1–e3, S0) equal to
    ≤ 5e-11 rel, masks / valid voxels identical; the 4 `resids` fail only on relative difference of values
    at machine precision (abs ≤ 9e-13), as in the phase 5 parity (report `baseline_logs\cmp_fit_lm.md`).
  - **no fit mask**: ParaVision magnitude images are > 0 everywhere (background noise ~1–2, tissue 20–150),
    so `b-min > 0` kept the whole field of view. New `dti-tensor --mask positive|otsu` (default `positive`,
    dataset 1 unchanged): `otsu` also keeps b-min > Otsu threshold of its positive voxels
    (`tensor.otsu_threshold`, threshold at the upper edge of the class-0 bin). `pipeline.run(tensor_params=)`.
  Tests: + per-voxel fit on low noisy signal (cost ≤ LSQ init and ≤ truth, voxel independence), Otsu,
  pipeline Otsu mask; 64 pass.
- 2026-11-23: **sanity checks** (step 5; `DATA_ROOT\parity\sanity_mouse.py`, overview
  `parity\baseline_logs\mou004_dti_overview.png`, slice 3 of 5). Diffusivities in µm²/ms, inside the Otsu
  mask (one leg cross-section, bone / vessel excluded):

  | scan | Δ (ms) | mask vox | invalid | MD p50 [p5–p95] | RD p50 [p5–p95] | AD (e1) p50 | FA p50 [p5–p95] | resid p50 |
  |---|---|---|---|---|---|---|---|---|
  | 21 SE | 10.5 | 6 866 | 1 | 1.13 [1.00–1.22] | 0.98 [0.84–1.07] | 1.44 | 0.25 [0.19–0.33] | 0.020 |
  | 23 STE | 40 | 6 751 | 0 | 1.08 [0.86–1.31] | 0.88 [0.65–1.11] | 1.48 | 0.32 [0.21–0.47] | 0.041 |
  | 22 STE | 150 | 6 599 | 11 | 0.93 [0.73–1.16] | 0.69 [0.49–0.94] | 1.40 | 0.43 [0.28–0.59] | 0.043 |

  - b-values: effective trace b of the A0 4.7 / 16.3 / 74.9 s/mm², nominal 500/1000 (reader, as `method`).
  - MD 0.9–1.1 µm²/ms: plausible for mouse muscle; FA 0.25–0.43 within 0.1–0.6.
  - Common valid mask (6 424 vox), medians: RD 0.98 → 0.88 → 0.69 decreasing with Δ (restricted
    diffusion), AD ~constant (1.45 / 1.48 / 1.40), FA rising; RD decreasing over the 3 Δ in 74 % of voxels,
    23 > 22 in 93 %.
  - No NaN / -1 blow-up: 0–11 invalid voxels (negative eigenvalue) per scan, no non-finite value.
  - RPBM not run (D12). Overview PNG checked by the user (2026-11-23): fine.
