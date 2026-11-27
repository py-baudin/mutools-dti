# mutools-dti refactor: overview

Date: 2026-11-23. Branch: `refactor` (created from `main` @ `6d3649a`).
Index and status: [README.md](README.md). Phase details: `phase-<n>.md`.

## 0. Goals and scope

1. Rewrite the package in readable, generic code: no hard-coded series names, mixing times or file names in
   the processing stages. The data model may change (§3).
2. Unit tests on the crucial functions only, **on dummy (synthetic) data only** (§6). Parity tests and scripts
   stay **outside the repo** (§4).
3. Remove the dependency on `mutools`. **Exception (temporary):** `mutools.fatwater.fwqpbo` (compiled QPBO
   library) stays, imported from a single adapter module, until parity is verified; it is then replaced by a
   new method written from scratch (Phase 10b).
4. I/O, interpolation and registration with `tomio` (>= 0.2) and `dicomstack` (>= 2.0). Bugs or missing
   features found in tomio/dicomstack are fixed in those repos (with a test there), not worked around here.
5. The `machines` API stays (toolbox, programs, targets, handlers, CLI `mutools-dti`).
6. Each optional block can be switched on/off: **denoising, registration, DOFS** (§3.3).
7. Parity with the current version on `aim.pat001.v1_bl.20200220`, **registration excluded**.
8. Then run on `20261118_090141_test_mrf_vivo2_1_1` (mouse, subset of scans, no DOFS).

Out of scope until parity: performance work, new methods, renaming the package.

## 1. Current state (measured 2026-11-23)

### Code
~2.3k lines. Stages are `machines` programs in `toolbox/dti.py` (893 lines):

| program | machine | input target(s) → output | mutools used |
|---|---|---|---|
| dti-parse | `dicom_loader`, `dicom_filter`, `dti_parse` | DICOM → `dwi` | toolbox.common.dicom, io.Volume |
| dti-denoise | `dti_denoise` | `dwi` → `dti_denoised` | noise.lpca, utils.imageutils |
| dti-register | `dti_register` | `dti_denoised`, `dwi` → `dti_registered` | registration.elastix, utils.arrayutils/imageutils |
| dti-regmaskSNR | `dti_regmaskSNR` | `dti_denoised`, `dwi`, `dti_registered` → `dti_snr_masked` | registration.elastix, io |
| dti-dofs | `dti_dofs` | `dti_registered` → `dti_dofs` | fatwater.fwqpbo/dualecho/fatmodel/utils |
| dti-roi | `RoiDTI` | `dti_denoised` → `roi_dti` | io.roilabels, toolbox.common.labels |
| dti-tensor | `dti_tensorcalc` | `dti_dofs` → `dti_fit` | io.Volume |
| dti-rpbm | `dti_rpbm` | `dti_fit`, `dti_denoised` → `dti_rpbm` | io.Volume |
| simple-ivim | `ivim` | stack → `ivim` | **broken**: imports `mutools_dti.ivim`, which does not exist |

Input targets are hard-wired: DOFS always reads `dti_registered`, the tensor fit always reads `dti_dofs`, so
no block can be skipped.

All outputs use `mutools.toolbox.common.handlers.default_handler` (one 3D `.mha` per volume with **NaN
written as -1**, `metadata.yml`, `transform.yml`, PNG images/figures, `labels.txt`). Volume names encode all
acquisition parameters (`dwi_ste_tm100_ro03_idir05`); stages rebuild them with `Formatter` and parse them with
`str.replace`. `dti_dofs` alone writes 400 files.

Unused (to delete, D4/D5): `b0corr.py`, `snrcalc.py`, `utils.quantize_matrices`, `tensorcalc.save_stats` and
`dti_stats`, commented SE/noise parsers, commented `dti_b0corr`/`dti_indices`, `toolbox/ivim.py`.

### Environment
- `python` on PATH (miniconda base) has neither mutools nor pydicom/SimpleITK.
- Conda env `mutools` has the working old stack: mutools 2.6.dev13, machines 1.4.dev9, **dicomstack 1.4.12,
  tomio 0.1.3** (editable installs whose metadata is older than the repos: dicomstack repo = 2.0.0, tomio
  repo = 0.2.0 on branch `elastix-next`). Keep this env untouched: it produces the baseline.
- Test suite: 1 test, **fails** (`NanoDB.first(unique=True)` does not exist).

### Data (stays where it is, never copied into the repo)
Root: `C:\Users\py.baudin\Documents\Projets\projects-2025\2025_diffusion\tests\` (`DATA_ROOT` below).

- `data\aim.pat001.v1_bl.20200220`: 3056 Siemens DICOM files. STE EPI DTI (`aim_ep2d_diff_TM*`),
  4 mixing times (100–400 ms) × 6 readouts (echoes) × 7 directions (1 b≈27 + 6 b≈400), magnitude + phase
  series, matrix 96×96×9, 2×2×9 mm.
- `work\aim.pat001.v1_bl.20200220`: May 2025 outputs (`dwi`, `dti_denoised`, `dti_registered`, `dti_dofs`,
  `dti_fit`, `roi_dti`; `~ndixon` = unfinished fwqpbo replacement attempt, not used). **Read-only.** Not the
  parity reference (§4); its `dti_registered` is the registration input for the DOFS baseline.
  `dti_registered/*.mha` and `dti_fit/*_tensor.mha` have spacing (1, 1, 1): geometry lost (bug B1).
- `data\20261118_090141_test_mrf_vivo2_1_1`: mouse, Bruker ParaVision raw study. The user exports the needed
  subset to DICOM; a Bruker reader in tomio may be written instead — both deferred to Phase 9. Protocol of
  the DTI scans (`Bruker:DtiEpi`, 96×96×5, 0.167 mm in-plane, single echo, magnitude only → no DOFS):

  | scan | mode | δ / Δ (ms) | slice (mm) | images | b-values |
  |---|---|---|---|---|---|
  | 20 | SE | 5 / 10.5 | 2 | 14 | 2 × b0 + 6 dirs × (500, 1000) |
  | 21 | SE | 5 / 10.5 | 1 | 14 | same |
  | 22 | STE | 3 / 150 | 1 | 14 | same (effective b up to 1339) |
  | 23 | STE | 3 / 40 | 1 | 14 | same |
  | 24–27 | STE | 3 / 40 | 1 | 3 | b≈0 only, varying spoiler |

## 2. Findings

### P1: correctness (fix after parity; keep the old behaviour until the parity checks pass)
- **B1. Geometry lost** in `dti_registered` volumes (elastix output) and in `*_tensor` (`np.stack`).
- **B2. `mask` overwritten in `dti_dofs`.** In the pair-averaging loop `mask = satmask == False` replaces the
  foreground mask; `make_ffmap(wmap, fmap, mask)` then uses the saturation mask of the previous direction for
  all later directions/mixing times. Affects `*_ffmap` outputs only.
- **B3. R2\* median-filtered twice** in `dofs.dofs_b0` (duplicated block); `r2star_unfiltered` is in fact
  filtered once. Changes `r2star` and every water map downstream.
- **B4. In-place NaNs on b-min volumes.** `vol[|vol| < 0.65 median] = nan` modifies the input volumes, so the
  idir01 volumes of the first mixing time also enter the per-direction DOFS with NaNs.
- **B5. `invalid_voxels` holds the valid voxels** (`fillvolume(~invalid, mask)`).
- **B6. `np.percentile(_wmaps, 99, axis=0)` over 3 pairs** is ~the max and is NaN wherever one pair is NaN
  → NaN weights fed to `np.ma.average`. Check intent (Fuehres et al. 2023).
- **B7. RPBM not reproducible**: random dictionary and noise without a seed. Add a `seed` parameter.
- **B8. Tensor fit: one global CG over all voxels** (cost averaged over voxels, global `tol`): the result in one
  voxel depends on the others and on the mask. Kept for parity (phase 5); **fixed 2026-11-23 (phase 9)**:
  per-voxel vectorized Levenberg-Marquardt (`tensor._fit_lm`), the global CG did not converge on the mouse data.

### P2: genericity / readability
- Hard-coded acquisition constants: `ECHO_TIMES`, `FIELD_STRENGTH = 2.89`, `DOFS_PAIRS`, bandwidth 1680,
  reference volume `dwi_ste_tm100_ro01_idir01`, `mixtime == 100`, `'tm100_ro01_mSNR_b0'`, `difftimes`
  default `[116.3, ...]` → protocol parameters with these defaults, read from DICOM when available
  (`MagneticFieldStrength`, `EchoTime`, `PixelBandwidth`).
- Selection by name parsing → selection on the acquisition table (§3.1).
- Hard-wired input targets → switches (§3.3).
- `dti.py` mixes machines plumbing and numerics → stages are plain functions, machines wrappers are thin.
- `dti_rpbm`: 16 output arrays allocated/reshaped by hand → dict of arrays.

### P3: cleanups when touching files
- Duplicate lines (`spacing = ...` twice in `dofs.dofs`), no-op `assert ndir, 6 == bmat.shape`,
  `options={'disp': True}` prints; `print` → `logging` in library code.

### Upstream issues (fix in tomio / dicomstack)
- **T1. tomio**: `read_volume(file, nan_as=-1)` raises `ValueError: cannot convert float NaN to integer` on
  integer volumes (uint8 masks). Fix: apply `nan_as` only to floating/complex data.
- **T2. tomio**: check `write_volume(..., nan_as=-1)` on complex volumes and bool masks, and 4D volumes.
- **T3. dicomstack 2.0**: check during Phase 2 (rescaling default, slice order, private Siemens fields).
- **T4. tomio**: `vol[..., [0, 2]]` (1d index array on the image axis) returned a plain array (geometry lost).
  Fixed with T1/T2 in tomio `da00ff3` (branch `elastix-next`). Known, not fixed: `read_volume(as_complex=True)`
  reads any real 4d volume whose last axis has size 2 as complex (matters for D18).

### Generalizations not recommended
- No plugin/registry system for readers or fitting methods: two readers and one tensor method do not justify
  it. A plain `if/elif` on the data source is enough.
- No pipeline engine or stage class hierarchy: `machines` is the pipeline engine; `pipeline.run` (§3.3) is a
  plain function with `if` blocks.
- One data class (`DwiSeries`), not a family of them; maps stay `dict[str, Volume]`.
- No numba/JAX: no stage is a bottleneck worth it (§8).

## 3. Design

### 3.1 Data model (proposal, D17)
`DwiSeries` (dataclass in `series.py`), one per **protocol** (one diffusion experiment: a mixing time for AIM,
a DICOM series for the mouse data):

| attribute | content |
|---|---|
| `name` | protocol name, e.g. `"dwi_ste_tm100"` |
| `signal` | `tomio.Volume` (x, y, z, n): the n images stacked on the last axis (complex for AIM) |
| `table` | `NanoDB` (`image name -> fields`, insertion order = order along axis 3 of `signal`): `bvalue`, `bvec`, `bmatrix` (row format `[xx, yy, zz, xy, xz, yz]`), `readout`, `idir`, `saturated` (count), plus source info (`SequenceName`, `SeriesNumber`...) |
| `params` | protocol-level values: `type` (`SE`/`STE`), `mixtime`, `difftime`, `echo_times`, `field_strength`, `bandwidth`, `pe_direction` |
| `invalid` | uint8 `Volume` (x, y, z, n), cause code per image voxel (`invalid.Cause`, 0 = valid; D24, phase 8 S1; was `satmask`, bool) |

Methods (few, plain): `select(*queries) -> DwiSeries` (NanoDB query on `table`, then the matching images
of `signal`), `groupby(field)`, `bmin()` (index of the b-min image), `with_signal(new_signal)`,
`to_dict()/from_dict()` (yaml-ready).

**NanoDB is kept (D21)** as the table implementation: dependency-free (~80 lines, tested), queries/groupby
are what the stages need (b-min, by readout/direction/type), and `name -> fields` is exactly today's
`metadata.yml`, so the handler maps series ↔ files without conversion. Change: guarantee that filtering keeps
insertion order (row i ↔ image i). Grouping *across* protocols (e.g. by mixing time) is a plain `sorted()`
on the list of `DwiSeries`, not NanoDB.

Stage outputs: `DwiSeries` for image-to-image stages (denoise, register, DOFS water maps), `dict[str, Volume]`
of maps per protocol for fits (tensor, RPBM), plus figures/images.

**On disk (D18)**: until parity, the handler writes a `DwiSeries` in **today's layout** (one 3D `.mha` per
image, names `dwi_ste_tm{mixtime:03d}_ro{readout:02d}_idir{idir:02d}`, `metadata.yml` with today's fields +
the new ones), and reads it back by grouping rows on `protocol`. Parity compares files directly. After parity,
decide whether to switch to one 4D `.mha` + `table.yml` per protocol (fewer files, simpler handler).

Common metadata (every reader fills it; stages use only these):

| field | AIM (Siemens) | mouse (DICOM export or tomio Bruker reader, to confirm) |
|---|---|---|
| `type` | `"STE"` | parameter per series |
| `mixtime` / `difftime` | from description / parameter | parameter (Δ = 10.5, 40, 150 ms) |
| `readout` | from sequence name | 1 |
| `echo_times` | parameter (`ECHO_TIMES`) | `EchoTime` |
| `idir` | as now (b-min = 1) | order of (b-value, direction) |
| `bvalue`, `bvec` | from `[Bmatrix]` (`inv_bmatrix`) | `DiffusionBValue`, `DiffusionGradientOrientation` |
| `bmatrix` | rearranged Siemens `[Bmatrix]` | `DiffusionBMatrix` if present, else b·g·gᵀ (check cross terms) |

### 3.2 Layout
```
src/mutools_dti/
    series.py         # DwiSeries
    catalog.py        # NanoDB, Formatter
    bmatrix.py        # inv_bmatrix, row-format conversions, (b, g) -> b-matrix
    readers/
        __init__.py   # read_dwi(stack or path, source="auto"|"aim"|"dicom") -> list[DwiSeries]
        siemens_aim.py  # AIM STE DICOM (dicomstack 2): magnitude*phase, saturation masks
        dicom_dwi.py  # generic DWI DICOM (Phase 9)
    denoise.py        # LPCA (port of mutools.noise.lpca)
    fatwater/
        fatmodel.py   # FatOlefinic, cshift_to_frequency (port, used paths only)
        dualecho.py   # dual_echo (port, used path only)
        ideal.py      # b0 water/fat/B0/R2* separation (phase 10b, replaced the fwqpbo adapter)
        dofs.py       # dofs_b0, dofs (pairs), average_pairs, make_ffmap
    tensor.py         # tensor_calc, dti_metrics
    rpbm.py           # dictionary, matching, process, fit_rpbm
    registration.py   # tomio.elastix wrappers (Phase 10)
    plot.py           # volumes_overview, checkerboard, plot_profiles
    pipeline.py       # stage functions + run() with switches (§3.3)
    toolbox/
        handlers.py   # default_handler (machines.MultiHandler + tomio), DwiSeries <-> files
        labels.py     # label files shipped with the package
        dti.py        # thin machines wrappers (same program/target names)
        toolbox.py    # Toolbox, CLI entry point (unchanged)
tests/                # unit tests, dummy data only
legacy/               # old package, read-only reference (D22), deleted in Phase 11
```
Outside the repo, in `DATA_ROOT\parity\` (D19): `compare_outputs.py`, `make_baseline.md`, `run_parity.py`
(stage-wise and end-to-end comparisons), `run_old_rpbm.py`.

Public names kept (D2): CLI `mutools-dti`, program names, target names, file names for dataset 1; except the
target `dwi`, renamed `dti_parsed` after parity (Phase 8).

### 3.3 Switches for optional blocks (D8)
- `pipeline.run(series, *, denoise=True, register=False, dofs=True, tensor=True, rpbm=False, **params)`:
  plain function chaining the stages with `if` blocks; DOFS is skipped automatically (with a message) when the
  protocol has a single readout.
- Program `dti-process IDS --denoise/--no-denoise --register/--no-register --dofs/--no-dofs
  [--rpbm] [--save-intermediate]`: runs `pipeline.run` from `dwi`, writes the final targets (`dti_fit`,
  optionally `dti_rpbm`) and, with `--save-intermediate`, the intermediate ones. Switches can also be set in
  the machines config file (`mutools.yml`).
- Step-by-step programs stay (`dti-denoise`, `dti-register`, `dti-dofs`, `dti-tensor`, `dti-rpbm`); each gets
  an `--input` parameter selecting its upstream target (`dwi`, `dti_denoised`, `dti_registered`, `dti_dofs`;
  default = today's input). Phase 1 checks how to do this in machines (parametrised input target, branch, or
  `variable` inputs); fallback: `dti-process` only for non-default chains.
- Default for `register`: `True` since Phase 10 (D20), settings: rigid (MI + foreground mask), one transformation per protocol (D26).

## 4. Parity method (scripts outside the repo, D19)

**Reference = fresh baseline from the current code** (`main` @ `6d3649a` + current mutools, env `mutools`),
generated in Phase 0 into `DATA_ROOT\baseline\`. `work/` is read-only and not the target: it matches the
baseline for `dwi`/`dti_denoised` but differs in a few hundred DOFS voxels (§8).

- **Stage-wise**: each new stage is fed the baseline output of the previous stage; its output is compared to
  the baseline output of the same stage. Registration is bypassed by feeding the DOFS stage the `work/`
  `dti_registered` (same input as the baseline).
- **End-to-end without registration** (Phase 7): baseline from the old code with a fake `dti_registered` =
  `dti_denoised` volumes + `dwi` saturation masks + metadata (all the old `dti_dofs` reads), on branch
  `~noreg`; compared with `dti-process --no-register`.
- `compare_outputs.py REF NEW [--rtol] [--atol]`: same file list; per volume: shape, NaN/-1 mask agreement,
  max abs diff, max and 99th-percentile rel diff inside the finite mask; `metadata.yml` key by key (floats
  with tolerance). Markdown table, non-zero exit code on failure. `--extra-keys protocol,satmask`: yaml keys allowed in NEW only
  (D23; added in Phase 2). Reads integer volumes without `nan_as`
  until T1 is fixed.
- Tolerances:

  | target | criterion |
  |---|---|
  | `dwi` | identical file list; `allclose(rtol=1e-9)`; metadata equal (floats 1e-12) |
  | `dti_denoised` | `allclose(rtol=1e-9)` (measured old-vs-old: 5e-13) |
  | `dti_dofs` | `allclose(rtol=1e-9)`, identical NaN masks (old code deterministic, §8) |
  | `dti_fit` | FA, MD, e1–3, RD: 99th pct rel diff < 1e-4 inside mask (global CG, B8) |
  | `dti_rpbm` | seed 0 in both versions (D6): `allclose(rtol=1e-6)` |

## 5. Phases

One file per phase:

- [Phase 0 — Setup and baseline](phase-0.md)
- [Phase 1 — Skeleton and foundations](phase-1.md)
- [Phase 2 — Parse (Siemens AIM DICOM)](phase-2.md)
- [Phase 3 — Denoise](phase-3.md)
- [Phase 4 — DOFS](phase-4.md)
- [Phase 5 — Tensor fit](phase-5.md)
- [Phase 6 — RPBM and ROI](phase-6.md)
- [Phase 7 — Switches and end-to-end parity without registration](phase-7.md)
- [Phase 8 — Post-parity fixes](phase-8.md)
- [Phase 9 — Dataset 2 (mouse)](phase-9.md)
- [Phase 10 — Registration with tomio](phase-10.md)
- [Phase 10a — Rationalization and improvements (user, 2026-11-23; no radically new methods)](phase-10a.md)
- [Phase 10b — Replace fwqpbo](phase-10b.md)
- [Phase 11 — Cleanup and release](phase-11.md)

## 6. Unit tests (crucial functions only, dummy data only)

| module | test |
|---|---|
| catalog | NanoDB filter/groupby/unique/first/single, order preserved by filters; Formatter |
| series | select/groupby/bmin; to_dict/from_dict round trip |
| toolbox.handlers | DwiSeries ↔ files round trip (complex + NaN as -1, bool mask, yml, labels) |
| bmatrix | `inv_bmatrix` round trip; Siemens ↔ row order; (b, g) → b-matrix |
| readers | Phase 9 reader on a dummy series (AIM reader is covered by parity, no dummy AIM DICOM) |
| denoise | σ recovered (Gaussian, Rician); LPCA reduces the error on a phantom |
| fatwater | `dual_echo` W/F on synthetic signals; `make_ffmap`; `average_pairs` with NaN/saturation |
| tensor | noise-free tensor recovered; FA/MD/RD on known tensors; invalid voxels |
| rpbm | `rpbm_calc_dt` limits; dictionary match on a noise-free curve |
| pipeline | `run` on a tiny synthetic single-readout series with each switch combination (smoke test) |

Tests write only to `tmp_path`. No real data in the repo, no data-dependent test in the repo.

## 7. Decisions (all confirmed by the user on 2026-11-23)

| id | decision | value |
|---|---|---|
| D1 | branch | `refactor` from `main`; commits only after the user agrees |
| D2 | package / CLI / program / target names | unchanged (`mutools_dti`, `mutools-dti`); exception (user, 2026-11-23): target `dwi` renamed `dti_parsed` in Phase 8, after parity (image names `dwi_ste_...` unchanged) |
| D3 | fwqpbo | temporary extra `fwqpbo = ["mutools"]`, lazy import in `fatwater/fwqpbo.py` only; replaced in Phase 10b by `fatwater/ideal.py` (D27, phase-10b.md); extra and adapter removed (2026-11-27) |
| D4 | unused code | not ported (D22) |
| D5 | `simple-ivim` | not ported (D22) |
| D6 | RPBM parity | old code run with `np.random.seed(0)`; new code `seed=0` |
| D7 | output names for dataset 1 | identical to the old ones until D18 is decided |
| D8 | skipping blocks | switches in `pipeline.run` / `dti-process`; `--input` on step programs (§3.3): machines variable input `@ma.input("input", [targets...], default=<today's input>, handler=...)` (checked in Phase 1); the output target does not record the choice: use `--branch` (or `-o`) for a non-default input |
| D9 | `invalid_voxels` (holds valid voxels) | kept until Phase 8, then renamed `valid_voxels` |
| D10 | dataset 2 | subset of scans (2026-11-23: scans 21, 23, 22); input format: tomio Bruker module (user, 2026-11-23) |
| D11 | dataset 2 input program | same `dti-parse`, `--source auto|aim|dicom|bruker`; 2026-11-23 (user): dataset 2 read from ParaVision files only (tomio Bruker module), scan selector `--scans`/`--match`; the DICOM export has no diffusion tags (phase 9) |
| D12 | RPBM on dataset 2 | not run |
| D13 | registration on dataset 2 | not in this plan |
| D14 | NaN on disk | `nan_as=-1` until parity; then (user, 2026-11-23) NaN no longer coded as -1 (Phase 8, done 2026-11-24: NaN written as NaN; invalid voxels in the cause-code volumes, D24) |
| D15 | tomio version | `tomio>=0.2` from the repo; Phase 10 may need branch `elastix-next` |
| D16 | logging | `logging` in library code, `print` only in toolbox wrappers |
| D17 | data model | `DwiSeries` per protocol (§3.1) |
| D18 | on-disk format | today's per-image layout until parity; Phase 8 (user, 2026-11-24): format 2, images as one 4D volume per protocol + `<protocol>_invalid`, marked by `format.yml`; old layout still read |
| D19 | parity scripts and baseline | outside the repo: `DATA_ROOT\parity\`, `DATA_ROOT\baseline\` |
| D20 | `register` default | `True` (Phase 10, 2026-11-24); settings D26 (phase-10.md) |
| D21 | NanoDB | kept, as `DwiSeries.table` (order-preserving); not used across protocols |
| D23 | names (user remark, 2026-11-23: name parsing will differ for Bruker data) | image names are opaque keys chosen by the reader (only the AIM reader knows `dwi_ste_tm..._ro.._idir..`); stages select on table fields only; links between files are explicit row fields in `metadata.yml`: `protocol` (rows → `DwiSeries`) and `satmask` (name of the saturation-mask file); derived names = protocol name + suffix built from fields. Legacy row fields kept unchanged until Phase 8 (incl. `bmatrix` in raw Siemens order); parity allows the two new keys |
| D24 | invalid voxels (user, 2026-11-24) | general rule: invalid voxels get a mask as soon as they are known (the stage that detects them), and every later stage uses that mask so they do not corrupt its results (no sentinel values such as 0 or NaN standing for "missing") |
| D22 | rewrite method (user, 2026-11-23) | new `src/mutools_dti` written from scratch; old package moved to `legacy/mutools_dti` (read-only reference, outside `src/`: not importable, not tested, not packaged), deleted in Phase 11 |

## 8. Baseline timings and reproducibility

Pre-plan measurement (2026-11-23, env `mutools`, old code on `main`, Windows laptop, scratch folder):

| stage | wall time | fresh run vs May 2025 `work/` |
|---|---|---|
| dti-parse (3056 DICOM) | 1 min 18 s | 181/181 volumes identical; metadata.yml floats differ at 1e-16 |
| dti-denoise | 4 min 25 s | max rel diff 5e-13 (float noise) |
| dti-dofs (from `work/` `dti_registered`) | 1 min 55 s | 99th pct rel diff ~1e-14, a few hundred voxels differ strongly (r2star: 91 NaN mismatches, B0map max abs diff 2.5) |
| dti-tensor | 31 s | 99th pct rel diff ~1e-12; 38–44 NaN mismatches per map (follow DOFS) |

- The old `dti-dofs` is **deterministic** (run twice: 400/400 files bit-identical) → strict DOFS tolerances.
- The differences from May 2025 do not come from mutools `fatwater` (same differences with `fatwater` from the
  2025-05-26 snapshot `93d08fa`). Not investigated further: `work/` is not the reference.
- Denoise is the slowest stage; no performance work before parity, except the vectorized LPCA patch stage
  (phase 3 decision).

## 9. Questions

Answered (2026-11-23): data stays in place; baseline in `DATA_ROOT\baseline\`; `~ndixon` not reused (fwqpbo
replacement starts anew); dataset 2 = mouse, subset, input format at Phase 9; unused code removed; reference
= fresh baseline of the current code; env `mutools-dti` OK; defaults D1–D16 OK; parity tests outside the
repo; data model `DwiSeries` (D17), on-disk layout (D18), parity folder (D19), register default (D20),
NanoDB kept (D21).

Open (asked when the phase starts):
- Phase 9: scan subset, input format, SE/STE type and Δ if not in the files.
- Phase 10b: method for the fwqpbo replacement.
