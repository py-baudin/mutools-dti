# Phase 10a — Rationalization and improvements

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

Added by the user (2026-11-23): after registration (phase 10), a pass over the whole pipeline for sections
that can be clearer, more efficient or more general. **No radically new methods** (new fat/water method:
phase 10b; no new diffusion models). The "Generalizations not recommended" of overview §2 still hold.

## Steps
1. Analysis of the whole pipeline (`src/mutools_dti`, readers to programs), on both datasets:
   - clarity: long functions, stage logic left in the toolbox wrappers, leftover `PARITY` workarounds not
     handled in phase 8, duplicated helpers, names;
   - efficiency: per-stage timings and profiles (cProfile) on dataset 1 and dataset 2; memory peaks;
   - genericity: AIM-specific constants and assumptions still in the stages (`ECHO_TIMES`,
     `FIELD_STRENGTH`, `DOFS_PAIRS`, `DIFFTIME_OFFSET`, readout/idir conventions) → protocol params filled
     by the readers, with the current values as defaults (overview P2).
   Output: a findings table in this file (item, gain, risk, effect on outputs), ranked; the user picks.
2. Seed items (to confirm in step 1):
   - ~~tensor fit: per-voxel solver instead of one global CG (B8)~~: done in phase 9 (2026-11-23, user);
   - RPBM: vectorized matching noise (needs a different noise stream: outputs change, seed kept; moved from
     phase 11);
   - DOFS: per-direction loop and pair averaging (vectorize over directions if the profile says so);
   - **DOFS weighted averaging of the pairs revised (user, 2026-11-23)**: weights (99th percentile over 3 pairs,
     B6, moved from phase 8), smoothing, saturated and NaN pairs; check the intent (Fuehres et al. 2023);
     use the masked-voxel labels of phase 8;
   - handler: remove `legacy_aim_fields` once old outputs are no longer read;
   - tensor without DOFS (`first_readout`): exclude saturated voxels.
   Not in scope: `fatwater/fwqpbo.py` (replaced in phase 10b).
3. Implementation of the accepted items, one commit each. Reference: new-code outputs of both datasets
   regenerated at the start of the phase. Pure refactors: identical outputs (`rtol=1e-9`); intended changes:
   before/after table (median FA/MD/RD in the mask) and the reason, as in phase 8.

## Decisions and measurements

### Step 1: analysis (2026-11-25)

Reference outputs regenerated at HEAD `edd9012`: `DATA_ROOT\ref10a\` (both subjects, `parity/run_profiled.sh`:
each program under cProfile + peak working set). The cProfile files miss most of the work, which machines runs
in its own threads, so the stage parts were timed in-process with `parity/bench_stages.py` (no machines).

| stage | dataset 1 (AIM) wall / peak | dataset 2 (mouse) wall / peak | where the time goes (in-process) |
|---|---|---|---|
| parse | 36 s / 0.9 GB | 0.5 s | dicomstack file loading 23 s (upstream) |
| denoise | 90 s / 1.7 GB | 13 s / 1.3 GB | `lpca_patches` 62 s (mouse 13 s), `rician_correction` 20 s (mouse 1.7 s) |
| register | 58 s / 1.0 GB | 8 s | `resample` 40 s (tomio pure-numpy cubic spline, magnitude + phasor of 168 images), estimate 1.3 s, QC figures 5 s |
| dofs | 42 s / 3.6 GB | (skipped) | fwqpbo b0 fit ~22 s (phase 10b); per-direction DOFS + averaging < 2 s |
| tensor | 6 s | 2 s | fit 2.3 s; 437–1127 voxels per protocol not converged after 100 iterations |
| rpbm (not in the default chain) | ~30 min (est.) | | 49 ms per voxel: legacy `randn` 26 ms, arithmetic 23 ms |

Findings (gain, risk, effect on outputs). Effect "identical" = `rtol=1e-9`.

| # | item | gain | risk | outputs |
|---|---|---|---|---|
| E1 | `rician_correction`: iterate only the voxels not converged yet (now: all voxels every iteration until a global `allclose`); `i0e/i1e` instead of `exp * iv` (same formula, no overflow) | denoise −20 s (dataset 1) | low | tiny change (per-voxel stop, < 1e-5 rel. on sigma2); before/after table |
| E2 | `lpca_patches`: patches in chunks, chunks in a thread pool (LAPACK `eigh` and matmul release the GIL) | denoise −40 s or more (12 cores), peak memory down | low | identical (same per-patch operations) |
| E3 | registration resample: one interpolation setup per transformation (`shot=protocol`: 42 images share it) instead of per image; or a faster spline in tomio (upstream) | register −30 s | medium (tomio change) | identical if the same spline is used |
| E4 | RPBM matching: in-place arithmetic (same noise stream) | rpbm −30 to 40 % | low | identical |
| E5 | RPBM noise: `Generator.standard_normal(float32)` | rpbm another −25 % | low | change (new stream; seed kept) |
| E6 | tensor: 437–1127 voxels per protocol not converged (+ overflow warnings in `cost_at`): find which voxels, fix the stop rule or flag them | correctness | low | change limited to those voxels |
| G1 | protocol params filled by the readers: `field_strength` (AIM: `ImagingFrequency`/γ = 2.895 T; or keep 2.89), `echo_times` (AIM: not in the standard tags: reader constant, CSA later), `difftime` (AIM: mixtime + 16.3; Bruker: `PVM_DwGradSep`, already read); `ECHO_TIMES`, `FIELD_STRENGTH`, `DIFFTIME_OFFSET` leave `pipeline`; `DOFS_PAIRS` stays a DOFS option | genericity (P2) | low | identical with 2.89; small DOFS change with 2.895 |
| G2 | one protocol order (`difftime`, then `mixtime`) and one `reference_group(series_list)` (b-min image, first readout, first protocol) instead of 4 copies (`reference_image`, `rpbm_mask`, `roi`, `dti_rpbm` mask name built by hand); `dofs` no longer needs `mixtime` | clarity, genericity | low | identical |
| G3 | DOFS echo pairs: echo i = i-th readout in sorted order (now `readouts.index(echo + 1)`: assumes readouts numbered from 1) | genericity | low | identical |
| C1 | `pipeline.dofs` (120 lines) split into the b0 part and the per-direction part; `fit_tensor` (`method = mask`, `mask` reused) | clarity | low | identical |
| C2 | drop reading the old outputs (no `format.yml`): `legacy_aim_fields`, `OLD_NAN`, `satmask` fallback, `parsed` input of `dti-dofs`, optional invalid in `dofs_series` (seed item "handler") | −80 lines | old baseline folders no longer usable as `--input` (parity scripts read them with tomio: unaffected) | identical |
| C3 | stale text: `first_readout` ("saturated voxels not excluded": they are, since D24 — **seed item "tensor without DOFS" already done**), `registration` module docstring (old settings described as default), `dofs.py` header (PARITY markers), "old layout" comments in `dti.py` | clarity | none | identical |
| C4 | `dualecho`: maps built as `0 * volume.real` (PARITY) → explicit zeros, NaN set by the caller outside the mask (already done in `dofs.dofs`) | clarity | low | identical (to check) |
| C5 | `inv_bmatrix`: `eigh` instead of `eig` (PARITY) | small | low | sign of `diffusion_direction` in the metadata only |
| D1 | RPBM uncertainties (PARITY): `a_corr_err = 6.29 / SV_err`, and absolute (`L_err`) mixed with relative (`a_err`, `kappa_err`, `SV_err`, `TD_err`, `TR_err`) values in the `RPBM_u*` maps: one consistent propagation (absolute) | correctness | low | `RPBM_u*` maps only |
| D2 | DOFS weighted averaging (B6): own step (README), after this table | | | change |

**User picks (2026-11-25): all items except the RPBM ones (E4, E5, D1 not done).** C2 accepted: old output
folders are no longer readable as `--input`.

### Step 2: implementation plan (2026-11-25)

Order: pure refactors first (each compared with the previous snapshot, starting from `ref10a`), then the
speed-ups, then the intended changes (each gives a new reference). One commit per item; the commit message
names the item (`phase 10a: C3 ...`).

Check after each item:
- `pytest` (unit tests updated with the item);
- full chain on both subjects: `bash parity/run_pipeline.sh <snapshot>` (DATA_ROOT; snapshot `p10a-<item>`),
  then `python parity/compare_outputs.py <previous>/<subject>/<target> <snapshot>/<subject>/<target>` for
  every target. Identical = default `rtol=1e-9`; intended changes: before/after table (median FA/MD/RD in the
  mask, `parity/medians.py`) + the reason, as in phase 8;
- timings for E1–E3 (`parity/bench_stages.py`, before/after).

| order | item | files | check |
|---|---|---|---|
| 1 | C3 stale text: `first_readout` docstring, `registration` module docstring, `fatwater/dofs.py` header, "old layout" comments of `dti.py` | pipeline, registration, fatwater/dofs, toolbox/dti | identical |
| 2 | C2 drop reading old outputs: `legacy_aim_fields`, `OLD_NAN`/`is_old_layout` in `load_volume`, `satmask` (field, `LINK_FIELDS`, `load_invalid` fallback, the `satmask` drop in `series_to_data`), `parsed` input of `dti-dofs`, optional invalid in `dofs_series`; handler docstring; tests of these paths removed | toolbox/handlers, toolbox/dti, pipeline | identical |
| 3 | C4 `dualecho`: `np.zeros` maps instead of `0 * volume.real` (PARITY note removed) | fatwater/dualecho | identical (else: explain, outside-mask values only) |
| 3b | C5 `inv_bmatrix`: `eigh` instead of `eig` (PARITY note removed) | bmatrix | identical images and maps; sign of `diffusion_direction` in the metadata may flip (`--extra-keys` or compare up to sign) |
| 4 | C1 `pipeline.dofs` split: `_dofs_b0(first, codes, ...)` (twitch, foreground, b0 fit, b0 maps) and `_dofs_directions(series, ...)` (pairs, averaging, water series); `fit_tensor`: `mask` argument kept, local names `method`/`mask` untangled | pipeline | identical |
| 5 | G2 `protocol_key(series)` (difftime, then mixtime; missing fields last) used by `dofs`, `fit_tensor`, `reference_image`, `rpbm_mask`, `roi`, `run`; `reference_group(series_list)` (first protocol, first readout: sub-series + b-min position) replaces the 4 copies; `dti_rpbm` uses `READOUT_NAME` instead of building the mask name | pipeline, toolbox/dti | identical (both datasets: same protocol order) |
| 6 | G3 DOFS pairs: echo i = i-th readout of the direction in readout order; error if a pair index exceeds the number of readouts | pipeline | identical |
| 7 | G1 protocol params from the readers: AIM reader writes `field_strength` (`ImagingFrequency`/γ), `echo_times` (reader constants), `difftime` (mixtime + 16.3); Bruker: `field_strength` (`BF1`/γ, if present), `difftime` already; `dofs` reads `field_strength`/`echo_times` from `series.params` (arguments override), `rpbm` the `difftime` param of each protocol (`difftimes` argument overrides); a missing param raises an error naming it ("re-run dti-parse"). **AIM field strength: `ImagingFrequency`/γ (2.895 T on dataset 1; user, 2026-11-25).** | readers, pipeline, toolbox/dti | intended small DOFS change (2.89 → 2.895 T): before/after table, new reference (`dti_parsed` metadata: new keys, `--extra-keys`) |
| 8 | E3 registration `resample`: the phasor resampled as two real volumes (real, imaginary) through tomio's fast path for real 3d global transforms, instead of the pure-numpy complex spline (40 s of 58 s) | registration | identical inside the field of view (to check: edge handling may differ, `outside_fov` voxels only); timing |
| 9 | E2 `lpca_patches`: patch stage in chunks of voxels (eigh, projections and per-chunk merge), chunks run in a `ThreadPoolExecutor` (`workers` argument, default `os.cpu_count()`); contributions merged in the same order | denoise | identical; timing, peak memory |
| 10 | E1 `rician_correction`: per-voxel convergence (iterate the active voxels only), `i0e/i1e` | denoise | intended tiny change: before/after table, new reference; timing |
| 11 | E6 tensor non-convergence: list the voxels (signal, invalid causes, iteration count, cost), fix the stop rule (e.g. relative step size, LM damping) or flag them (new cause, user), overflow warnings in `cost_at` silenced/avoided | tensor (+ invalid if a cause is added) | intended change on those voxels: before/after table, new reference |

Then the DOFS weighted averaging step (B6, README).

Not recommended: vectorizing DOFS over the directions (seed item: < 2 s of the 42 s, the rest is fwqpbo, phase
10b); skipping LPCA patches in the background (the denoise foreground is ~95 % of the volume: no gain);
float32 in LPCA (changes outputs for ~10 s).

### Step 3: implementation

- **C3 (2026-11-25)**: docstrings and comments only (`first_readout`: invalid codes kept, saturated voxels
  excluded by `fit_tensor`; `registration` module docstring: default preset `rigid` (D26), `CONFIG` = preset
  `old`; `fatwater/dofs.py` header: the two remaining `PARITY:` markers and where they are handled; `dti.py`:
  "old layout" comments now say what the metadata holds). No code change: pytest only (85 passed), no chain
  run. Left for their own items: `handlers.py` old-output text (C2), `dualecho` PARITY (C4), `bmatrix` PARITY
  (C5), RPBM PARITY markers (E4/E5/D1 not done).
- **C2 (2026-11-25)**: old outputs no longer read. `handlers`: `OLD_NAN`/`is_old_layout` (-1 decoding),
  per-image volume branch, `satmask` link field (`LINK_FIELDS`, `load_invalid` fallback, drop in
  `series_to_data`), `legacy_aim_fields` removed; `data_rows` raises on a folder without `format.yml` or rows
  without `protocol` (message: re-run the programs). `dti-dofs`: `parsed` input removed. `dofs_series`:
  `<protocol>_invalid` required. Tests: 3 old-output tests removed, 1 refusal test added (83 passed). Chain
  `p10a-C2` vs `ref10a`: all targets identical, both subjects. The AIM row field `dicom saturated voxels`
  (info only) stays.
- **C4 (2026-11-25)**: `dual_echo` maps start as `np.zeros` (input real dtype) instead of `0 * volume.real`;
  default mask `np.ones`. Outside the mask the maps now hold 0 instead of the input NaN: `dofs.dofs` reads
  them under the mask only. pytest 83 passed; chain `p10a-C4` vs `p10a-C2`: all targets identical, both
  subjects.
- **C5 (2026-11-25)**: `inv_bmatrix` uses `eigh` (ascending eigenvalues, no `argsort`); docstring: direction
  defined up to its sign. `test_inv_bmatrix_siemens_value` compares the direction up to sign (83 passed).
  Chain `p10a-C5` vs `p10a-C4`: all images, maps and ROI tables identical; `metadata.yml` differs only by
  whole-vector sign flips of `diffusion_direction` (subject 1: 84 of 168, subject 2: 6 of 42; checked with a
  sign-aware yaml walk), b-values identical. `diffusion_direction` is metadata only (the tensor fit uses the
  b-matrix).
- **C1 (2026-11-25)**: `pipeline.dofs` = input checks, b0 exclusions applied to every protocol, assembly;
  `_dofs_b0(first, codes, ...)` (twitch, foreground, b0 fit, b0 maps; returns `fit`, `foreground`, `fitmask`,
  `unfitted`) and `_dofs_directions(series, codes, b0, ...)` (pairs, averaging, water series, per-direction
  maps); pair names in `DOFS_PAIR_NAME`. Code order kept (`iv.flag`/`iv.inherit` only set unset codes: the
  first protocol flagged twice is unchanged). `fit_tensor`: `method = mask` alias dropped, local voxel mask
  named `fitted`. pytest 83 passed; chain `p10a-C1` vs `p10a-C5`: all targets identical, both subjects.
- **G2 (2026-11-25)**: `protocol_key(series)` (difftime, then mixtime; missing values last) used by `dofs`
  (no longer needs `mixtime`) and `fit_tensor`; `reference_group(series_list)` → (protocol series,
  first-readout sub-series, b-min position) used by `reference_image` (kept: thin wrapper), `rpbm_mask`, `roi`.
  `dti_rpbm`: mask name from `READOUT_NAME`; its first protocol still by mixtime from the rows, and `run`/`rpbm`
  still read `mixtime` for the RPBM diffusion times (G1). Same order on both datasets (AIM: tm100–400, no
  difftime; mouse: scan21/23/22 by difftime, as with mixtime-missing-as-0 before). New test
  `test_protocol_key_and_reference_group` (84 passed); chain `p10a-G2` vs `p10a-C1`: all targets identical,
  both subjects.
- **G3 (2026-11-25)**: DOFS echo i = i-th readout in readout order (stable sort), in `_dofs_directions` (images
  and pair codes) and in `_dofs_b0` (b-min images); before: `readouts.index(echo + 1)` (readouts numbered
  from 1; a missing echo silently skipped). A pair index beyond the number of readouts raises an error. New
  test `test_dofs_readout_order` (readouts 10..60, rows reversed: same maps and water series; 4 readouts:
  error; fails on the old code); 85 passed. Chain `p10a-G3` vs `p10a-G2`: all targets identical, both subjects.
- **G1 (2026-11-25)**: protocol params from the readers. AIM reader: params `difftime` = mixtime +
  `DIFFTIME_OFFSET` (16.3, moved from pipeline), `field_strength` = `ImagingFrequency` / `GAMMA` (42.577478
  MHz/T: 2.89497 T on dataset 1; user); row field `echo_time` = `ECHO_TIMES[readout - 1]` (moved from
  pipeline; error beyond 6 readouts). **Deviation from the step-2 plan: echo times are a row field (each image
  carries the echo time of its readout), not an `echo_times` protocol list** (fits G3: echo i = i-th readout).
  Bruker reader: `field_strength` = acqp `BF1` / `GAMMA` when present (7.0537 T on dataset 2; not used: no
  DOFS). `pipeline.dofs(echo_times=None, field_strength=None)`: from the data (`field_strength` of each
  protocol, `echo_time` of the rows in readout order), arguments override; missing → error naming the field
  ("re-run dti-parse"), helpers `protocol_param`, `row_values`. `rpbm(tensor_maps, protocols, ...)`:
  `protocols` = {protocol: diffusion time} (was {protocol: mixtime} + 16.3), `difftimes` still overrides;
  `run` and `dti-rpbm` read the `difftime` param (error if missing; `dti-rpbm` first protocol = smallest
  difftime). Tests: synthetic series carry the params, new `test_protocol_params_from_data`, Bruker dummy scan
  with `BF1`, RPBM test protocols as diffusion times (86 passed).
  Chain `p10a-G1` vs `p10a-G3` (`--extra-keys echo_time,difftime,field_strength`): all targets identical
  except dataset 1 `dti_dofs` (398/407 files: every water/fat map; masks, codes, `nanmask` identical) and
  `dti_fit`; dataset 2 identical. Tensor masks: 130–151 voxels per protocol move between fitted and
  `negative_eigenvalue` (both ways), a few `bad_signal`; fitted voxels 21277 → 21264, 22517 → 22503,
  21944 → 21945, 22461 → 22445. Medians (`parity/medians.py`, dataset 1):

  | protocol | FA before → after | MD | RD | wmean median |
  |---|---|---|---|---|
  | tm100 | 0.26363 → 0.26374 | 1.4364 → 1.4364 | 1.2324 → 1.2325 | 1003.2 → 1003.2 |
  | tm200 | 0.28397 → 0.28403 | 1.3521 → 1.3520 | 1.1385 → 1.1384 | 937.14 → 937.09 |
  | tm300 | 0.30390 → 0.30355 | 1.3058 → 1.3058 | 1.0823 → 1.0822 | 885.14 → 884.75 |
  | tm400 | 0.31671 → 0.31675 | 1.2576 → 1.2573 | 1.0294 → 1.0290 | 867.04 → 866.58 |

  Reason: field strength 2.89 → 2.89497 T (fat chemical shift in Hz in the b0 fit and the dual-echo model).
  New reference for the next items: `p10a-G1`.
- **E3 (2026-11-26)**: `registration.resample` resamples the unit phasor as two real volumes (real, imaginary;
  phase = `arctan2`) through tomio's fast path (SimpleITK, real 3d data, global transform), like the magnitude;
  before: complex phasor through tomio's pure-numpy `InterpolatorBSpline`. pytest 86 passed.
  **Not identical (small intended change, edge ring only)**: inside the field of view, ≥ 2 voxels from its edge,
  same values (phasor 4e-13, phase 3e-11 rad); in the one-voxel ring at the field-of-view edge (1125 voxels on
  one tm200 image, inside `field_of_view`: not `outside_fov`) the numpy spline returned a zero phasor (phase 0)
  while the magnitude (SimpleITK) was non-zero (8–30: background); now magnitude and phase come from the same
  interpolator. Chain `p10a-E3` vs `p10a-G1`: dataset 2 all targets identical; dataset 1 `dti_registered`
  differs (tm200–400; that ring), `dti_dofs` 2 of 407 files at 1.75e-9 rel (masks, codes identical),
  `dti_fit` masks identical, FA/MD/RD/e* < 1e-7 rel; `tensor`/`S0_fit`/`resids` differ much more in 12–19 voxels per
  protocol (all in the fit mask; tensor values up to 1e255): the non-converged voxels of E6 (a tiny input change
  moves them anywhere); `dti_snr_masked`, `roi_dti` identical. Medians (`parity/medians.py`): identical to all
  printed digits. Timing (`pipeline.register`, dataset 1, machine loaded: absolute times ~3× step 1):
  resample 136 → 15 s, register 170 → 32 s. New reference: `p10a-E3`. (`parity/bench_stages.py`: `load_target`
  passes `format.yml`, required since C2.)
- **E2 (2026-11-26)**: `lpca_patches(workers=None, chunk=1024)`: PCA stage (correlations, `eigh`, projections)
  on slabs along the first axis (about `chunk` patches each, copied from the sliding-window view), run in a
  `ThreadPoolExecutor` (`os.cpu_count()` threads); results written into one `filtered` array; merge unchanged
  (weights applied in place). Bitwise identical for any chunking and number of threads (new test
  `test_lpca_patches_chunks_identical`; 87 passed). Bench (42 volumes 96×96×9, one call, machine loaded):
  70 s / 7.7 GB peak → 1 thread 68 s / 2.3 GB, 12 threads 23 s / 2.4 GB (chunk 864: 23.5 s / 2.4 GB; 8000:
  24 s / 6.5 GB); remaining time: threaded PCA ~15 s, merge loop ~6.6 s (single thread; reordering it would
  change the sums). Chain `p10a-E2` vs `p10a-E3`: all targets identical, both subjects; program wall times
  dataset 1 denoise 69 s (step 1: 90 s), register 35 s (step 1: 58 s; E3).
- **E1 (2026-11-26)**: `rician_correction`: per-voxel fixed-point iteration (a voxel stops when `np.isclose(new,
  current)`, keeps the current SNR² and its correction factor; before: all voxels until a global `allclose`);
  `_khi` with `i0e`/`i1e` (`exp(-x/2) I_k(x/4)^2 = (i_ke(x/4))^2`: same formula, no overflow). New test
  `test_rician_correction` (exact Rice moments → SNR and σ² within 1e-3; per-voxel independence; zero variance);
  88 passed. On the captured calls of one denoise run: dataset 1 27 s → 1.7 s (24 calls), dataset 2 2.3 → 0.25 s;
  σ² rel. change ≤ 7e-6, SNR ≤ 1.6e-5; all voxels converge in ≤ 21 iterations (median 4–5).
  Chain `p10a-E1` vs `p10a-E2`: `dti_parsed` identical; every later target changes at rounding level
  (`--p99 1e-3` passes) except: `transform.yml` (parameters ~1e-6 rel.), a few denoised voxels up to 5.6 % (the
  quantized Rice SNR table: a σ² change of ~1e-6 moves them to the next bin; p99 4e-7), one voxel of dataset 1
  tm100 changes NaN status in the FA/MD/RD/e* maps (fit masks identical: 25612, 25364, 24984, 24925). Medians
  (dataset 1): FA tm100 0.26374 → 0.26375, tm400 0.31675 → 0.31678; MD, RD, wmean unchanged at 5 digits.
  Program wall time dataset 1 denoise 69 → 50 s. New reference: `p10a-E1`.
- **E6 (2026-11-26)**: diagnosis on the captured `tensor_calc` inputs of `p10a-E1` (dataset 1, 7 images per
  fit): of the 440–1127 voxels per protocol not converged after 100 iterations, ~98 % had ≥ 1 zero signal, and
  nearly every voxel with a zero signal failed (0–6 per protocol converged). A zero is fitted only by D → ∞: the
  cost decreases geometrically forever (with 1000 iterations almost none converge, max|D| median 0.019 → 0.023
  mm²/s). 110–176 per protocol ended positive-definite and stayed valid with diverging values (the ~579 voxels
  "recovered" by the 2026-11-24 zero-signal choice; the 1e255 tensors seen in E3). The other 2–65 per protocol had
  near-zero minimum signals (0.04–0.2) and mostly converge with more iterations. Dataset 2: all converged.
  **User (2026-11-26): both** — zero signals not fitted (`bad_signal`) and a new cause `not_converged`.
  Implementation: `tensor.fittable` = every signal finite and > 0 (`LOG_FLOOR` removed: plain log in the initial
  guess); `_fit_lm` returns `converged`, `tensor_calc` returns it last; `invalid.Cause.NOT_CONVERGED = 11`
  (chain order: after `below_otsu`; `negative_eigenvalue` 12, RPBM 13, 14: codes on disk shift, CHANGELOG);
  `fit_tensor` flags it before `negative_eigenvalue` (voxel kept in `_mask`, metrics NaN); overflow warnings of
  rejected trial steps silenced (`cost_at`, relative decrease). Tests: zero-signal test reversed, new
  `test_tensor_calc_not_converged`, pipeline test with zero → `bad_signal` and a `not_converged` case (89 passed).
  Chain `p10a-E6` vs `p10a-E1`: upstream targets identical except `labels_invalid.txt` (new cause); no
  `not_converged` voxel on either dataset; no overflow warning. Dataset 2: `_invalid` codes renumbered only
  (11 → 12), scan23 metrics ≤ 1.2e-6 rel. (initial guess: the 1 % floor no longer lifts small signals; same
  optimum within `tol`). Dataset 1 (valid voxels; `bad_signal`, `negative_eigenvalue` counts):

  | protocol | valid E1 → E6 | bad_signal | negative_eigenvalue | FA median | MD | RD |
  |---|---|---|---|---|---|---|
  | tm100 | 21265 → 21089 | 319 → 1387 | 4347 → 3455 | 0.26375 → 0.26400 | 1.4364 → 1.4357 | 1.2325 → 1.2313 |
  | tm200 | 22503 → 22371 | 219 → 692 | 2861 → 2520 | 0.28403 → 0.28403 | 1.3520 → 1.3516 | 1.1384 → 1.1375 |
  | tm300 | 21945 → 21837 | 185 → 619 | 3039 → 2713 | 0.30355 → 0.30330 | 1.3058 → 1.3052 | 1.0822 → 1.0814 |
  | tm400 | 22445 → 22280 | 222 → 683 | 2480 → 2184 | 0.31678 → 0.31662 | 1.2573 → 1.2562 | 1.0290 → 1.0276 |

  (`medians.py` wmean median rises, e.g. tm100 1003 → 1052: the DOFS maps are identical, the fit mask lost
  low-signal voxels.) Left as is: a few converged valid voxels still have max|D| 0.026–0.038 mm²/s (low signal;
  metrics clipped at `DIFF_MAX`). New reference: `p10a-E6`.
- **B6 DOFS pair averaging (2026-11-26) — TO VALIDATE (user) before going further.**
  Intent: the Fuehres et al. MRM 2023 paper was not found; related work of the same group (Gadjimuradov,
  Führes, Laun et al., MRM 2022, liver DWI) is weighted averaging against signal dropout: smooth weight maps
  relative to the best repetition, raised to a power. Diagnosis on `p10a-E6` (dataset 1; scripts
  `DATA_ROOT\parity\b6_stats.py`, `b6_zeros.py`): NaN weights (99th percentile over 3 pairs) on 0–42
  direction-voxels per protocol only (`weights` cause 0–35); no negative pair water; ~15 % of direction-voxels
  with 1–2 valid pairs. Main failure: **water/fat swaps**, pair water exactly 0 while the other pairs have
  water (> 50) in up to 10 % of voxels (tm100: pair 1 9.2 %, pair 2 1.8 %, pair 3 9.8 %), in fatty voxels
  (b0 ff median 0.7; pair fat 3–5× the other pairs' water). The old weights (smoothed ratio, power 4) handle
  them only partly (weighted mean 0.58–1.98× the other pairs, p5–p95) and favour the locally brightest pair.
  **User (2026-11-26): B6 fix + Führes-style weights + swap rule; a single valid pair is kept.**
  Implementation: `fw.swapped_pairs` (water 0 and another valid pair > 0; never the last valid pair; all-zero
  voxels kept); `fw.average_pairs`: weight (Ŝ_p / max_q Ŝ_q)^4, Ŝ_p = pair map smoothed over its valid
  voxels (`smooth_valid`, σ 3 mm), max over the valid pairs, equal weights where all Ŝ are 0; weighted mean
  defined wherever one pair is valid. Cause `swapped` = 8 replaces `weights` (later codes unchanged; pair
  maps only: a direction never becomes invalid by a swap). Tests: `test_average_pairs` exact weights, new
  `test_average_pairs_flat_and_single`, `test_swapped_pairs` (91 passed).
  Chain `p10a-B6` vs `p10a-E6`: upstream targets identical except `labels_invalid.txt`; dataset 2 identical.
  Dataset 1 (`b6_compare.py`, `b6_fa.py`, `b6_dirs.py`): 25k–44k swapped pair-voxels per protocol, spread
  evenly over the diffusion directions (half at b-min); where removed, the direction's water +9 % (tm100) to
  +18 % (tm400); `weights` voxels gone.

  | protocol | valid E6 → B6 | FA median | MD | RD |
  |---|---|---|---|---|
  | tm100 | 21089 → 21395 | 0.26400 → 0.27121 | 1.4357 → 1.4322 | 1.2313 → 1.2247 |
  | tm200 | 22371 → 22136 | 0.28403 → 0.28501 | 1.3516 → 1.3491 | 1.1375 → 1.1328 |
  | tm300 | 21837 → 21702 | 0.30330 → 0.30676 | 1.3052 → 1.3037 | 1.0814 → 1.0784 |
  | tm400 | 22280 → 22163 | 0.31662 → 0.32068 | 1.2562 → 1.2538 | 1.0276 → 1.0215 |

  Voxels valid in both: with a swapped pair (~10 %, b0 ff ~0.6) FA rises most (tm100 0.387 → 0.417, tm300
  0.370 → 0.393); without (b0 ff ~0.07) +0.0014 to +0.0046 (new weights only). **Open question**: removing
  zero-water outliers should lower FA (less noise), not raise it; possible cause: the remaining pairs of
  fatty voxels hold the opposite swap (fat as water), not detected. To validate: look at fatty voxels (maps /
  overview figure), decide whether to keep the change or adjust it. Candidate reference: `p10a-B6`
  (not adopted until validated).
  **Review (user, 2026-11-27): swap rule dropped, weights kept.** Slice with the largest weighted-mean change
  (`DATA_ROOT\parity\b6_slice.py OLD NEW OUT.png [--ffmax=0.2]`): tm100 idir01 slice 7, all the change in fat
  (subcutaneous ring, region by the bones), +200 to +700 where the true water is ~0: the zero-water pair was
  likely right and the remaining pairs held fat as water (opposite swap). Within b0 FF < 0.2 the largest change
  was a smooth band (+100 to +250) along the muscle/fat edge, from the weights (smoothing σ 3 mm), with few
  swapped voxels. Implementation: `swapped_pairs`, cause `swapped` and its test removed; code 8 unused (later
  codes unchanged). pytest 90 passed. Chain `p10a-B6b` vs `p10a-E6`: upstream targets identical except
  `labels_invalid.txt`; dataset 2 identical. Within FF < 0.2 the largest change is now ±100–200 on a few
  muscle-edge voxels (tm100 idir01 slice 1).

  | protocol | FA E6 → B6b | MD | RD |
  |---|---|---|---|
  | tm100 | 0.26400 → 0.26690 | 1.4357 → 1.4362 | 1.2313 → 1.2314 |
  | tm200 | 0.28403 → 0.28344 | 1.3516 → 1.3519 | 1.1375 → 1.1388 |
  | tm300 | 0.30330 → 0.30236 | 1.3052 → 1.3059 | 1.0814 → 1.0829 |
  | tm400 | 0.31662 → 0.31578 | 1.2562 → 1.2572 | 1.0276 → 1.0287 |

  Adopted (user, 2026-11-27); new reference: `p10a-B6b`.
