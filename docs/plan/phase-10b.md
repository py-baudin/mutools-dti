# Phase 10b — Replace fwqpbo

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. New method written from scratch (user: the `~ndixon` attempt is not reused). Same interface as
   `fatwater/fwqpbo.py::reconstruct` (b0 map, R2\*, water/fat maps from the multi-echo b-min images).
   Method chosen with the user.
2. Validation vs fwqpbo on dataset 1: B0/R2\*/water maps in the mask, then FA/MD/RD.
3. Remove the `fwqpbo` extra and the last `mutools` import.

## Method (D27, user 2026-11-27)

New module `fatwater/ideal.py`, method name `ideal` (`dofs_b0`, `dti-dofs --method`). Inspired by the
first two stages of `Dev\fwsifs\src\fwsifs\fwsifs.py::pdff` (candidates, selection), followed by a
VARPRO + IDEAL-style fit. Written from scratch in numpy/scipy (no numba, no numexpr, no fwsifs import).

Context: 6 echoes, TE 1.11–12.19 ms (ΔTE ≈ 2.22 ms, uniform), 2.895 T, fat model `FatOlefinic`
(single 5.3 ppm peak, ≈ 74 Hz from water: fat-suppressed acquisition). The ambiguity is the water/fat swap
(a fat voxel looks like water with B0 shifted by ≈ 74 Hz); B0 aliasing (2π/ΔTE ≈ 450 Hz) is not the issue.

Signal model (per voxel): `s(t) = exp((i b0 - r2) t) · e^{iφ0} · (w + f · c(t))`, `c` the fat model,
`w, f` real (PCLS: one common phase φ0), one mono-exponential R2\* (as fwqpbo and as the DOFS R2\*
correction assume).

Stages:
1. **Candidates** (fwsifs stage 1): two initial guesses per voxel, water-dominant and fat-dominant
   (0.8/0.2 and 0.2/0.8 of the signal norm). A few iterations of: model phase `angle(A·wf)`, R2\* update
   from the magnitudes, magnitude NNLS for `wf`. Each candidate gives a B0 phasor from the consecutive-echo
   phase differences after removing its chemical-shift phase. Confidence per voxel from the best residual.
2. **Selection** (fwsifs stage 2): each voxel picks the candidate closest to a confidence-weighted box
   filter (in the mask) of the selected phasors; repeat, shrinking the filter (size in mm) when few voxels
   move. Gives the initial B0 (wrapped) and R2\*.
3. **Fit**: VARPRO (PCLS eliminates `w, f, φ0`) with a per-voxel linearized (Gauss-Newton / LM) update of
   `(b0, r2)`, plus a light B0 penalty `mu_b0 · (b0 - b0_filtered)` (confidence-weighted filter
   recomputed each iteration). R2\* clipped to `[0, r2_max]`. Fit run for the selection and for its flip;
   per connected region of the mask, the lower cost is kept (global swap, see 2026-11-27 below).

Decisions (user, 2026-11-27):
- no B0 unwrapping: B0 stays wrapped in (−π/ΔTE, π/ΔTE] (water/fat do not depend on it with uniform
  echoes; `_b0_B0map` is only saved);
- PCLS, single R2\*, decay in `t` (not fwsifs' `t²`; no water-susceptibility shift, no `ndb`);
- B0 penalty in the fit; R2\* masked median 3³ kept after the fit (as today).

Outputs as fwqpbo: `wmap`, `fmap` (magnitudes), `b0map` (rad/ms), `r2star` (1/s), `resids`
(‖pred − obs‖ / ‖obs‖). Tests: synthetic phantom (smooth B0 field, water/fat regions incl. pure fat,
R2\*, noise) — no swap, B0/R2\*/ff recovered; uniform echo-time check.

## Decisions and measurements

- 2026-11-27: step 1 done, method D27 above.
- 2026-11-27: step 2, implementation: `fatwater/ideal.py`, `dofs_b0(method="ideal")`, `dti-dofs --method
  ideal`; tests (phantom: no swap, B0/R2\*/ff; missing echoes; echo spacing). Missing echoes (NaN, twitches)
  skipped per voxel. Findings while tuning:
  - with a single-peak fat model, water at b0 and fat at b0 + Δ (Δ ≈ 74 Hz) give the same complex signal:
    no per-voxel criterion can choose (fwsifs' stage-1 residuals are equal for both candidates), only B0
    smoothness. First run on dataset 1: spatially consistent but globally swapped (ff median 0.89) →
    selection started from candidate 0, then fit of the selection and of its flip, lower cost per region;
  - selection filter radius 6 mm left a B0 jump where ff crosses 0.5 (phantom, 20 % swapped) → 20 mm
    (phantom swap-free; dataset 1 unchanged).
  b0 maps vs fwqpbo on dataset 1 (tm100, `p10a-B6b` registered input; `DATA_ROOT\parity\p10b_compare.py`,
  figure `DATA_ROOT\p10b\ff_resids.png`): ff median 0.100 (fwqpbo 0.130), |Δff| median 0.025, p95 0.21
  (5.7 % of voxels > 0.2, mostly slice z=7 where fwqpbo has a broad ff ≈ 0.3 region); B0 Δ median −0.0006
  rad/ms (p5/p95 −0.12/0.08); R2\* Δ median −0.8 1/s; NRMSE median 0.263 (fwqpbo 0.252, p95 0.54 vs 0.65);
  12 s vs 24–32 s. NRMSE > 0.2 in most voxels for both methods (whole slices 0, 6, 7): data/model, not
  method.
- 2026-11-27: phase errors (user: 20 % residual in water-only voxels is too large). Echo times 1.11, 3.33,
  5.55, 7.76, 9.98, 12.19 ms (row field `echo_time`). In water-only muscle voxels the magnitudes fit a mono-
  exponential to NRMSE 1.7 %, but each echo carries its own smooth phase error (not a linear ramp; echo 3
  ≈ −0.4 rad on average, up to −1 rad), already in `dti_parsed` (identical after denoise and registration):
  no single-B0 complex model fits it (fwqpbo neither). Decision (user): water, fat and R2\* from magnitude
  fits, as fwsifs' stage 1; the complex stages only choose the side (water- or fat-dominant) and give B0.
  - the candidate fixed-point scheme converges slowly (3913 voxels unconverged after 100 iterations,
    looser tolerances change ff by up to 0.24 at p99) → kept short (20 iterations, initialization), then a
    per-voxel Levenberg-Marquardt magnitude fit of (w, f, R2\*) (w, f >= 0), 30 iterations (vs 100: ff
    p99 0.0008), side enforced (w = f if it crossed);
  - dataset 1: NRMSE median 0.040 (water-only 0.015, p95 0.054; was 0.26); ff median 0.022 (complex 0.10,
    fwqpbo 0.13): muscle ff ≈ 0 and uniform over slices (the slice-dependent ff of the complex fits, e.g.
    z=7, was phase error taken as fat); residual 0.1–0.2 left at the subcutaneous fat and its edges;
    R2\* median 36 1/s; 15 s. Phantom unchanged (no swap).
  Downstream (`DATA_ROOT\p10b-ideal`: `p10a-B6b` parse/denoise/register outputs copied, then `dti-dofs
  --method ideal`, `dti-tensor`; `dti-roi` not run: no label file in that folder), muscle ROI of
  `work\<ID>\roi_dti` (`DATA_ROOT\parity\p10b_downstream.py p10a-B6b p10b-ideal`): b0 ff in muscles
  median 0.047 → 0.003 (p95 0.27 → 0.07); valid tensor voxels +15 to +49 per protocol (of ~10 000);
  FA median Δ 0.0000 (p5/p95 ±0.006), per-muscle median ΔFA within ±0.0006, MD/RD Δ ≤ 1e-4 µm²/ms: the
  tensor maps barely depend on the b0 method. New reference candidate `p10b-ideal`.
- 2026-11-27: step 3 done. `fatwater/fwqpbo.py` and `dofs._fwqpbo` removed; `method="ideal"` default in
  `dofs_b0`, `pipeline.dofs`, `dti-dofs` (only choice); extra `fwqpbo` removed from `pyproject.toml`; adapter
  test removed (92 tests). No `mutools` import left in `src/` or `tests/` (module docstrings still cite the
  ported mutools functions; `DEFAULT_CONFIG = "mutools.yml"` left for the phase 11 grep). Checked with
  `mutools` made unimportable: tests pass, and a default `dti-dofs` (no `--method`) on the `p10b-ideal`
  registered data reproduces its 404 DOFS files exactly. Reference `p10b-ideal` adopted (user).
- 2026-11-27: **review on FKRP (10 baseline visits, `2026_dti/fkrp`), D27 revised (user).** Ground truth: bdixon3pt
  PDFF (`1_mutools_dev/work/<id>.legs`, musegai segmentation; not registered to the DTI: per-muscle medians, 70
  visit x muscle samples; DOFS separates water and olefinic fat only, expected ff = k P / (1 - P + k P)).
  - Old fits (2023) = fwqpbo: rerun with the recovered adapter (worktree of `9f2d505^`) on the new inputs, same
    b0 ff (median |diff| 0.003-0.025): the ff differences come from the method, not the inputs.
  - Magnitude-stage ideal: right in lean muscle (ff ~ 0) but fails in fat-replaced muscle: mixed voxels split
    into ~0.2 / ~0.8 (hard jumps in the maps), e.g. GAS_MED at PDFF 0.83 -> ff 0.22 (fwqpbo 0.46); RMS residual
    of the olefinic fit for PDFF > 0.4: 0.19 (fwqpbo 0.10). The comparison of residuals with fwqpbo was not
    fair (magnitude vs complex, user). The complex stages alone (no magnitude stage) match fwqpbo.
  - The b0 method changes the tensor maps in fatty muscle (DOFS assigns water per pair from the b0 ff): pat003
    tm100 MD 1.63 (fwqpbo) vs 1.24 (magnitude ideal); the "tensor maps barely depend on the b0 method" above
    holds for lean data only (dataset 1).
  - Complex residual: in water voxels mostly perpendicular to the prediction (per-echo phase errors 0.1-0.25
    rad, random between images: no correlation between directions or mixing times, slice-dependent, heavy
    tails); in mixed voxels large at echoes 3-4 in magnitude too: model error. Per-voxel grid over a fat
    frequency offset: +20 Hz (~0.16 ppm) in almost every visit and muscle (IQR 10-15 Hz in fatty muscle),
    cost -50 to -63 % (B0 alone: 0-6 %), echoes 3-4 residual 0.15-0.17 -> 0.05-0.07; no anterior/posterior
    difference. Not the echo timing: the protocol's echo shifts (`sWipMemBlock.alFree[14..19]`) are 1.1, 3.3,
    5.5, 7.8, 10.0, 12.2 ms. Headers: phase partial Fourier 6/8, adaptive coil combine, b-min echoes are
    separate acquisitions 35 s apart (phase-error causes: motion, coil combine, partial Fourier, drift).
  - Decisions (user): (1) AIM reader echo times from the protocol (Siemens reader only), `echo_spacing` rtol 5 %;
    (2) fat frequency offset `ws` (cause unknown, not called a susceptibility shift) fitted as in fwsifs; the
    magnitude stage dropped (water/fat from the complex fit); both prototypes in one API: `ws="candidates"`
    (default: ws per voxel from a damped magnitude Gauss-Newton step in the candidate stage, selection and B0
    penalty on b0 + ff ws as fwsifs) and `ws="fixed"` (ws from `ws_start_hz` in stages 1-2, runs repeated from
    the global ws), `ws="off"`; mu_ws 10, ws filter 10 mm, start 20 Hz, range -50..100 Hz; (3) the per-echo
    phase correction (estimate and remove per-echo phase maps) not now.
  - Prototypes (scratch) vs PDFF, RMS of the olefinic fit all / PDFF > 0.4 / PDFF < 0.2: fwqpbo 0.047 / 0.096 /
    0.017; magnitude ideal 0.087 / 0.192 / 0.010; complex 0.049 / 0.103 / 0.018; ws per voxel, mu 10: 0.045 /
    0.086 / 0.024 (fixed start) and 0.046 / 0.086 / 0.026 (candidates). Phantom: candidates mode recovers ws in
    -10..+35 Hz from a 20 Hz start in one run (the fixed-start mode swapped part of the phantom with a wrong
    start: hence the repeated runs). Lean-muscle floor (~0.02-0.04) left: per-echo phase errors.
  - Port: the candidate ws step needed damping (`WS_DAMPING`, 1 % of an all-fat voxel's curvature): undamped,
    voxels with f ~ 0 walked to either bound depending on rounding (3.7 % of the voxels changed by a reordered
    product); damped, a 1e-12 input perturbation changes ff by < 1e-8. Tests: `test_ideal_ws` (both modes,
    ws 0 and 35 Hz from 20 Hz), `test_ideal_ws_off`; DOFS output `<protocol>_b0_ws`.
  - FKRP rerun with the revised pipeline (parse -> roi, `2026_dti/fkrp/work_ws`, report `report_ws`), vs the old
    fits (fwqpbo) in the legacy ROI, 280 visit x muscle x protocol means: MD -0.7 %, r 0.91 (magnitude-stage run:
    -4.2 %, r 0.48); FA -6.2 %, r 0.82 (magnitude-stage run: -4.0 %, r 0.92). Lean visits unchanged; the
    remaining differences are in the fatty visits (pat003, pat005, pat008: FA -0.02 to -0.09), with the phase
    10/10a changes (registration D26, B6 weights) and the per-direction DOFS without ws. b0 ff vs PDFF: RMS
    0.046 / 0.088 / 0.023 (all / PDFF > 0.4 / < 0.2), fwqpbo 0.047 / 0.096 / 0.017.
  - Open: the per-direction DOFS (`dofs.dofs`, dual-echo per pair) still uses the nominal olefinic frequency
    (no ws); per-echo phase errors.
- 2026-11-27: registration and per-direction DOFS with ws (FKRP).
  - No tm100 registration figure: tm100 is the reference group (D26, `shot="protocol"`), not moved; figures only
    for moved protocols. The "17 %" of the report is old vs new registered images: the new registration
    changes the images little (pat003: 0 % tm100, 1-3 % others), the old one by 17-21 % (pat003, every TM).
    NCC with the reference (pat003): old registration lowers it (tm100 mean 0.928 -> 0.916, min 0.764 -> 0.713;
    tm400 0.932 -> 0.919), new unchanged / slightly higher; pat001: both improve tm400 alike. The old pat003
    fits were made on misregistered images (inflated FA): the lower new FA there is plausible.
  - ws in the per-direction DOFS (`dual_echo(..., ws=)`, `dofs.dofs` passes the b0 ws; `work_wsd`, report
    `report_wsd`): worse, also in lean visits (all: FA +9.7 %, MD r 0.18; pat010 FA 0.313 -> 0.413). Cause:
    the fixed pairs `DOFS_PAIRS` = (1,5), (3,6), (2,4) are conditioned for 74 Hz: |cos t2 - cos t1| = 0.93 /
    1.65 / 0.92 at 74 Hz, 0.13 / 1.60 / 0.26 at 94 Hz (noise x4-7). Best-conditioned pairs at 94 Hz: 3+5
    1.92, 1+3 1.79, 3+6 1.60, 2+5 1.30, 1+2 1.17 (at 74 Hz: 1+4 1.76, 1+3 1.71, 4+6 1.70, 3+6 1.65). Not
    adopted; uncommitted, decision pending (pairs chosen by conditioning for the fitted ws, or a multi-echo
    fit per direction).
- 2026-11-27: per-direction DOFS from all 6 echoes (user): `dual_echo` generalized to 2 or more echoes (least
  squares on |s_k|^2 = u + v cos theta_k, exact closed form for 2), `dti-dofs --echoes pairs|all`
  (`pipeline.dofs(pairs="all")`), with the b0 ws. Unweighted (`work_wsa`): lean visits back in line, but pat010
  FA 0.368 (old 0.313): unflagged motion dropouts (single acquisitions at 0.1-0.5 of the signal over most of a
  slice, e.g. tm100 d4 echo 6); tm100 coverage 80 % (a twitch invalidated the whole group). Weighted (user):
  `dofs.echo_weighted_ls`, w1 = valid echoes, w3 = exp(-4 R2* t), w2 = min(1, smoothed observed / smoothed
  predicted)^4 from a first fit (sigma 3 mm, power 4, as the pair weights; vs the voxel maximum would
  down-weight the water-fat beat), second fit; group invalid below `dualecho.MIN_WEIGHTED_ECHOES` = 3 valid
  echoes. Prototype on 3 visits (pat010 d4 z1 water vs a dropout-free direction: 0.79 unweighted -> 0.92).
  FKRP (`work_wsw`, report `report_wsw`) vs old, 280 means: FA -4.2 %, r 0.915; MD +0.1 %, r 0.80 (pairs at 74 Hz
  `work_ws`: -6.2 %, r 0.82 / -0.7 %, r 0.91); pat010 FA 0.302, MD 1.45 (old 0.313, 1.44); tm100 coverage 96.1 %
  (old 93.4 %). Lean visits as old; fatty visits differ in MD (pat003 1.42, pat005 1.51, pat008 1.51; old 1.74,
  1.71, 1.58, with the old pat003 misregistered). Decision (user): `--echoes all` (weighted) is the default; the
  pairs stay as `--echoes pairs`. `docs/pipeline.md` written (user request; references to confirm).
