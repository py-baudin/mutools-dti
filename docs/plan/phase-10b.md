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
