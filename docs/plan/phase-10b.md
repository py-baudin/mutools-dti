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
   recomputed each iteration). R2\* clipped to `[0, r2_max]`.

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
