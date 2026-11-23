# Phase 0 — Setup and baseline

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. Create conda env `mutools-dti` (Python 3.12): editable installs of `tomio` (repo), `dicomstack` (repo),
   `machines` (repo), `mutools` (temporary, fwqpbo only), then `mutools-dti[test]`. Env `mutools` untouched.
2. Create `DATA_ROOT\parity\` with `compare_outputs.py` (prototype exists in the session scratch: per-file
   NaN mismatch, max abs, p99/max rel).
3. Baseline with the old code (env `mutools`, branch `main`) into `DATA_ROOT\baseline\`:
   - `dti-parse --path <aim>` → `dwi`; `dti-denoise` → `dti_denoised` (under cProfile: locate the ~170 s
     spent outside the computation, phase 3);
   - copy `work\...\dti_registered` → `dti-dofs` → `dti-tensor`;
   - `run_old_rpbm.py` (sets `np.random.seed(0)`, then runs `dti-rpbm`) → `dti_rpbm`;
   - fake `dti_registered` → `dti-dofs`, `dti-tensor` on branch `~noreg`.
   - Record commands, `pip freeze`, commits, timings in `make_baseline.md`.

## Decisions and measurements

- 2026-11-23, pre-plan runs (old code, env `mutools`, scratch folder): timings and comparison with the May
  2025 `work/` outputs in overview §8.
- 2026-11-23: old `dti-dofs` run twice on the same input → 400/400 files bit-identical (deterministic):
  strict DOFS tolerances.
- 2026-11-23: reference for parity = fresh baseline of current `main` + mutools, not `work/` (user).
- 2026-11-23, env `mutools-dti` (Python 3.12): editable installs of `epgpy3` (required by `mutools`, not on
  PyPI; same source as env `mutools`), `tomio`, `dicomstack`, `machines`, `mutools`, `mutools-dti`, plus
  `pytest` (the `[test]` extra comes in phase 1). Version drift vs env `mutools`: numpy 2.1.3 → 2.5.5,
  scipy 1.17.1 → 1.18.1, numba 0.64.0 → 0.68.1, SimpleITK 2.5.6 → 2.5.8, pydicom 3.0.1 → 3.0.2.
- 2026-11-23: existing test `test_utils.py::test_nanodb_class` fails in both envs (`NanoDB.first()` has no
  `unique` argument): pre-existing, left as is; `NanoDB` is replaced by `catalog.py` in phase 1.
- 2026-11-23 (user): env `mutools-dti` pins numpy 2.1.3, scipy 1.17.1, numba 0.64.0 (llvmlite 0.46.0),
  SimpleITK 2.5.6 to match env `mutools` until parity (phase 7), so library drift cannot mask or mimic code
  deviations; upgrade after parity. `pip check` clean. Not pinned (no numerical role): pandas 3.1.1,
  matplotlib 3.11.2, pydicom 3.0.2, nibabel 5.5.0.
- 2026-11-23: `DATA_ROOT\parity\compare_outputs.py REF NEW [--rtol 1e-9] [--atol 0] [--p99 TOL]
  [--yaml-tol 1e-12] [--pattern GLOB] [--all]`: file lists (PNG listed, not compared); volumes: shape,
  geometry (atol 1e-9, fails), NaN/-1 mask, allclose or `--p99` (p99 rel diff, for `dti_fit`) inside the
  common finite mask; integer volumes without NaN handling (T1); YAML key by key; other files byte-exact.
  Markdown table of failures, exit 1 on failure. Checked: `work/dwi` vs itself 182/182; `dti_dofs` vs
  `dti_dofs~ndixon` 398/401 fail; `dti_fit` vs `~ndixon` with `--p99 1e-4` 44/45 fail.
- 2026-11-23: fresh old `dti-parse` (pre-plan run) vs `work/dwi`: volumes identical, but `metadata.yml`
  has 12 `diffusion_direction` sign flips (tm400, idir 06–07, all readouts); the pre-plan check had not
  compared YAML. Equivalent physically (b·g·gᵀ unchanged); likely eigenvector sign in `inv_bmatrix`, which
  depends on the numpy/LAPACK build. The comparison stays strict: baseline and new code run with the same
  pinned libraries; if flips appear in parity, check `inv_bmatrix` sign handling (fix after parity: fix a
  sign convention).
- 2026-11-23: baseline `dwi`, `dti_denoised` in `DATA_ROOT\baseline\` (old code from a detached worktree of
  `main` on `PYTHONPATH`; logs in `DATA_ROOT\parity\baseline_logs\`, not in `baseline\`, which machines parses
  as targets). `dwi` 21 s, `dti_denoised` 2 min 11 s under cProfile (pre-plan run: 4 min 25 s; the "~170 s
  outside the computation" did not reproduce). vs `work/`: all volumes pass `rtol=1e-9`; same 12
  `diffusion_direction` sign flips as the pre-plan run; denoise PNG names differ (`-original` vs
  `-not-denoised`). Commands and versions in `make_baseline.md`.
- 2026-11-23: denoise profile: cProfile misattributes time across the machines worker thread (joins/locks
  dominate `cumtime`). `tottime` hot spots: `lpca._khi` 17 s, `eigh` 11 s, `select_patches` 11 s,
  `pca_denoise` 10 s, `merge_patches` 9 s, `zlib.compress` (mha write) 8 s, ~2M `np.all` calls 5 s; ≈70 s of
  131 s. Precise breakdown with explicit timers in phase 3.
- 2026-11-23: **env `mutools` actually runs numpy 2.4.2** (conda `numpy-base` + MKL 2025.0.0); `pip freeze`
  and `conda list` show 2.1.3 from a stale pip dist-info. The pin of env `mutools-dti` to numpy 2.1.3 (pip
  wheel, OpenBLAS) therefore does not match the baseline (version and LAPACK backend; the backend can flip
  eigenvector signs in `inv_bmatrix`). Other pins (scipy, numba, llvmlite, SimpleITK) match.
- 2026-11-23 (user): env `mutools-dti` re-pinned to the baseline's numpy builds: pip numpy 2.1.3 removed;
  conda `defaults` numpy 2.4.2 (`py312h22cce72_0`), numpy-base (`py312h1df51cf_0`), mkl 2025.0.0, blas=mkl,
  intel-openmp, mkl_fft 2.1.1, mkl_random 1.3.0, mkl-service 2.5.2: same builds as env `mutools`. `pip check`
  clean. Check: old `dti-parse` run in env `mutools-dti` vs baseline `dwi`: 182/182 files pass, metadata
  included (no sign flips): the envs are numerically equivalent for parse.
- 2026-11-23: baseline `dti_dofs`, `dti_fit` in `DATA_ROOT\baseline\` (old code, env `mutools`, input = copy of
  `work/` `dti_registered`): `dti-dofs` 57 s (401 files), `dti-tensor` 17 s (45 files). vs `work/`: same
  deviations as the pre-plan run (DOFS: a few hundred voxels, r2star 91 NaN mismatches, B0map max abs 2.51;
  fit: 38–48 NaN mismatches per map following DOFS, p99 rel ≤ 2e-11). Env check: the same old code run in env
  `mutools-dti` reproduces both targets exactly (401/401, 45/45 at `rtol=1e-9`), so parity for phases 4–5 can
  use strict tolerances. `compare_outputs.py` now forces UTF-8 stdout (crashed on `≠` when redirected on
  Windows). machines `-d path=` rejects absolute Windows paths: use a relative workdir.
- 2026-11-23 (user): baseline `dti_rpbm` moved to phase 6 (details there).
- 2026-11-23: baseline `~noreg`: fake `dti_registered~noreg` = the 168 `dwi_ste_*_idirNN` volumes and
  `metadata.yml` of baseline `dti_denoised` + the 13 `saturation_mask_*` of baseline `dwi` (what old
  `dti-register` writes, with an identity transform; no `transform.yml`, DOFS does not read it). Old
  `dti-dofs`/`dti-tensor` on `<ID>~noreg` (machines branch): 52 s / 401 files, 24 s / 45 files. Sanity check vs
  registered `dti_fit`: differs as expected (masks, 6–10k NaN mismatches per MD map), MD distributions
  close (p95 1.99 vs 1.95 at tm100). `make_baseline.md` completed (commands for all targets, runs table).
