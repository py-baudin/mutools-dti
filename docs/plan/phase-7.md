# Phase 7 — Switches and end-to-end parity without registration

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `pipeline.run` + `dti-process` with switches (overview §3.3); `--input` on step programs.
2. `dti-process --no-register` on dataset 1 vs `~noreg` baseline; table in this file.
3. Also run `--no-denoise` and `--no-dofs` once (no reference: checks they run and give plausible maps).
4. **Parity reached**; tag `v2.0.dev1` (ask).

`dti-process` (steps 1–2) moved to phase 11, CLI refactor (user, 2026-11-23).

## Decisions and measurements

- 2026-11-23: machines (1.4.dev14) allows one output per machine; only a `MetaMachine` writes several
  targets (intermediates then forced temporary). User first chose a MetaMachine of the step machines, then
  noted that machines will soon allow multiple outputs: `dti-process` wiring deferred (see open question).
- 2026-11-23: `pipeline.run(series_list, *, denoise, register, dofs, tensor, rpbm, coeff, dofs_params,
  rpbm_params) -> {stage: output}`. `register=True` raises (phase 10); `rpbm` needs `tensor`. DOFS skipped
  (log message) when a protocol has a single readout. Without DOFS: tensor on `first_readout` (magnitude of
  the first readout, rows kept; saturated voxels not excluded). RPBM mask = `rpbm_mask` = `foreground_mask` of
  the raw b-min image, first readout, smallest mixing time: the same values as the old denoising mask (the
  denoise stage computes it before denoising; checked in a test), so RPBM no longer needs `dti_denoised`.
- 2026-11-23: `--input` on step programs (D8): `dti-dofs --input dti_registered|dti_denoised|dwi` (default
  `dti_registered`) + fixed input `dwi` for the saturation masks when the chosen input has none (row field
  `satmask`; old metadata completed by `legacy_aim_fields`); `dti-tensor --input dti_dofs|dti_registered|
  dti_denoised|dwi` (default `dti_dofs`; any input with images → `first_readout`); `dti-rpbm --mask
  dti_denoised|dwi` (mask computed by `rpbm_mask` when the `_mask` map is absent). `dti-denoise` keeps `dwi`
  (no other upstream target). Default chains unchanged.
- 2026-11-23: `tests/test_pipeline.py` (6 tests): `run` with denoise × dofs switches (+ RPBM, small
  dictionary) on 3 synthetic single-readout protocols; options/errors; `first_readout`, `rpbm_mask` = denoise
  mask. 58 unit tests pass.
- 2026-11-23 (user): `dti-process` waits for multi-output machines (one machine calling `pipeline.run`,
  writing `dti_fit`, optionally `dti_rpbm` and the intermediates). Until then the end-to-end checks use the
  step programs with `--input` (same stage functions as `pipeline.run`).
- 2026-11-23: end-to-end `~noreg`, new code from `dwi` (`DATA_ROOT\parity\run_noreg_new.sh`: `dti-denoise`
  1 min 41 s, `dti-dofs --input dti_denoised` 58 s, `dti-tensor` 25 s, branch `~noreg` of `new\`). machines
  does not fall back to the unbranched input for a branched id: `dwi` copied to `dwi~noreg`.

  | target | result |
  |---|---|
  | `dti_dofs~noreg` | 400/401 at `rtol=1e-9`; `nanmask` geometry fixed (old: none), values equal |
  | `dti_fit~noreg` | 29/45 at `--p99 1e-4`; all maps p99 rel ≤ 2e-12; failures: 4 voxels (3 tm300, 1 tm400) with NaN mismatches in FA/MD/RD/e1–3 (+`invalid_voxels`), resids p99 rel ≤ 0.09 at abs ≤ 1.7e-13 (as in the baseline env check) |

  The 4 voxels are degenerate: fitted tensor ~1e-16 (no decay), the smallest eigenvalue (~1e-17) changes
  sign between versions → invalid in the new run. Accepted as numerical noise (global CG, B8).
- 2026-11-23: step 3 (`DATA_ROOT\parity\run_switches_new.sh`, branches `~nodn`: `dti-dofs --input dwi` +
  `dti-tensor`; `~nodofs`: `dti-tensor --input dti_denoised`). Both run; median metrics in the tensor mask:

  | run | tm | valid voxels | MD p50 | FA p50 | RD p50 |
  |---|---|---|---|---|---|
  | noreg | 100 | 27155 | 1.431 | 0.286 | 1.221 |
  | noreg | 400 | 29450 | 1.253 | 0.333 | 1.017 |
  | nodn | 100 | 12630 | 1.427 | 0.274 | 1.211 |
  | nodn | 400 | 12623 | 1.251 | 0.348 | 1.006 |
  | nodofs | 100 | 38016 | 1.114 | 0.320 | 0.863 |
  | nodofs | 400 | 39596 | 1.147 | 0.376 | 0.861 |

  No denoise: same medians, ~45% of the valid voxels (noisier DOFS → more NaN). No DOFS: MD ~20% lower
  and more voxels (fat not suppressed: low diffusivity, subcutaneous fat in the foreground). Plausible.
- 2026-11-23: **parity reached** without registration: `dwi`, `dti_denoised`, `dti_dofs`, `dti_fit`, `roi_dti`,
  `dti_rpbm` (phase 6: values identical, geometry added), end-to-end `~noreg` with the step programs. `dti-process`
  moved to phase 11 (CLI refactor, user).
