# Phase 7 — Switches and end-to-end parity without registration

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `pipeline.run` + `dti-process` with switches (overview §3.3); `--input` on step programs.
2. `dti-process --no-register` on dataset 1 vs `~noreg` baseline; table in this file.
3. Also run `--no-denoise` and `--no-dofs` once (no reference: checks they run and give plausible maps).
4. **Parity reached**; tag `v2.0.dev1` (ask).

## Decisions and measurements

(none yet)
