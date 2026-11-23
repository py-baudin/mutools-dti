# Phase 4 — DOFS

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `fatwater/fatmodel.py`, `fatwater/dualecho.py`: port the used code paths (current mutools versions:
   they produce the baseline), `make_ffmap`.
2. `fatwater/fwqpbo.py`: lazy import of `mutools.fatwater.fwqpbo`, clear error if mutools is missing; the
   fat model passed must be accepted by fwqpbo (mutools `FatOlefinic` or duck-type compatible: check).
3. `fatwater/dofs.py`: `dofs_b0`, `dofs` (pairs), `average_pairs(wmaps, satmasks, method)`; B2–B4, B6 kept
   with `# PARITY:` comments.
4. `pipeline.dofs(series_list, echo_times, field_strength, pairs, ...)`: today's constants as defaults; b0
   and R2\* maps from the first (smallest) mixing time, explicit.
5. Tests: `dual_echo` W/F on synthetic signals; `make_ffmap`; `average_pairs` with NaN/saturation.
6. Parity `dti_dofs`.

## Decisions and measurements

(none yet)
