# Phase 11 — Cleanup and release

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
0. Delete `legacy/` (D22).
1. Final pass for code left unused by the refactor.
2. Short user README (install, programs and switches; limited doc), CHANGELOG; version decided by the user.
3. Per-voxel tensor solver (B8), RPBM vectorization: separate branch, only if timings justify it.
4. `grep -r mutools src tests pyproject.toml` is empty.

## Decisions and measurements

(none yet)
