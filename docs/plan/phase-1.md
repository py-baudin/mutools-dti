# Phase 1 — Skeleton and foundations

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. Delete unused code (D4, D5).
2. `pyproject.toml` only (drop `setup.cfg`), version `2.0.dev0`; deps `numpy`, `scipy`, `tomio>=0.2`,
   `dicomstack>=2.0`, `machines`, `matplotlib`, `pillow`, `pyyaml`; extras `fwqpbo = ["mutools>=2.6.dev11"]`
   (temporary), `test = ["pytest"]`. Entry point unchanged.
3. `catalog.py` (NanoDB, Formatter) + tests (fix the failing test).
4. `series.py` (`DwiSeries`) + tests.
5. tomio T1 fix (+ test in tomio), check T2.
6. `toolbox/handlers.py`: `default_handler` with tomio; `DwiSeries` ↔ today's file layout. Test: round trip
   (complex + NaN, bool mask, metadata.yml, labels) in `tmp_path`.
7. `plot.py`: port `volumes_overview`, `make_checkboard` (used options only), keep `plot_profiles`.
8. `toolbox/labels.py`: ship the label file(s) needed by `dti-roi`.
9. machines check for `--input` (overview §3.3): pick the mechanism, write it in D8.
10. `CHANGELOG.md` (`Unreleased` section), updated by every later change. No architecture document:
    overview §3 is the design reference.

## Decisions and measurements

(none yet)
