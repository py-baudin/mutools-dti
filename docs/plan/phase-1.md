# Phase 1 — Skeleton and foundations

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. New package from scratch (D22): `git mv src/mutools_dti legacy/mutools_dti` (old test to `legacy/test/`);
   new `src/mutools_dti` with an empty machines toolbox (CLI loads, no programs). Unused code (D4, D5) is
   simply not ported.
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

- 2026-11-23 (user): D22, rewrite in a new `src/` instead of editing the old code in place (old package ~2.2k
  lines, almost every module split, renamed or replaced). Done: old package and `test/mutools_dti/test_utils.py`
  moved to `legacy/` (+ `legacy/README.md`); new `src/mutools_dti/{__init__,toolbox/__init__,toolbox/toolbox}.py`
  (toolbox with the old name/description/config, no programs). Each phase adds its programs to the new
  `toolbox/dti.py`; `dti-register`/`dti-regmaskSNR` are missing until phase 10. Checked in env `mutools-dti`:
  `import mutools_dti` resolves to the new `src/`, `mutools-dti --help` runs. Env `mutools` (editable install
  of this repo) now also sees the new package: old-code runs must keep the `main` worktree on `PYTHONPATH`
  (as `make_baseline.md` already does). New tests go to `tests/` (overview §3.2).
- 2026-11-23: step 2 done. `pyproject.toml` (setuptools, `packages.find` in `src`, pytest `testpaths =
  ["tests"]`), `setup.cfg` and stale `src/mutools_dti.egg-info` removed; deps unpinned except `tomio>=0.2`,
  `dicomstack>=2.0` (versions in env `mutools-dti`: numpy 2.4.2, scipy 1.17.1, tomio 0.2.0, dicomstack 2.0.0,
  machines 1.4.dev14, matplotlib 3.11.2, pillow 13.0.0, pyyaml 6.0.4). Reinstalled editable `--no-deps` in env
  `mutools-dti`: version 2.0.dev0, `mutools-dti --help` runs. Env `mutools` still resolves the package (old
  metadata 1.0.dev1, unaffected).
- 2026-11-23: step 3 done. `catalog.py` ports only what the legacy stages use: selectors `==`/`!=`, filter
  call, `first`, `single`, `unique`, `groupby` (`is_in`/`not_in` and `quantize_matrices` unused, not ported).
  Changes vs legacy: `__getattr__` raises for `_`-prefixed names (no selector for dunders); `Formatter` no
  longer rejects formats with trailing literal text (legacy counted literal chunks as unnamed fields) and
  refuses extra positional values. Order preservation was already true (dict comprehension), now tested.
  `tests/test_catalog.py`: 6 tests pass; legacy test (`first(unique=True)`) not ported.
- 2026-11-23 (user remark): image-name parsing will not carry over to Bruker data → D23 (overview §7): names
  are opaque keys, selection on table fields, explicit `protocol`/`satmask` row fields for file links.
- 2026-11-23: step 4 done. `series.py`: dataclass `DwiSeries(name, signal, table, params, satmask)`, checks
  (4d signal, one row per image, satmask shape, satmask cast to bool with the signal geometry); `images`,
  `index`, `image`, `take`, `select`, `groupby`, `bmin`, `with_signal`, `to_dict`/`from_dict`. Selection by
  position (`take`) keeps the geometry thanks to tomio T4. `tests/test_series.py`: 7 tests.
- 2026-11-23: step 5 done, in tomio `da00ff3` (`elastix-next`, all 462 tomio tests pass): T1 `nan_as` ignored on
  integer/bool data when reading; T2 checked: complex and float, 3d and 4d round trips OK, but bool masks were
  written as int64 with `nan_as` → fixed (dtype kept); T4 (new) 1d index array on a non-spatial axis keeps the
  geometry. Difference with old `mutools.io` to keep in mind for parity: old read did not apply `nan_as` to
  complex volumes (a NaN written as `-1+0j` came back as `-1+0j`), tomio gives `nan+0j`; old write also
  replaced ±inf. Matters only if complex volumes with NaN are written (not the case for `dwi`).
- 2026-11-23: step 6 done. `toolbox/handlers.py`: `default_handler` (machines `MultiHandler`, tomio): volumes
  (`.mha`, NaN as -1, complex), info (yaml, insertion order kept: `sort_keys=False`), labels, figures,
  images; no `tables` (pandas, unused by the stages). `series_to_data(series_list, volumes, satmask=True)` /
  `data_to_series(data) -> (series_list, other_volumes)` implement D23: rows get `protocol`; masks written
  under the row's `satmask` name, only when non-empty (as the old reader); params stored in every row and read
  back as the fields constant over a protocol's rows (so loaded `params` may hold more keys than the
  reader's, e.g. `num_directions`); rows without an image file are skipped (outputs with derived maps only).
  Old outputs (no `protocol` field) go through `legacy_aim_fields` (PARITY, the only AIM name rule on load).
  Checked on the baseline `dwi`: 4 protocols × 42 images, 13 masks linked, 2 s. `tests/test_handlers.py`:
  4 tests (round trip complex + NaN, bool mask, yml order, labels; no satmask; missing images; legacy).
- 2026-11-23: step 7 done. `plot.py`: `volumes_overview(volumes, n, axis)` (only the path used: default
  options; magnitude, gray levels between 1st/99th percentiles, NaN black), `make_checkerboard` (renamed from
  `make_checkboard`, same pattern: im2 at the origin), `plot_profiles` (same figure, axes API, no global
  `plt.sca`). Pillow fix (phase 3 note): `uint8` instead of the old `int8` cast + `mode="L"` (refused by
  Pillow 13; also wrapped values > 127). PNGs are not compared by the parity check. `tests/test_plot.py`: 3.
- 2026-11-23: step 8 done. The 9 `labels_<name>.txt` files of `mutools.toolbox.common.labels` copied to
  `toolbox/label_files/` (package data in `pyproject.toml`; folder not named `labels/` to avoid a clash with
  `labels.py`); `toolbox/labels.py`: `auto_labels(expr, required)` (same rule: file name equals the target
  index, case-insensitive), `available()`. Note: with the AIM index (`aim.pat001.v1_bl.20200220`) no file
  matches, so the old `dti-roi` needs `--labels` or `--no-labels`; `work/roi_dti/labels.txt` has the
  contents of `labels_leg.txt` (= `labels_legs.txt`). `tests/test_labels.py`: 1.
- 2026-11-23: step 9 done (D8). machines 1.4.dev14 variable input: `@ma.input("input", ["dwi", "dti_denoised",
  ...], handler=default_handler, default="dti_denoised")` gives `--input TEXT [default=dti_denoised]`, loads
  the chosen target with the handler, refuses other values. Checked with a dummy toolbox (scratch). Caveat: an
  existing output is skipped whatever `--input` is (the choice is not part of the output target): use
  `--branch` for a non-default chain or `-o`. A step whose second input depends on the choice (DOFS needs the
  saturation masks of `dwi` when not reading `dti_registered`) gets a fixed second input (Phase 7).
- 2026-11-23: step 10 done. `CHANGELOG.md` with an `Unreleased (2.0.dev0)` section.
- Phase 1 done: 21 unit tests pass (env `mutools-dti`). No parity check in this phase.
- 2026-11-23 (user): duplicate label files removed, plural names kept (the files hold both sides):
  `labels_leg.txt` (= `labels_legs.txt`) and `labels_thigh.txt` (= `labels_thighs.txt`); 7 label files shipped.

