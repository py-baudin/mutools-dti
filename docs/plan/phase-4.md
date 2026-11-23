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

- 2026-11-23: step 1 done. `fatwater/fatmodel.py`: `FatModel` (fractions, frequencies, components, call),
  `FatOlefinic`, `cshift_to_frequency`; `fatwater/dualecho.py`: `dual_echo(echo_times, volumes, model, mask,
  B0)`, only the used path (single peak without decay, `unwrap=False`; other models raise
  `NotImplementedError`). Not ported (unused: `apply_b0_correction` was always False): `FatOlefinicCorrected`,
  the chemical-shift B0 correction, the other fat models and dual-echo branches.
- 2026-11-23: step 2 done. `fatwater/fwqpbo.py`: lazy import of `mutools.fatwater` (clear `ImportError`
  pointing to the `fwqpbo` extra); fwqpbo resolves fat models with `get_fat_model` (mutools instance or class
  name), so the adapter passes the mutools model of the same name after checking peaks/fractions/decays
  match. Plain arrays passed (fwqpbo builds its outputs from `images[0]`); `pixel_spacing` must be a tuple
  (fwqpbo compares it with `"auto"`). The only `mutools` import in `src/` (checked by grep).
- 2026-11-23: step 3 done. `fatwater/dofs.py`: `foreground_mask`, `make_ffmap`, `dofs_b0` (B3 kept; the old
  options passed as is, incl. `r2_max`, ignored by fwqpbo which reads `R2max`: PARITY comment),
  `dofs(echo_times, volumes, resb0, bvalue, pairs, B0)`, `average_pairs(wmaps, satmasks, spacing)` (B6 kept;
  masked-array assignments as the old code).
- 2026-11-23: step 4 done. `pipeline.dofs(series_list, echo_times, field_strength, pairs, method)` with
  today's constants as defaults (`ECHO_TIMES`, `FIELD_STRENGTH`, `DOFS_PAIRS` in `pipeline.py`); b0/R2* from
  the protocol with the smallest `mixtime`, explicit; per direction (`groupby("idir")`), echo i = readout
  i + 1, saturation masks from `DwiSeries.satmask` (no name lookup). B4 kept: images are views of one
  mutable copy, so the in-place NaNs of the b-min images are seen by the per-direction DOFS. B2 kept: an
  explicit `ffmask` variable. B1 consequence kept: all outputs take the geometry of the first protocol (in
  `dti_registered` only the registration reference `tm100_ro01_idir01` has a geometry; the old outputs got
  it from the b0 maps); the weighted-mean smoothing uses that spacing. Returns water series (one image per
  direction: weighted-mean water map; rows = first-readout rows, names `<protocol>_idir<idir>`) for the
  in-memory pipeline, and the maps. Program `dti-dofs` (`--method fwqpbo`): writes the maps and the input STE
  rows (`series_to_data(..., images=False)`).
- 2026-11-23: step 5 done. `tests/test_fatwater.py`: 7 tests (fat model; `dual_echo` recovers max/min of
  W, F on synthetic signals; multi-peak not ported; `make_ffmap`; `average_pairs` with NaN, zeros and
  saturation; DOFS foreground mask; adapter model check, skipped without mutools).
- 2026-11-23: step 6, parity `dti_dofs` (input: baseline `dti_registered` = `work/`): **400/401** pass at
  rtol 1e-9, **all 400 maps bit-identical** (max abs diff 0), `metadata.yml` equal (`--extra-keys`).
  **Deviation accepted** (as Phase 3): `nanmask` same values, but now written with the geometry (old: plain
  array, spacing 1); it is also written as a 4d scalar image (x, y, z, 6) instead of a 6-component vector
  image (same array read by tomio). Wall time 3 min 4 s (machine slow today, see Phase 3; baseline 57 s).
- Phase 4 done: 39 unit tests pass.
