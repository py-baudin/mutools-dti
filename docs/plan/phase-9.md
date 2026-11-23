# Phase 9 — Dataset 2 (mouse) — starts when the user provides the data

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. Input decision at that time: user's DICOM export (→ `readers/dicom_dwi.py`, dicomstack fixes if needed)
   **or** a Bruker ParaVision I/O module in tomio (`method`/`visu_pars` JCAMP-DX, `2dseq` with per-frame
   slopes, geometry, diffusion parameters) used by a thin reader here.
2. Scan subset from the user; SE/STE type and Δ as parameters when not in the files.
3. Unit test on a dummy series (synthetic DICOM written with pydicom, or a synthetic ParaVision folder).
4. Run `dti-process --no-dofs --no-register` (DOFS auto-skipped anyway: single readout).
5. Sanity checks (no reference): b-values match the protocol; MD/RD plausible for mouse muscle (~1–2 µm²/ms
   at short Δ), RD decreasing with Δ for STE series; FA 0.1–0.6 in muscle; no NaN/-1 blow-up in the mask;
   overview PNG checked by the user. RPBM not run (D12). Results note in this file.

## Decisions and measurements

(none yet)
