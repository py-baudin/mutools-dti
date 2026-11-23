# Phase 10 — Registration with tomio

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. `registration.py`: rigid in-plane with `tomio.register` (old config: Gaussian pyramid 5 levels, linear
   interpolation, rigid about axis 2, mean squares); `tomio.warp` for saturation masks and SNR maps.
2. `dti-register`, `dti-regmaskSNR` rewritten on the table (no name parsing); `register=True` default (D20).
3. Validation (no bit parity): vs `work/` `dti_registered` — residual mean squares to the reference image,
   checkerboard/profile figures, FA/MD in the mask after DOFS + tensor. Accept if downstream maps differ less
   than old-vs-new registration noise, or are visibly better.

## Decisions and measurements

(none yet)
