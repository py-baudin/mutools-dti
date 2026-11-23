# Phase 10a — Rationalization and improvements

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

Added by the user (2026-11-23): after registration (phase 10), a pass over the whole pipeline for sections
that can be clearer, more efficient or more general. **No radically new methods** (new fat/water method:
phase 10b; no new diffusion models). The "Generalizations not recommended" of overview §2 still hold.

## Steps
1. Analysis of the whole pipeline (`src/mutools_dti`, readers to programs), on both datasets:
   - clarity: long functions, stage logic left in the toolbox wrappers, leftover `PARITY` workarounds not
     handled in phase 8, duplicated helpers, names;
   - efficiency: per-stage timings and profiles (cProfile) on dataset 1 and dataset 2; memory peaks;
   - genericity: AIM-specific constants and assumptions still in the stages (`ECHO_TIMES`,
     `FIELD_STRENGTH`, `DOFS_PAIRS`, `DIFFTIME_OFFSET`, readout/idir conventions) → protocol params filled
     by the readers, with the current values as defaults (overview P2).
   Output: a findings table in this file (item, gain, risk, effect on outputs), ranked; the user picks.
2. Seed items (to confirm in step 1):
   - ~~tensor fit: per-voxel solver instead of one global CG (B8)~~: done in phase 9 (2026-11-23, user);
   - RPBM: vectorized matching noise (needs a different noise stream: outputs change, seed kept; moved from
     phase 11);
   - DOFS: per-direction loop and pair averaging (vectorize over directions if the profile says so);
   - **DOFS weighted averaging of the pairs revised (user, 2026-11-23)**: weights (99th percentile over 3 pairs,
     B6, moved from phase 8), smoothing, saturated and NaN pairs; check the intent (Fuehres et al. 2023);
     use the masked-voxel labels of phase 8;
   - handler: remove `legacy_aim_fields` once old outputs are no longer read;
   - tensor without DOFS (`first_readout`): exclude saturated voxels.
   Not in scope: `fatwater/fwqpbo.py` (replaced in phase 10b).
3. Implementation of the accepted items, one commit each. Reference: new-code outputs of both datasets
   regenerated at the start of the phase. Pure refactors: identical outputs (`rtol=1e-9`); intended changes:
   before/after table (median FA/MD/RD in the mask) and the reason, as in phase 8.

## Decisions and measurements

(none yet)
