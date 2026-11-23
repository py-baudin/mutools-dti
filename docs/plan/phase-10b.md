# Phase 10b — Replace fwqpbo

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
1. New method written from scratch (user: the `~ndixon` attempt is not reused). Same interface as
   `fatwater/fwqpbo.py::reconstruct` (b0 map, R2\*, water/fat maps from the multi-echo b-min images).
   Method chosen with the user.
2. Validation vs fwqpbo on dataset 1: B0/R2\*/water maps in the mask, then FA/MD/RD.
3. Remove the `fwqpbo` extra and the last `mutools` import.

## Decisions and measurements

(none yet)
