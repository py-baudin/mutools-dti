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
4. Rigid settings: the old ones may not be optimal (user, 2026-11-24). Compare configurations
   (`DATA_ROOT\parity\compare_registration.py`, results `p10\compare.md`): readout spread (readouts of one
   direction share the shot: same motion), NCC and gradient alignment to the reference in the denoise mask;
   finalists through DOFS + tensor. Pick with the user.
5. Non-rigid step after the best rigid one (user, 2026-11-24): tomio B-spline stage (in-plane, `axis=2`),
   evaluated with the same criteria (+ folding check).

## Decisions and measurements

- D25 (2026-11-24): registration output on the reference grid; images: cubic spline, cause codes: nearest
  neighbour; voxels mapped outside the moving image: new cause `outside_fov` (code 3, after `background`; the
  later causes are renumbered +1, outputs written before carry the old numbers, their label files say which).
  All images registered onto the b-min image, first readout, smallest mixing time (as old: tm200-400 onto the
  tm100 reference), each from the initial parameters (old `reset=True`). Registration on the magnitude (tomio
  pyramid `magnitude=True`), the complex images resampled.
- Denoise maps (`<protocol>_ro<readout>_{mask,sigma2,mSNR_b0,mSNR_b400}`) warped with the transformation of
  their readout's b-min image and written to `dti_registered`. Transformations in `transform.yml` (tomio
  serialized form; none for the reference image).
- `dti-regmaskSNR` → `pipeline.snr_maps`: SNR maps NaN where the readout's b-min image is `saturated` (as
  old), mean magnitude over readouts named `<protocol>_mSNR_b0_mean` (old `mSNR_b0_tm<mixtime>`: needed a
  mixing time). Input `dti_registered` (default) or `dti_denoised`.
- Old settings ported in `registration.CONFIG` (rigid axis 2, MSE, Gaussian pyramid 5 levels, linear
  interpolator mode nearest); tomio defaults otherwise (seeded random coordinates sampler: deterministic).
  ~0.5 s per image; `dti-register` on dataset 1: 2 min 18 s (168 images).
- Phase of the non-b-min images may be unreliable (user, 2026-11-24): complex images resampled as magnitude
  (cubic spline, clipped at 0) × phase of the interpolated unit phasor (`registration.resample`), not as real
  and imaginary parts. Dataset 1, same transforms: complex interpolation loses a median 0.01-0.03 % of the
  magnitude in the denoise mask, but 37 % (tm100) to 56 % (tm400) at the 99th percentile (phase
  discontinuities; b-min and DW images alike).
- Rigid settings compared (2026-11-24, `p10\compare.md`; 167 moving images; spread/motion in mm, displacement
  of 5 muscle points; ncc/ngf in the tm100 ro01 denoise mask; scores computed before the magnitude/phase
  resampling, same for every config):

  | config | spread | motion | ncc b-min | ncc DW | ngf | time (s) |
  |---|---|---|---|---|---|---|
  | unregistered | | | 0.9382 | 0.9324 | 0.7434 | |
  | old (mutools, old denoise input) | 0.143 | 0.448 | 0.9466 | 0.9396 | 0.7614 | |
  | old settings (tomio) | 0.285 | 1.017 | 0.9478 | 0.9397 | 0.7715 | 144 |
  | mse + foreground mask | 0.283 | 0.687 | 0.9486 | 0.9419 | 0.7654 | 119 |
  | mse, full sampler | 0.288 | 0.334 | 0.9497 | 0.9367 | 0.7561 | 431 |
  | mi | 0.283 | 0.830 | 0.9481 | 0.9422 | 0.7727 | 103 |
  | mi + foreground mask | 0.220 | 0.788 | 0.9487 | 0.9430 | 0.7714 | 102 |
  | mi, 10k samples | 0.245 | 0.771 | 0.9490 | 0.9432 | 0.7719 | 165 |
  | ngf | 0.501 | 0.863 | 0.9439 | 0.9362 | 0.7647 | 158 |
  | ngf + foreground mask | 0.260 | 1.053 | 0.9472 | 0.9406 | 0.7795 | 150 |

  Motion is sub-voxel (voxels 2 × 2 × 9 mm); every config improves the alignment scores by a similar small
  amount, and the estimated motion depends strongly on the config (0.3 to 1.1 mm): weakly determined.
  Readout spread is 20-50 % of the motion (old mutools: 32 %, fewer motion found). Candidate: mi + foreground
  mask (lowest spread of the tomio configs, best ncc DW, fastest). To check downstream (DOFS + tensor).
- MSE is not intensity-invariant: on a synthetic shift with the moving image scaled by 0.8, MSE finds a spurious
  1° rotation and +0.2 mm (unit test uses pure shifts). DW images vs the b-min reference: same bias expected.
