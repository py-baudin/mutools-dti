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
- Non-rigid stages after the rigid candidate (2026-11-24, `p10\compare_subset.md`; subset: tm100 and tm400,
  readouts 1-3, 41 moving images; MI + foreground mask in every stage; B-splines in-plane, `axis=2`; tomio
  default bending with MI is 1, so `bs40` = `bs40_b1`):

  | config | spread | motion | ncc b-min | ncc DW | ngf | time (s, 41 images) | folded |
  |---|---|---|---|---|---|---|---|
  | unregistered | | | 0.9396 | 0.9378 | 0.7730 | | |
  | rigid (mi + fg) | 0.136 | 0.761 | 0.9503 | 0.9481 | 0.8007 | 41 | |
  | + affine | 0.330 | 1.127 | 0.9555 | 0.9532 | 0.8042 | 52 | 0 |
  | + B-spline 40 mm, bending 1 | 0.305 | 1.217 | 0.9591 | 0.9572 | 0.8117 | 563 | 0 |
  | + B-spline 20 mm, bending 1 | 0.303 | 1.242 | 0.9597 | 0.9578 | 0.8129 | 1233 | 0 |
  | + B-spline 20 mm, bending 10 | 0.280 | 1.054 | 0.9585 | 0.9558 | 0.8083 | 1205 | 0 |

  Affine: half of the non-rigid NCC gain at ~1.3× the rigid time (eddy-current distortions are mostly affine
  along phase encoding). B-spline: a further +0.004 NCC at 10-30× the time (~14-30 s per image: 40-80 min for
  dataset 1). No folding. The readout spread doubles with the extra degrees of freedom; it is no longer a pure
  precision measure (eddy currents decay along the readouts). The alignment scores compare DW images to the
  b-min reference: a non-rigid stage can raise them by warping contrast differences. Decide downstream
  (DOFS + tensor: fit residuals, FA/MD in the muscle).
- Downstream (2026-11-24; `DATA_ROOT\parity\run_phase10.sh`, `compare_downstream.py`, `p10\downstream.md`;
  register (preset) → DOFS → tensor, full dataset 1; muscle ROI of `work\roi_dti`, 7 muscles, ~10k voxels,
  drawn on the reference image). Tensor residual useless (7 images, 7 unknowns: exact fit); instead: median
  angle between principal eigenvectors of tm200-400 and tm100 (fibre direction independent of the mixing time).

  | variant | angle tm200 / tm300 / tm400 (°) | FA IQR in muscle tm100 / tm300 | register time |
  |---|---|---|---|
  | none | 3.87 / 4.52 / 4.48 | 0.0364 / 0.0461 | |
  | old settings | 3.76 / 4.78 / 3.98 | 0.0396 / 0.0491 | 3 min 14 s |
  | rigid (mi + fg) | 3.83 / 4.39 / 4.17 | 0.0403 / 0.0575 | 3 min 10 s |
  | + affine | 3.84 / 4.20 / 4.07 | 0.0408 / 0.0531 | 4 min 24 s |
  | + B-spline 40 mm | 3.60 / 4.05 / 3.98 | 0.0410 / 0.0512 | 34 min |

  Median FA/MD change < 1 % in every variant; valid fraction 99.1-99.8 % everywhere. Every registration
  widens the within-muscle FA spread (+10-25 %) while the cross-protocol angle improves only slightly (B-spline
  best, 0.3-0.5°). Reading: motion is sub-voxel and weakly determined (rigid comparison), and independent
  per-image estimates on low-SNR DW images add jitter between the directions of one tensor. Idea: one
  transformation per shot (protocol, direction) estimated on the readouts' sum (readouts share the motion),
  applied to all readouts.
- Grouped transformations (2026-11-24, `pipeline.register(shot=...)`, `dti-register --shot`): images of a
  group share one transformation, estimated on their summed magnitude against the summed reference group
  (not moved). Same downstream criteria (`p10\downstream.md`):

  | variant | angle tm200 / tm300 / tm400 (°) | FA IQR tm100 / tm200 / tm300 / tm400 | register time |
  |---|---|---|---|
  | none | 3.87 / 4.52 / 4.48 | 0.0364 / 0.0421 / 0.0461 / 0.0460 | |
  | rigid per image | 3.83 / 4.39 / 4.17 | 0.0403 / 0.0460 / 0.0575 / 0.0482 | 3 min 10 s |
  | B-spline per image | 3.60 / 4.05 / 3.98 | 0.0410 / 0.0489 / 0.0512 / 0.0525 | 34 min |
  | rigid per shot (`idir`) | 3.74 / 4.17 / 4.02 | 0.0364 / 0.0455 / 0.0503 / 0.0509 | 76 s |
  | affine per shot | 3.74 / 4.23 / 4.10 | 0.0382 / 0.0463 / 0.0474 / 0.0502 | 142 s |
  | **rigid per protocol** | 3.68 / 4.03 / 3.85 | 0.0364 / 0.0413 / 0.0435 / 0.0428 | 67 s |
  | affine per protocol | 3.66 / 4.11 / 3.85 | 0.0364 / 0.0410 / 0.0435 / 0.0425 | 65 s |
  | B-spline per protocol | 3.61 / 4.07 / 3.79 | 0.0364 / 0.0408 / 0.0444 / 0.0431 | 174 s |

  One transformation per protocol is the only variant that lowers the within-muscle FA spread below no
  registration, with the best or near-best angles. Affine and B-spline per protocol: no clear gain over rigid
  (differences of the order of the run-to-run differences between variants). Reading: on this subject the
  motion between directions of a protocol is below what the per-image or per-shot estimates resolve (they add
  jitter); the motion that matters is between protocols (separate series, minutes apart).
  Not checked: dataset 2 (no registration there, D13), other subjects with more motion.
- D26 (user, 2026-11-24): defaults preset `rigid` (MI + foreground mask) and `shot="protocol"` (`dti-register`,
  `pipeline.register`); `pipeline.run(register=True)` (D20). Old settings: `--preset old --shot none`. Affine,
  B-spline and per-shot grouping stay available (`--preset`, `--shot idir`). Caveat: motion within a
  protocol is not corrected.
- Full run on both subjects (2026-11-24, `DATA_ROOT\parity\run_pipeline.sh run_20261124`, RPBM skipped,
  user): dataset 2 registration diverged with the 5-level pyramid (scans 22/23 already aligned, moved by
  30-60 voxels; `p10\mouse_registration.png`): 0.17 mm voxels, coarse levels a few pixels wide. Preset
  `rigid` now uses a 2-level pyramid: dataset 2 shifts < 0.5 voxel; dataset 1 transformations identical for
  2-5 levels (FA/MD vs `r7` ≤ 1e-5). Dataset 2 tensor medians vs unregistered (phase 9): MD within 0.3 %,
  FA within 0.7 %. `--scans` takes comma-separated values (`--scans 21 23 22` reads 23 and 22 as subject IDs).
- MSE is not intensity-invariant: on a synthetic shift with the moving image scaled by 0.8, MSE finds a spurious
  1° rotation and +0.2 mm (unit test uses pure shifts). DW images vs the b-min reference: same bias expected.
