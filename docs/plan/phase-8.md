# Phase 8 — Post-parity fixes

Status: see [README.md](README.md). Context, data model, parity method and global decisions: [overview.md](overview.md).
Each phase ends with: unit tests pass, the phase's parity check passes (or deviations are written here), status line in README updated, commit proposed to the user.

## Steps
One commit per fix with a before/after table on dataset 1 (median FA/MD/RD in the mask/ROI): B1–B5, D9
rename, target `dwi` → `dti_parsed` (D2 exception; folder/target only, image names `dwi_ste_...` unchanged;
`--input` choices and docs follow). Decide D18 (4D on-disk format).
NaN on disk (D14, user 2026-11-23): stop coding NaN as -1 (ambiguous: a real -1 is read as NaN, and complex
data was never decoded, see the Phase 3 handler notes); write the invalid (NaN) voxels as a separate mask
file instead, decided together with D18 (one mask per volume, per protocol, or per output). Handler only
(`toolbox/handlers.py`: `NAN_AS`, `load_volume`/`save_volume`), plus a reader for old outputs if they still
need to be read; `compare_outputs.py` gets the new convention. Regenerate the new-code reference after each accepted change.

B6 (99th-percentile weights) moved to phase 10a: the DOFS weighted averaging is revised as a whole (user,
2026-11-23).

**Masked voxels (user, 2026-11-23): special attention all along the chain.** Every voxel excluded at any
step is tracked, with a label for its cause. Steps:
1. Audit: a table in this file of every place a voxel is excluded, zeroed, set to NaN or clipped, from the
   reader to RPBM: stage, condition, why (SNR, muscle twitch, saturation, background, fit failure...), effect
   (NaN / 0 / dropped from a mask), and whether later stages see it. Known so far: reader saturation masks;
   denoising mask; b-min twitch exclusion (`|v| < 0.65 median`; recorded per readout in `nanmask`; b0
   maps only since B4, before it dropped by accident the voxels with all pairs hit from the tm100 tensor
   mask: decide whether a twitch exclusion is wanted and its rule); DOFS foreground mask; fwqpbo mask;
   `wmap/fmap > 5e4` clipping; per-pair saturation in the averaging; NaN weights (B6); tensor mask (`bmin > 0`
   / Otsu); invalid tensors (`valid_voxels`, B5/D9); RPBM mask / QC. To complete by reading the code.
2. Cause labels: one label value per cause (table of labels in this file and in the code); each stage
   adds its causes; written as a label volume per protocol (and its ITK-SNAP label file) next to the
   outputs. Decided with D14/D18: the label volume replaces the "separate NaN mask file" of D14 (NaN in a
   map = a non-zero label). Overlapping causes: first cause in chain order, or a bit field (to decide in
   step 1; user: no preference, 2026-11-23).
3. Implementation with B4 and B5/D9 (both are masking bugs), then the D14 handler change.

## Decisions and measurements

Method (all fixes): dataset 1, branch `~p8` (`dti-dofs --input dti_denoised` from `dti_denoised~noreg`, then
`dti-tensor`), script `DATA_ROOT\parity\run_phase8.sh LABEL` → snapshot `DATA_ROOT\p8\LABEL\` with
`medians.md` (`parity\medians.py`: median FA/MD/RD in `<protocol>_mask`, median of the weighted-mean water maps
in the mask, NaN count). Reference before any fix: `p8\0-ref` (code at `v2.0.dev1`).

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN |
|---|---|---|---|---|---|---|
| 0-ref | tm100 | 0.29233 | 1.4265 | 1.2137 | 384.14 | 31 |
| 0-ref | tm200 | 0.31392 | 1.3382 | 1.1063 | 294.89 | 14 |
| 0-ref | tm300 | 0.33473 | 1.289 | 1.048 | 274.48 | 4 |
| 0-ref | tm400 | 0.34128 | 1.2457 | 1.0064 | 259.26 | 15 |

- **B1 (2026-11-23)**: DOFS per-protocol maps (pairs, means, weights, water series) take the geometry of their
  own protocol (b0 maps and `nanmask`: first protocol); `average_pairs` smoothing uses that protocol's
  spacing; `_tensor` and `_invalid_voxels` written as volumes with the protocol geometry. `p8\1-B1` vs
  `0-ref`: `dti_dofs` 401/401 bit-identical (the 4 protocols share one geometry without registration),
  `dti_fit` values bit-identical, 8 files differ by geometry only (`_tensor`, `_invalid_voxels`). Medians
  unchanged. The `dti_registered` geometry loss is the old elastix code; the new registration (phase 10) must
  keep the geometry.
- **B2 (2026-11-23)**: the fat-fraction maps of the pairs use the foreground (b0) mask for every direction
  (the old code replaced it with the last pair's non-saturated mask after each direction). `p8\2-B2` vs
  `p8\1-B1`: `dti_fit` 45/45 identical, `dti_dofs` 395/401: only `tm100` and `tm200` `pair{1,2,3}_idir02_ffmap`
  change (voxels saturated in `idir01`, before 0, now computed; max abs diff 0.36). Medians unchanged
  (`_ffmap` is not used downstream).
- **B3 (2026-11-23)**: R2* median-filtered once (3×3×3) in `dofs_b0`; `r2star_unfiltered` is now the raw
  fwqpbo map (not used downstream). `p8\3-B3` vs `p8\2-B2`: `_b0_r2star` and every water map / weight /
  tensor map change. Medians: FA +0.0006 to +0.0017, MD/RD −0.1 % to −0.2 %, wmean +1.3 % to +4.5 %.
  The `wmean NaN` counts (31/14/4/15 → 0) are not a B3 effect: they were voxels with a finite `_wmap_mean` but a
  NaN `_wmap_weighted_mean` (NaN weights of the 99th-percentile normalisation, B6); the new R2* moves them
  away by chance. To be handled with B6 in phase 10a.

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN |
|---|---|---|---|---|---|---|
| 3-B3 | tm100 | 0.29292 | 1.4262 | 1.2133 | 389.19 | 0 |
| 3-B3 | tm200 | 0.31404 | 1.3378 | 1.1043 | 308.04 | 0 |
| 3-B3 | tm300 | 0.33551 | 1.288 | 1.0465 | 284.67 | 0 |
| 3-B3 | tm400 | 0.343 | 1.2455 | 1.0057 | 266.71 | 0 |

- **B4 (2026-11-23)**: the twitch exclusion (`|v| < 0.65 median` → NaN) is applied to copies of the b-min
  images (b0 maps only); the per-direction DOFS reads the input signals unchanged. Test
  `test_dofs_twitch_nans_not_in_place` (fails on the old code). `p8\4-B4` vs `p8\3-B3`: only `tm100`
  changes. `dti_dofs`: 14 files, all `tm100_idir01` (pair maps: bit-identical where both are finite, only
  NaN voxels added; means and weights change). Before, the leaked NaNs made `tm100_idir01_wmap_mean` 0 where
  all three pairs had a NaN echo, which dropped those voxels from the tensor mask (`bmin > 0`): mask 36800 →
  39518 voxels (+2718, none removed). Not a twitch criterion: `nanmask` (4D, one channel per b-min readout,
  written in `dti_dofs` only, read by no later stage) flags 41059 voxels (19885 in the b0 mask); 14297 of
  them were already in the old tensor mask (a finite mean from the pairs left), 17015 in the new one. The added voxels look unreliable (idir01 water median 79 vs 615, FA median 0.53, 65 voxels
  > 1e4, max 4.95e4 just under the `5e4` clipping). On the old mask: wmean unchanged (389.19 → 389.02), FA
  0.2929 → 0.3001, MD 1.4262 → 1.4173, RD 1.2133 → 1.1946 (the weighted-mean smoothing spreads the change to
  neighbours). **Open (user: defer to the audit)**: whether twitch voxels are excluded from the tensor fit
  on purpose, and by which rule (any / all / k flagged readouts; a `twitch` cause label built from `nanmask`).

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN |
|---|---|---|---|---|---|---|
| 4-B4 | tm100 | 0.30459 | 1.4151 | 1.1884 | 332.94 | 0 |
| 4-B4 | tm200 | 0.31404 | 1.3378 | 1.1043 | 308.04 | 0 |
| 4-B4 | tm300 | 0.33551 | 1.288 | 1.0465 | 284.67 | 0 |
| 4-B4 | tm400 | 0.343 | 1.2455 | 1.0057 | 266.71 | 0 |

- **B5/D9 (2026-11-24)**: `dti_fit/<protocol>_invalid_voxels` renamed `<protocol>_valid_voxels` (content
  unchanged: True for the mask voxels with no negative eigenvalue). `parity\sanity_mouse.py` follows.
  `p8\5-B5` vs `p8\4-B4`: `dti_dofs` 401/401 and `dti_fit` 45/45 identical after the name mapping; medians
  unchanged.

### Masked-voxel audit (2026-11-24)

Code at 15582a9; counts on dataset 1, `p8\5-B5` (no registration, 82944 voxels, 4 protocols × 7 directions ×
6 readouts). "Partial" = the voxel keeps a value computed from fewer data; "voxel" = the voxel loses its value.

| # | stage | where | condition | why | effect | seen later | dataset 1 |
|---|---|---|---|---|---|---|---|
| 1 | parse (AIM) | `readers/siemens_aim.py` | `abs > 4094.5` per image | ADC saturation (12 bit) | `satmask` per image, signal unchanged | DOFS (#9) only; denoise and tensor-without-DOFS use the saturated signal | 287 / 69 / 8 / 1 voxels (tm100..400, any image) |
| 1b | parse (Bruker) | `readers/bruker.py` | none | | | | |
| 2 | denoise | `denoise.foreground_mask` | mean magnitude of the b-min image > 5th pct of its unique values | background | `_ro<k>_mask` written; **not used by denoising** (LPCA runs on all voxels) | RPBM mask (#15) | 27338 (tm100 ro01) |
| 3 | denoise | `lpca_patches` / Rician lookup | `norm ≈ 0` → NaN; SNR outside the Rice table → LPCA value kept | numerical | never hit (every voxel is in a patch) | | 0 |
| 4 | DOFS b0 | `fatwater.dofs.foreground_mask` | mean b-min magnitude (all readouts, first protocol) > 60th pct of its unique values, holes filled, dilated 2 voxels in-plane | background | outside: fwqpbo not run, NaN b0 maps; per-direction maps NaN (#6) | everything after: water 0 → tensor mask (#12) | 43835 inside |
| 5 | DOFS b0 | `pipeline.dofs` (twitch) | per b-min readout: `abs < 0.65 × median over readouts` → NaN (copies, B4) | muscle twitch (signal drop in one readout) | partial: fwqpbo fits the voxel without those echoes (NaN residuals set to 0, `pcls_dict`); `nanmask` written | no (`nanmask` read by nobody) | 41059 voxels with ≥1 flagged readout, 19885 in #4 |
| 6 | DOFS dir | `fatwater.dofs.dofs` | outside #4 | background | pair water/fat maps NaN | `average_pairs` → 0 (#10) | |
| 7 | DOFS dir | `dualecho.dual_echo`, `dofs` | `d1, d2 < 0` clipped to 0; `B < 0` → 0 | no real dual-echo solution / noise | pair water map can be exactly 0 | `average_pairs`: 0 = missing (#10) | with #8: 8.7k voxels per pair × direction (of 43835) |
| 8 | DOFS dir | `pipeline.dofs` | pair `wmap > 5e4` → 0 (same for fmap) | "binning issues" (old comment) | pair water map 0 | as #7; indistinguishable from #7 on disk | see #7 |
| 9 | DOFS dir | `pipeline.dofs` → `average_pairs` | either readout of the pair saturated (#1) | saturation | partial: pair dropped from the mean | | |
| 10 | DOFS dir | `average_pairs` | pair water map 0 or NaN (#6–#9) | missing value | partial: pair dropped; all 3 pairs missing → direction mean and weighted mean **0** (masked mean) | tensor (#12, #13) | 4.3–4.5k voxels per direction in #4 |
| 11 | DOFS dir | `average_pairs` | 99th-pct normalisation NaN → weight NaN (B6) | | weighted mean NaN | tensor (#13) | 0 since B3 (by chance) |
| 12 | tensor | `pipeline.fit_tensor` | b-min water `> 0` (`positive`), + Otsu (`otsu`) | background, saturation, #10 on the b-min direction | `_mask` | metrics computed on `_mask` | 39518 / 39716 / 39710 / 39731 |
| 13 | tensor | `tensor.tensor_calc` | any direction `≤ 0` or NaN (#10 or #11 on a non-b-min direction) | log of the signal | **voxel not fitted but left in `_mask`**: D = 0, then FA = 1, MD = RD = e = 0, `valid` True (**B9**) | medians, RPBM | 1221 / 1024 / 1093 / 1047 |
| 14 | tensor | `tensor._fit_lm` | not converged in 100 iterations | | kept (warning) | | |
| 15 | tensor | `tensor.dti_metrics` | any eigenvalue < 0 | non-physical tensor | metrics NaN, `valid_voxels` False | RPBM (`finite_mask`) | 9706 / 9421 / 9795 / 9089 (3326 / 2776 / 3204 / 2544 in #2) |
| 16 | tensor | `tensor.dti_metrics` | FA > 1 → 1; diffusivities > 3e-3 → 3e-3 | outliers | clipped values, no flag | RPBM | |
| 17 | RPBM | `pipeline.rpbm` | #2 of the first protocol and first readout (recomputed if absent), holes filled in-plane; RD and D0 finite (#15 in any protocol); `--QC`: RD (mostly) decreasing instead of #2 | background, invalid tensors, non-monotonic RD | NaN parameters; `denoised_mask`, `finite_mask`, `valid_mask` written | | |
| 18 | RPBM | `rpbm.fit_rpbm` | parameter > `CLIP` → NaN (uncertainty kept) | outliers | NaN parameter | | |
| 19 | on disk | `toolbox/handlers.py` | NaN, ±inf written as -1; float values ≈ -1 read as NaN | D14 | ambiguous | | |

Findings:
- **B9 (new)**: #13. The unfitted voxels look like valid fits with FA 1 and MD 0 and are counted in the
  `medians.md` FA/MD/RD medians and fed to RPBM (finite RD 0). Fix: `_mask` = the voxels actually fitted
  (or NaN metrics and `valid` False for them).
- 0 means "missing" in the DOFS averaging (#7, #8, #10): a real water value of 0 and a missing value are the same,
  and three different causes (background, no dual-echo solution, clipping) end up as one 0. Then a direction
  with no water value makes the voxel unfittable (#13) rather than fitted on the other directions.
- The twitch rule (#5) is a per-echo exclusion from the b0 fit, not a voxel exclusion: with B4, no voxel is
  dropped for twitching. The open question of B4 (twitch voxels out of the tensor fit?) is a new rule, not a
  fix.
- Two foreground masks with different rules (#2: 5th percentile, no fill; #4: 60th percentile, filled and
  dilated), and RPBM uses #2 while the tensor uses #4 (through #12).
- Saturation is excluded only by DOFS (#9); denoise, `first_readout` (tensor without DOFS) and Bruker data
  ignore it.
- 24 % of the tensor mask (12 % of the denoise foreground) has a negative eigenvalue (#15).

Proposed cause labels (one volume per protocol, final status of each voxel, **first cause in chain order**;
partial exclusions #5, #9, #10 written as count maps, not labels):

| label | cause | from |
|---|---|---|
| 0 | valid tensor | |
| 1 | background (outside the DOFS foreground, or below Otsu) | #4, #12 |
| 2 | no water value in the b-min direction | #10 → #12 |
| 3 | no water value in another direction | #10, #11 → #13 (B9) |
| 4 | negative eigenvalue | #15 |
| 5 | outside the RPBM mask / not monotonic (RPBM volume only) | #17 |

### Invalid-voxel flow (D24, user 2026-11-24)

User choices (2026-11-24): per-image cause codes in `DwiSeries` (replacing `satmask`); the two foreground
masks kept as two causes (denoise background first, DOFS background second); flagged voxels excluded from
the LPCA patches (and from the global noise PCA), like voxels outside the volume (zero column, not counted:
exact "missing" in the patch correlation).

Measured (`p8\5-B5`): the denoise foreground (25.9k to 28.9k voxels per protocol and readout) is inside the DOFS
foreground (43835) up to 0.1 to 4 %; 12k voxels of each tensor mask are outside it (median FA 0.48 to 0.53 vs
0.28 to 0.32 inside): they leave the tensor fit, the medians will move.

Implementation steps (one commit each, `run_phase8.sh` snapshot and medians after each):
- S1 data model: `invalid.py` (cause codes, chain order, ITK-SNAP label file, `first_cause` reduction);
  `DwiSeries.invalid` uint8 replaces `satmask`; handlers write `<protocol>_invalid` (4D, per protocol: D18
  for this file), read old `saturation_mask_*` files as code `saturated`.
- S2 parse: saturation → code. S3 denoise: LPCA and noise PCA skip invalid voxels; denoise background → code
  per readout. S4 DOFS: twitch, DOFS background, pairs with an invalid echo dropped, no dual-echo value,
  clipping, weighted-mean failure → codes; water series carry `invalid`. S5 tensor: fit only voxels with no
  invalid image (B9), NaN metrics elsewhere, Otsu and negative eigenvalue → codes; 3D `<protocol>_invalid`.
  S6 RPBM: tensor invalid volumes replace its mask and `isfinite` test. S7 D14: NaN no longer written as -1.

- **S1 (2026-11-24)**: `invalid.py` (`Cause` codes 1–12 in chain order, `flag` keeps the first cause,
  `first_cause`, `valid`, `counts`, ITK-SNAP `labels`); `DwiSeries.invalid` (uint8, default all valid) replaces
  `satmask`, `DwiSeries.flag(mask, cause, images)`, `valid()`; the AIM reader flags `saturated`; handlers write
  `<protocol>_invalid.mha` (4D, one channel per image) and `labels_invalid.txt` with every series output
  (`dwi`, `dti_denoised`), no more per-image `saturation_mask_*` files nor `satmask` row fields; old outputs
  (masks named by `satmask` fields) are read as code `saturated`; `dti-dofs` falls back on the `dwi` masks
  for an old `dti_denoised`. DOFS pair exclusion: any code of the pair's readouts (only `saturated` exists at
  S1). `p8\6-S1` vs `p8\5-B5`: all volumes identical, `metadata.yml` differs by the dropped `satmask` field;
  medians unchanged. New `dti-parse` (`dwi~s1`): images and rows identical to `dwi~p8`, codes = old masks
  (4 protocols). Helper `parity\same_snapshots.py A B`.

- **S2** (saturation code at parse) was done with S1.
- **S3 (2026-11-24)**: denoise. Voxels invalid in any image of a readout group are left out of the global noise
  PCA (mean and components on the valid voxels), of the local 3×3×3 noise statistics and of the final Gaussian
  filter (`masked_filter`: filt(x w) / filt(w), unbiased count from the valid voxels), and of every LPCA patch
  (zero column, not counted: exact "missing", checked against the per-patch loop); they keep their input
  values. Background (outside `<protocol>_ro<k>_mask`) is flagged `background` in the images of readout k.
  Tests: `test_lpca_patches_exclude_vs_loop`, `test_excluded_voxels_do_not_corrupt` (changing an excluded voxel
  changes nothing else), `test_denoise_invalid`.
  New chain script `parity\run_phase8_chain.sh LABEL [SRC]` (from the new parse `dwi~s1`: denoise, DOFS,
  tensor; SRC = a checkout run through `PYTHONPATH`, e.g. the worktree `Dev\mutools-dti-ref`). Reference
  `p8\7-S1chain` (S1 code): identical to `p8\6-S1` (volumes; `metadata.yml` differs).
  `p8\8-S3` vs `p8\7-S1chain`:
  - denoising: readouts without saturated voxels change by rounding only (rel ≤ 5e-13: the mean of the PCA is
    taken over a copy); readouts with saturated voxels (tm100 ro1–6: 286 to 2, tm200 ro1–5: 69 to 1, tm300
    and tm400 ro1: 8, 1) change everywhere through the noise map (sigma2 median ratio 1.000 to 1.002, 1–99 %
    0.93–1.07 in tm100 ro1) and the discrete LPCA eigenvalue cut: foreground rel. diff median 3e-5 to
    1.7e-3, max 5 % to 76 % (tm100 ro2).
  - DOFS: the background codes drop the pairs with a background echo (S1 rule), so the tensor mask shrinks
    to about the denoise foreground: 39518 → 25857 (tm100; −13.7k to −14.3k per protocol, +5 to +8). On the
    voxels in both masks: FA +0.0014 to +0.0020, MD −0.03 % to −0.17 %.
  - New: 44 to 168 voxels with a NaN weighted mean (B6 NaN weights next to the dropped pairs), and 392 to 597
    voxels of the new tensor mask unfitted (B9: FA 1). Both are handled in S4/S5.

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN |
|---|---|---|---|---|---|---|
| 8-S3 | tm100 | 0.27959 | 1.4253 | 1.2141 | 1005.8 | 44 |
| 8-S3 | tm200 | 0.28931 | 1.3478 | 1.1292 | 936.17 | 70 |
| 8-S3 | tm300 | 0.30765 | 1.2991 | 1.0727 | 871.73 | 66 |
| 8-S3 | tm400 | 0.32215 | 1.2511 | 1.018 | 858.98 | 168 |

(medians over the tensor mask, now about the denoise foreground: not comparable with the earlier rows)

- **S4–S6 (2026-11-24, one commit: they share `pipeline.py`)**. User (2026-11-24): a dual-echo value clipped
  at 0 is not invalid (a small negative value is noise): 0 is a valid water value, no more "0 = missing".
  - S4 DOFS: `twitch` flagged on the b-min readouts of the first protocol (`nanmask` still written),
    `background_dofs` outside the DOFS foreground (all protocols, one grid required); the b0 fit takes the
    invalid b-min echoes as NaN (any cause, the B4 copies) and fits the foreground voxels with ≥ 3 valid
    echoes (`MIN_B0_ECHOES`; the others inherit the first cause of their echoes); a pair is invalid where an
    echo is invalid, `clipped` (`> DOFS_CLIP` = 5e4, pair maps NaN instead of 0) or non-finite
    (`no_dualecho`); `average_pairs` takes the per-pair invalid masks (0 kept as a value; NaN where every
    pair is invalid); a direction is invalid where all its pairs are (first cause) or the weighted mean is
    NaN (`weights`, B6 normalisation unchanged); the water series carries the direction codes, written as
    `dti_dofs/<protocol>_invalid.mha` (4D, one channel per direction) and read back by `dofs_series`.
  - Found while checking S4 (`p8\9-S4`): the R2* median filter spread the NaNs outside the fit mask into
    914 edge voxels of the fit (NaN R2*, then NaN pair maps, flagged `no_dualecho` by the guard). The old
    code had it too (edge then in the background). Fixed: `fatwater.dofs.masked_median` (median over the
    in-mask neighbours; equal to `median_filter` where the cube is inside the mask).
  - S5 tensor: fitted voxels = all images valid and positive (`not_positive` for the rest: B9 fixed),
    `below_otsu`, `negative_eigenvalue`; `<protocol>_invalid` (3D, first cause); metrics, S0, tensor and
    residuals NaN at invalid voxels; `_mask` = fitted voxels; `_valid_voxels` = code 0.
  - S6 RPBM: `RPBM_invalid` = first cause over the protocols' tensor codes, then `background` (outside the
    mask) or `rpbm_qc`, then `rpbm_outlier` (some parameter above its limit); the codes replace the
    `isfinite` test (kept for old tensor outputs, flagged `not_positive`). Unit tests only (no RPBM run on
    dataset 1 in this step: 1 h 30 with dictionary generation).
  - Tests: `test_dofs_invalid`, `test_masked_median`, `test_average_pairs` (0 valid, all pairs invalid),
    `test_pipeline_fit_tensor_invalid` (B9), `test_pipeline_rpbm_and_roi` (codes).
  - `p8\10-S6` vs `p8\8-S3`: b0 fit 43852 → 26889 voxels (DOFS foreground ∩ ≥ 3 valid echoes, ≈ denoise
    foreground). Tensor codes (tm100 / tm200 / tm300 / tm400): saturated 53 / 16 / 15 / 15, twitch 31 / 0 / 0 /
    0, weights 5 / 1 / 0 / 1, not_positive 1382 / 708 / 644 / 728 (a direction with water exactly 0: valid
    water, but the log-linear start of the fit needs > 0), negative_eigenvalue 3447 / 2541 / 2667 / 2140; valid
    21102 / 22376 / 22023 / 22366; no FA = 1 left, all metrics finite on valid voxels. On the voxels valid in
    both: FA −0.0016 to +0.0020, MD +0.2 % to +0.5 %. `parity\medians.py`: "wmean NaN" now counts inside the
    mask (0 everywhere; 8-S3 recomputed: 0 / 0 / 3 / 0).

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN (in mask) |
|---|---|---|---|---|---|---|
| 10-S6 | tm100 | 0.26382 | 1.4356 | 1.2312 | 1052 | 0 |
| 10-S6 | tm200 | 0.28509 | 1.3532 | 1.1388 | 955.06 | 0 |
| 10-S6 | tm300 | 0.30297 | 1.305 | 1.0809 | 896.44 | 0 |
| 10-S6 | tm400 | 0.31722 | 1.2584 | 1.0289 | 885.5 | 0 |

- **Zero signals fitted (user, 2026-11-24)**: `tensor.fittable` (finite, ≥ 0, some signal > 0); the log-linear
  initial guess floors the zeros at `LOG_FLOOR` = 1 % of the voxel's largest signal, Levenberg-Marquardt fits
  the data with its zeros. Cause `not_positive` renamed `bad_signal` (negative, non-finite or zero in every
  image). Test `test_tensor_calc_zero_signal`. `p8\11-zero` (tensor rerun on the `10-S6` DOFS) vs `p8\10-S6`:
  codes unchanged outside the former `not_positive` voxels; of these (1382 / 708 / 644 / 728), 175 / 121 / 121
  / 162 are now valid, 891 / 366 / 354 / 318 have a negative eigenvalue, 316 / 221 / 169 / 248 stay
  `bad_signal` (water 0 in all 7 directions). The recovered valid voxels have an unusual FA (median 0.16 /
  0.24 / 0.55 / 0.56 vs 0.26 / 0.29 / 0.30 / 0.32): a zero water direction mostly marks an unreliable voxel.
  Medians: FA −0.0003 to +0.0003, MD +0.03 % to +0.1 %.

| snapshot | protocol | FA | MD | RD | wmean | wmean NaN (in mask) |
|---|---|---|---|---|---|---|
| 11-zero | tm100 | 0.26363 | 1.4364 | 1.2324 | 1003.2 | 0 |
| 11-zero | tm200 | 0.28495 | 1.3537 | 1.1397 | 933.31 | 0 |
| 11-zero | tm300 | 0.30305 | 1.3056 | 1.0821 | 876.38 | 0 |
| 11-zero | tm400 | 0.31749 | 1.2597 | 1.0304 | 866.44 | 0 |

- **D18 + S7 (user 2026-11-24: images as 4D)**: on-disk format 2, marked by `format.yml`
  (`mutools_dti_format: 2`, written by every output): images as one 4D `<protocol>.mha` per protocol (channel i
  = the protocol's i-th row of `metadata.yml`), next to `<protocol>_invalid.mha`; NaN written as NaN (±inf as
  NaN), D14 done. Old outputs (no `format.yml`) still read: per-image volumes, -1 decoded as NaN, `satmask`
  masks. `handlers.format_info`, `is_old_layout`; test `test_handler_old_layout`. Parity helpers
  `medians.py`, `same_snapshots.py` decode -1 only without `format.yml`; `run_phase8_chain.sh` takes
  `PARSED=<branch>`. `dwi~s7` (new parse): 4 × (`<protocol>.mha`, `_invalid.mha`) + metadata, format, labels.
  `p8\12-S7` (chain from `dwi~s7`) vs `p8\11-zero`: all volumes identical (`dti_dofs` 406, `dti_fit` 50),
  `labels_invalid.txt` differs (cause renamed after `10-S6`), `format.yml` added; medians identical.
- **D2 rename (2026-11-24)**: target `dwi` → `dti_parsed` (outputs of `dti-parse`, `dti-parse-bruker`; inputs
  of `dti-denoise`, `dti-dofs --input`/`parsed`, `dti-tensor --input`, `dti-rpbm --mask`). No fallback to
  `dwi`: existing folders are renamed by hand (CHANGELOG). New parse `dti_parsed~s13` vs `dwi~s7`: 11/11 files
  identical; `run_phase8_chain.sh` now copies into `dti_parsed~c<LABEL>` (default `PARSED=dti_parsed~s13`);
  `p8\13-parsed` vs `p8\12-S7`: `dti_dofs` 407/407, `dti_fit` 51/51 identical, medians identical.

Draft (before the user choices):

Rule: invalid voxels get a mask in the stage that detects them; every later stage uses it. Applied to the
audit:
- Data model: `DwiSeries.satmask` (bool, per image) becomes `DwiSeries.invalid`: uint8 (x, y, z, n), 0 =
  valid, else the cause code of that image voxel (first cause in chain order, codes ordered by the chain).
  `take`/`select`/`groupby` carry it like `satmask` today. Stages add codes, never clear them.
- Per-voxel causes (background) set every image of the voxel; per-image causes (saturation, twitch, no
  dual-echo solution) set one image. A stage needing all images of a voxel (tensor fit: 7 unknowns, 7 images
  on AIM) treats a voxel with any invalid image as invalid.
- Codes: 1 saturation (parse, #1), 2 background (one foreground mask, computed once, #2/#4 merged), 3 twitch
  (#5, b-min readouts), 4 no dual-echo water value (#7, per pair, then per direction when all pairs are
  invalid), 5 clipped `> 5e4` (#8), 6 weighted-mean failure (#11), 7 not fitted / below Otsu (#12/#13), 8
  negative eigenvalue (#15), 9 RPBM exclusion (#17), 10 RPBM outlier (#18).
- Uses: denoise (LPCA) keeps all voxels (patches need a full grid) but the flagged voxels stay flagged; DOFS
  b0 fit uses background, saturation and twitch; per-direction DOFS drops the pairs with an invalid echo
  (replaces the 0-as-missing of `average_pairs`); tensor fits only the voxels with no invalid image (B9 fixed
  by construction) and writes NaN metrics elsewhere; RPBM uses the tensor-stage invalid volume instead of
  its own mask and `isfinite` test.
- On disk (D14/D18): one uint8 volume per protocol output, `<protocol>_invalid` (4D, one channel per image,
  or 3D reduced = first cause over images, for the tensor and RPBM outputs) + ITK-SNAP label file; NaN no
  longer written as -1.
