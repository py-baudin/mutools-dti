# mutools-dti: processing pipeline

This document describes the processing stages of `mutools-dti` (version 2, branch `refactor`) for muscle
diffusion MRI with stimulated-echo (STE) acquisitions and Dixon olefinic fat suppression (DOFS). It explains
what each stage does, its defaults and outputs, and how it differs from the previous version (1.x, the
`mutools_dti` package based on `mutools`). References are listed at the end.

## 1. Data and chain

**Input data.** The main use case is the Siemens AIM protocol: STE diffusion-weighted EPI acquired at several
mixing times (TM 100, 200, 300, 400 ms), each with 7 diffusion directions (one b-min, about 25–100 s/mm², and
six at about 400 s/mm²) and 6 readouts. The readouts are shifted relative to the stimulated echo (echo shifts
1.1, 3.3, 5.5, 7.8, 10.0, 12.2 ms) so that water and fat can be separated from the multi-echo signal
(DOFS, [Burakiewicz 2018]). Every readout × direction is a separate acquisition (repetition time 5 s), and
every slice a separate excitation (2D multi-slice EPI). Bruker ParaVision single-readout data are also read
(`dti-parse-bruker`); DOFS is then skipped.

**Chain.** The stages are command-line programs (`mutools-dti <program> <id>`) that read and write named
targets in a work folder:

| stage | program | input target | output target |
|---|---|---|---|
| parse | `dti-parse` (`dti-parse-bruker`) | DICOM folder (ParaVision scans) | `dti_parsed` |
| denoise | `dti-denoise` | `dti_parsed` | `dti_denoised` |
| register | `dti-register` | `dti_denoised` | `dti_registered` |
| SNR maps | `dti-regmaskSNR` | `dti_registered` | `dti_snr_masked` |
| fat/water separation | `dti-dofs` | `dti_registered` | `dti_dofs` |
| tensor fit | `dti-tensor` | `dti_dofs` | `dti_fit` |
| ROI template | `dti-roi` | `dti_denoised` | `roi_dti` |
| RPBM | `dti-rpbm` | `dti_fit` | `dti_rpbm` |

Each step program can take another upstream target (`--input`, e.g. `dti-tensor --input dti_denoised` to skip
DOFS). In Python, `pipeline.run` chains the stages with switches (`denoise`, `register`, `dofs`, `tensor`,
`rpbm`).

**Data model.** The images of one protocol (one mixing time) form a `DwiSeries`: a 4D volume (complex for
AIM), a table of the acquisition fields of each image (b-value, b-matrix, readout, direction, echo time...),
protocol parameters (mixing and diffusion times, field strength) and a per-voxel cause code for invalid
voxels. On disk, a protocol is one 4D `.mha` file, its `metadata.yml` table and `<protocol>_invalid.mha`.

**Invalid voxels.** A voxel found invalid by a stage is flagged with a cause code (saturated, background,
outside the field of view, muscle twitch, no DOFS value, clipped, bad signal, fit not converged, negative
eigenvalue...) and excluded by every later stage. The codes are written with each output
(`<protocol>_invalid.mha`, legend in `labels_invalid.txt`, readable in ITK-SNAP). Metrics are NaN at invalid
voxels.

## 2. Stages

### 2.1 Parse (`dti-parse`)

Reads the DICOM files (`dicomstack`) and builds one series per mixing time (series description
`aim_ep2d_diff_TM<mixtime>`). The complex image is the product of the magnitude series and of the phase series
(rescaled from [−4096, 4096] to [−π, π]). The readout and the direction are derived from the sequence name
(scan index), the b-value and direction from the Siemens b-matrix, the field strength from the imaging
frequency. The echo shift of each readout is read from the protocol stored in the Siemens series header (CSA,
`sWipMemBlock.alFree[14..19]`). Voxels above the 12-bit range of the magnitude images are flagged
`saturated`.

### 2.2 Denoise (`dti-denoise`)

Local PCA denoising [Manjón 2013], per protocol and readout (b-min image first):

- noise variance map from a global PCA of the diffusion-weighted images (least significant components),
  corrected for the Rician bias of magnitude data [Koay 2006] and smoothed (Gaussian filter, as version 1);
- patch-wise PCA (one 4×4×4 patch per voxel), components with eigenvalue below `coeff² × σ²` discarded
  (`--coeff`, default 1.3), patches merged with weights 1 / (1 + kept components); Rician correction of the
  result; the phase of the complex images is kept;
- outputs: denoised images, noise variance (`_sigma2`), SNR maps of the b-min and b≈400 images (`_mSNR_b0`,
  `_mSNR_b400`), foreground mask of the b-min image (voxels outside: `background`), overview images.

Invalid voxels are left out of the noise estimation and of the patches.

### 2.3 Register (`dti-register`)

In-plane registration with `tomio.elastix`, a numpy/SimpleITK implementation of the Elastix framework
[Klein 2010]. Default (preset `rigid`, `--shot protocol`):

- reference: the b-min image of the first readout of the first protocol (TM 100);
- one rigid in-plane transformation (one rotation, two translations) per protocol, estimated on the summed
  magnitudes of the protocol; the first protocol is the reference group and is not moved (motion within a
  protocol is not corrected);
- metric: mutual information restricted to a foreground mask; 2-level Gaussian pyramid; L-BFGS; seeded random
  sampler (deterministic);
- resampling on the reference grid (cubic spline), magnitude and phase interpolated separately; cause codes
  by nearest neighbour; voxels mapped outside the moving image flagged `outside_fov`; the denoising maps are
  warped with the transformation of their readout's b-min image;
- outputs: registered series, `transform.yml`, checkerboard overviews and intensity profiles (moved protocols
  only).

Other presets: `old` (settings of version 1), `affine`, `bspline`; `--shot none` registers every image
separately.

### 2.4 SNR maps (`dti-regmaskSNR`)

Collects the SNR maps of the denoising (registered with the images), sets them to NaN where the b-min image
is saturated, and writes their mean over the readouts (`<protocol>_mSNR_b0_mean`).

### 2.5 Fat/water separation (`dti-dofs`)

The AIM acquisition suppresses the main fat resonances; the remaining olefinic fat (≈ 5.3 ppm, ≈ 74 Hz from
water at 2.9 T) is separated from water using the echo shifts [Burakiewicz 2018]. Two steps:

**(a) b0 fat/water fit** (`fatwater/ideal.py`, b-min images of the first protocol, 6 echoes, complex). Signal
model per voxel:

  s(t) = exp((i·b0 − R2*)·t) · e^{iφ0} · (W + F·c(t)·e^{i·ws·t})

with c the olefinic fat model, W, F real, one R2* for water and fat, and ws a fat frequency offset relative to
the model. The fit follows the IDEAL / variable projection approach [Reeder 2004; Hernando 2008; Golub 2003]
with a region-growing style initialization and a fitted fat frequency offset, as in `fwsifs` [Baudin 2026]:

1. candidates: per voxel, a water-dominant and a fat-dominant solution from magnitude fits (R2*, W, F, ws),
   each giving a B0 phasor;
2. selection: each voxel takes the candidate closest to a confidence-weighted local mean of the selected B0
   (field b0 + ff·ws, smoothed with a shrinking filter);
3. fit: Levenberg–Marquardt on (b0, R2*, ws) with W, F, φ0 eliminated by phase-constrained least squares; b0
   and ws are pulled towards their local means (ws is determined only where water and fat are both present);
   the selection and its global flip are both fitted and the lower cost kept per connected region.

Outputs: water, fat, fat fraction, B0, R2* (median-filtered), ws (Hz) and residual maps (`<protocol>_b0_*`).
Voxels with a signal drop in one b-min readout are flagged `twitch` and that echo is skipped; voxels outside
the DOFS foreground or with fewer than 3 valid echoes are not fitted.

On the AIM data, ws ≈ +20 Hz (≈ 0.16 ppm): the fat signal behaves as if it were ≈ 94 Hz from water. This was
measured independently in the b-min fit and in the diffusion-weighted images; its cause (e.g. a lipid-induced
susceptibility shift as in [Baudin 2026], or the spectral model) is not established. The phase of each echo also
carries an error of 0.1–0.25 rad, random between images (motion, coil combination, partial Fourier); it is not
modelled and leaves a small fat fraction floor (≈ 0.02–0.04) in lean muscle.

**(b) Per-direction water maps** (`fatwater/dofs.py`, magnitudes of each direction's 6 echoes, corrected for
R2*). The squared magnitudes satisfy |s_k|² = u + v·cos θ_k with u = W² + F², v = 2WF and θ_k the fat phase
at echo k; (W + F)² = u + v and (W − F)² = u − v give two solutions, assigned to water and fat with the fat
fraction expected from step (a) at the b-value of the direction (fat diffuses much less than water). Two modes:

- `--echoes all` (default): the 6 echoes in one weighted least-squares fit with the fitted ws. The weight of echo
  k is w1·w2·w3: w1 = 0 for flagged echoes (twitch, saturation), w3 = exp(−4·R2*·t_k) (variance of the
  R2*-corrected squared magnitudes), w2 = min(1, smoothed observed / smoothed predicted magnitude)⁴ against
  unflagged signal dropouts (motion during the diffusion encoding, which removes most of the signal of one
  acquisition over a slice; same idea as [Führes 2023]), from a first fit with w1·w3 (σ 3 mm), then a second fit.
  A direction is invalid where fewer than 3 echoes are valid;
- `--echoes pairs` (version 1 method): three disjoint echo pairs (1+5, 3+6, 2+4), each solved in closed form
  [Eggers 2011], then averaged with weights (S_p / max_q S_q)⁴ from the pair water maps smoothed over their valid
  voxels (σ 3 mm), against signal dropouts (as in [Führes 2023]); the fat frequency is the nominal 74 Hz.

The pairs were chosen for the nominal fat frequency: at ≈ 94 Hz two of them are nearly degenerate
(|cos θ₂ − cos θ₁| 0.13 and 0.26, against 0.93 at 74 Hz) and amplify noise; the all-echo fit is well
conditioned at any frequency. Outputs: per-pair (or per-group) water, fat and fat fraction maps, the
(weighted) mean water map of each direction (input of the tensor fit), and cause codes (`no_dualecho`,
`clipped`).

### 2.6 Tensor fit (`dti-tensor`)

Diffusion tensor fit of the DOFS water images [Kingsley 2006]: log-linear least squares as the initial guess,
then non-linear least squares on S = S0·exp(−b:D) by Levenberg–Marquardt, independently in each voxel. Fitted
voxels: positive b-min signal (`--mask positive`), optionally above the Otsu threshold [Otsu 1979] of the
b-min image (`--mask otsu`, for images with a noise background), and all images valid and positive.
Outputs: tensor, S0, residual, eigenvalues e1–e3, MD, FA, RD (diffusivities in 10⁻³ mm²/s, clipped), mask
and cause codes (`bad_signal`, `not_converged`, `negative_eigenvalue`).

### 2.7 ROI template (`dti-roi`)

Writes the reference image (magnitude of the b-min image of the registration reference) and an empty label
volume on the same grid, with a label file (`--labels`; `--no-labels` for none), for drawing muscle ROIs in
ITK-SNAP.

### 2.8 RPBM (`dti-rpbm`)

Fit of the random permeable barrier model [Novikov 2011; Fieremans 2017] to the radial diffusivity at the
diffusion times of the protocols (mixing time + 16.3 ms by default), adapted from the NYU Matlab code. The free
diffusivity D0 is the mean axial diffusivity of the protocols after the first. Methods: dictionary matching
(default; median of the matches over sub-dictionaries, bounds from the 2.5 and 97.5 percentiles) or non-linear
least squares (`--fit-method lsq`). `--seed` makes runs reproducible; `--QC` fits only voxels where the
radial diffusivity decreases with time. Outputs: RPBM parameters (D0, τ, ζ and the derived fibre size a,
permeability κ, surface-to-volume ratio S/V and tortuosity) with their uncertainties, masks and cause codes.

## 3. Differences with version 1

| stage | version 1 | version 2 |
|---|---|---|
| package | `mutools_dti` on `mutools` (I/O, registration, fat/water, noise) | standalone; `tomio` (I/O, registration), `dicomstack` (DICOM), `machines` (CLI) |
| storage | one 3D file per image, NaN written as −1, saturation masks per image | one 4D file per protocol, NaN as NaN, per-voxel cause codes (`_invalid`) |
| invalid voxels | saturation masks, ad hoc NaN handling | cause codes, flagged by the detecting stage and excluded by all later ones |
| parse | echo times hard-coded (1.11 … 12.19 ms) | echo shifts read from the protocol (1.1 … 12.2 ms) |
| denoise | LPCA | same method and results (to 1e-15), ≈ 5× faster; invalid voxels excluded |
| register | every image registered separately (mean squares, no mask, 5-level pyramid) | one rigid transformation per protocol (mutual information in a foreground mask); old settings: `--preset old --shot none` |
| b0 fat/water | `fwqpbo` (graph cut, [Berglund 2017]) | `ideal` with the fat frequency offset ws; water/fat from the complex fit |
| per-direction DOFS | three dual-echo pairs at 74 Hz, averaged with weights relative to a per-voxel 99th percentile (NaN when one pair was invalid) | the 6 echoes in one weighted least-squares fit with the fitted fat frequency (flagged echoes excluded, dropouts and late echoes down-weighted); the pairs remain available (`--echoes pairs`, weights relative to the best valid pair) |
| tensor fit | one conjugate-gradient minimization over all voxels | per-voxel Levenberg–Marquardt (the old fit did not converge on low-signal data); unchanged to 1e-11 on the reference data |
| FA | NaN for isotropic tensors (rounding) | 0 |
| RPBM | random, not reproducible | `--seed`; maps written with the image geometry |
| removed | SE parsing, `b0corr`, `snrcalc`, tensor statistics, `simple-ivim` | — |

Design decisions and measurements: `docs/plan/`.

## References

- [Baudin 2026] Baudin PY, Reyngoudt H, Schunk V, et al. Effects of lipid-induced magnetic microstructure on fat fraction quantification in muscular dystrophies. Magn Reson Med 2026; published online 13 August 2026. doi:10.1002/mrm.70565
- [Berglund 2017] Berglund J, Skorpil M. Multi-scale graph-cut algorithm for efficient water-fat separation. Magn Reson Med 2017; 78:941–949. doi:10.1002/mrm.26479
- [Burakiewicz 2018] Burakiewicz J, Hooijmans MT, Webb AG, Verschuuren JJGM, Niks EH, Kan HE. Improved olefinic fat suppression in skeletal muscle DTI using a magnitude-based Dixon method. Magn Reson Med 2018; 79:152–159. doi:10.1002/mrm.26655
- [Eggers 2011] Eggers H, Brendel B, Duijndam A, Herigault G. Dual-echo Dixon imaging with flexible choice of echo times. Magn Reson Med 2011; 65:96–107. doi:10.1002/mrm.22578
- [Fieremans 2017] Fieremans E, Lemberskiy G, Veraart J, Sigmund EE, Gyftopoulos S, Novikov DS. In vivo measurement of membrane permeability and myofiber size in human muscle using time-dependent diffusion tensor imaging and the random permeable barrier model. NMR Biomed 2017; 30:e3612. doi:10.1002/nbm.3612
- [Führes 2023] Führes T, Saake M, Lorenz J, et al. Reduction of the cardiac pulsation artifact and improvement of lesion conspicuity in flow-compensated diffusion images in the liver—A quantitative evaluation of postprocessing algorithms. Magn Reson Med 2023; 89:423–439. doi:10.1002/mrm.29427
- [Golub 2003] Golub G, Pereyra V. Separable nonlinear least squares: the variable projection method and its applications. Inverse Problems 2003; 19:R1–R26. doi:10.1088/0266-5611/19/2/201
- [Hernando 2008] Hernando D, Haldar JP, Sutton BP, Ma J, Kellman P, Liang ZP. Joint estimation of water/fat images and field inhomogeneity map. Magn Reson Med 2008; 59:571–580. doi:10.1002/mrm.21522
- [Kingsley 2006] Kingsley PB. Introduction to diffusion tensor imaging mathematics: Part III. Tensor calculation, noise, simulations, and optimization. Concepts Magn Reson Part A 2006; 28A:155–179. doi:10.1002/cmr.a.20050
- [Klein 2010] Klein S, Staring M, Murphy K, Viergever MA, Pluim JPW. elastix: a toolbox for intensity-based medical image registration. IEEE Trans Med Imaging 2010; 29:196–205. doi:10.1109/TMI.2009.2035616
- [Koay 2006] Koay CG, Basser PJ. Analytically exact correction scheme for signal extraction from noisy magnitude MR signals. J Magn Reson 2006; 179:317–322. doi:10.1016/j.jmr.2006.01.016
- [Manjón 2013] Manjón JV, Coupé P, Concha L, Buades A, Collins DL, Robles M. Diffusion weighted image denoising using overcomplete local PCA. PLoS ONE 2013; 8:e73021. doi:10.1371/journal.pone.0073021
- [Novikov 2011] Novikov DS, Fieremans E, Jensen JH, Helpern JA. Random walks with barriers. Nat Phys 2011; 7:508–514. doi:10.1038/nphys1936
- [Otsu 1979] Otsu N. A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern 1979; 9:62–66. doi:10.1109/TSMC.1979.4310076
- [Reeder 2004] Reeder SB, Wen Z, Yu H, et al. Multicoil Dixon chemical species separation with an iterative least-squares estimation method. Magn Reson Med 2004; 51:35–45. doi:10.1002/mrm.10675

Software: fwsifs (https://github.com/py-baudin/fwsifs), RPBM Matlab code (https://github.com/NYU-DiffusionMRI/RPBM), tomio (https://github.com/py-baudin/tomio), dicomstack (https://github.com/py-baudin/dicomstack), machines (https://github.com/py-baudin/machines).