"""Multi-echo fat/water separation with B0 and R2* (D27, replaces fwqpbo).

Signal model (per voxel), times in ms:

    s(t) = exp((i b0 - r2) t) . exp(i phi0) . (w + f c(t))

with c the fat model (phase relative to water), w, f real (phase-constrained least squares, PCLS: one
common phase phi0), b0 in rad/ms, r2 (R2*) in 1/ms, one decay for water and fat.

Three stages:

1. candidates: per voxel, a water-dominant and a fat-dominant guess, each refined by a few magnitude
   fits (R2*, w, f) and turned into a B0 phasor (consecutive-echo phase differences once the
   candidate's chemical-shift phase is removed);
2. selection: each voxel takes the candidate closest to a confidence-weighted local mean of the
   selected phasors, repeated with a shrinking filter (local water/fat swaps);
3. fit: variable projection (PCLS gives w, f, phi0 for given b0, r2) with IDEAL-style linearized
   (Levenberg-Marquardt) updates of b0 and r2, and a penalty pulling b0 towards its local mean; done
   for the selection and for its flip, the lower total cost is kept per connected region (global swap).

B0 is not unwrapped: it is returned in (-pi/dTE, pi/dTE] (with uniform echo spacing and a free phi0,
b0 and b0 + 2 pi/dTE give the same water and fat).
"""

import logging

import numpy as np
from scipy import ndimage

LOGGER = logging.getLogger(__name__)


def reconstruct(
    echo_times,
    images,
    *,
    mask,
    fat_model,
    field_strength,
    pixel_spacing,
    n_candidate_iter=10,
    selection_radius=20.0,
    max_selection_iter=100,
    min_moving=10,
    n_fit_iter=20,
    mu_b0=2.0,
    b0_radius=3.0,
    r2_max=1e3,
):
    """water, fat, B0 and R2* maps from complex multi-echo images

    echo_times: (ms), uniformly spaced; images: complex arrays, one per echo; mask: voxels to fit;
    fat_model: FatModel (called with `B0=field_strength`); field_strength (T); pixel_spacing (mm).
    selection_radius, b0_radius: filter radii (mm) of the selection stage and of the B0 penalty;
    mu_b0: weight of the B0 penalty (residuals are normalized by the median signal norm);
    r2_max: (1/s).
    Returns a dict of arrays: wmap, fmap (magnitudes at t=0), b0map (rad/ms), r2star (1/s),
    resids (|pred - obs| / |obs|); 0 outside the mask.
    """
    times = np.asarray(echo_times, dtype=float)
    dte = echo_spacing(times)
    mask = np.asarray(mask, dtype=bool)
    spacing = np.asarray(pixel_spacing, dtype=float)

    obs = np.stack([np.asarray(image)[mask] for image in images], axis=-1)
    valid = np.isfinite(obs)  # missing echoes (NaN) are skipped per voxel
    obs = np.where(valid, obs, 0)
    norm = np.linalg.norm(obs, axis=-1)
    fitted = norm > 1e-8 * max(norm.max(initial=0), 1e-30)
    scale = np.median(norm[fitted]) if fitted.any() else 1.0
    obs = obs / scale
    norm = norm / scale

    fat = np.asarray(fat_model(times, B0=field_strength))
    A = np.stack([np.ones_like(fat), fat], axis=-1)  # (echoes, [water, fat])

    # 1. candidates
    phasors, r2s, resids = [], [], []
    for init in ([0.8, 0.2], [0.2, 0.8]):
        phasor, r2, resid = candidate(times, obs, valid, A, init, n_candidate_iter, r2_max * 1e-3)
        phasors.append(phasor)
        r2s.append(r2)
        resids.append(resid)
    conf = np.where(fitted, np.clip(1 - np.minimum(*resids) / np.maximum(norm, 1e-30), 0, 1) * norm, 0)

    # 2. selection (started from candidate 0: with a single-peak fat model the magnitude residuals of the
    # two candidates are equal, |w + f c| = |f + w c|, and cannot choose)
    choose = select(
        phasors, np.ones(len(obs), dtype=bool), mask, conf, filter_size(selection_radius, spacing),
        max_selection_iter, min_moving,
    )

    # 3. fit, of the selection and of its flip (the other spatially consistent solution); per connected
    # region of the mask, the one with the lower cost
    results = []
    for chosen in (choose, ~choose):
        b0 = np.angle(np.where(chosen, phasors[0], phasors[1])) / dte
        r2 = np.where(chosen, r2s[0], r2s[1])
        b0, r2 = fit(times, obs, valid, A, b0, r2, mask, conf, filter_size(b0_radius, spacing), dte, mu_b0,
                     n_fit_iter, r2_max * 1e-3)
        wf, phi0, resid = pcls(times, obs, valid, A, b0, r2)
        results.append((b0, r2, wf, resid, np.sum(np.abs(resid) ** 2, axis=-1)))
    regions, nregion = ndimage.label(mask)
    regions = regions[mask]
    cost = [np.bincount(regions, weights=res[-1], minlength=nregion + 1) for res in results]
    flip = (cost[1] < cost[0])[regions]
    LOGGER.debug("fit: costs %.4g (selection) %.4g (flip)", cost[0].sum(), cost[1].sum())
    b0, r2, wf, resid = (np.where(flip.reshape((-1,) + (1,) * (a.ndim - 1)), a1, a) for a, a1 in
                         zip(results[0][:4], results[1][:4]))

    b0 = np.angle(np.exp(1j * b0 * dte)) / dte
    resid = np.linalg.norm(resid, axis=-1) / np.maximum(norm, 1e-30)
    wf[~fitted] = 0
    resid[~fitted] = 0
    return {
        "wmap": to_volume(np.abs(wf[:, 0]) * scale, mask),
        "fmap": to_volume(np.abs(wf[:, 1]) * scale, mask),
        "b0map": to_volume(np.where(fitted, b0, 0), mask),
        "r2star": to_volume(np.where(fitted, r2, 0) * 1e3, mask),
        "resids": to_volume(resid, mask),
    }


def echo_spacing(times, rtol=0.02):
    """the echo spacing (ms); raises if the echo times are not uniformly spaced"""
    diffs = np.diff(times)
    if len(times) < 3 or np.any(np.abs(diffs - diffs.mean()) > rtol * diffs.mean()):
        raise ValueError(f"ideal: needs >= 3 uniformly spaced echo times, got {list(times)}")
    return diffs.mean()


#
# 1. candidates


def candidate(times, obs, valid, A, init, niter, r2_max):
    """B0 phasor, R2* (1/ms) and magnitude residual of one initial water/fat guess

    Each iteration: phase of the current model, R2* update (damped Gauss-Newton on the magnitudes),
    then non-negative water/fat from the decay-corrected magnitudes with the model phase.
    """
    mag = np.abs(obs)
    wf = np.broadcast_to(np.asarray(init, dtype=float), (len(obs), 2))
    r2 = np.zeros(len(obs))
    for i in range(niter):
        model = wf @ A.T
        if i > 0:
            pred = np.abs(model) * np.exp(-r2[:, None] * times)
            denom = np.maximum(np.sum(valid * (times * pred) ** 2, axis=-1), 1e-30)
            step = np.sum(valid * times * pred * (pred - mag), axis=-1) / denom
            r2 = np.clip(r2 + 0.3 * step, 0, r2_max)
        corrected = mag * np.exp(1j * np.angle(model) + r2[:, None] * times)
        wf = nnls2(A, corrected, valid)
    model = wf @ A.T
    resid = np.linalg.norm(valid * (np.abs(model) * np.exp(-r2[:, None] * times) - mag), axis=-1)
    # phase evolution between consecutive echoes, chemical-shift phase removed
    shift = np.exp(1j * np.angle(model))
    prod = obs[:, 1:] * np.conj(obs[:, :-1]) * shift[:, :-1] * np.conj(shift[:, 1:])  # 0 if one is missing
    return np.exp(1j * np.angle(np.sum(prod, axis=-1))), r2, resid


def nnls2(A, b, valid):
    """per-voxel non-negative least squares, 2 real unknowns: min |A x - b| over the valid echoes, x >= 0"""
    Av = valid[..., None] * A  # (n, echoes, 2)
    M = np.real(np.einsum("nek,nel->nkl", Av.conj(), Av))
    y = np.real(np.einsum("nek,ne->nk", Av.conj(), b))
    x = np.einsum("nkl,nl->nk", np.linalg.pinv(M), y)
    # a negative entry: refit the other one alone
    only0 = np.clip(y[:, 0] / np.maximum(M[:, 0, 0], 1e-30), 0, None)
    only1 = np.clip(y[:, 1] / np.maximum(M[:, 1, 1], 1e-30), 0, None)
    x = np.where((x[:, 1] < 0)[:, None], np.stack([only0, 0 * only0], axis=-1), x)
    x = np.where((x[:, 0] < 0)[:, None], np.stack([0 * only1, only1], axis=-1), x)
    return np.clip(x, 0, None)


#
# 2. selection


def select(phasors, choose, mask, conf, size, maxiter, min_moving):
    """per voxel, True for candidate 0: the one closest to the local weighted mean of the selection"""
    size = np.array(size)
    for i in range(maxiter):
        mean = weighted_filter(np.where(choose, phasors[0], phasors[1]), mask, conf, size)
        mean = mean / np.maximum(np.abs(mean), 1e-30)
        new = np.abs(phasors[0] - mean) < np.abs(phasors[1] - mean)
        moving = np.sum(new != choose)
        LOGGER.debug("selection %d: filter %s, %d voxels moving", i + 1, size, moving)
        choose = new
        if moving < min_moving:
            if np.all(size <= 1):
                break
            size = np.maximum(size - 2, 1)
    return choose


#
# 3. fit


def pcls(times, obs, valid, A, b0, r2):
    """phase-constrained least squares: real (w, f), common phase phi0, complex residual

    min over x real, phi0 of |s - M x exp(i phi0)|, M = diag(exp((i b0 - r2) t)) A:
    phi0 = angle(h^T G^-1 h) / 2, x = G^-1 Re(exp(-i phi0) h), with G = Re(M^H M), h = M^H s.
    """
    M = (valid * np.exp((1j * b0[:, None] - r2[:, None]) * times))[..., None] * A  # (n, echoes, 2)
    G = np.real(np.einsum("nek,nel->nkl", M.conj(), M))
    h = np.einsum("nek,ne->nk", M.conj(), obs)
    Ginv = np.linalg.pinv(G)
    phi0 = 0.5 * np.angle(np.einsum("nk,nkl,nl->n", h, Ginv, h))
    x = np.einsum("nkl,nl->nk", Ginv, np.real(np.exp(-1j * phi0)[:, None] * h))
    resid = obs - np.einsum("nek,nk->ne", M, x) * np.exp(1j * phi0)[:, None]
    return x, phi0, resid


def fit(times, obs, valid, A, b0, r2, mask, conf, size, dte, mu_b0, niter, r2_max):
    """Levenberg-Marquardt on (b0, r2) per voxel, (w, f, phi0) by PCLS, b0 pulled to its local mean

    The step solves the IDEAL linearization of the model in (b0, r2, w, f, phi0); only the (b0, r2)
    part is kept, the linear parameters are then recomputed by PCLS (variable projection).
    """
    lam = np.full(len(obs), 1e-3)

    def b0_target(b0):
        mean = weighted_filter(np.exp(1j * b0 * dte), mask, conf, size)
        return b0 + np.angle(mean * np.exp(-1j * b0 * dte)) / dte  # local mean, unwrapped near b0

    def cost(b0, r2, target):
        _, _, resid = pcls(times, obs, valid, A, b0, r2)
        return np.sum(np.abs(resid) ** 2, axis=-1) + (mu_b0 * (b0 - target)) ** 2

    for i in range(niter):
        target = b0_target(b0)
        x, phi0, resid = pcls(times, obs, valid, A, b0, r2)
        current = np.sum(np.abs(resid) ** 2, axis=-1) + (mu_b0 * (b0 - target)) ** 2
        # Jacobian of the prediction in (b0, r2, w, f, phi0), real and imaginary parts stacked
        decay = valid * np.exp((1j * b0[:, None] - r2[:, None]) * times + 1j * phi0[:, None])
        pred = decay * (x @ A.T)
        cols = [1j * times * pred, -times * pred, decay * A[:, 0], decay * A[:, 1], 1j * pred]
        J = np.stack(cols, axis=-1)
        J = np.concatenate([J.real, J.imag], axis=1)
        r = np.concatenate([resid.real, resid.imag], axis=1)
        JJ = np.einsum("nek,nel->nkl", J, J)
        Jr = np.einsum("nek,ne->nk", J, r)
        JJ[:, 0, 0] += mu_b0**2
        Jr[:, 0] += mu_b0**2 * (target - b0)
        diag = np.einsum("nkk->nk", JJ)
        step = np.linalg.solve(JJ + (lam[:, None] * diag + 1e-12)[..., None] * np.eye(5), Jr[..., None])[..., 0]
        b0_new = b0 + step[:, 0]
        r2_new = np.clip(r2 + step[:, 1], 0, r2_max)
        better = cost(b0_new, r2_new, target) < current
        b0 = np.where(better, b0_new, b0)
        r2 = np.where(better, r2_new, r2)
        lam = np.clip(np.where(better, lam / 3, lam * 5), 1e-6, 1e6)
        LOGGER.debug("fit %d: cost %.4g, %d voxels improved", i + 1, current.sum(), better.sum())
    return b0, r2


#
# utils


def filter_size(radius, spacing):
    """odd box-filter size (voxels) covering `radius` (mm) on each side"""
    return 2 * np.round(np.broadcast_to(radius, spacing.shape) / spacing).astype(int) + 1


def weighted_filter(values, mask, weights, size):
    """weighted box mean over the mask voxels, evaluated at the mask voxels (values: one per voxel)"""
    w = to_volume(weights, mask).astype(float)
    num = to_volume(values * weights, mask)
    if np.iscomplexobj(num):
        num = ndimage.uniform_filter(num.real, size, mode="nearest") + 1j * ndimage.uniform_filter(
            num.imag, size, mode="nearest"
        )
    else:
        num = ndimage.uniform_filter(num, size, mode="nearest")
    den = ndimage.uniform_filter(w, size, mode="nearest")
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0)[mask]


def to_volume(values, mask):
    values = np.asarray(values)
    volume = np.zeros(mask.shape, dtype=values.dtype)
    volume[mask] = values
    return volume
