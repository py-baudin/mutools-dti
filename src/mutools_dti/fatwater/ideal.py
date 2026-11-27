"""Multi-echo fat/water separation with B0, R2* and a water-fat frequency offset (D27, replaces fwqpbo).

Signal model (per voxel), times in ms:

    s(t) = exp((i b0 - r2) t) . exp(i phi0) . (w + f c(t) exp(i ws t))

with c the fat model (phase relative to water), w, f real (phase-constrained least squares, PCLS: one
common phase phi0), b0 in rad/ms, r2 (R2*) in 1/ms, one decay for water and fat, and `ws` (rad/ms) a
frequency offset of the fat relative to the model (cause unknown; ~ +20 Hz on the AIM data, phase 10b).
Water and fat come from the complex fit (phase 10b: the former magnitude-only stage split mixed voxels
into water- or fat-dominant values and failed in fat-replaced muscle).

Stages:

1. candidates: per voxel, a water-dominant and a fat-dominant guess, each refined by magnitude fits
   (R2*, w, f, and ws with `ws="candidates"`: the water-fat beat of the magnitudes depends on ws, not on
   the per-echo phase errors) and turned into a B0 phasor (consecutive-echo phase differences once the
   candidate's chemical-shift phase is removed);
2. selection: each voxel takes the candidate closest to a confidence-weighted local mean of the
   selected phasors, repeated with a shrinking filter (local water/fat swaps); with `ws="candidates"` the
   phasors are those of b0 + ff ws (the offset counted as a water shift, as fwsifs: the field to smooth
   does not jump with ff);
3. fit: variable projection (PCLS gives w, f, phi0) with Levenberg-Marquardt updates of b0, r2 and ws,
   b0 (or b0 + ff ws) pulled towards its local mean, ws towards a local mean weighted by
   confidence x 4 ff (1 - ff) (ws is only determined where water and fat are both present); done for the
   selection and for its flip, the lower total cost kept per connected region (global swap).

ws modes: "candidates" (stages 1-3 as above), "fixed" (ws starts at `ws_start_hz` in stages 1-2, fitted in
stage 3; run again from the weighted median of the fitted ws while it moves by more than `ws_tol_hz`, at most
`MAX_WS_RUNS` runs), "off" (ws = `ws_start_hz`, not fitted).

B0 is not unwrapped: it is returned in (-pi/dTE, pi/dTE] (with uniform echo spacing and a free phi0,
b0 and b0 + 2 pi/dTE give the same water and fat).
"""

import logging

import numpy as np
from scipy import ndimage

LOGGER = logging.getLogger(__name__)

HZ = 2 * np.pi * 1e-3  # Hz -> rad/ms
WS_MODES = ("candidates", "fixed", "off")
WS_DAMPING = 1e-2  # candidate stage: damping of the ws step (fraction of an all-fat voxel's curvature)
MAX_WS_RUNS = 3  # ws="fixed": runs until the global ws moves by less than ws_tol_hz


def reconstruct(
    echo_times,
    images,
    *,
    mask,
    fat_model,
    field_strength,
    pixel_spacing,
    ws="candidates",
    ws_start_hz=20.0,
    mu_ws=10.0,
    ws_radius=10.0,
    ws_range_hz=(-50.0, 100.0),
    ws_tol_hz=5.0,
    max_candidate_iter=30,
    candidate_tol=1e-4,
    selection_radius=20.0,
    max_selection_iter=100,
    min_moving=10,
    n_fit_iter=30,
    mu_b0=2.0,
    b0_radius=3.0,
    r2_max=1e3,
):
    """water, fat, B0, R2* and ws maps from complex multi-echo images

    echo_times: (ms), uniformly spaced; images: complex arrays, one per echo; mask: voxels to fit;
    fat_model: FatModel (called with `B0=field_strength`); field_strength (T); pixel_spacing (mm).
    ws: "candidates", "fixed" or "off" (module docstring); ws_start_hz: start (or fixed) value (Hz);
    mu_ws: weight of the ws penalty; ws_radius: its filter radius (mm); ws_range_hz: bounds (Hz);
    ws_tol_hz: ("fixed") change of the global ws that triggers a new run.
    selection_radius, b0_radius: filter radii (mm) of the selection stage and of the B0 penalty;
    mu_b0: weight of the B0 penalty (residuals are normalized by the median signal norm);
    r2_max: (1/s); max_candidate_iter, candidate_tol: candidate stage.
    Returns a dict of arrays: wmap, fmap (magnitudes at t=0), b0map (rad/ms, water), r2star (1/s), ws (Hz),
    resids (||pred - obs|| / ||obs||), 0 outside the mask; and `ws_global` (Hz): weighted median of ws over
    the mixed voxels.
    """
    if ws not in WS_MODES:
        raise ValueError(f"ideal: ws must be one of {WS_MODES}, got {ws!r}")
    opts = dict(mask=mask, fat_model=fat_model, field_strength=field_strength, pixel_spacing=pixel_spacing,
                ws=ws, mu_ws=mu_ws, ws_radius=ws_radius, ws_range_hz=ws_range_hz,
                max_candidate_iter=max_candidate_iter, candidate_tol=candidate_tol,
                selection_radius=selection_radius, max_selection_iter=max_selection_iter, min_moving=min_moving,
                n_fit_iter=n_fit_iter, mu_b0=mu_b0, b0_radius=b0_radius, r2_max=r2_max)
    res = reconstruct_once(echo_times, images, ws_start_hz=ws_start_hz, **opts)
    for _ in range(MAX_WS_RUNS - 1):
        if ws != "fixed" or abs(res["ws_global"] - ws_start_hz) <= ws_tol_hz:
            break
        LOGGER.info("ideal: ws %.1f Hz (start %.1f Hz), new run", res["ws_global"], ws_start_hz)
        ws_start_hz = res["ws_global"]
        res = reconstruct_once(echo_times, images, ws_start_hz=ws_start_hz, **opts)
    return res


def reconstruct_once(echo_times, images, *, mask, fat_model, field_strength, pixel_spacing, ws, ws_start_hz,
                     mu_ws, ws_radius, ws_range_hz, max_candidate_iter, candidate_tol, selection_radius,
                     max_selection_iter, min_moving, n_fit_iter, mu_b0, b0_radius, r2_max):
    """one run of stages 1-3 (see `reconstruct`)"""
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
    ws0 = ws_start_hz * HZ
    ws_range = (ws_range_hz[0] * HZ, ws_range_hz[1] * HZ) if ws != "off" else (ws0, ws0)
    shift_b0 = ws == "candidates"

    # 1. candidates
    cands = [
        candidate(times, obs, valid, fat, init, ws0, max_candidate_iter, candidate_tol, r2_max * 1e-3, ws_range,
                  update_ws=ws == "candidates")
        for init in ([0.8, 0.2], [0.2, 0.8])
    ]
    wfs, r2s, wss, resids, phasors = (list(x) for x in zip(*cands))
    conf = np.where(fitted, np.clip(1 - np.minimum(*resids) / np.maximum(norm, 1e-30), 0, 1) * norm, 0)

    # 2. selection (started from candidate 0: with a single-peak fat model the magnitude residuals of the
    # two candidates are equal, |w + f c| = |f + w c|, and cannot choose)
    sel_phasors = phasors
    if shift_b0:
        sel_phasors = [p * np.exp(1j * fraction(wf) * s * dte) for p, wf, s in zip(phasors, wfs, wss)]
    choose = select(sel_phasors, np.ones(len(obs), dtype=bool), mask, conf,
                    filter_size(selection_radius, spacing), max_selection_iter, min_moving)

    # 3. fit, of the selection and of its flip (the other spatially consistent solution); per connected
    # region of the mask, the one with the lower cost
    results = []
    for chosen in (choose, ~choose):
        b0 = np.angle(np.where(chosen, phasors[0], phasors[1])) / dte
        r2 = np.where(chosen, r2s[0], r2s[1])
        ws_ = np.where(chosen, wss[0], wss[1])
        b0, r2, ws_ = fit(times, obs, valid, fat, b0, r2, ws_, mask, conf, filter_size(b0_radius, spacing),
                          filter_size(ws_radius, spacing), dte, mu_b0, mu_ws, n_fit_iter, r2_max * 1e-3, ws_range,
                          shift_b0)
        wf, phi0, resid = pcls(times, obs, valid, a_matrix(fat, times, ws_), b0, r2)
        results.append((b0, r2, ws_, wf, resid, np.sum(np.abs(resid) ** 2, axis=-1)))
    regions, nregion = ndimage.label(mask)
    regions = regions[mask]
    cost = [np.bincount(regions, weights=res[-1], minlength=nregion + 1) for res in results]
    flip = (cost[1] < cost[0])[regions]
    LOGGER.debug("fit: costs %.4g (selection) %.4g (flip)", cost[0].sum(), cost[1].sum())
    b0, r2, ws_, wf, resid, _ = (
        np.where(flip.reshape(-1, *([1] * (results[0][k].ndim - 1))), results[1][k], results[0][k])
        for k in range(6)
    )
    b0 = np.angle(np.exp(1j * b0 * dte)) / dte
    nrmse = np.linalg.norm(resid, axis=-1) / np.maximum(norm, 1e-30)

    ff = fraction(wf)
    weight = np.where(fitted, conf * 4 * ff * (1 - ff), 0)
    order = np.argsort(ws_)
    cumw = np.cumsum(weight[order])
    ws_global = ws_[order][np.searchsorted(cumw, cumw[-1] / 2)] / HZ if cumw[-1] > 0 else ws_start_hz
    LOGGER.info("ideal: ws %.1f Hz (weighted median over the mixed voxels)", ws_global)

    def out(values):
        return to_volume(np.where(fitted, values, 0), mask)

    return {
        "wmap": out(np.abs(wf[:, 0]) * scale),
        "fmap": out(np.abs(wf[:, 1]) * scale),
        "b0map": out(b0),
        "r2star": out(r2 * 1e3),
        "ws": out(ws_ / HZ),
        "resids": out(nrmse),
        "ws_global": ws_global,
    }


def echo_spacing(times, rtol=0.05):
    """the mean echo spacing (ms); raises if the echo times are not uniformly spaced within `rtol`

    The fit uses the actual times; the spacing only sets the B0 phasors and wrapping period (stages 1-2).
    rtol: the AIM protocol's echo shifts (1.1, 3.3, 5.5, 7.8, 10.0, 12.2 ms) deviate by up to 3.6 % from the
    mean spacing.
    """
    diffs = np.diff(times)
    if len(times) < 3 or np.any(np.abs(diffs - diffs.mean()) > rtol * diffs.mean()):
        raise ValueError(f"ideal: needs >= 3 uniformly spaced echo times, got {list(times)}")
    return diffs.mean()


def a_matrix(fat, times, ws):
    """(voxels, echoes, 2): water column 1, fat column c(t) exp(i ws t)"""
    fcol = fat[None, :] * np.exp(1j * np.asarray(ws)[:, None] * times)
    return np.stack([np.ones_like(fcol), fcol], axis=-1)


def fraction(wf):
    """fat fraction |f| / (|w| + |f|)"""
    return np.abs(wf[:, 1]) / np.maximum(np.abs(wf).sum(axis=1), 1e-12)


#
# 1. candidates


def candidate(times, obs, valid, fat, init, ws0, maxiter, tol, r2_max, ws_range, update_ws):
    """magnitude fit from one initial water/fat guess: (w, f), R2* (1/ms), ws (rad/ms), magnitude residual,
    B0 phasor

    Each iteration: phase of the current model, R2* update (damped Gauss-Newton on the magnitudes),
    non-negative water/fat from the decay-corrected magnitudes with the model phase, then (`update_ws`) a
    damped Gauss-Newton step on ws (magnitudes; `WS_DAMPING`, clipped to +-0.1 rad/ms); per voxel, until the normalized
    residual changes by less than `tol` (at most `maxiter` iterations).
    """
    mag = np.abs(obs)
    norm = np.maximum(np.linalg.norm(mag, axis=-1), 1e-30)

    def model(wf, ws):
        return np.einsum("nek,nk->ne", a_matrix(fat, times, ws), wf)

    def residual(wf, r2, ws, idx):
        pred = np.abs(model(wf, ws)) * np.exp(-r2[:, None] * times)
        return np.linalg.norm(valid[idx] * (pred - mag[idx]), axis=-1)

    n = len(obs)
    wf = np.tile(np.asarray(init, dtype=float), (n, 1))
    r2 = np.zeros(n)
    ws = np.full(n, ws0)
    resid = residual(wf, r2, ws, slice(None))
    active = np.arange(n)  # voxels not converged yet
    for i in range(maxiter):
        m, v, w_, r, s = mag[active], valid[active], wf[active], r2[active], ws[active]
        z = model(w_, s)
        if i > 0:
            pred = np.abs(z) * np.exp(-r[:, None] * times)
            denom = np.maximum(np.sum(v * (times * pred) ** 2, axis=-1), 1e-30)
            step = np.sum(v * times * pred * (pred - m), axis=-1) / denom
            r = np.clip(r + 0.3 * step, 0, r2_max)
        A = a_matrix(fat, times, s)
        w_ = nnls2(A, m * np.exp(1j * np.angle(z) + r[:, None] * times), v)
        if update_ws:
            z = np.einsum("nek,nk->ne", A, w_)
            absz = np.maximum(np.abs(z), 1e-12)
            decay = np.exp(-r[:, None] * times)
            J = v * np.real(np.conj(z) * 1j * times * A[..., 1] * w_[:, 1:2]) / absz * decay
            # damping: 1 % of the curvature of an all-fat voxel (ws undetermined where f ~ 0 or w ~ 0)
            damp = WS_DAMPING * np.sum(v * (times * absz * decay) ** 2, axis=-1)
            step = np.sum(J * v * (m - absz * decay), axis=-1) / np.maximum(np.sum(J * J, axis=-1) + damp, 1e-30)
            s = np.clip(s + np.clip(0.5 * step, -0.1, 0.1), *ws_range)
        new = residual(w_, r, s, active)
        wf[active], r2[active], ws[active] = w_, r, s
        converged = np.abs(new - resid[active]) / norm[active] < tol
        resid[active] = new
        if i > 0:
            active = active[~converged]
        if not len(active):
            break
    LOGGER.debug("candidate %s: %d iterations, %d voxels not converged", init, i + 1, len(active))
    # phase evolution between consecutive echoes, chemical-shift phase removed
    shift = np.exp(1j * np.angle(model(wf, ws)))
    prod = obs[:, 1:] * np.conj(obs[:, :-1]) * shift[:, :-1] * np.conj(shift[:, 1:])  # 0 if one is missing
    return wf, r2, ws, resid, np.exp(1j * np.angle(np.sum(prod, axis=-1)))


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

    A: (voxels, echoes, 2). min over x real, phi0 of |s - M x exp(i phi0)|, M = diag(exp((i b0 - r2) t)) A:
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


def fit(times, obs, valid, fat, b0, r2, ws, mask, conf, size_b0, size_ws, dte, mu_b0, mu_ws, niter, r2_max,
        ws_range, shift_b0):
    """Levenberg-Marquardt on (b0, r2, ws) per voxel, (w, f, phi0) by PCLS; b0 (b0 + ff ws if `shift_b0`)
    pulled to its local mean, ws to its local mean weighted by conf x 4 ff (1 - ff); ws within `ws_range`

    The step solves the linearization of the model in (b0, r2, ws, w, f, phi0); only the (b0, r2, ws)
    part is kept, the linear parameters are then recomputed by PCLS (variable projection).
    """
    lam = np.full(len(obs), 1e-3)

    def b0_target(b0, ws, ff):
        offset = ff * ws if shift_b0 else 0
        b0s = b0 + offset
        mean = weighted_filter(np.exp(1j * b0s * dte), mask, conf, size_b0)
        return b0s + np.angle(mean * np.exp(-1j * b0s * dte)) / dte - offset  # local mean, unwrapped near b0s

    def ws_target(ws, ff):
        return weighted_filter(ws, mask, conf * 4 * ff * (1 - ff) + 1e-6, size_ws)

    def cost(b0, r2, ws, tb0, tws):
        _, _, resid = pcls(times, obs, valid, a_matrix(fat, times, ws), b0, r2)
        return np.sum(np.abs(resid) ** 2, axis=-1) + (mu_b0 * (b0 - tb0)) ** 2 + (mu_ws * (ws - tws)) ** 2

    for i in range(niter):
        A = a_matrix(fat, times, ws)
        x, phi0, resid = pcls(times, obs, valid, A, b0, r2)
        ff = fraction(x)
        tb0, tws = b0_target(b0, ws, ff), ws_target(ws, ff)
        current = np.sum(np.abs(resid) ** 2, axis=-1) + (mu_b0 * (b0 - tb0)) ** 2 + (mu_ws * (ws - tws)) ** 2
        # Jacobian of the prediction in (b0, r2, ws, w, f, phi0), real and imaginary parts stacked
        decay = valid * np.exp((1j * b0[:, None] - r2[:, None]) * times + 1j * phi0[:, None])
        pred = decay * np.einsum("nek,nk->ne", A, x)
        fpart = decay * A[..., 1] * x[:, 1:2]
        cols = [1j * times * pred, -times * pred, 1j * times * fpart, decay * A[..., 0], decay * A[..., 1], 1j * pred]
        J = np.stack(cols, axis=-1)
        J = np.concatenate([J.real, J.imag], axis=1)
        r = np.concatenate([resid.real, resid.imag], axis=1)
        JJ = np.einsum("nek,nel->nkl", J, J)
        Jr = np.einsum("nek,ne->nk", J, r)
        JJ[:, 0, 0] += mu_b0**2
        Jr[:, 0] += mu_b0**2 * (tb0 - b0)
        JJ[:, 2, 2] += mu_ws**2
        Jr[:, 2] += mu_ws**2 * (tws - ws)
        diag = np.einsum("nkk->nk", JJ)
        step = np.linalg.solve(JJ + (lam[:, None] * diag + 1e-12)[..., None] * np.eye(6), Jr[..., None])[..., 0]
        b0_new = b0 + step[:, 0]
        r2_new = np.clip(r2 + step[:, 1], 0, r2_max)
        ws_new = np.clip(ws + step[:, 2], *ws_range)
        better = cost(b0_new, r2_new, ws_new, tb0, tws) < current
        b0, r2, ws = (np.where(better, new, old) for new, old in ((b0_new, b0), (r2_new, r2), (ws_new, ws)))
        lam = np.clip(np.where(better, lam / 3, lam * 5), 1e-6, 1e6)
        LOGGER.debug("fit %d: cost %.4g, %d voxels improved", i + 1, current.sum(), better.sum())
    return b0, r2, ws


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
