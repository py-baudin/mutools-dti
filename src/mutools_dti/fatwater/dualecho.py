"""Dual-echo magnitude fat/water separation (Eggers et al.), port of the used path of
mutools.fatwater.dualecho.dual_echo: single peak without decay, no phase unwrapping; extended to 2 or more echoes
(least squares) and a per-voxel fat frequency offset."""

import numpy as np

MIN_WEIGHTED_ECHOES = 3  # weighted least squares: echoes of positive weight needed (2 unknowns)


def dual_echo(echo_times, volumes, model, mask=None, B0=3, ws=None, weights=None, return_pred=False):
    """the two magnitude solutions (A, B) of the dual-echo equations, unassigned to water/fat

    |s_k|^2 = u + v cos(theta_k), u = W^2 + F^2, v = 2 W F, theta_k the fat phase at echo k: solved for (u, v) by
    (weighted) least squares over the echoes (exact for 2 echoes: the closed form of Eggers et al.), then
    (W + F)^2 = u + v, (W - F)^2 = u - v.
    echo_times (ms), volumes: 2 or more images (complex or magnitude), model: single-peak FatModel without decay.
    ws: per-voxel fat frequency offset (rad/ms, image shape; `fatwater.ideal`), None: 0.
    weights: per-echo weights (one image per echo), None: equal; with weights, a voxel needs
    `MIN_WEIGHTED_ECHOES` echoes of positive weight (else NaN).
    Returns 2 float arrays (A >= B), 0 outside the mask; NaN where the fat phases do not separate (u, v);
    with `return_pred`, also the predicted |s_k|^2 (one image per echo, NaN outside the mask).
    """
    times = np.asarray(echo_times, dtype=float)
    if len(volumes) != len(times) or len(times) < 2:
        raise ValueError(f"dual_echo: needs 2 or more echoes, one time per volume ({len(times)}, {len(volumes)})")
    fat = np.asarray(model(times, B0=B0))
    if not np.allclose(np.abs(fat), 1):
        raise NotImplementedError("dual_echo: only single-peak fat models without decay are ported")

    first = np.asarray(volumes[0])
    if mask is None:
        mask = np.ones(first.shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    mags = np.stack([np.abs(np.asarray(vol)[mask]) ** 2 for vol in volumes])  # (echoes, voxels)
    shift = 0 if ws is None else np.asarray(ws)[mask]
    cos = np.cos(np.angle(fat)[:, None] + np.multiply.outer(times, np.atleast_1d(shift)))  # (echoes, voxels or 1)
    cos = np.broadcast_to(cos, mags.shape)
    if weights is None:
        w = np.ones_like(mags)
        too_few = np.zeros(mags.shape[1], dtype=bool)
    else:
        w = np.stack([np.asarray(wk, dtype=float)[mask] for wk in weights])
        w = np.where(np.isfinite(mags) & np.isfinite(w), np.clip(w, 0, None), 0)
        too_few = np.sum(w > 0, axis=0) < MIN_WEIGHTED_ECHOES
    mags = np.where(w > 0, mags, 0)

    # normal equations of min sum_k w_k (u + v cos_k - m_k)^2
    sw, swc, swcc = w.sum(axis=0), (w * cos).sum(axis=0), (w * cos**2).sum(axis=0)
    swm, swmc = (w * mags).sum(axis=0), (w * mags * cos).sum(axis=0)
    det = sw * swcc - swc**2
    degenerate = np.isclose(np.sqrt(np.clip(det, 0, None)) / np.maximum(sw, 1e-30), 0) | too_few
    det = np.where(degenerate, 1, det)
    u = (swcc * swm - swc * swmc) / det
    v = (sw * swmc - swc * swm) / det
    d1 = np.clip(u + v, 0, None)
    d2 = np.clip(u - v, 0, None)
    d1[degenerate] = np.nan
    d2[degenerate] = np.nan
    W1 = 0.5 * (d1**0.5 + d2**0.5)
    W2 = 0.5 * (d1**0.5 - d2**0.5)

    amap = np.zeros(first.shape, dtype=first.real.dtype)
    bmap = np.zeros(first.shape, dtype=first.real.dtype)
    amap[mask] = W1
    bmap[mask] = W2
    if not return_pred:
        return amap, bmap
    pred = np.full((len(times),) + first.shape, np.nan)
    pred[:, mask] = np.where(degenerate, np.nan, np.clip(u + v * cos, 0, None))
    return amap, bmap, pred
