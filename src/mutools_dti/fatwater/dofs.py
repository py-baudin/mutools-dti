"""Dixon olefinic fat suppression (DOFS) for diffusion-weighted images.

Burakiewicz J, Hooijmans MT, Webb AG, Verschuuren JJGM, Niks EH, Kan HE. Improved olefinic fat suppression in
skeletal muscle DTI using a magnitude-based dixon method. Magn Reson Med 2018; 79:152-159.

Port of the old mutools_dti.dofs, used paths only (no chemical-shift B0 correction: `apply_b0_correction`
was always False). Behaviours of the old code still kept are marked `PARITY:` (fwqpbo `r2_max`: phase 10b).
Pair averaging revised in phase 10a (B6): swap rule, weights from the smoothed pair maps.
"""

import numpy as np
from scipy import ndimage

from . import dualecho, fatmodel
from . import fwqpbo as fwqpbo_adapter


def foreground_mask(volumes, threshold=0.6):
    """mean magnitude above the `threshold` quantile of its unique values, holes filled (in-plane), dilated
    by 2 voxels (in-plane)"""
    meanvol = np.mean(np.abs(volumes), axis=0)
    vrange = np.unique(meanvol)
    mask = meanvol > np.percentile(vrange, threshold * 100)
    struct = ndimage.generate_binary_structure(2, 1)[..., np.newaxis]
    mask = ndimage.binary_fill_holes(mask, structure=struct)
    return ndimage.binary_dilation(mask, structure=struct, iterations=2)


def make_ffmap(wmap, fmap, mask=None):
    """fat fraction fmap / (wmap + fmap) in the mask, 0 elsewhere (NaN where fmap is NaN)"""
    wmap = np.asarray(wmap)
    fmap = np.asarray(fmap)
    fwsum = (wmap + fmap).astype(float)
    fwsum[np.isnan(fwsum)] = 0
    mask = slice(None) if mask is None else np.asarray(mask, dtype=bool)
    ffmap = 0 * fmap.astype(float)
    ffmap[mask] = fmap[mask] / np.maximum(fwsum[mask], 1e-8)
    return ffmap


def masked_median(arr, mask, size=3):
    """median filter (cube of `size`) over the voxels of `mask` only, computed in the mask, NaN outside

    Same as `ndimage.median_filter(arr, size)` (mode "reflect") where the whole cube is in the mask.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    arr = np.asarray(arr, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    half = size // 2
    values = np.pad(np.where(mask, arr, np.nan), half, mode="symmetric")
    windows = sliding_window_view(values, (size,) * arr.ndim)[mask]
    out = np.full(arr.shape, np.nan)
    with np.errstate(all="ignore"):
        out[mask] = np.nanmedian(windows.reshape(len(windows), -1), axis=1)
    return out


def dofs_b0(echo_times, volumes, mask, B0, spacing, method="fwqpbo"):
    """water, fat, B0 and R2* maps from the multi-echo images of a (nominal) b=0 acquisition"""
    model = fatmodel.FatOlefinic()
    if method != "fwqpbo":
        raise NotImplementedError(method)
    opts = {
        "nR2": 500,
        "r2_max": 5e2,  # PARITY: fwqpbo reads `R2max`: ignored (default 1e3)
        "nB0": 1000,
    }
    wmap, fmap, b0map, r2star, resids = fwqpbo_adapter.reconstruct(
        echo_times,
        volumes,
        mask=mask,
        fat_model=model,
        field_strength=B0,
        pixel_spacing=tuple(float(s) for s in spacing),  # fwqpbo compares it with "auto"
        return_arguments=["wmap", "fmap", "b0map", "r2star", "resids"],
        **opts,
    )
    # median-filter R2* to prevent artifacts (B3: the old code filtered twice); over the fitted voxels only
    # (D24: the NaNs outside the mask spread into its edge with a plain median filter)
    r2star_unfiltered = r2star
    r2star = masked_median(r2star, mask, 3)
    return {
        "wmap": wmap,
        "mask": mask,
        "fmap": fmap,
        "b0map": b0map,
        "r2star_unfiltered": r2star_unfiltered,
        "r2star": r2star,
        "resids": resids,
    }


def dofs(echo_times, volumes, resb0, bvalue, pairs, B0=3, adc_water=1.5e-3, adc_fat=1e-5):
    """water and fat maps of magnitude diffusion-weighted images (one per echo), averaged over echo pairs

    resb0: output of dofs_b0 (water/fat maps for the expected fat fraction, R2* for the echo-time decay)
    pairs: echo index pairs, e.g. [(0, 4)]
    """
    wmap0 = resb0["wmap"]
    fmap0 = resb0["fmap"]
    r2star = resb0["r2star"]
    mask = np.asarray(resb0["mask"]) > 0

    # expected fat fraction at this b-value (fat diffuses much less than water)
    F = fmap0 * np.exp(-bvalue * adc_fat)
    W = wmap0 * np.exp(-bvalue * adc_water)
    ffmap0 = F * (F > 1e-8) / np.maximum(F + W, 1e-8)

    model = fatmodel.FatOlefinic()
    wmap = np.zeros_like(wmap0)
    fmap = np.zeros_like(fmap0)
    nvalue = 0
    for i1, i2 in pairs:
        # magnitudes corrected for the R2* decay
        S1 = volumes[i1] * np.exp(1e-3 * r2star * echo_times[i1])
        S2 = volumes[i2] * np.exp(1e-3 * r2star * echo_times[i2])
        A, B = dualecho.dual_echo((echo_times[i1], echo_times[i2]), [S1, S2], model, mask=mask, B0=B0)
        B = np.maximum(B, 0)

        # assign A/B to water/fat with the expected fat fraction
        C1 = A > B
        C2 = ~C1
        mask01 = (ffmap0 < 0.1) & mask
        wmap[mask01 & C1] += A[mask01 & C1]
        fmap[mask01 & C1] += B[mask01 & C1]
        wmap[mask01 & C2] += B[mask01 & C2]
        fmap[mask01 & C2] += A[mask01 & C2]

        mask09 = (ffmap0 > 0.9) & mask
        wmap[mask09 & C2] += A[mask09 & C2]
        fmap[mask09 & C2] += B[mask09 & C2]
        wmap[mask09 & C1] += B[mask09 & C1]
        fmap[mask09 & C1] += A[mask09 & C1]

        mask10 = ~(mask01 | mask09) & mask
        D1 = np.abs(W - A) < np.abs(W - B)
        D2 = ~D1
        wmap[mask10 & D1] += A[mask10 & D1]
        fmap[mask10 & D1] += B[mask10 & D1]
        wmap[mask10 & D2] += B[mask10 & D2]
        fmap[mask10 & D2] += A[mask10 & D2]
        nvalue += 1

    wmap /= nvalue
    fmap /= nvalue
    wmap[~mask] = np.nan
    fmap[~mask] = np.nan
    return wmap, fmap


def swapped_pairs(wmaps, invalid):
    """water/fat swaps: a pair whose water is 0 while another valid pair has water > 0 (the dual-echo
    separation gave all the signal to fat). Never the last valid pair; where every valid pair has 0 water,
    nothing is flagged. Returns one bool mask per pair."""
    wmaps = np.array([np.where(np.asarray(bad, dtype=bool), np.nan, wmap) for wmap, bad in zip(wmaps, invalid)])
    with np.errstate(invalid="ignore"):
        positive = np.any(wmaps > 0, axis=0)
        return [(wmap == 0) & positive for wmap in wmaps]


def smooth_valid(arr, valid, sigma):
    """Gaussian smoothing over the `valid` voxels only (normalized convolution); NaN where no valid voxel
    is in reach"""
    num = ndimage.gaussian_filter(np.where(valid, arr, 0.0), sigma=sigma)
    den = ndimage.gaussian_filter(valid.astype(float), sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def average_pairs(wmaps, invalid, spacing, sigma=3.0, power=4):
    """mean and weighted mean of the water maps of several echo pairs

    Weighted averaging against signal dropouts (as in the liver DWI work of Führes, Gadjimuradov et al.): the
    weight of pair p is (S_p / max_q S_q) ** power, where S_p is the water map of pair p smoothed over its
    valid voxels (Gaussian, `sigma` mm) and the max runs over the pairs valid in the voxel; equal weights
    where every S_q is 0.
    wmaps: list of water maps (one per pair); invalid: list of bool masks of the invalid voxels of each pair
    (excluded, D24; 0 is a valid water value); spacing: voxel size (mm).
    Returns {"mean": ..., "weights": [relative weights S_p / max_q S_q, NaN where pair p is invalid],
    "weighted_mean": ...}; NaN where every pair is invalid (and only there).
    """
    sigma = sigma / np.asarray(spacing, dtype=float)
    valid = np.array([~np.asarray(bad, dtype=bool) & np.isfinite(wmap) for wmap, bad in zip(wmaps, invalid)])
    wmaps = np.where(valid, np.array(wmaps, dtype=float), np.nan)
    none = ~np.any(valid, axis=0)
    count = np.maximum(valid.sum(axis=0), 1)

    mean = np.where(none, np.nan, np.nansum(wmaps, axis=0) / count)

    smoothed = np.array([np.where(v, smooth_valid(w, v, sigma), np.nan) for w, v in zip(wmaps, valid)])
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nanmax(np.where(valid, smoothed, -np.inf), axis=0)
        relative = np.where(valid, np.maximum(smoothed / norm, 0), np.nan)  # (no negative water seen)
    flat = valid & (norm <= 0)  # every valid pair smoothed to 0: equal weights
    relative[flat] = 1.0
    weights = np.where(valid, relative, 0.0) ** power
    total = weights.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        weighted = np.where(none, np.nan, np.nansum(weights * np.nan_to_num(wmaps), axis=0) / total)
    return {"mean": mean, "weights": list(relative), "weighted_mean": weighted}
