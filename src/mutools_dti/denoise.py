"""LPCA denoising of DWI series with Rician noise correction (port of mutools.noise.lpca, same numerics).

Manjón JV, Coupé P, Concha L, Buades A, Collins DL, Robles M. Diffusion Weighted Image Denoising Using
Overcomplete Local PCA. PLoS ONE 2013; 8:e73021.

The patch stage is vectorized (one batched eigen-decomposition, zero-padded sliding windows); patch
contributions are merged in the order of the old per-patch loop, so results match it to rounding (~1e-15).
"""

import itertools

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, special, stats


def foreground_mask(*volumes, pc=5):
    """voxels whose mean magnitude is above the `pc` percentile of its unique values"""
    mean_vol = np.mean([np.abs(vol) for vol in volumes], axis=0)
    threshold = np.percentile(np.unique(mean_vol), pc)
    return mean_vol > threshold


def noise_estimation(volumes, spacing=None, rician=True, filter=True):
    """local noise variance from a global PCA of a volume series (least-significant components)

    spacing: voxel size; the final Gaussian filter has sigma = 5/3 * spacing (in voxels, as the old code)
    Returns: (rician-corrected and) filtered noise variance, raw local variance, SNR
    """
    vols = np.abs(np.asarray(volumes)).astype(float)
    nvol = vols.shape[0]
    shape = vols.shape[1:]
    ndim = len(shape)

    # centered observations
    flatvols = vols.reshape(nvol, -1).T
    flatvols = flatvols - np.mean(flatvols, axis=0)

    # global PCA; noise field: median component among the low-variance ones
    d, V = compute_pca(flatvols, center=False)
    maxd = 4 * np.median(d)
    i_noise = np.argmin(np.abs(d - np.median(d[d < maxd])))
    noise = np.dot(flatvols, V[:, i_noise]).reshape(shape)

    # local noise variance in 3x3x3 regions (unbiased)
    struct = (3,) * ndim
    struct_size = np.prod(struct)
    noise_mean = ndimage.uniform_filter(noise, size=struct)
    noise_var = ndimage.uniform_filter((noise - noise_mean) ** 2, size=struct)
    noise_var *= struct_size / (struct_size - 1)

    mean_sig = np.mean(vols, axis=0)
    if rician:
        sigma2, snr = rician_correction(mean_sig, noise_var)
    else:
        sigma2 = noise_var
        snr = mean_sig / noise_var**0.5

    if filter:
        spacing = np.ones(ndim) if spacing is None else np.asarray(spacing)[:ndim]
        sigma2 = ndimage.gaussian_filter(sigma2, sigma=5 / 3 * spacing)

    return sigma2, noise_var, snr


def compute_pca(M, center=True):
    """eigenvalues and eigenvectors of the covariance of M (nobs x nfeature)"""
    M = np.asarray(M)
    nobs, nfeature = M.shape
    if center:
        M = M - np.mean(M, axis=0)
    norm_m = np.max(np.std(M, axis=0))
    if nobs > nfeature:
        C = np.dot(M.T, M) / nobs / norm_m**2
        d, V = np.linalg.eigh(C)
    else:
        # transpose trick
        C = np.dot(M, M.T) / nobs / norm_m**2
        d, V = np.linalg.eigh(C)
        V = M.T.dot(V)
        V /= np.linalg.norm(V, axis=0)
    return d * norm_m**2, V


def rician_correction(mean_r, var_r, niter=100, min_snr=1):
    """Gaussian variance and SNR from magnitude mean and variance.

    Koay CG, Basser PJ. Analytically exact correction scheme for signal extraction from noisy magnitude MR
    signals. J Magn Reson 2006; 179:317-322.
    """

    def _khi(snr2):
        # correction factor of the magnitude variance
        return (
            2
            + snr2
            - np.pi
            / 8
            * np.exp(-snr2 / 2)
            * ((2 + snr2) * special.iv(0, snr2 / 4) + snr2 * special.iv(1, snr2 / 4)) ** 2
        )

    var_r = np.asarray(var_r)
    mean2_r = np.asarray(mean_r) ** 2
    mask = ~np.isclose(var_r, 0)
    snr2_r = mean2_r[mask] / var_r[mask]

    snr2 = 1
    for _ in range(niter):
        khi = _khi(np.clip(snr2, 0, 1000))
        _snr2 = np.clip(khi * (1 + snr2_r) - 2, min_snr, np.inf)
        if np.allclose(snr2, _snr2):
            break
        snr2 = _snr2

    var = np.zeros_like(var_r)
    var[mask] = var_r[mask] / khi
    snr = np.zeros_like(var_r)
    snr[mask] = snr2**0.5
    return var, snr


def lpca_denoising(volumes, sigma2, patch=4, coeff=2.3, rician=True, num_snr=1000, range_snr=(0.5, 30)):
    """LPCA denoising of a volume series (list of 3d arrays, complex or real) with local noise variance
    `sigma2`; eigenvalues below `coeff**2 * sigma2` are discarded. Returns a list of arrays (phase kept)."""
    mags = np.asarray([np.abs(vol) for vol in volumes], dtype=float)
    sigma2 = np.asarray(sigma2)
    gdenoised = lpca_patches(mags, sigma2, patch=patch, coeff=coeff)

    if not rician:
        denoised = gdenoised
    else:
        # Rice distribution mean -> SNR (quantized)
        snr_values = np.concatenate([np.linspace(*range_snr, num_snr), [np.inf]])
        exp_values = np.concatenate([stats.rice(snr_values[:-1]).mean(), [np.inf]])
        mask = ~np.isclose(sigma2, 0)
        indices = np.digitize(gdenoised[:, mask] / sigma2[mask] ** 0.5, exp_values)
        denoised = np.array(gdenoised)
        denoised[:, mask] = snr_values[indices] * sigma2[mask] ** 0.5
        # out-of-range values
        isinf = np.isinf(denoised)
        denoised[isinf] = gdenoised[isinf]

    if np.iscomplexobj(volumes[0]):
        return [np.exp(1j * np.angle(vol)) * voldn for vol, voldn in zip(volumes, denoised)]
    return [0 * np.asarray(vol) + voldn for vol, voldn in zip(volumes, denoised)]


def lpca_patches(mags, sigma2, patch=4, coeff=2.3):
    """patch stage of LPCA (before the Rician correction): mags (nvol, x, y, z) -> (nvol, x, y, z)

    One patch per voxel (patch^3 voxels, clipped at the volume bounds); PCA of each patch, components with
    eigenvalue <= coeff^2 * sigma2(voxel) discarded; patches merged with weights 1 / (1 + n_kept).
    """
    mags = np.asarray(mags, dtype=float)
    nvol, shape = mags.shape[0], mags.shape[1:]
    ndim = len(shape)
    lo = (patch - 1) // 2
    hi = patch - 1 - lo
    window = (patch,) * ndim
    size = patch**ndim

    # patches (npatch, nvol, size), zero outside the volume; n: number of voxels inside
    padded = np.pad(mags, [(0, 0)] + [(lo, hi)] * ndim)
    patches = sliding_window_view(padded, window, axis=tuple(range(1, ndim + 1)))
    patches = patches.reshape(nvol, -1, size).transpose(1, 0, 2)
    valid = sliding_window_view(np.pad(np.ones(shape), [(lo, hi)] * ndim), window).reshape(-1, size)
    n = valid.sum(axis=1)

    # PCA of each patch (correlation with the transpose trick), thresholding, forward/backward projection
    corrs = patches @ patches.transpose(0, 2, 1) / n[:, None, None]
    ds, ws = np.linalg.eigh(corrs)
    keep = ds > (coeff**2 * sigma2.ravel())[:, None]
    coefs = (ws.transpose(0, 2, 1) @ patches) * keep[:, :, None]
    filtered = ws @ coefs  # (npatch, nvol, size)
    del patches, coefs, corrs

    # merge: each voxel sums its contributions in increasing patch (center) order, as the old loop,
    # i.e. in decreasing offset order within the patch
    weights = 1 / (1 + keep.sum(axis=1))
    filtered = (filtered * weights[:, None, None]).reshape(shape + (nvol,) + window)
    wvalid = (valid * weights[:, None]).reshape(shape + window)
    acc = np.zeros((nvol,) + tuple(s + patch - 1 for s in shape))
    norm = np.zeros(acc.shape[1:])
    for offset in reversed(list(itertools.product(range(patch), repeat=ndim))):
        region = tuple(slice(o, o + s) for o, s in zip(offset, shape))
        acc[(slice(None),) + region] += np.moveaxis(filtered[(Ellipsis,) + offset], -1, 0)
        norm[region] += wvalid[(Ellipsis,) + offset]
    inner = tuple(slice(lo, lo + s) for s in shape)
    acc, norm = acc[(slice(None),) + inner], norm[inner]

    out = np.full(acc.shape, np.nan)
    nonzero = ~np.isclose(norm, 0)
    out[:, nonzero] = acc[:, nonzero] / norm[nonzero]
    return out
