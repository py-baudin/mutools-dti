"""LPCA denoising of DWI series with Rician noise correction (port of mutools.noise.lpca, same numerics).

Manjón JV, Coupé P, Concha L, Buades A, Collins DL, Robles M. Diffusion Weighted Image Denoising Using
Overcomplete Local PCA. PLoS ONE 2013; 8:e73021.

The patch stage is vectorized (batched eigen-decompositions over chunks of patches, run in threads; zero-padded
sliding windows); patch
contributions are merged in the order of the old per-patch loop, so results match it to rounding (~1e-15).
"""

import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, special, stats


def foreground_mask(*volumes, pc=5):
    """voxels whose mean magnitude is above the `pc` percentile of its unique values"""
    mean_vol = np.mean([np.abs(vol) for vol in volumes], axis=0)
    threshold = np.percentile(np.unique(mean_vol), pc)
    return mean_vol > threshold


def masked_filter(filt, arr, weights):
    """`filt` (a linear smoothing filter) of `arr` over the voxels of weight 1 only: filt(arr w) / filt(w)

    Returns the filtered array and filt(w) (0 where no voxel of weight 1 is in reach; the result is 0 there).
    """
    norm = filt(weights)
    out = np.zeros_like(norm)
    np.divide(filt(arr * weights), norm, out=out, where=norm > 1e-12)
    return out, norm


def noise_estimation(volumes, spacing=None, rician=True, filter=True, exclude=None):
    """local noise variance from a global PCA of a volume series (least-significant components)

    spacing: voxel size; the final Gaussian filter has sigma = 5/3 * spacing (in voxels, as the old code)
    exclude: bool mask of invalid voxels (D24): left out of the PCA and of the local statistics and filter
        (their values are computed from their valid neighbours)
    Returns: (rician-corrected and) filtered noise variance, raw local variance, SNR
    """
    vols = np.abs(np.asarray(volumes)).astype(float)
    nvol = vols.shape[0]
    shape = vols.shape[1:]
    ndim = len(shape)
    use = np.ones(shape, bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    masked = not use.all()

    # centered observations (valid voxels)
    flatvols = vols.reshape(nvol, -1).T
    flatvols = flatvols - np.mean(flatvols[use.ravel()], axis=0)

    # global PCA; noise field: median component among the low-variance ones
    d, V = compute_pca(flatvols[use.ravel()], center=False)
    maxd = 4 * np.median(d)
    i_noise = np.argmin(np.abs(d - np.median(d[d < maxd])))
    noise = np.dot(flatvols, V[:, i_noise]).reshape(shape)

    # local noise variance in 3x3x3 regions (unbiased)
    struct = (3,) * ndim
    struct_size = np.prod(struct)
    if not masked:
        noise_mean = ndimage.uniform_filter(noise, size=struct)
        noise_var = ndimage.uniform_filter((noise - noise_mean) ** 2, size=struct)
        noise_var *= struct_size / (struct_size - 1)
    else:

        def box(arr):
            return ndimage.uniform_filter(arr, size=struct)

        weights = use.astype(float)
        noise_mean, frac = masked_filter(box, noise, weights)
        noise_var, _ = masked_filter(box, (noise - noise_mean) ** 2, weights)
        count = np.round(frac * struct_size)
        noise_var *= np.where(count > 1, count / np.maximum(count - 1, 1), 0)

    mean_sig = np.mean(vols, axis=0)
    if rician:
        sigma2, snr = rician_correction(mean_sig, noise_var)
    else:
        sigma2 = noise_var
        snr = mean_sig / noise_var**0.5

    if filter:
        spacing = np.ones(ndim) if spacing is None else np.asarray(spacing)[:ndim]
        sigma = 5 / 3 * spacing
        if not masked:
            sigma2 = ndimage.gaussian_filter(sigma2, sigma=sigma)
        else:
            sigma2, _ = masked_filter(lambda arr: ndimage.gaussian_filter(arr, sigma=sigma), sigma2, weights)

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

    Fixed-point iteration per voxel: a voxel stops when its new SNR^2 is close to the current one (`np.isclose`
    defaults); it keeps the current SNR^2 and its correction factor.
    """

    def _khi(snr2):
        # correction factor of the magnitude variance; exp(-x/2) I_k(x/4)^2 = (exp(-x/4) I_k(x/4))^2: scaled
        # Bessel functions (no overflow)
        return 2 + snr2 - np.pi / 8 * ((2 + snr2) * special.i0e(snr2 / 4) + snr2 * special.i1e(snr2 / 4)) ** 2

    var_r = np.asarray(var_r)
    mean2_r = np.asarray(mean_r) ** 2
    mask = ~np.isclose(var_r, 0)
    snr2_r = mean2_r[mask] / var_r[mask]

    snr2 = np.ones_like(snr2_r)
    khi = np.empty_like(snr2_r)
    active = np.arange(snr2_r.size)  # voxels not converged yet
    for _ in range(niter):
        current = snr2[active]
        khi[active] = _khi(np.clip(current, 0, 1000))
        new = np.clip(khi[active] * (1 + snr2_r[active]) - 2, min_snr, np.inf)
        done = np.isclose(new, current)
        snr2[active[~done]] = new[~done]
        active = active[~done]
        if not active.size:
            break

    var = np.zeros_like(var_r)
    var[mask] = var_r[mask] / khi
    snr = np.zeros_like(var_r)
    snr[mask] = snr2**0.5
    return var, snr


def lpca_denoising(
    volumes, sigma2, patch=4, coeff=2.3, rician=True, num_snr=1000, range_snr=(0.5, 30), exclude=None
):
    """LPCA denoising of a volume series (list of 3d arrays, complex or real) with local noise variance
    `sigma2`; eigenvalues below `coeff**2 * sigma2` are discarded. Returns a list of arrays (phase kept).

    exclude: bool mask of invalid voxels (D24): left out of every patch (as voxels outside the volume); their
        values are returned unchanged.
    """
    mags = np.asarray([np.abs(vol) for vol in volumes], dtype=float)
    sigma2 = np.asarray(sigma2)
    gdenoised = lpca_patches(mags, sigma2, patch=patch, coeff=coeff, exclude=exclude)
    if exclude is not None:
        gdenoised[:, np.asarray(exclude, dtype=bool)] = 0  # NaN (no patch); input values restored below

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

    if exclude is not None:
        exclude = np.asarray(exclude, dtype=bool)
        denoised[:, exclude] = mags[:, exclude]

    if np.iscomplexobj(volumes[0]):
        return [np.exp(1j * np.angle(vol)) * voldn for vol, voldn in zip(volumes, denoised)]
    return [0 * np.asarray(vol) + voldn for vol, voldn in zip(volumes, denoised)]


def lpca_patches(mags, sigma2, patch=4, coeff=2.3, exclude=None, workers=None, chunk=1024):
    """patch stage of LPCA (before the Rician correction): mags (nvol, x, y, z) -> (nvol, x, y, z)

    One patch per voxel (patch^3 voxels, clipped at the volume bounds); PCA of each patch, components with
    eigenvalue <= coeff^2 * sigma2(voxel) discarded; patches merged with weights 1 / (1 + n_kept).
    exclude: bool mask of voxels left out of every patch, as the voxels outside the volume (zero column, not
    counted); NaN at these voxels (no contribution).
    workers: threads of the PCA stage (default: os.cpu_count(); LAPACK and matmul release the GIL);
    chunk: about that many patches per task (slabs along the first axis). Same per-patch operations and same
    merge order whatever the chunking: identical results.
    """
    mags = np.asarray(mags, dtype=float)
    nvol, shape = mags.shape[0], mags.shape[1:]
    ndim = len(shape)
    lo = (patch - 1) // 2
    hi = patch - 1 - lo
    window = (patch,) * ndim
    size = patch**ndim
    inside = np.ones(shape)
    if exclude is not None:
        inside[np.asarray(exclude, dtype=bool)] = 0
        mags = mags * inside

    # patch windows (nvol, x, y, z, *window), zero outside the volume and at the excluded voxels (a view: each
    # chunk copies its own patches); n: voxels counted
    padded = np.pad(mags, [(0, 0)] + [(lo, hi)] * ndim)
    windows = sliding_window_view(padded, window, axis=tuple(range(1, ndim + 1)))
    valid = sliding_window_view(np.pad(inside, [(lo, hi)] * ndim), window).reshape(-1, size)
    n = np.maximum(valid.sum(axis=1), 1)
    threshold = (coeff**2 * np.asarray(sigma2)).ravel()

    # PCA of each patch (correlation with the transpose trick), thresholding, forward/backward projection;
    # patches in slabs along the first axis (a slab = a contiguous range of patch indices)
    npatch = int(np.prod(shape))
    per_row = npatch // shape[0]
    filtered = np.empty((npatch, nvol, size))
    nkept = np.empty(npatch, dtype=int)

    def pca(rows):
        part = slice(rows.start * per_row, rows.stop * per_row)
        patches = windows[:, rows].reshape(nvol, -1, size).transpose(1, 0, 2)
        corrs = patches @ patches.transpose(0, 2, 1) / n[part, None, None]
        ds, ws = np.linalg.eigh(corrs)
        keep = ds > threshold[part, None]
        coefs = (ws.transpose(0, 2, 1) @ patches) * keep[:, :, None]
        filtered[part] = ws @ coefs  # (patches, nvol, size)
        nkept[part] = keep.sum(axis=1)

    step = max(1, chunk // per_row)
    slabs = [slice(i, min(i + step, shape[0])) for i in range(0, shape[0], step)]
    workers = os.cpu_count() if workers is None else workers
    if workers > 1 and len(slabs) > 1:
        with ThreadPoolExecutor(min(workers, len(slabs))) as pool:
            list(pool.map(pca, slabs))
    else:
        for rows in slabs:
            pca(rows)

    # merge: each voxel sums its contributions in increasing patch (center) order, as the old loop,
    # i.e. in decreasing offset order within the patch
    weights = 1 / (1 + nkept)
    filtered *= weights[:, None, None]
    filtered = filtered.reshape(shape + (nvol,) + window)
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
