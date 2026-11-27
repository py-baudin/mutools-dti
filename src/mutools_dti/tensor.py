"""DTI tensor fit and metrics.

Following:
    Kingsley PB. Introduction to diffusion tensor imaging mathematics: Part III. Tensor calculation, noise,
    simulations, and optimization. Concepts in Magnetic Resonance Part A 2006; 28A:155-179.

Tensors and b-matrices are in row format `[xx, yy, zz, xy, xz, yz]` (see `bmatrix.py`).
"""

import logging

import numpy as np

LOGGER = logging.getLogger(__name__)

# upper-triangle indices of the row format
ROW_INDICES = ((0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2))

# metrics clipping and scaling (old defaults, mm^2/s -> 10^-3 mm^2/s)
DIFF_MAX = 0.003
DIFF_SCALE = 1000


def fill_volume(values, mask):
    """array of shape `mask.shape`, `values` inside the mask, 0 outside"""
    arr = np.zeros(mask.shape, dtype=values.dtype)
    arr[mask] = values
    return arr


def fittable(S):
    """voxels of a signal stack (N, ...) that can be fitted: every signal finite and > 0 (a zero signal is
    fitted only by an infinite diffusivity: the fit diverges; E6, user 2026-11-26)"""
    S = np.asarray(S)
    with np.errstate(invalid="ignore"):
        return np.all(np.isfinite(S) & (S > 0), axis=0)


def tensor_calc(volumes, bmatrices, mask=None, return_lsq=False, tol=1e-10, maxiter=100):
    """Diffusion tensor fit ("B-matrix approach"), independent in each voxel.

    Log-linear least squares as initial guess, then non-linear least squares on S = S0 exp(-b:D), solved by
    Levenberg-Marquardt, vectorized over the voxels (one 7x7 system per voxel and iteration). Replaces the old
    single conjugate-gradient minimization over all voxels together (B8), which did not converge on low-signal
    data.

    Args:
        volumes: sequence of N diffusion-weighted volumes (same shape)
        bmatrices: (N, 6) b-matrices, row format
        mask: voxels to fit (default: all); voxels with a signal not finite or not > 0 are excluded (`fittable`)
        return_lsq: also return the log-linear estimates
        tol: a voxel stops when the relative decrease of its cost is below `tol`
        maxiter: maximum number of iterations

    Returns:
        S0 (shape), D (shape + (6,)), resid (shape): relative L2 residual |S - fit| / |S|, converged (shape,
        bool: fitted and stopped before `maxiter`); 0 outside the fitted voxels.
        With `return_lsq`: (S0_lsq, D_lsq, S0, D, resid, converged).
    """
    S = np.asarray(volumes, dtype=float)
    bmat = np.asarray(bmatrices, dtype=float)
    ndir = S.shape[0]
    if bmat.shape != (ndir, 6):
        raise ValueError(f"Expected {ndir}x6 b-matrices, got shape {bmat.shape}")

    if mask is None:
        mask = True
    mask = (np.asarray(mask) > 0) & fittable(S)
    S = S[:, mask]

    # log-linear least squares (initial guess)
    B = np.block([[-bmat[:, :3], -2 * bmat[:, 3:], np.ones((ndir, 1))]])
    alpha, *_ = np.linalg.lstsq(B, np.log(S), rcond=None)
    D_lsq = alpha[:6]
    S0_lsq = np.exp(alpha[-1])

    # non-linear least squares: Levenberg-Marquardt per voxel
    D, S0, nit, converged = _fit_lm(S, bmat, D_lsq, S0_lsq, tol=tol, maxiter=maxiter)
    LOGGER.info("Tensor fit (%d voxels): %d iterations", S.shape[1], nit)

    b2mat = np.c_[bmat[:, :3], 2 * bmat[:, 3:]]
    resid = np.sum((S - S0 * np.exp(-b2mat @ D)) ** 2, axis=0) ** 0.5
    resid /= np.sum(S**2, axis=0) ** 0.5

    def fill_tensor(D):
        return np.stack([fill_volume(D[i], mask) for i in range(6)], axis=-1)

    out = (fill_volume(S0, mask), fill_tensor(D), fill_volume(resid, mask), fill_volume(converged, mask))
    if return_lsq:
        return (fill_volume(S0_lsq, mask), fill_tensor(D_lsq)) + out
    return out


def _fit_lm(S, bmat, D, S0, tol=1e-10, maxiter=100):
    """Levenberg-Marquardt (Marquardt scaling) of S = S0 exp(-b:D), all voxels at once

    S: (N, V) signal; D: (6, V), S0: (V,) initial values. Returns D, S0, number of iterations, converged (V,).
    """
    b2mat = np.c_[bmat[:, :3], 2 * bmat[:, 3:]]  # (N, 6)
    x = np.concatenate([D, S0[np.newaxis]]).T.copy()  # (V, 7)
    S = S.T  # (V, N)

    def model(x):
        R = np.exp(-x[:, :6] @ b2mat.T)  # (V, N)
        return R, x[:, 6:] * R

    nvox = x.shape[0]
    lam = np.full(nvox, 1e-3)
    active = np.ones(nvox, dtype=bool)
    current = cost_at(x, S, b2mat)
    nit = 0
    for nit in range(1, maxiter + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        xa = x[idx]
        R, fit = model(xa)
        r = S[idx] - fit  # (v, N)
        # Jacobian of the model: d/dD = -S0 R b2, d/dS0 = R
        J = np.concatenate([-(fit[..., np.newaxis] * b2mat), R[..., np.newaxis]], axis=2)  # (v, N, 7)
        JtJ = np.einsum("vni,vnj->vij", J, J)
        Jtr = np.einsum("vni,vn->vi", J, r)
        diag = np.einsum("vii->vi", JtJ)
        A = JtJ + (lam[idx, np.newaxis] * np.maximum(diag, 1e-300))[..., np.newaxis] * np.eye(7)
        try:
            step = np.linalg.solve(A, Jtr[..., np.newaxis])[..., 0]
        except np.linalg.LinAlgError:
            step = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(A, Jtr)])
        xnew = xa + step
        new = cost_at(xnew, S[idx], b2mat)
        better = np.isfinite(new) & (new <= current[idx])
        with np.errstate(over="ignore", invalid="ignore"):  # rejected steps (non-finite cost)
            decrease = (current[idx] - new) / np.maximum(current[idx], 1e-300)
        acc = idx[better]
        x[acc] = xnew[better]
        lam[acc] = np.maximum(lam[acc] / 10, 1e-12)
        rej = idx[~better]
        lam[rej] *= 10
        # converged: accepted step with a small relative decrease, or damping blown up (no descent left)
        done = np.zeros(idx.size, dtype=bool)
        done[better] = decrease[better] < tol
        done |= lam[idx] > 1e12
        current[acc] = new[better]
        active[idx[done]] = False
    if active.any():
        LOGGER.warning("Tensor fit: %d voxel(s) not converged after %d iterations", active.sum(), maxiter)
    return x[:, :6].T, x[:, 6], nit, ~active


def cost_at(x, S, b2mat):
    """sum of squared residuals per voxel (x: (v, 7), S: (v, N)); inf where a trial step overflows"""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sum((S - x[:, 6:] * np.exp(-x[:, :6] @ b2mat.T)) ** 2, axis=1)


def otsu_threshold(values, nbins=256):
    """Otsu threshold of a set of values (maximum between-class variance on a histogram)"""
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    hist, edges = np.histogram(values, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mean0 = m0 / np.maximum(w0, 1)
    mean1 = (m0[-1] - m0) / np.maximum(w1, 1)
    between = (w0 * w1 * (mean0 - mean1) ** 2)[:-1]
    # class 0 = bins 0..k: threshold at the upper edge of bin k; middle of a flat maximum (empty bins)
    best = np.flatnonzero(between >= between.max() * (1 - 1e-12))
    return (edges[best[0] + 1] + edges[best[-1] + 1]) / 2


def eigenvalues(D):
    """eigenvalues of row-format tensors (..., 6), largest first (..., 3)"""
    D = np.asarray(D)
    mat = np.zeros(D.shape[:-1] + (3, 3))
    mat[(Ellipsis,) + ROW_INDICES] = D[..., :6]
    return np.linalg.eigvalsh(mat, UPLO="U")[..., ::-1]


def dti_metrics(D, mask, clip_values=True, scale_diff=True):
    """DTI metrics inside a mask.

    Voxels with a negative eigenvalue are invalid: NaN metrics.

    Args:
        D: (..., 6) tensors, row format
        mask: voxels to compute (`mask > 0`)
        clip_values: FA <= 1, diffusivities <= DIFF_MAX
        scale_diff: diffusivities multiplied by DIFF_SCALE

    Returns:
        maps {MD, FA, e1, e2, e3, Drad} (0 outside the mask) and `valid`: True for the valid voxels of the
        mask (written as `<protocol>_valid_voxels`).
    """
    mask = np.asarray(mask) > 0
    l = eigenvalues(np.asarray(D)[mask])
    invalid = np.any(l < 0, axis=1)
    l[invalid] = np.nan

    # rotational invariants
    I1 = np.sum(l, axis=1)  # trace
    I2 = np.sum(l * l[:, [1, 2, 0]], axis=1)
    I4 = I1**2 - 2 * I2  # D:D

    MD = I1 / 3
    I4[I4 == 0] = 1e-5  # avoid zero division
    FA = np.sqrt(np.clip(1 - I2 / I4, 0, None))  # clip: rounding may give -1e-16 (isotropic tensors)
    e1, e2, e3 = l[:, 0], l[:, 1], l[:, 2]
    Drad = (e2 + e3) / 2

    if clip_values:
        FA[FA > 1] = 1
        for arr in (MD, e1, e2, e3, Drad):
            arr[arr > DIFF_MAX] = DIFF_MAX
    if scale_diff:
        MD, e1, e2, e3, Drad = (arr * DIFF_SCALE for arr in (MD, e1, e2, e3, Drad))

    maps = {"MD": MD, "FA": FA, "e1": e1, "e2": e2, "e3": e3, "Drad": Drad}
    return {name: fill_volume(arr, mask) for name, arr in maps.items()}, fill_volume(~invalid, mask)
