"""DTI tensor fit and metrics.

Following:
    Kingsley PB. Introduction to diffusion tensor imaging mathematics: Part III. Tensor calculation, noise,
    simulations, and optimization. Concepts in Magnetic Resonance Part A 2006; 28A:155-179.

Tensors and b-matrices are in row format `[xx, yy, zz, xy, xz, yz]` (see `bmatrix.py`).
"""

import logging

import numpy as np
from scipy import optimize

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


def tensor_calc(volumes, bmatrices, mask=None, return_lsq=False, tol=1e-6):
    """Diffusion tensor fit ("B-matrix approach").

    Log-linear least squares as initial guess, then non-linear least squares on S = S0 exp(-b:D).

    PARITY (B8): one conjugate-gradient minimization over all voxels together (cost averaged over the
    voxels, global `tol`): the result in a voxel depends on the other voxels and on the mask.

    Args:
        volumes: sequence of N diffusion-weighted volumes (same shape)
        bmatrices: (N, 6) b-matrices, row format
        mask: voxels to fit (default: all); voxels with a non-positive signal are excluded
        return_lsq: also return the log-linear estimates

    Returns:
        S0 (shape), D (shape + (6,)), resid (shape): relative L2 residual |S - fit| / |S|;
        0 outside the fitted voxels. With `return_lsq`: (S0_lsq, D_lsq, S0, D, resid).
    """
    S = np.asarray(volumes)
    bmat = np.asarray(bmatrices, dtype=float)
    ndir = S.shape[0]
    if bmat.shape != (ndir, 6):
        raise ValueError(f"Expected {ndir}x6 b-matrices, got shape {bmat.shape}")

    if mask is None:
        mask = True
    mask = (np.asarray(mask) > 0) & np.all(S > 0, axis=0)
    S = S[:, mask]

    # log-linear least squares (initial guess)
    x = np.nan_to_num(np.log(S))
    B = np.block([[-bmat[:, :3], -2 * bmat[:, 3:], np.ones((ndir, 1))]])
    alpha, *_ = np.linalg.lstsq(B, x, rcond=None)
    D_lsq = alpha[:6]
    S0_lsq = np.exp(alpha[-1])

    # non-linear least squares
    b2mat = np.c_[bmat[:, :3], 2 * bmat[:, 3:]]

    def cost(arr, S):
        nobs = S.shape[1]
        arr = np.reshape(arr, (-1, nobs))
        S0, D = arr[-1], arr[:6]
        return 1 / nobs * np.sum((S - S0 * np.exp(-b2mat @ D)) ** 2)

    def jac(arr, S):
        nobs = S.shape[1]
        arr = np.reshape(arr, (-1, nobs))
        S0, D = arr[-1], arr[:6]
        R = np.exp(-b2mat @ D)
        dS0 = -2 * np.sum(R * (S - S0 * R), axis=0)
        dD = 2 * b2mat.T @ (S0 * R * (S - S0 * R))
        return 1 / nobs * np.concatenate([dD, dS0[np.newaxis]], axis=0).ravel()

    init = np.concatenate([D_lsq, S0_lsq[np.newaxis]]).flatten()
    res = optimize.minimize(cost, init, jac=jac, tol=tol, method="cg", args=(S,))
    LOGGER.info("Tensor fit (%d voxels): %s (%d iterations)", S.shape[1], res.message, res.nit)
    sol = res.x.reshape(7, -1)
    S0, D = sol[-1], sol[:6]

    resid = np.sum((S - S0 * np.exp(-b2mat @ D)) ** 2, axis=0) ** 0.5
    resid /= np.sum(S**2, axis=0) ** 0.5

    def fill_tensor(D):
        return np.stack([fill_volume(D[i], mask) for i in range(6)], axis=-1)

    out = (fill_volume(S0, mask), fill_tensor(D), fill_volume(resid, mask))
    if return_lsq:
        return (fill_volume(S0_lsq, mask), fill_tensor(D_lsq)) + out
    return out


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
        mask. PARITY (B5): the old code calls it `invalid` but it holds the valid voxels.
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
    FA = (1 - I2 / I4) ** 0.5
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
