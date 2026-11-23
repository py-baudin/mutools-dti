"""b-matrix conversions.

Formats of the 6 independent b-matrix elements:
    "siemens": [xx, xy, xz, yy, yz, zz] (Siemens private field `[Bmatrix]`)
    "rows":    [xx, yy, zz, xy, xz, yz] (row format of the tensor fit)
"""

import numpy as np

SIEMENS_TO_ROWS = [0, 3, 5, 1, 2, 4]
ROWS_TO_SIEMENS = [0, 3, 4, 1, 5, 2]


def siemens_to_rows(bmatrix):
    """[xx, xy, xz, yy, yz, zz] -> [xx, yy, zz, xy, xz, yz] (last axis)"""
    return np.asarray(bmatrix)[..., SIEMENS_TO_ROWS]


def rows_to_siemens(bmatrix):
    """[xx, yy, zz, xy, xz, yz] -> [xx, xy, xz, yy, yz, zz] (last axis)"""
    return np.asarray(bmatrix)[..., ROWS_TO_SIEMENS]


def to_matrix(bmatrix, fmt="siemens"):
    """3x3 symmetric matrix from the 6 elements"""
    b = np.asarray(bmatrix, dtype=float)
    if fmt == "rows":
        b = rows_to_siemens(b)
    elif fmt != "siemens":
        raise ValueError(f"Unknown b-matrix format: {fmt}")
    return np.array([[b[0], b[1], b[2]], [b[1], b[3], b[4]], [b[2], b[4], b[5]]])


def inv_bmatrix(bmatrix, fmt="siemens"):
    """b-value and gradient direction from a b-matrix: largest eigenvalue and its eigenvector.

    PARITY: `np.linalg.eig` (not `eigh`) as the old code, the sign of the direction is the one it returns.
    """
    ev, evec = np.linalg.eig(to_matrix(bmatrix, fmt))
    order = np.argsort(ev)
    return ev[order][-1], evec[:, order][:, -1]


def from_bvec(bvalue, bvec, fmt="rows"):
    """b-matrix b * g g^T of an ideal gradient direction g (normalized)"""
    g = np.asarray(bvec, dtype=float)
    norm = np.linalg.norm(g)
    if norm == 0:
        return np.zeros(6)
    g = g / norm
    rows = bvalue * np.array([g[0] ** 2, g[1] ** 2, g[2] ** 2, g[0] * g[1], g[0] * g[2], g[1] * g[2]])
    if fmt == "rows":
        return rows
    elif fmt == "siemens":
        return rows_to_siemens(rows)
    raise ValueError(f"Unknown b-matrix format: {fmt}")
