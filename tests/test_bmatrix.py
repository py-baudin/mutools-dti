import numpy as np
import pytest

from mutools_dti import bmatrix


def test_formats():
    siemens = np.array([1, 2, 3, 4, 5, 6])  # xx, xy, xz, yy, yz, zz
    rows = bmatrix.siemens_to_rows(siemens)
    assert list(rows) == [1, 4, 6, 2, 3, 5]  # xx, yy, zz, xy, xz, yz
    assert list(bmatrix.rows_to_siemens(rows)) == list(siemens)
    # several b-matrices at once (last axis)
    assert bmatrix.siemens_to_rows(np.stack([siemens, siemens])).shape == (2, 6)
    mat = bmatrix.to_matrix(siemens)
    assert np.array_equal(mat, mat.T) and mat[1, 2] == 5 and mat[2, 2] == 6
    assert np.array_equal(bmatrix.to_matrix(rows, fmt="rows"), mat)
    with pytest.raises(ValueError):
        bmatrix.to_matrix(siemens, fmt="foo")


@pytest.mark.parametrize("fmt", ["rows", "siemens"])
def test_inv_bmatrix_roundtrip(fmt):
    rng = np.random.default_rng(0)
    for _ in range(10):
        g = rng.normal(size=3)
        g /= np.linalg.norm(g)
        b = rng.uniform(10, 1000)
        bvalue, bvec = bmatrix.inv_bmatrix(bmatrix.from_bvec(b, g, fmt=fmt), fmt=fmt)
        assert np.isclose(bvalue, b)
        assert np.isclose(abs(np.dot(bvec, g)), 1)  # direction up to sign


def test_inv_bmatrix_siemens_value():
    # AIM example (tm100, idir02): trace = b-value for a rank-1 b-matrix
    b = [200.0, 0.0, -194.0, 0.0, 0.0, 187.0]
    bvalue, bvec = bmatrix.inv_bmatrix(b)
    assert np.isclose(bvalue, 387.60886120937397, rtol=1e-12)
    expected = np.array([0.7188485111942244, 0.0, -0.695166755501043])
    assert np.allclose(bvec * np.sign(bvec @ expected), expected, rtol=1e-12)  # up to sign


def test_from_bvec():
    assert np.allclose(bmatrix.from_bvec(1000, [0, 0, 2]), [0, 0, 1000, 0, 0, 0])
    assert np.allclose(bmatrix.from_bvec(0, [1, 0, 0]), 0)
    assert np.allclose(bmatrix.from_bvec(500, [0, 0, 0]), 0)
    b = bmatrix.from_bvec(2, [1, 1, 0], fmt="siemens")
    assert np.allclose(b, [1, 1, 0, 1, 0, 0])
