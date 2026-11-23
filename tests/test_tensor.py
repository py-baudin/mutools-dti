import numpy as np
import pytest

from mutools_dti import bmatrix, tensor


def directions():
    """b=0 + 12 non-collinear directions (icosahedron-like)"""
    dirs = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, -1, 0], [1, 0, -1], [0, 1, -1], [1, 1, 1], [-1, 1, 1], [1, -1, 1],
    ]  # fmt: skip
    return np.array([np.zeros(6)] + [bmatrix.from_bvec(500.0, d) for d in dirs])


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q


def to_rows(mat):
    return mat[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def make_tensors(evals, n):
    """n rotated tensors with eigenvalues `evals` (row format)"""
    return np.array([to_rows(R @ np.diag(evals) @ R.T) for R in (rotation(i) for i in range(n))])


def signal(S0, D, bmat):
    """noise-free signal (N, ...) of row-format tensors D (..., 6)"""
    b2 = np.c_[bmat[:, :3], 2 * bmat[:, 3:]]
    return S0 * np.exp(-np.einsum("nk,...k->n...", b2, D))


def test_tensor_calc_noise_free():
    bmat = directions()
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 8).reshape(2, 4, 6)
    S0 = np.full((2, 4), 100.0)
    S = signal(S0, D, bmat)

    S0_lsq, D_lsq, S0_fit, D_fit, resid = tensor.tensor_calc(S, bmat, return_lsq=True)
    assert np.allclose(D_lsq, D, rtol=0, atol=1e-12)
    assert np.allclose(S0_lsq, S0, rtol=1e-12)
    assert np.allclose(D_fit, D, rtol=1e-6, atol=1e-9)
    assert np.allclose(S0_fit, S0, rtol=1e-6)
    assert np.all(resid < 1e-6)


def test_tensor_calc_mask():
    bmat = directions()
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 4).reshape(2, 2, 6)
    S = signal(np.full((2, 2), 100.0), D, bmat)
    S[3, 1, 1] = 0  # non-positive signal: excluded
    mask = np.array([[True, False], [True, True]])
    S0, D_fit, resid = tensor.tensor_calc(S, bmat, mask=mask)
    assert S0[0, 1] == 0 and S0[1, 1] == 0
    assert np.all(D_fit[0, 1] == 0) and np.all(D_fit[1, 1] == 0)
    assert np.allclose(D_fit[mask & (S0 > 0)], D[mask & (S0 > 0)], atol=1e-9)

    with pytest.raises(ValueError):
        tensor.tensor_calc(S, bmat[:-1])


def test_dti_metrics_isotropic():
    D = make_tensors([1e-3, 1e-3, 1e-3], 3)
    maps, valid = tensor.dti_metrics(D, np.ones(3))
    assert np.allclose(maps["FA"], 0, atol=1e-6)
    assert np.allclose(maps["MD"], 1.0)
    assert np.allclose(maps["Drad"], 1.0)
    assert valid.all()


def test_dti_metrics_prolate():
    l1, l2 = 2.0e-3, 0.5e-3
    D = make_tensors([l1, l2, l2], 3)
    maps, valid = tensor.dti_metrics(D, np.ones(3))
    MD = (l1 + 2 * l2) / 3
    FA = np.sqrt(1.5 * ((l1 - MD) ** 2 + 2 * (l2 - MD) ** 2) / (l1**2 + 2 * l2**2))
    assert np.allclose(maps["FA"], FA)
    assert np.allclose(maps["MD"], MD * 1000)
    assert np.allclose(maps["e1"], l1 * 1000)
    assert np.allclose(maps["e2"], l2 * 1000) and np.allclose(maps["e3"], l2 * 1000)
    assert np.allclose(maps["Drad"], l2 * 1000)
    # no scaling, clipping
    maps, _ = tensor.dti_metrics(D * 2, np.ones(3), scale_diff=False)
    assert np.allclose(maps["e1"], tensor.DIFF_MAX)
    assert np.allclose(maps["e2"], 2 * l2)


def test_dti_metrics_invalid():
    D = np.concatenate([make_tensors([2e-3, 1e-3, 0.5e-3], 2), make_tensors([2e-3, 1e-3, -0.5e-3], 1)])
    mask = np.array([1, 0, 1])
    maps, valid = tensor.dti_metrics(D, mask)
    # PARITY (B5): `valid` holds the valid voxels of the mask
    assert valid.tolist() == [True, False, False]
    assert np.isfinite(maps["FA"][0]) and maps["FA"][1] == 0
    for arr in maps.values():
        assert np.isnan(arr[2])


def test_pipeline_fit_tensor():
    import tomio

    from mutools_dti import pipeline

    bmat = directions()[:7]  # b=0 + 6 directions
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 6).reshape(2, 3, 1, 6)
    S = signal(np.full((2, 3, 1), 100.0), D, bmat)
    S[:, 0, 0, 0] = 0  # b=0 not positive: not fitted
    rows, maps = {}, {}
    for tm in (200, 100):
        for idir in range(1, 8):
            for ro in (2, 1):
                row = {"type": "STE", "mixtime": tm, "idir": idir, "readout": ro, "protocol": f"p{tm}"}
                row["bvalue"] = float(np.trace(bmatrix.to_matrix(bmat[idir - 1], "rows")))
                rows[f"p{tm}_ro{ro}_idir{idir}"] = {**row, "bmatrix": list(bmatrix.rows_to_siemens(bmat[idir - 1]))}
            maps[f"p{tm}_idir{idir:02d}_wmap_weighted_mean"] = tomio.Volume(S[idir - 1], spacing=(2, 2, 3))

    water = pipeline.dofs_series(rows, maps)
    assert [s.name for s in water] == ["p200", "p100"]
    assert water[0].images == [f"p200_idir{i:02d}" for i in range(1, 8)]
    assert all(row["readout"] == 1 for row in water[0].table.values())
    assert water[0].params["mixtime"] == 200

    out = pipeline.fit_tensor(water, return_lsq=True)
    assert list(out)[0].startswith("p100_")
    assert {"p100_tensor", "p100_FA", "p100_RD", "p100_invalid_voxels", "p100_MD_lsq"} <= set(out)
    assert out["p100_mask"].tolist() == (S[0] > 0).tolist()
    assert tuple(out["p100_FA"].spacing) == (2, 2, 3)
    assert np.allclose(out["p100_tensor"][1:], D[1:], atol=1e-9)
    assert np.all(out["p100_tensor"][0, 0] == 0)
