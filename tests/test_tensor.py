import numpy as np
import pytest

from mutools_dti import bmatrix, tensor
from mutools_dti.invalid import Cause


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

    S0_lsq, D_lsq, S0_fit, D_fit, resid, converged = tensor.tensor_calc(S, bmat, return_lsq=True)
    assert np.allclose(D_lsq, D, rtol=0, atol=1e-12)
    assert np.allclose(S0_lsq, S0, rtol=1e-12)
    assert np.allclose(D_fit, D, rtol=1e-6, atol=1e-9)
    assert np.allclose(S0_fit, S0, rtol=1e-6)
    assert np.all(resid < 1e-6) and converged.all()


def test_tensor_calc_mask():
    bmat = directions()
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 4).reshape(2, 2, 6)
    S = signal(np.full((2, 2), 100.0), D, bmat)
    S[3, 1, 1] = -1  # negative signal: excluded
    mask = np.array([[True, False], [True, True]])
    S0, D_fit, resid, converged = tensor.tensor_calc(S, bmat, mask=mask)
    assert S0[0, 1] == 0 and S0[1, 1] == 0
    assert np.all(D_fit[0, 1] == 0) and np.all(D_fit[1, 1] == 0)
    assert np.allclose(D_fit[mask & (S0 > 0)], D[mask & (S0 > 0)], atol=1e-9)
    assert converged.tolist() == [[True, False], [True, False]]

    with pytest.raises(ValueError):
        tensor.tensor_calc(S, bmat[:-1])


def test_tensor_calc_low_signal_noisy():
    """per-voxel fit: converges on low, noisy signal (S0 ~ 30, the old global CG did not), and each voxel
    is independent of the others (B8 removed)"""
    rng = np.random.default_rng(0)
    bmat = np.concatenate([directions(), 2 * directions()[1:]])  # b 0, 500, 1000
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 500)
    S0 = rng.uniform(10, 50, 500)
    S = signal(S0, D, bmat) + rng.normal(0, 0.5, (len(bmat), 500))
    S0_lsq, D_lsq, S0_fit, D_fit, resid, converged = tensor.tensor_calc(S, bmat, return_lsq=True)

    # least-squares optimum: the cost is lower than at the log-linear estimate and at the truth
    def cost(S0_, D_):
        return np.sum((S - signal(S0_, D_, bmat)) ** 2, axis=0)

    assert np.all(cost(S0_fit, D_fit) <= cost(S0_lsq, D_lsq) * (1 + 1e-9))
    assert np.all(cost(S0_fit, D_fit) <= cost(S0, D) * (1 + 1e-9))
    assert np.median(np.abs(D_fit - D)) < 1e-4
    assert converged.all()

    # voxel independence: fitting a subset gives the same values
    _, D_sub, _, _ = tensor.tensor_calc(S[:, :50], bmat)
    assert np.allclose(D_sub, D_fit[:50], rtol=0, atol=1e-12)


def test_otsu_threshold():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(2, 0.5, 5000), rng.normal(50, 10, 1000)])
    thr = tensor.otsu_threshold(values)
    assert 5 < thr < 35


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
    S[:, 0, 0, 0] = -1  # negative signal: not fitted
    rows, maps = {}, {}
    for tm in (200, 100):
        for idir in range(1, 8):
            for ro in (2, 1):
                row = {"type": "STE", "mixtime": tm, "idir": idir, "readout": ro, "protocol": f"p{tm}"}
                row["bvalue"] = float(np.trace(bmatrix.to_matrix(bmat[idir - 1], "rows")))
                rows[f"p{tm}_ro{ro}_idir{idir}"] = {**row, "bmatrix": list(bmatrix.rows_to_siemens(bmat[idir - 1]))}
            maps[f"p{tm}_idir{idir:02d}_wmap_weighted_mean"] = tomio.Volume(S[idir - 1], spacing=(2, 2, 3))
        maps[f"p{tm}_invalid"] = np.zeros((2, 3, 1, 7), np.uint8)

    water = pipeline.dofs_series(rows, maps)
    assert [s.name for s in water] == ["p200", "p100"]
    assert water[0].images == [f"p200_idir{i:02d}" for i in range(1, 8)]
    assert all(row["readout"] == 1 for row in water[0].table.values())
    assert water[0].params["mixtime"] == 200

    out = pipeline.fit_tensor(water, return_lsq=True)
    assert list(out)[0].startswith("p100_")
    assert {"p100_tensor", "p100_FA", "p100_RD", "p100_valid_voxels", "p100_MD_lsq"} <= set(out)
    assert out["p100_mask"].tolist() == (S[0] > 0).tolist()
    assert tuple(out["p100_FA"].spacing) == (2, 2, 3)
    assert np.allclose(out["p100_tensor"][1:], D[1:], atol=1e-9)
    assert np.all(np.isnan(out["p100_tensor"][0, 0]))
    assert out["p100_invalid"][0, 0, 0] == Cause.BAD_SIGNAL and not out["p100_valid_voxels"][0, 0, 0]


def test_tensor_calc_zero_signal():
    """E6 (user, 2026-11-26): a zero signal is not fitted (only D -> inf fits it: the fit diverges)"""
    bmat = directions()[:7]
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 3)
    S = signal(np.full(3, 100.0), D, bmat)
    S[3, 1] = 0.0  # one direction of voxel 1
    S[:, 2] = 0.0  # no signal at all
    assert tensor.fittable(S).tolist() == [True, False, False]
    S0, Dfit, resid, converged = tensor.tensor_calc(S, bmat)
    assert np.allclose(Dfit[0], D[0], atol=1e-9) and converged[0]
    assert np.all(S0[1:] == 0) and np.all(Dfit[1:] == 0) and not converged[1:].any()
    S[2, 0] = np.nan
    assert not tensor.fittable(S)[0]


def test_tensor_calc_not_converged():
    """E6: voxels stopped by `maxiter` are reported (converged False)"""
    rng = np.random.default_rng(0)
    bmat = directions()
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 20)
    S = signal(np.full(20, 30.0), D, bmat) + rng.normal(0, 0.5, (len(bmat), 20))
    *_, converged = tensor.tensor_calc(S, bmat, maxiter=1)
    assert not converged.any()
    *_, converged = tensor.tensor_calc(S, bmat)
    assert converged.all()


def test_pipeline_fit_tensor_invalid(monkeypatch):
    """B9 / D24: voxels with an invalid or unusable image (any direction) are not fitted, NaN metrics;
    E6: zero signal -> `bad_signal`, fit not converged -> `not_converged` (in `_mask`, metrics NaN)"""
    import tomio

    from mutools_dti import pipeline
    from mutools_dti.series import DwiSeries

    bmat = directions()[:7]
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 1)[0]
    S = signal(np.full((4, 4, 1), 100.0), np.broadcast_to(D, (4, 4, 1, 6)), bmat)
    S[3, 1, 2, 0] = -5  # non-b-min direction negative (B9: was left in the mask with FA 1)
    S[3, 0, 1, 0] = 0  # zero: not fitted (E6)
    codes = np.zeros((4, 4, 1, 7), np.uint8)
    codes[2, 2, 0, 5] = Cause.SATURATED
    table = {
        f"p_idir{i + 1:02d}": {"idir": i + 1, "readout": 1, "bvalue": float(bmat[i, :3].sum()), "bmatrix": list(bmatrix.rows_to_siemens(bmat[i]))}
        for i in range(7)
    }
    series = DwiSeries("p", tomio.Volume(np.moveaxis(S, 0, -1)), table, invalid=codes)
    out = pipeline.fit_tensor([series])
    assert out["p_invalid"][1, 2, 0] == Cause.BAD_SIGNAL and out["p_invalid"][2, 2, 0] == Cause.SATURATED
    assert out["p_invalid"][0, 1, 0] == Cause.BAD_SIGNAL and not out["p_mask"][0, 1, 0]
    assert np.count_nonzero(out["p_invalid"][~out["p_mask"]]) == 3 and out["p_mask"].sum() == 13
    for name in ("FA", "MD", "RD", "e1"):
        assert np.isnan(out[f"p_{name}"][1, 2, 0]) and np.isnan(out[f"p_{name}"][2, 2, 0])
    assert np.isfinite(out["p_FA"][out["p_invalid"] == 0]).all()

    # not converged (fit stopped after 1 iteration, on noisy signals): flagged, kept in `_mask`, metrics NaN
    calc = tensor.tensor_calc
    monkeypatch.setattr(tensor, "tensor_calc", lambda *a, **k: calc(*a, maxiter=1, **k))
    noisy = np.moveaxis(S, 0, -1) + np.random.default_rng(0).normal(0, 1, (4, 4, 1, 7))
    noisy[S.transpose(1, 2, 3, 0) <= 0] = -5  # keep the bad voxels bad
    out = pipeline.fit_tensor([DwiSeries("p", tomio.Volume(noisy), table, invalid=codes)])
    nc = out["p_invalid"] == Cause.NOT_CONVERGED
    assert nc.sum() > 0 and out["p_mask"][nc].all() and np.isnan(out["p_FA"][nc]).all()


def test_pipeline_fit_tensor_otsu():
    import tomio

    from mutools_dti import pipeline
    from mutools_dti.series import DwiSeries

    rng = np.random.default_rng(2)
    bmat = directions()[:7]
    D = make_tensors([2.0e-3, 1.2e-3, 0.8e-3], 1)[0]
    S0 = np.full((8, 8, 1), 1.5)
    S0[2:6, 2:6] = 80.0  # tissue in a noise background, all positive
    S = signal(S0, np.broadcast_to(D, (8, 8, 1, 6)), bmat)
    S = np.abs(S + rng.normal(0, 0.3, S.shape)) + 1e-3
    table = {
        f"p_idir{i + 1:02d}": {"idir": i + 1, "readout": 1, "bvalue": float(bmat[i, :3].sum()), "bmatrix": list(bmatrix.rows_to_siemens(bmat[i]))}
        for i in range(7)
    }
    series = DwiSeries("p", tomio.Volume(np.moveaxis(S, 0, -1), spacing=(1, 1, 1)), table)
    out = pipeline.fit_tensor([series], mask="otsu")
    assert out["p_mask"][..., 0].tolist() == (S0[..., 0] > 40).tolist()
    assert pipeline.fit_tensor([series])["p_mask"].all()
    with pytest.raises(ValueError):
        pipeline.fit_tensor([series], mask="bad")
