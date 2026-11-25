import numpy as np
import pytest
import tomio

from mutools_dti import pipeline, rpbm
from mutools_dti.catalog import NanoDB
from mutools_dti.invalid import Cause
from mutools_dti.series import DwiSeries

DIFFTIMES = [116.3, 216.3, 316.3, 416.3]


@pytest.mark.parametrize("zeta", [0.5, 2.0, 4.0])
def test_calc_dt_limits(zeta):
    # short times: 1 - D(t)/D0 ~ sqrt(t) (t < 1e-5: numerical cancellation, not used: t = time / tau > 0.1)
    d3, d4 = rpbm.rpbm_calc_dt(1e-3, zeta), rpbm.rpbm_calc_dt(1e-4, zeta)
    assert d4 == pytest.approx(1, abs=0.03)
    assert (1 - d4) / (1 - d3) == pytest.approx(np.sqrt(0.1), rel=0.1)
    assert rpbm.rpbm_calc_dt(1e6, zeta) == pytest.approx(1 / (1 + zeta), rel=1e-2)
    values = [rpbm.rpbm_calc_dt(t, zeta) for t in [1e-3, 1e-1, 1, 10, 1e3]]
    assert np.all(np.diff(values) < 0)


def small_dictionary(seed=0, gridsize=20, ndict=5):
    return rpbm.make_dictionary(DIFFTIMES, np.random.RandomState(seed), gridsize=gridsize, ndict=ndict)


def test_dictionary_match_noise_free():
    dic = small_dictionary()
    g, j = 7, 3
    D0 = 1.8
    rd = D0 * dic.signal[:, g, j]
    tau, zeta = rpbm.match_robust(rd, D0, dic, np.random.RandomState(1), snr=np.inf)
    assert tau[j] == dic.tau[g, j]
    assert zeta[j] == dic.zeta[g, j]


def test_dictionary_save_load(tmp_path):
    dic = small_dictionary(gridsize=3, ndict=2)
    dic.save(tmp_path / "dict.npz")
    loaded = rpbm.Dictionary.load(tmp_path / "dict.npz")
    for field in ["difftimes", "tau", "zeta", "signal"]:
        assert np.array_equal(getattr(loaded, field), getattr(dic, field))
    # old files: RD_signal, no difftimes
    np.savez(tmp_path / "old.npz", tau=dic.tau, zeta=dic.zeta, ndict=dic.ndict, RD_signal=dic.signal)
    old = rpbm.Dictionary.load(tmp_path / "old.npz")
    assert old.difftimes is None and np.array_equal(old.signal, dic.signal)


def old_fit(RD, Dfix, uDfix, mask, gridsize, ndict, seed):
    """the old code (dictionary generation, per-voxel matching and post-processing), global RNG"""
    np.random.seed(seed)
    tau_d = np.random.rand(gridsize, ndict) * 1000
    zeta_d = np.random.rand(gridsize, ndict) * 5
    signal = np.zeros([len(DIFFTIMES), gridsize, ndict])
    for g in range(gridsize):
        for j in range(ndict):
            for i, t in enumerate(DIFFTIMES):
                signal[i, g, j] = rpbm.rpbm_calc_dt(t / tau_d[g, j], zeta_d[g, j])
    out = {}
    for idx in np.where(mask.reshape(-1))[0]:
        rd, d0, ud0 = RD.reshape(-1, 4)[idx], Dfix.reshape(-1)[idx], uDfix.reshape(-1)[idx]
        sig = signal * d0 + np.random.randn(*signal.shape) * (3 / 30)
        taus, zetas = [], []
        for n in range(ndict):
            diff = sig[..., n] - rd[:, np.newaxis]
            k = np.argmin(np.sum(diff * diff, axis=0))
            taus.append(tau_d[k, n])
            zetas.append(zeta_d[k, n])
        tau, zeta = np.median(taus), np.median(zetas)
        L = np.sqrt(d0 * tau)
        tau_err = (np.percentile(taus, 97.5) - tau) / 2
        zeta_err = (np.percentile(zetas, 97.5) - zeta) / 2
        L_err = 0.5 * np.sqrt((ud0 / d0) ** 2 + (tau_err / tau) ** 2) * L
        out[idx] = {"tau": tau, "zeta": zeta, "kappa": d0 / (2 * L), "SV": zeta * 2 / L, "L_err": L_err,
                    "SV_err": 0.5 * np.sqrt((L_err / L) ** 2 + (zeta_err / zeta) ** 2)}
    return out


def test_fit_rpbm_reproduces_old_code():
    rng = np.random.default_rng(3)
    shape = (3, 4, 2)
    D0 = rng.uniform(1.5, 2.2, shape)
    uD0 = rng.uniform(0.01, 0.1, shape)
    RD = D0[..., None] * np.linspace(0.8, 0.6, 4) + rng.normal(0, 0.02, shape + (4,))
    mask = rng.random(shape) > 0.3
    old = old_fit(RD, D0, uD0, mask, 30, 7, seed=5)
    # dictionary drawn from the generator handed to the fit: same stream as generating it inside the fit
    rs = np.random.RandomState(5)
    dic = rpbm.make_dictionary(DIFFTIMES, rs, gridsize=30, ndict=7)
    maps, umaps = rpbm.fit_rpbm(RD, D0, uD0, mask, DIFFTIMES, dictionary=dic, seed=rs)

    for idx, ref in old.items():
        i = np.unravel_index(idx, shape)
        for name in ["tau", "zeta", "kappa", "SV"]:
            value = ref[name]
            expected = np.nan if value > rpbm.CLIP[name] else np.float32(value)
            np.testing.assert_equal(maps[name][i], expected)
        np.testing.assert_equal(umaps["SV"][i], np.float32(ref["SV_err"]))
    assert np.all(np.isnan(maps["tau"][~mask]))


def test_pipeline_rpbm_and_roi():
    rng = np.random.default_rng(0)
    shape = (4, 4, 2)
    header = {"spacing": (2.0, 2.0, 9.0)}
    protocols = {"p100": 116.3, "p200": 216.3, "p300": 316.3, "p400": 416.3}  # diffusion times
    tensor_maps = {}
    for k, p in enumerate(protocols):
        tensor_maps[p + "_e1"] = tomio.Volume(rng.uniform(1.8, 2.0, shape), **header)
        tensor_maps[p + "_RD"] = tomio.Volume(rng.uniform(1.0, 1.2, shape) * (1 - 0.1 * k), **header)
    tensor_maps["p300_RD"][0, 0, 0] = np.nan
    mask = np.ones(shape, dtype=bool)
    dic = small_dictionary()
    maps = pipeline.rpbm(tensor_maps, protocols, mask, dictionary=dic, seed=0)
    assert len(maps) == 20
    assert maps["RPBM_tau"].shape == shape and maps["RPBM_tau"].spacing == (2.0, 2.0, 9.0)
    assert not maps["valid_mask"][0, 0, 0] and np.isnan(maps["RPBM_tau"][0, 0, 0])
    assert maps["RPBM_invalid"][0, 0, 0] == Cause.BAD_SIGNAL  # old tensor maps (no codes): non-finite RD
    again = pipeline.rpbm(tensor_maps, protocols, mask, dictionary=dic, seed=0)
    np.testing.assert_array_equal(maps["RPBM_zeta"], again["RPBM_zeta"])
    with pytest.raises(ValueError):
        pipeline.rpbm(tensor_maps, protocols, mask, difftimes=[1, 2, 3, 4], dictionary=dic)

    # D24: tensor codes of any protocol exclude the voxel, first cause kept; outside the mask: background
    # (the mask is hole-filled in-plane: a corner voxel is not a hole)
    codes = np.zeros(shape, np.uint8)
    codes[1, 1, 1] = Cause.NEGATIVE_EIGENVALUE
    tensor_maps["p200_invalid"] = tomio.Volume(codes, **header)
    mask[3, 3, 0] = False
    maps = pipeline.rpbm(tensor_maps, protocols, mask, dictionary=dic, seed=0)
    inv = np.asarray(maps["RPBM_invalid"])
    assert inv[1, 1, 1] == Cause.NEGATIVE_EIGENVALUE and np.isnan(maps["RPBM_tau"][1, 1, 1])
    assert inv[3, 3, 0] == Cause.BACKGROUND and not maps["valid_mask"][3, 3, 0]
    fitted = np.asarray(maps["valid_mask"]) > 0
    assert set(np.unique(inv[fitted])) <= {0, Cause.RPBM_OUTLIER} and np.all(inv[~fitted] != 0)

    # roi: b-min image of the first readout of the smallest mixing time
    signal = tomio.Volume(rng.normal(size=shape + (4,)), **header)
    rows = {f"r{ro}_b{b}": {"readout": ro, "bvalue": b} for ro in (2, 1) for b in (400, 27)}
    series = [DwiSeries("p200", signal, NanoDB(rows), params={"mixtime": 200}),
              DwiSeries("p100", signal, NanoDB(rows), params={"mixtime": 100})]
    vol, roi = pipeline.roi(series)
    np.testing.assert_array_equal(vol, np.abs(signal[..., 3]))
    assert roi.dtype == np.uint8 and not roi.any() and roi.spacing == (2.0, 2.0, 9.0)
