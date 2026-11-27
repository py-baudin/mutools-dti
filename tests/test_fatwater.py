import numpy as np
import pytest

from mutools_dti.fatwater import dofs, dualecho, fatmodel

B0 = 2.89
TE = (1.11, 9.98)  # ms


def synthetic(water, fat, times, phase=0.4, ws=0.0):
    """complex dual-echo signals of water + olefinic fat (fat frequency offset ws, rad/ms)"""
    c = fatmodel.FatOlefinic()(times, B0=B0)
    return [np.exp(1j * phase) * (water + fat * ci * np.exp(1j * ws * t)) for ci, t in zip(c, times)]


def test_fat_model():
    model = fatmodel.FatOlefinic()
    assert np.allclose(model.frequencies(B0=3), 1e-3 * 42.58e6 * 3 * 1e-6 * 0.6)  # kHz
    signal = model([0, 1, 2], B0=B0)
    assert np.allclose(np.abs(signal), 1) and signal[0] == 1


def test_dual_echo():
    rng = np.random.default_rng(0)
    water = rng.uniform(0, 100, (6, 5, 2))
    fat = rng.uniform(0, 100, (6, 5, 2))
    mask = np.ones(water.shape, bool)
    mask[0] = False
    A, B = dualecho.dual_echo(TE, synthetic(water, fat, TE), fatmodel.FatOlefinic(), mask=mask, B0=B0)
    # the two solutions, unassigned: (max, min) of water and fat
    assert np.allclose(A[mask], np.maximum(water, fat)[mask])
    assert np.allclose(B[mask], np.minimum(water, fat)[mask])
    assert np.all(A[~mask] == 0)


def test_dual_echo_ws():
    """per-voxel fat frequency offset: recovered with ws, biased without"""
    rng = np.random.default_rng(1)
    water = rng.uniform(0, 100, (6, 5, 2))
    fat = rng.uniform(0, 100, (6, 5, 2))
    ws = rng.uniform(0.05, 0.2, water.shape)  # rad/ms, ~ 8-32 Hz
    images = synthetic(water, fat, TE, ws=ws)
    A, B = dualecho.dual_echo(TE, images, fatmodel.FatOlefinic(), B0=B0, ws=ws)
    assert np.allclose(A, np.maximum(water, fat))
    assert np.allclose(B, np.minimum(water, fat))
    A0, _ = dualecho.dual_echo(TE, images, fatmodel.FatOlefinic(), B0=B0)
    assert not np.allclose(A0, np.maximum(water, fat), atol=1)


def test_dual_echo_all_echoes():
    """least squares over 6 echoes with a per-voxel fat frequency offset; 2 echoes: the closed form"""
    rng = np.random.default_rng(2)
    times = np.array([1.1, 3.3, 5.5, 7.8, 10.0, 12.2])
    water = rng.uniform(0, 100, (6, 5, 2))
    fat = rng.uniform(0, 100, (6, 5, 2))
    ws = rng.uniform(0.05, 0.2, water.shape)
    images = synthetic(water, fat, times, ws=ws)
    A, B = dualecho.dual_echo(times, images, fatmodel.FatOlefinic(), B0=B0, ws=ws)
    assert np.allclose(A, np.maximum(water, fat))
    assert np.allclose(B, np.minimum(water, fat))
    with pytest.raises(ValueError):
        dualecho.dual_echo(times[:1], images[:1], fatmodel.FatOlefinic(), B0=B0)


def test_echo_weighted_ls():
    """weighted least squares over 6 echoes: flagged echo ignored, unflagged dropout down-weighted"""
    rng = np.random.default_rng(3)
    times = np.array([1.1, 3.3, 5.5, 7.8, 10.0, 12.2])
    shape = (16, 16, 3)
    water = np.full(shape, 100.0)
    fat = np.full(shape, 20.0)
    ws = np.full(shape, 0.12)
    images = [np.abs(im) + rng.normal(0, 0.5, shape) for im in synthetic(water, fat, times, ws=ws)]
    images[3] = images[3] * 0.1  # dropout over the whole volume region (unflagged)
    images[5][:8] = 1e4  # garbage, flagged
    valid = [np.ones(shape, bool) for _ in times]
    valid[5][:8] = False
    mask = np.ones(shape, bool)
    r2 = np.zeros(shape)
    A, B = dofs.echo_weighted_ls(times, images, valid, r2, fatmodel.FatOlefinic(), mask, B0, ws, (2, 2, 9))
    A0, _ = dualecho.dual_echo(times, images, fatmodel.FatOlefinic(), mask=mask, B0=B0, ws=ws)
    assert np.median(np.abs(A - 100)) < 3 and np.median(np.abs(B - 20)) < 3
    assert np.median(np.abs(A0 - 100)) > 10  # unweighted: biased


def test_dual_echo_multipeak_not_ported():
    class TwoPeaks(fatmodel.FatModel):
        weights = [1, 1]
        cshifts = [1.3, 5.3]

    with pytest.raises(NotImplementedError):
        dualecho.dual_echo(TE, synthetic(np.ones(3), np.ones(3), TE), TwoPeaks())


def test_make_ffmap():
    wmap = np.array([3.0, 1.0, 0.0, np.nan, 2.0])
    fmap = np.array([1.0, 1.0, 0.0, 1.0, np.nan])
    ff = dofs.make_ffmap(wmap, fmap)
    assert np.allclose(ff[:3], [0.25, 0.5, 0.0])
    assert ff[3] == pytest.approx(1e8)  # as the old code: NaN sum set to 0 -> fmap / 1e-8
    assert np.isnan(ff[4])
    mask = np.array([True, False, True, True, True])
    ff = dofs.make_ffmap(wmap, fmap, mask)
    assert ff[1] == 0 and ff[0] == 0.25


def test_masked_median():
    from scipy import ndimage

    rng = np.random.default_rng(0)
    arr = rng.random((10, 9, 5))
    mask = np.zeros(arr.shape, bool)
    mask[2:8, 1:7, :] = True
    out = dofs.masked_median(np.where(mask, arr, np.nan), mask)
    ref = ndimage.median_filter(arr, 3)
    inner = ndimage.binary_erosion(mask, np.ones((3, 3, 3)), border_value=1)
    assert np.allclose(out[inner], ref[inner])
    assert np.isfinite(out[mask]).all() and np.isnan(out[~mask]).all()  # edge: in-mask neighbours only
    # corner of the mask at the volume border: slice 0 counted twice (mode "reflect", as median_filter)
    assert out[2, 1, 0] == np.median(np.r_[arr[2:4, 1:3, 0].ravel(), arr[2:4, 1:3, 0:2].ravel()])


def test_average_pairs():
    shape = (12, 10, 3)
    wmaps = [np.full(shape, 100.0), np.full(shape, 110.0), np.full(shape, 90.0)]
    wmaps[0][0, 0, 0] = np.nan  # outside the mask in one pair
    wmaps[1][5, 5, 1] = 0.0  # zero: a valid water value (D24)
    invalid = [np.zeros(shape, bool) for _ in range(3)]
    invalid[2][3, 3, 1] = True  # invalid in pair 3: excluded
    invalid[0][7, 7, 2] = invalid[1][7, 7, 2] = invalid[2][7, 7, 2] = True  # all pairs invalid
    out = dofs.average_pairs(wmaps, invalid, spacing=(2.0, 2.0, 9.0))

    mean = out["mean"]
    assert mean[1, 1, 1] == pytest.approx(100.0)
    assert mean[0, 0, 0] == pytest.approx(100.0)  # (110 + 90) / 2
    assert mean[5, 5, 1] == pytest.approx(190 / 3)  # (100 + 0 + 90) / 3
    assert mean[3, 3, 1] == pytest.approx(105.0)  # (100 + 110) / 2
    assert np.isnan(mean[7, 7, 2]) and np.isnan(out["weighted_mean"][7, 7, 2])
    assert len(out["weights"]) == 3
    # weighted mean between the extreme values, and the masked values excluded; defined wherever a pair is
    wm = out["weighted_mean"]
    assert np.array_equal(np.isfinite(wm), np.isfinite(mean))
    ok = np.isfinite(wm)
    assert np.all((wm[ok] >= -1e-9) & (wm[ok] <= 110 + 1e-9))
    assert 100 <= wm[3, 3, 1] <= 110
    # constant maps: weights (90/110, 100/110, 1) ** 4 away from the special voxels
    w = np.array([100, 110, 90]) / 110.0
    assert wm[11, 0, 2] == pytest.approx(np.sum(w**4 * [100, 110, 90]) / np.sum(w**4))
    assert out["weights"][1][11, 0, 2] == pytest.approx(1.0) and np.isnan(out["weights"][2][3, 3, 1])
    # inputs unchanged
    assert np.isnan(wmaps[0][0, 0, 0]) and wmaps[1][5, 5, 1] == 0


def test_average_pairs_flat_and_single():
    shape = (6, 6, 2)
    wmaps = [np.zeros(shape), np.zeros(shape), np.full(shape, 50.0)]
    invalid = [np.zeros(shape, bool), np.zeros(shape, bool), np.ones(shape, bool)]
    out = dofs.average_pairs(wmaps, invalid, spacing=(1.0, 1.0, 1.0))
    assert np.all(out["weighted_mean"] == 0)  # every valid pair 0: equal weights, no NaN
    invalid = [np.ones(shape, bool), np.ones(shape, bool), np.zeros(shape, bool)]
    out = dofs.average_pairs(wmaps, invalid, spacing=(1.0, 1.0, 1.0))
    assert np.all(out["weighted_mean"] == 50)  # one valid pair: its value


def test_foreground_mask():
    vol = np.zeros((20, 20, 2))
    vol[5:15, 5:15] = 100.0
    vol[9, 9] = 0.0  # hole: filled
    vol += np.linspace(0, 1, vol.size).reshape(vol.shape)
    mask = dofs.foreground_mask([vol, vol])
    assert mask[9, 9, 0] and mask[4, 10, 0]  # filled, dilated by 2 in-plane
    assert not mask[0, 0, 0]


def phantom(seed=0, noise=1.0, ws_hz=0.0):
    """multi-echo phantom: smooth B0, ff from 0 to 1 (incl. a pure-fat disc), two R2* values, fat frequency
    offset ws_hz"""
    rng = np.random.default_rng(seed)
    times = np.array([1.11, 3.33, 5.55, 7.76, 9.98, 12.19])
    shape = (40, 40, 4)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    b0 = 0.35 * x + 0.25 * y**2 - 0.1 + 0.05 * z  # rad/ms
    r2 = 0.03 + 0.02 * (y > 0)  # 1/ms
    ff = np.clip(0.5 * (x + 1) * (y < 0.3), 0, 1)
    ff[(x**2 + (y - 0.6) ** 2) < 0.1] = 1.0
    mask = (x**2 + y**2) < 0.95
    c = fatmodel.FatOlefinic()(times, B0=B0)
    images = [
        100 * np.exp((1j * b0 - r2) * t + 0.7j) * ((1 - ff) + ff * ci * np.exp(2j * np.pi * 1e-3 * ws_hz * t))
        + noise * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        for t, ci in zip(times, c)
    ]
    return times, images, mask, {"b0": b0, "r2": r2 * 1e3, "ff": ff}


def run_ideal(times, images, mask, **kwargs):
    from mutools_dti.fatwater import ideal

    return ideal.reconstruct(
        times, images, mask=mask, fat_model=fatmodel.FatOlefinic(), field_strength=B0, pixel_spacing=(2, 2, 9),
        **kwargs,
    )


def test_ideal_phantom():
    times, images, mask, truth = phantom()
    res = run_ideal(times, images, mask)
    ff = res["fmap"] / np.maximum(res["wmap"] + res["fmap"], 1e-8)
    assert np.percentile(np.abs(ff - truth["ff"])[mask], 99) < 0.05  # no swap
    assert np.percentile(np.abs(res["b0map"] - truth["b0"])[mask], 95) < 0.02
    assert np.percentile(np.abs(res["r2star"] - truth["r2"])[mask], 95) < 10
    assert np.median(res["resids"][mask]) < 0.05
    assert np.all(res["wmap"][~mask] == 0)


@pytest.mark.parametrize("mode", ["candidates", "fixed"])
@pytest.mark.parametrize("ws_hz", [0.0, 35.0])
def test_ideal_ws(mode, ws_hz):
    """fat frequency offset recovered from a 20 Hz start, no swap"""
    times, images, mask, truth = phantom(ws_hz=ws_hz)
    res = run_ideal(times, images, mask, ws=mode, ws_start_hz=20.0, ws_tol_hz=1.0)
    ff = res["fmap"] / np.maximum(res["wmap"] + res["fmap"], 1e-8)
    mixed = mask & (truth["ff"] > 0.2) & (truth["ff"] < 0.8)
    assert np.percentile(np.abs(ff - truth["ff"])[mask], 99) < 0.05
    assert abs(np.median(res["ws"][mixed]) - ws_hz) < 2
    assert abs(res["ws_global"] - ws_hz) < 2
    assert np.percentile(np.abs(res["b0map"] - truth["b0"])[mask], 95) < 0.03


def test_ideal_ws_off():
    """ws not fitted: fixed at its start value"""
    times, images, mask, truth = phantom()
    res = run_ideal(times, images, mask, ws="off", ws_start_hz=0.0)
    ff = res["fmap"] / np.maximum(res["wmap"] + res["fmap"], 1e-8)
    assert np.all(res["ws"][mask] == 0)
    assert np.percentile(np.abs(ff - truth["ff"])[mask], 99) < 0.05
    with pytest.raises(ValueError, match="ws must be"):
        run_ideal(times, images, mask, ws="voxel")


def test_ideal_missing_echoes():
    times, images, mask, truth = phantom(noise=0.1)
    images = [np.array(im) for im in images]
    images[2][:20] = np.nan  # one echo missing in half the volume
    images[4][::3] = np.nan
    res = run_ideal(times, images, mask)
    ff = res["fmap"] / np.maximum(res["wmap"] + res["fmap"], 1e-8)
    assert np.all(np.isfinite(ff[mask]))
    assert np.percentile(np.abs(ff - truth["ff"])[mask], 99) < 0.05


def test_ideal_uniform_echoes():
    from mutools_dti.fatwater import ideal

    assert np.isclose(ideal.echo_spacing(np.array([1.11, 3.33, 5.55, 7.76])), 2.2167, atol=1e-3)
    with pytest.raises(ValueError):
        ideal.echo_spacing(np.array([1.0, 2.0, 4.0]))
