import numpy as np
import pytest

from mutools_dti.fatwater import dofs, dualecho, fatmodel

B0 = 2.89
TE = (1.11, 9.98)  # ms


def synthetic(water, fat, times, phase=0.4):
    """complex dual-echo signals of water + olefinic fat"""
    c = fatmodel.FatOlefinic()(times, B0=B0)
    return [np.exp(1j * phase) * (water + fat * ci) for ci in c]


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


def test_swapped_pairs():
    shape = (4, 4, 2)
    wmaps = [np.full(shape, 100.0), np.full(shape, 90.0), np.full(shape, 80.0)]
    invalid = [np.zeros(shape, bool) for _ in range(3)]
    wmaps[0][0, 0, 0] = 0  # swap: flagged
    wmaps[0][1, 1, 0] = wmaps[1][1, 1, 0] = wmaps[2][1, 1, 0] = 0  # all zero: kept
    wmaps[2][2, 2, 0] = 0  # zero, other pairs invalid: last valid pair, kept
    invalid[0][2, 2, 0] = invalid[1][2, 2, 0] = True
    wmaps[1][3, 3, 1] = 0  # zero, one other valid pair with water: flagged
    invalid[0][3, 3, 1] = True
    swapped = dofs.swapped_pairs(wmaps, invalid)
    assert [int(s.sum()) for s in swapped] == [1, 1, 0]
    assert swapped[0][0, 0, 0] and swapped[1][3, 3, 1]


def test_foreground_mask():
    vol = np.zeros((20, 20, 2))
    vol[5:15, 5:15] = 100.0
    vol[9, 9] = 0.0  # hole: filled
    vol += np.linspace(0, 1, vol.size).reshape(vol.shape)
    mask = dofs.foreground_mask([vol, vol])
    assert mask[9, 9, 0] and mask[4, 10, 0]  # filled, dilated by 2 in-plane
    assert not mask[0, 0, 0]


def test_fwqpbo_adapter_model():
    pytest.importorskip("mutools.fatwater.fwqpbo")
    from mutools_dti.fatwater import fwqpbo

    _, mfm = fwqpbo.import_fwqpbo()
    ref = fwqpbo.mutools_fat_model(fatmodel.FatOlefinic(), mfm)
    assert np.allclose(ref([1.0, 2.0], B0=B0), fatmodel.FatOlefinic()([1.0, 2.0], B0=B0))
