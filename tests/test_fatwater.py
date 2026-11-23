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


def test_average_pairs():
    shape = (12, 10, 3)
    wmaps = [np.full(shape, 100.0), np.full(shape, 110.0), np.full(shape, 90.0)]
    wmaps[0][0, 0, 0] = np.nan  # outside the mask in one pair
    wmaps[1][5, 5, 1] = 0.0  # zero: missing value
    satmasks = [np.zeros(shape, bool) for _ in range(3)]
    satmasks[2][3, 3, 1] = True  # saturated in pair 3: excluded
    out = dofs.average_pairs(wmaps, satmasks, spacing=(2.0, 2.0, 9.0))

    mean = out["mean"]
    assert mean[1, 1, 1] == pytest.approx(100.0)
    assert mean[0, 0, 0] == pytest.approx(100.0)  # (110 + 90) / 2
    assert mean[5, 5, 1] == pytest.approx(95.0)  # (100 + 90) / 2
    assert mean[3, 3, 1] == pytest.approx(105.0)  # (100 + 110) / 2
    assert len(out["weights"]) == 3
    # weighted mean between the extreme values, and the masked values excluded
    wm = out["weighted_mean"]
    assert np.all((wm >= 90 - 1e-9) & (wm <= 110 + 1e-9))
    assert 100 <= wm[3, 3, 1] <= 110
    # inputs unchanged
    assert np.isnan(wmaps[0][0, 0, 0]) and wmaps[1][5, 5, 1] == 0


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
