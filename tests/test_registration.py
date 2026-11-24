import numpy as np
import tomio
from tomio import elastix

from mutools_dti import pipeline, registration
from mutools_dti.catalog import NanoDB
from mutools_dti.invalid import Cause
from mutools_dti.series import DwiSeries

SHAPE = (40, 40, 3)
SPACING = (2.0, 2.0, 5.0)


def phantom(shift=(0.0, 0.0)):
    """smooth asymmetric blob, centre shifted by `shift` (mm, axes 0 and 1)"""
    x, y = np.meshgrid(*[(np.arange(n) - n / 2) * s for n, s in zip(SHAPE[:2], SPACING[:2])], indexing="ij")
    x, y = x - shift[0], y - shift[1]
    img = 400 * np.exp(-(x**2 / 300 + y**2 / 120)) + 200 * np.exp(-((x - 12) ** 2 + (y + 8) ** 2) / 40)
    return np.repeat(img[..., None], SHAPE[2], axis=2)


def make_series(name, mixtime, shifts):
    """one readout: b-min image, then images shifted by `shifts` (mm)"""
    images, rows = [], {}
    for i, shift in enumerate([(0.0, 0.0)] + list(shifts)):
        images.append(phantom(shift))
        rows[f"{name}_ro01_idir{i + 1:02d}"] = {"readout": 1, "idir": i + 1, "bvalue": 0.0 if i == 0 else 500.0}
    signal = tomio.Volume(np.stack(images, axis=-1), spacing=SPACING)
    return DwiSeries(name, signal, NanoDB(rows), params={"mixtime": mixtime})


def translation(transform):
    """in-plane displacement (mm) of the image centre by a serialized transformation"""
    trans = elastix.as_transformation(transform)
    centre = np.array([[n / 2 * s for n, s in zip(SHAPE, SPACING)]])
    return (trans(centre) - centre)[0, :2]


def test_register_recovers_shift():
    fixed = tomio.Volume(phantom(), spacing=SPACING)
    moving = tomio.Volume(phantom((3.0, -2.0)), spacing=SPACING)
    (reg,), (tr,) = registration.register(fixed, [moving])
    assert np.allclose(translation(tr), [3.0, -2.0], atol=0.3)
    assert reg.shape == fixed.shape and reg.spacing == fixed.spacing
    err_before = np.mean((np.asarray(fixed) - np.asarray(moving)) ** 2)
    err_after = np.mean((np.asarray(fixed) - np.asarray(reg)) ** 2)
    assert err_after < 0.05 * err_before
    # field of view: a 3 mm shift leaves ~1-2 columns without data on one side
    fov = registration.field_of_view(tr, moving)
    assert fov[SHAPE[0] // 2, SHAPE[1] // 2].all() and not fov.all()
    assert registration.register(fixed, []) == ([], [])


def test_pipeline_register():
    series_list = [make_series("p200", 200, [(-4.0, 2.0)]), make_series("p100", 100, [(3.0, 0.0), (0.0, -3.0)])]
    p100 = series_list[1]
    codes = np.array(p100.invalid)
    codes[20, 20, 1, 1] = Cause.SATURATED
    p100.invalid = tomio.Volume(codes, **p100.signal.header)
    maps = {
        "p100_ro01_mSNR_b0": p100.image(0),  # reference image: unchanged
        "p200_ro01_mSNR_b0": series_list[0].image(0),  # transformation of the p200 b-min image
        "p200_ro01_other": series_list[0].image(0),  # unknown map: dropped
    }

    registered, warped, transforms, images, figures = pipeline.register(
        series_list, maps, config="old", shot=None, overviews=False
    )
    assert pipeline.reference_image(series_list) == (p100, "p100_ro01_idir01")
    assert set(transforms) == {"p200_ro01_idir01", "p200_ro01_idir02", "p100_ro01_idir02", "p100_ro01_idir03"}
    assert np.allclose(translation(transforms["p100_ro01_idir02"]), [3.0, 0.0], atol=0.3)
    assert np.allclose(translation(transforms["p200_ro01_idir02"]), [-4.0, 2.0], atol=0.3)
    assert np.allclose(translation(transforms["p200_ro01_idir01"]), [0.0, 0.0], atol=0.3)

    new100 = registered[1]
    assert new100.images == p100.images and new100.signal.shape == p100.signal.shape
    assert np.array_equal(new100.image(0), p100.image(0))  # reference copied
    ref = np.asarray(p100.image(0))
    assert np.abs(ref - np.asarray(new100.image(1))).max() < 0.05 * ref.max()
    # codes: saturated voxel moved by -3 mm along axis 0 (1.5 voxels), outside the field of view flagged
    codes = np.asarray(new100.invalid)
    sat = np.argwhere(codes[..., 1] == Cause.SATURATED)
    assert 1 <= len(sat) <= 2 and set(sat[:, 2]) == {1} and set(sat[:, 1]) == {20}
    assert set(sat[:, 0]) <= {18, 19}
    assert np.any(codes[..., 1] == Cause.OUTSIDE_FOV) and not np.any(codes[..., 0])

    assert set(warped) == {"p100_ro01_mSNR_b0", "p200_ro01_mSNR_b0"}
    assert warped["p100_ro01_mSNR_b0"] is maps["p100_ro01_mSNR_b0"]

    snr = pipeline.snr_maps(registered, warped)
    assert set(snr) == {"p100_ro01_mSNR_b0", "p200_ro01_mSNR_b0", "p100_mSNR_b0_mean", "p200_mSNR_b0_mean"}
    assert np.allclose(snr["p100_mSNR_b0_mean"], np.abs(ref))


def test_snr_maps_saturated():
    series = make_series("p100", 100, [])
    codes = np.array(series.invalid)
    codes[1, 2, 0, 0] = Cause.SATURATED
    codes[3, 3, 0, 0] = Cause.BACKGROUND  # not masked
    series.invalid = tomio.Volume(codes, **series.signal.header)
    snr = pipeline.snr_maps([series], {"p100_ro01_mSNR_b0": series.image(0)})
    vol = np.asarray(snr["p100_ro01_mSNR_b0"])
    assert np.isnan(vol[1, 2, 0]) and np.isnan(vol).sum() == 1
    assert np.isnan(np.asarray(snr["p100_mSNR_b0_mean"])[1, 2, 0])


def test_run_register():
    series_list = [make_series("p200", 200, [(-4.0, 2.0)]), make_series("p100", 100, [(3.0, 0.0)])]
    out = pipeline.run(series_list, denoise=False, register=True, dofs=False, tensor=False)
    assert set(out) == {"register"}
    assert set(out["register"][2]) == {"p200_ro01_idir01", "p200_ro01_idir02"}  # per protocol: p100 not moved


def test_resample_random_phase():
    """complex images: magnitude unaffected by an unreliable (random) phase"""
    rng = np.random.default_rng(0)
    fixed = tomio.Volume(phantom(), spacing=SPACING)
    mag = phantom((3.0, -2.0))
    moving = tomio.Volume(mag * np.exp(1j * rng.uniform(-np.pi, np.pi, SHAPE)), spacing=SPACING)
    (reg,), (tr,) = registration.register(fixed, [moving])
    expected = registration.resample(tr, tomio.Volume(mag, spacing=SPACING))
    assert np.iscomplexobj(reg) and not np.iscomplexobj(expected)
    assert np.allclose(np.abs(np.asarray(reg)), np.asarray(expected))
    assert np.allclose(translation(tr), [3.0, -2.0], atol=0.3)


def test_register_per_shot():
    """shot="idir": the readouts of one direction share one transformation; the reference shot is not moved"""
    rng = np.random.default_rng(1)
    images, rows = [], {}
    for ro, scale in [(1, 1.0), (2, 0.6)]:
        for idir, shift in [(1, (0.0, 0.0)), (2, (3.0, -2.0))]:
            images.append(scale * phantom(shift) + rng.normal(0, 5, SHAPE))
            rows[f"ro{ro}_idir{idir}"] = {"readout": ro, "idir": idir, "bvalue": 0.0 if idir == 1 else 500.0}
    series = DwiSeries("p100", tomio.Volume(np.stack(images, axis=-1), spacing=SPACING), NanoDB(rows),
                       params={"mixtime": 100})

    registered, _, transforms, _, _ = pipeline.register([series], shot="idir", overviews=False)
    assert set(transforms) == {"ro1_idir2", "ro2_idir2"}
    assert transforms["ro1_idir2"] == transforms["ro2_idir2"]
    assert np.allclose(translation(transforms["ro1_idir2"]), [3.0, -2.0], atol=0.3)
    new = registered[0]
    assert np.array_equal(new.image(2), series.image(2))  # reference shot (idir 1, readout 2) unchanged


def test_register_per_protocol():
    """shot="protocol": one transformation per protocol; the reference protocol is not moved"""
    series_list = [make_series("p200", 200, [(3.0, -2.0)]), make_series("p100", 100, [(0.0, 0.0)])]
    # p200: every image shifted by the same amount (protocol motion)
    p200 = series_list[0]
    shifted = np.stack([phantom((3.0, -2.0))] * 2, axis=-1)
    series_list[0] = p200.with_signal(tomio.Volume(shifted, **p200.signal.header))
    registered, _, transforms, _, _ = pipeline.register(series_list, shot="protocol", overviews=False)
    assert set(transforms) == {"p200_ro01_idir01", "p200_ro01_idir02"}
    assert np.allclose(translation(transforms["p200_ro01_idir01"]), [3.0, -2.0], atol=0.3)
    assert np.array_equal(registered[1].signal, series_list[1].signal)
