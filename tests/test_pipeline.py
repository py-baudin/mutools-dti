import itertools

import numpy as np
import pytest
import tomio

from mutools_dti import bmatrix, pipeline, rpbm
from mutools_dti.invalid import Cause
from mutools_dti.catalog import NanoDB
from mutools_dti.series import DwiSeries

DIRS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
MIXTIMES = [300, 100, 200]
ECHO_TIMES = [1.11, 3.33, 5.55, 7.76, 9.98, 12.19]  # synthetic echo shifts (ms)


def synthetic_series(readouts=(1,), shape=(12, 12, 4), seed=0):
    """single-voxel-type phantom: b-min + 6 directions per readout, one protocol per mixing time"""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]), indexing="ij")
    S0 = np.repeat((400 * np.exp(-(x**2 + y**2) / 0.4) + 20)[..., None], shape[2], axis=2)
    bmats = [np.zeros(6)] + [bmatrix.from_bvec(500.0, d) for d in DIRS]
    series_list = []
    for k, tm in enumerate(MIXTIMES):
        D = np.array([2.0e-3, 1.0e-3, 0.8e-3, 0, 0, 0]) * (1 - 0.05 * k)
        rows, images = {}, []
        for ro in readouts:
            for idir, bmat in enumerate(bmats, start=1):
                b2 = np.r_[bmat[:3], 2 * bmat[3:]]
                images.append(S0 * np.exp(-b2 @ D) / ro + rng.normal(0, 5, shape))
                rows[f"p{tm}_ro{ro}_idir{idir}"] = {
                    "type": "STE",
                    "mixtime": tm,
                    "readout": ro,
                    "echo_time": ECHO_TIMES[ro - 1],
                    "idir": idir,
                    "bvalue": float(bmat[:3].sum()),
                    "bmatrix": list(bmatrix.rows_to_siemens(bmat)),
                }
        signal = tomio.Volume(np.stack(images, axis=-1), spacing=(2.0, 2.0, 5.0))
        series_list.append(DwiSeries(f"p{tm}", signal, NanoDB(rows), params={"type": "STE", "mixtime": tm, "difftime": tm + 16.3, "field_strength": 2.89}))
    return series_list


@pytest.mark.parametrize("denoise, dofs", list(itertools.product([True, False], repeat=2)))
def test_run_switches(denoise, dofs):
    series_list = synthetic_series()
    dic = rpbm.make_dictionary([116.3, 216.3, 316.3], np.random.RandomState(0), gridsize=10, ndict=3)
    out = pipeline.run(
        series_list, denoise=denoise, dofs=dofs, rpbm=True, rpbm_params={"dictionary": dic, "seed": 0}
    )
    # single readout: DOFS always skipped
    assert set(out) == {"register", "tensor", "rpbm"} | ({"denoise"} if denoise else set())
    tensor_maps = out["tensor"]
    assert list(tensor_maps)[0].startswith("p100_")
    fa = np.asarray(tensor_maps["p100_FA"])
    center = fa[4:8, 4:8]
    assert np.all(np.isfinite(center)) and 0.2 < np.median(center) < 0.6
    assert tensor_maps["p100_FA"].spacing == (2.0, 2.0, 5.0)
    assert np.any(np.isfinite(np.asarray(out["rpbm"]["RPBM_tau"])))


def test_run_options():
    series_list = synthetic_series()
    out = pipeline.run(series_list, denoise=False, tensor=True)
    assert set(out) == {"register", "tensor"}
    with pytest.raises(ValueError):
        pipeline.run(series_list, tensor=False, rpbm=True)


def test_dofs_invalid(monkeypatch):
    """D24 in DOFS: invalid echoes NaN in the b0 fit only (inputs unchanged, B4); twitch flagged on the b-min
    readouts of the first protocol, pairs with an invalid echo dropped, codes carried by the water series"""
    from mutools_dti.fatwater import dofs as fw

    def fake_dofs_b0(echo_times, volumes, mask, B0, spacing, method="ideal"):
        assert any(np.isnan(v).any() for v in volumes)  # invalid echoes skipped here
        shape = volumes[0].shape
        return {"wmap": np.full(shape, 300.0), "fmap": np.full(shape, 10.0), "mask": mask,
                "b0map": np.zeros(shape), "r2star": np.full(shape, 30.0),
                "r2star_unfiltered": np.full(shape, 30.0), "ws": np.zeros(shape), "resids": np.zeros(shape)}

    monkeypatch.setattr(fw, "dofs_b0", fake_dofs_b0)
    series_list = synthetic_series(readouts=(1, 2, 3, 4, 5, 6))
    # a saturated echo (readout 5 = echo index 4, pair 1) in direction 3 of p200
    p200 = series_list[2]
    sat = p200.images.index("p200_ro5_idir3")
    p200.flag(np.pad(np.ones((1, 1, 1), bool), [(6, 5), (6, 5), (2, 1)]), Cause.SATURATED, images=[sat])
    before = [np.array(s.signal) for s in series_list]
    water, maps = pipeline.dofs(series_list, pairs=pipeline.DOFS_PAIRS)
    for s, ref in zip(series_list, before):
        np.testing.assert_array_equal(np.asarray(s.signal), ref)

    twitch = np.asarray(maps["nanmask"])
    assert twitch.any()
    fit = np.asarray(maps["p100_b0_mask"]) > 0
    w100 = {s.name: s for s in water}["p100"]
    codes = np.asarray(w100.invalid)
    assert codes.shape == w100.signal.shape and set(np.unique(codes)) <= {0, Cause.TWITCH, Cause.BACKGROUND_DOFS}
    assert not np.any(codes[..., 1:] == Cause.TWITCH)  # twitch: b-min direction only
    for p, (e1, e2) in enumerate(pipeline.DOFS_PAIRS, start=1):
        wmap = np.asarray(maps[f"p100_pair{p}_idir01_wmap"])
        hit = fit & (twitch[..., e1] | twitch[..., e2])
        assert np.isnan(wmap[hit]).all() and np.isfinite(wmap[fit & ~hit]).all()
        assert np.isfinite(np.asarray(maps[f"p100_pair{p}_idir02_wmap"])[fit]).all()
    # water NaN exactly where the direction is invalid
    assert np.array_equal(np.isnan(np.asarray(w100.signal)), codes != 0)

    w200 = {s.name: s for s in water}["p200"]
    assert np.isnan(np.asarray(maps["p200_pair1_idir03_wmap"])[6, 6, 2])
    assert np.isfinite(np.asarray(maps["p200_pair2_idir03_wmap"])[6, 6, 2])
    assert w200.invalid[6, 6, 2, 2] == 0  # other pairs left: direction valid


def test_dofs_all_echoes(monkeypatch):
    """pairs="all" (default): one group of every readout per direction, one "pair" map, weighted mean = that map"""
    from mutools_dti.fatwater import dofs as fw

    def fake_dofs_b0(echo_times, volumes, mask, B0, spacing, method="ideal"):
        shape = volumes[0].shape
        return {"wmap": np.full(shape, 300.0), "fmap": np.full(shape, 10.0), "mask": mask,
                "b0map": np.zeros(shape), "r2star": np.full(shape, 30.0),
                "r2star_unfiltered": np.full(shape, 30.0), "ws": np.full(shape, 20.0), "resids": np.zeros(shape)}

    monkeypatch.setattr(fw, "dofs_b0", fake_dofs_b0)
    series_list = synthetic_series(readouts=(1, 2, 3, 4, 5, 6))
    water, maps = pipeline.dofs(series_list)
    assert "p100_pair1_idir01_wmap" in maps and "p100_pair2_idir01_wmap" not in maps
    # a twitch (one b-min echo) does not invalidate the direction in the b0 fit mask: 5 valid echoes left
    twitch = (np.asarray(maps["nanmask"]).sum(axis=-1) == 1) & (np.asarray(maps["p100_b0_mask"]) > 0)
    w100 = {s.name: s for s in water}["p100"]
    assert twitch.any() and not np.any(w100.invalid[..., 0][twitch] == Cause.TWITCH)
    pair = np.asarray(maps["p100_pair1_idir01_wmap"])
    mean = np.asarray(maps["p100_idir01_wmap_weighted_mean"])
    ok = np.isfinite(pair)
    assert ok.any() and np.allclose(mean[ok], pair[ok])


def test_dofs_readout_order(monkeypatch):
    """G3: echo i = i-th readout in readout order (any numbering, any row order); too few readouts: error"""
    from mutools_dti.fatwater import dofs as fw

    def fake_dofs_b0(echo_times, volumes, mask, B0, spacing, method="ideal"):
        # depends on the echo order: weighted sum of the echoes
        wmap = sum((k + 1) * np.nan_to_num(np.abs(v)) for k, v in enumerate(volumes)) / 50
        shape = volumes[0].shape
        return {"wmap": wmap, "fmap": 0.1 * wmap, "mask": mask, "b0map": np.zeros(shape),
                "r2star": np.full(shape, 30.0), "r2star_unfiltered": np.full(shape, 30.0),
                "ws": np.zeros(shape), "resids": np.zeros(shape)}

    monkeypatch.setattr(fw, "dofs_b0", fake_dofs_b0)
    ref_list = synthetic_series(readouts=(1, 2, 3, 4, 5, 6), shape=(8, 8, 2))
    # same images, readouts numbered 10..60, rows in reverse order
    new_list = []
    for s in ref_list:
        names = s.images[::-1]
        rows = {n: {**s.table[n], "readout": 10 * s.table[n]["readout"]} for n in names}
        signal = tomio.Volume(np.asarray(s.signal)[..., [s.index(n) for n in names]], **s.signal.header)
        new_list.append(DwiSeries(s.name, signal, NanoDB(rows), params=dict(s.params)))
    ref_water, ref_maps = pipeline.dofs(ref_list)
    new_water, new_maps = pipeline.dofs(new_list)
    assert set(ref_maps) == set(new_maps)
    for name in ref_maps:
        np.testing.assert_array_equal(np.asarray(new_maps[name]), np.asarray(ref_maps[name]), err_msg=name)
    for ref, new in zip(ref_water, new_water):
        np.testing.assert_array_equal(np.asarray(new.signal), np.asarray(ref.signal))
        assert [row["readout"] for row in new.table.values()] == [10] * len(new)

    with pytest.raises(ValueError, match="readouts"):
        pipeline.dofs(synthetic_series(readouts=(1, 2, 3, 4), shape=(8, 8, 2)), pairs=pipeline.DOFS_PAIRS)


def test_protocol_params_from_data(monkeypatch):
    """G1: echo times and field strength read from the data, arguments override; missing: error naming it"""
    from mutools_dti.fatwater import dofs as fw

    seen = []

    def fake_dofs_b0(echo_times, volumes, mask, B0, spacing, method="ideal"):
        seen.append((list(echo_times), B0))
        shape = volumes[0].shape
        return {"wmap": np.full(shape, 300.0), "fmap": np.full(shape, 10.0), "mask": mask,
                "b0map": np.zeros(shape), "r2star": np.full(shape, 30.0),
                "r2star_unfiltered": np.full(shape, 30.0), "ws": np.zeros(shape), "resids": np.zeros(shape)}

    monkeypatch.setattr(fw, "dofs_b0", fake_dofs_b0)
    series_list = synthetic_series(readouts=(1, 2, 3, 4, 5, 6), shape=(6, 6, 2))
    pipeline.dofs(series_list)
    assert seen[-1] == (ECHO_TIMES, 2.89)
    pipeline.dofs(series_list, echo_times=[1, 2, 3, 4, 5, 6], field_strength=3.0)
    assert seen[-1] == ([1, 2, 3, 4, 5, 6], 3.0)

    for s in series_list:
        del s.params["field_strength"]
    with pytest.raises(ValueError, match="field_strength.*re-run dti-parse"):
        pipeline.dofs(series_list)
    for s in series_list:
        for row in s.table.values():
            del row["echo_time"]
    with pytest.raises(ValueError, match="echo_time"):
        pipeline.dofs(series_list, field_strength=3.0)
    del series_list[0].params["difftime"]
    with pytest.raises(ValueError, match="difftime"):
        pipeline.protocol_param(series_list[0], "difftime")


def test_first_readout_and_rpbm_mask():
    series_list = synthetic_series(readouts=(2, 1))
    water = pipeline.first_readout(series_list)
    assert [len(s) for s in water] == [7, 7, 7]
    assert all(row["readout"] == 1 for row in water[0].table.values())
    assert np.all(np.asarray(water[0].signal) >= 0)
    # mask: same as the denoising mask of the first protocol (smallest mixing time), first readout
    _, maps, _ = pipeline.denoise(series_list, overviews=False)
    np.testing.assert_array_equal(pipeline.rpbm_mask(series_list), maps["p100_ro01_mask"])


def test_protocol_key_and_reference_group():
    series_list = synthetic_series(readouts=(2, 1), shape=(4, 4, 2))
    # mixing time only (AIM)
    assert [s.name for s in sorted(series_list, key=pipeline.protocol_key)] == ["p100", "p200", "p300"]
    series, group, position = pipeline.reference_group(series_list)
    assert series.name == "p100" and group.images[position] == "p100_ro1_idir1"
    # diffusion time first, missing values last (Bruker: SE protocol without mixing time)
    params = {"p300": {"difftime": 150.0, "mixtime": 140.0}, "p100": {"mixtime": 1.0}, "p200": {"difftime": 10.0}}
    for s in series_list:
        s.params = params[s.name]
    assert [s.name for s in sorted(series_list, key=pipeline.protocol_key)] == ["p200", "p300", "p100"]
    assert pipeline.reference_group(series_list)[0].name == "p200"


def test_denoise_invalid():
    """D24: invalid voxels left out and unchanged; background flagged per readout"""
    series = synthetic_series(readouts=(1, 2))[1]
    codes = np.zeros(series.signal.shape, np.uint8)
    codes[6, 6, 2, 3] = Cause.SATURATED  # readout 1, idir 4
    series = DwiSeries(series.name, series.signal, series.table, params=series.params, invalid=codes)
    (out,), maps, _ = pipeline.denoise([series], overviews=False)
    out_codes = np.asarray(out.invalid)
    assert out_codes[6, 6, 2, 3] == Cause.SATURATED
    # saturated voxel: left out of readout 1 (all its images keep their values), denoised in readout 2
    np.testing.assert_array_equal(np.asarray(out.signal)[6, 6, 2, :7], np.asarray(series.signal)[6, 6, 2, :7])
    assert not np.array_equal(np.asarray(out.signal)[6, 6, 2, 7:], np.asarray(series.signal)[6, 6, 2, 7:])
    for ro, images in ((1, slice(0, 7)), (2, slice(7, 14))):
        background = ~(np.asarray(maps[f"p100_ro{ro:02d}_mask"]) > 0)
        assert background.any()
        sub = out_codes[..., images]
        assert np.all(sub[background] != 0) and np.all(sub[~background] != Cause.BACKGROUND)
    assert not np.asarray(series.invalid)[background].any()  # input unchanged
