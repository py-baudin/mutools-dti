import itertools

import numpy as np
import pytest
import tomio

from mutools_dti import bmatrix, pipeline, rpbm
from mutools_dti.catalog import NanoDB
from mutools_dti.series import DwiSeries

DIRS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
MIXTIMES = [300, 100, 200]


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
                    "idir": idir,
                    "bvalue": float(bmat[:3].sum()),
                    "bmatrix": list(bmatrix.rows_to_siemens(bmat)),
                }
        signal = tomio.Volume(np.stack(images, axis=-1), spacing=(2.0, 2.0, 5.0))
        series_list.append(DwiSeries(f"p{tm}", signal, NanoDB(rows), params={"type": "STE", "mixtime": tm}))
    return series_list


@pytest.mark.parametrize("denoise, dofs", list(itertools.product([True, False], repeat=2)))
def test_run_switches(denoise, dofs):
    series_list = synthetic_series()
    dic = rpbm.make_dictionary([116.3, 216.3, 316.3], np.random.RandomState(0), gridsize=10, ndict=3)
    out = pipeline.run(
        series_list, denoise=denoise, dofs=dofs, rpbm=True, rpbm_params={"dictionary": dic, "seed": 0}
    )
    # single readout: DOFS always skipped
    assert set(out) == {"tensor", "rpbm"} | ({"denoise"} if denoise else set())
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
    assert set(out) == {"tensor"}
    with pytest.raises(NotImplementedError):
        pipeline.run(series_list, register=True)
    with pytest.raises(ValueError):
        pipeline.run(series_list, tensor=False, rpbm=True)


def test_first_readout_and_rpbm_mask():
    series_list = synthetic_series(readouts=(2, 1))
    water = pipeline.first_readout(series_list)
    assert [len(s) for s in water] == [7, 7, 7]
    assert all(row["readout"] == 1 for row in water[0].table.values())
    assert np.all(np.asarray(water[0].signal) >= 0)
    # mask: same as the denoising mask of the first protocol (smallest mixing time), first readout
    _, maps, _ = pipeline.denoise(series_list, overviews=False)
    np.testing.assert_array_equal(pipeline.rpbm_mask(series_list), maps["p100_ro01_mask"])
