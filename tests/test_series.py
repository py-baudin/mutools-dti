import numpy as np
import pytest
import tomio
import yaml

from mutools_dti.series import DwiSeries


def make_series(satmask=True):
    # 2 readouts x 3 images, rows deliberately not sorted by readout
    rows = [
        ("img_a", {"readout": 2, "bvalue": 400, "idir": 2}),
        ("img_b", {"readout": 1, "bvalue": 27, "idir": 1}),
        ("img_c", {"readout": 1, "bvalue": 400, "idir": 2}),
        ("img_d", {"readout": 2, "bvalue": 27, "idir": 1}),
        ("img_e", {"readout": 1, "bvalue": 400, "idir": 3}),
        ("img_f", {"readout": 2, "bvalue": 400, "idir": 3}),
    ]
    n = len(rows)
    # image i holds the value i (+ i*1j) everywhere
    signal = np.ones((3, 4, 2, n)) * (np.arange(n) * (1 + 1j))
    signal = tomio.Volume(signal, spacing=(2, 2, 9), origin=(1, 2, 3))
    mask = None
    if satmask:
        mask = np.zeros((3, 4, 2, n), bool)
        mask[0, 0, 0, 3] = True
    return DwiSeries("proto", signal, dict(rows), params={"mixtime": 100}, satmask=mask)


def test_series_basic():
    series = make_series()
    assert len(series) == 6
    assert series.images == ["img_a", "img_b", "img_c", "img_d", "img_e", "img_f"]
    img = series.image("img_c")
    assert isinstance(img, tomio.Volume) and img.shape == (3, 4, 2)
    assert np.all(img == 2 + 2j)
    assert img.spacing == (2, 2, 9)
    assert np.all(series.image(4) == 4 + 4j)
    assert series.satmask.dtype == bool


def test_series_checks():
    series = make_series()
    with pytest.raises(ValueError):
        DwiSeries("x", series.signal[..., :5], series.table)
    with pytest.raises(ValueError):
        DwiSeries("x", series.signal, series.table, satmask=series.satmask[..., :5])
    with pytest.raises(ValueError):
        DwiSeries("x", series.signal[..., 0], {"a": {}})


def test_series_select():
    series = make_series()
    sub = series.select(series.table.readout == 1)
    assert sub.images == ["img_b", "img_c", "img_e"]  # order kept
    assert [complex(sub.signal[0, 0, 0, i]) for i in range(3)] == [1 + 1j, 2 + 2j, 4 + 4j]
    assert sub.signal.spacing == (2, 2, 9)  # geometry kept
    assert sub.params == {"mixtime": 100} and sub.name == "proto"
    assert not sub.satmask.any()

    sub = series.select(series.table.readout == 2, series.table.bvalue == 27)
    assert sub.images == ["img_d"]
    assert sub.satmask[0, 0, 0, 0]

    empty = series.select(series.table.readout == 3)
    assert len(empty) == 0 and empty.signal.shape == (3, 4, 2, 0)


def test_series_take():
    series = make_series()
    sub = series.take([3, 0])
    assert sub.images == ["img_d", "img_a"]
    assert complex(sub.signal[0, 0, 0, 0]) == 3 + 3j


def test_series_groupby_bmin():
    series = make_series()
    groups = dict(series.groupby("readout"))
    assert list(groups) == [1, 2]
    assert groups[1].images == ["img_b", "img_c", "img_e"]
    assert groups[2].images == ["img_a", "img_d", "img_f"]
    assert groups[2].bmin() == 1
    assert series.bmin() == 1  # first of the smallest b-values

    groups = dict(series.groupby("readout", "idir"))
    assert list(groups)[:2] == [(1, 1), (1, 2)]
    assert groups[2, 3].images == ["img_f"]


def test_series_with_signal():
    series = make_series()
    new = series.with_signal(np.abs(series.signal))
    assert new.images == series.images and new.signal.dtype == float
    assert series.signal.dtype == complex  # original unchanged


def test_series_dict_roundtrip():
    series = make_series()
    dct = yaml.safe_load(yaml.safe_dump(series.to_dict()))
    new = DwiSeries.from_dict(dct, series.signal, series.satmask)
    assert new.name == series.name and new.params == series.params
    assert list(new.table) == list(series.table)
    assert new.table == series.table
    assert np.array_equal(new.signal, series.signal)
