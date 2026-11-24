import numpy as np
import tomio
import yaml

from mutools_dti import invalid as iv
from mutools_dti.series import DwiSeries
from mutools_dti.toolbox import handlers

GEOM = dict(spacing=(2.0, 2.0, 9.0), origin=(1.0, 2.0, 3.0))


def make_series(name, mixtime, n=3, shape=(4, 5, 2)):
    rng = np.random.default_rng(mixtime)
    signal = rng.random(shape + (n,)) + 1j * rng.random(shape + (n,))
    signal[0, 0, 0, 1] = np.nan  # NaN kept (format 2)
    signal[0, 1, 0, 1] = -1 - 1.2246468e-16j  # magnitude 1, phase pi: real part exactly -1, kept
    codes = np.zeros(shape + (n,), np.uint8)
    codes[1, 1, 1, 0] = iv.Cause.SATURATED
    codes[0, 0, 0, :] = iv.Cause.BACKGROUND
    # opaque image names (D23): nothing is parsed from them
    table = {
        f"{name}_img{i}": {"idir": i + 1, "bvalue": 27.0 if i == 0 else 400.0, "bmatrix": [1.0, 0, 0, 1, 0, 1]}
        for i in range(n)
    }
    return DwiSeries(
        name, tomio.Volume(signal, **GEOM), table, params={"mixtime": mixtime, "type": "STE"}, invalid=codes
    )


def roundtrip(tmp_path, data):
    handlers.default_handler.save(None, tmp_path, data)
    return handlers.default_handler.load(None, tmp_path)


def test_handler_roundtrip(tmp_path):
    s1, s2 = make_series("protoA", 100), make_series("protoB", 200)
    mask = tomio.Volume(np.zeros((4, 5, 2), bool), **GEOM)
    mask[2, 2, 1] = True
    fmap = tomio.Volume(np.ones((4, 5, 2)), **GEOM)
    fmap[0, 1, 0] = np.nan
    data = handlers.series_to_data([s1, s2], {"protoA_mask": mask, "protoA_map": fmap})
    data["labels"]["labels"] = tomio.labelfile.Labels({1: "muscle", 2: "fat"})

    loaded = roundtrip(tmp_path, data)

    # files: per protocol 4d images and 4d codes, 2 maps, metadata, format marker, 2 label files
    files = sorted(p.name for p in tmp_path.iterdir())
    assert sorted(f for f in files if f.endswith(".mha")) == [
        "protoA.mha", "protoA_invalid.mha", "protoA_map.mha", "protoA_mask.mha", "protoB.mha", "protoB_invalid.mha"
    ]
    assert {"labels_invalid.txt", "format.yml", "metadata.yml"} <= set(files)
    assert tomio.read_volume(tmp_path / "protoA.mha", as_complex=True).shape == (4, 5, 2, 3)
    meta = yaml.safe_load((tmp_path / "metadata.yml").read_text())
    assert list(meta) == list(s1.table) + list(s2.table)  # order kept on disk
    assert meta["protoB_img1"]["protocol"] == "protoB" and meta["protoB_img1"]["mixtime"] == 200

    series, others = handlers.data_to_series(loaded)
    assert [s.name for s in series] == ["protoA", "protoB"]
    for new, ref in zip(series, [s1, s2]):
        assert new.images == ref.images
        # params are stored in every row
        assert new.table == {name: {**ref.params, **row} for name, row in ref.table.items()}
        assert new.params["mixtime"] == ref.params["mixtime"] and new.params["type"] == "STE"
        assert new.signal.dtype == complex
        assert np.array_equal(new.signal, ref.signal, equal_nan=True)  # NaN kept, -1 kept
        assert new.invalid.dtype == np.uint8 and np.array_equal(new.invalid, ref.invalid)
        assert new.signal.spacing == GEOM["spacing"] and new.signal.origin == GEOM["origin"]

    assert sorted(others) == ["protoA_map", "protoA_mask"]
    assert others["protoA_mask"].dtype.kind in "biu"
    assert np.array_equal(np.asarray(others["protoA_mask"]) > 0, mask)
    assert np.isnan(others["protoA_map"][0, 1, 0]) and others["protoA_map"][0, 0, 0] == 1

    labels = loaded["labels"]["labels"]
    assert labels[1] == "muscle" and labels[2] == "fat"
    assert loaded["labels"]["labels_invalid"][int(iv.Cause.SATURATED)] == "saturated"


def test_handler_old_satmask(tmp_path):
    # old outputs: per-image saturation masks named by the rows' `satmask` fields -> code `saturated`
    s1 = make_series("protoA", 100)
    data = handlers.series_to_data([s1])
    del data["volumes"]["protoA_invalid"]
    mask = np.zeros((4, 5, 2), bool)
    mask[2, 3, 1] = True
    data["volumes"]["old_mask"] = tomio.Volume(mask, **GEOM)
    data["info"]["metadata"]["protoA_img1"]["satmask"] = "old_mask"
    (series,), others = handlers.data_to_series(roundtrip(tmp_path, data))
    assert not others
    assert series.invalid[2, 3, 1, 1] == iv.Cause.SATURATED and np.count_nonzero(series.invalid) == 1
    assert "satmask" not in handlers.series_to_data([series])["info"]["metadata"]["protoA_img1"]


def test_handler_no_codes(tmp_path):
    s1 = make_series("protoA", 100)
    data = handlers.series_to_data([s1])
    del data["volumes"]["protoA_invalid"]
    (series,), others = handlers.data_to_series(roundtrip(tmp_path, data))
    assert not series.invalid.any() and not others


def test_handler_missing_images(tmp_path):
    # rows without image files (outputs that store derived maps only) are skipped
    s1 = make_series("protoA", 100)
    data = handlers.series_to_data([s1])
    data["volumes"] = {"protoA_map": tomio.Volume(np.ones((4, 5, 2)))}
    series, others = handlers.data_to_series(roundtrip(tmp_path, data))
    assert series == [] and list(others) == ["protoA_map"]


def test_legacy_aim_fields():
    rows = {
        "dwi_ste_tm100_ro01_idir01": {"mixtime": 100, "dicom saturated voxels": 3},
        "dwi_ste_tm100_ro01_idir02": {"mixtime": 100, "dicom saturated voxels": 0},
    }
    new = handlers.legacy_aim_fields(rows)
    assert new["dwi_ste_tm100_ro01_idir01"]["protocol"] == "dwi_ste_tm100"
    assert new["dwi_ste_tm100_ro01_idir01"]["satmask"] == "saturation_mask_tm100_ro01_idir01"
    assert "satmask" not in new["dwi_ste_tm100_ro01_idir02"]
    assert "protocol" not in rows["dwi_ste_tm100_ro01_idir01"]  # input unchanged


def test_handler_old_layout(tmp_path):
    # old outputs: one volume per image (row key), NaN written as -1, no format.yml
    signal = np.arange(24, dtype=float).reshape(2, 3, 4) + 1
    meta = {"old_ro01_idir01": {"mixtime": 100, "protocol": "p100"}, "old_ro01_idir02": {"mixtime": 100, "protocol": "p100"}}
    tomio.write_volume(tmp_path / "old_ro01_idir01.mha", tomio.Volume(signal, **GEOM))
    signal2 = signal.copy()
    signal2[0, 0, 0] = -1  # old NaN code
    tomio.write_volume(tmp_path / "old_ro01_idir02.mha", tomio.Volume(signal2, **GEOM))
    (tmp_path / "metadata.yml").write_text(yaml.safe_dump(meta))
    assert handlers.is_old_layout(tmp_path)
    (series,), others = handlers.data_to_series(handlers.default_handler.load(None, tmp_path))
    assert series.name == "p100" and series.images == list(meta) and series.signal.shape == (2, 3, 4, 2)
    assert np.isnan(series.signal[0, 0, 0, 1]) and series.signal[0, 0, 0, 0] == 1 and not others
