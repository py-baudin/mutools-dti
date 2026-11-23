import numpy as np
import tomio
import yaml

from mutools_dti.series import DwiSeries
from mutools_dti.toolbox import handlers

GEOM = dict(spacing=(2.0, 2.0, 9.0), origin=(1.0, 2.0, 3.0))


def make_series(name, mixtime, n=3, shape=(4, 5, 2)):
    rng = np.random.default_rng(mixtime)
    signal = rng.random(shape + (n,)) + 1j * rng.random(shape + (n,))
    signal[0, 0, 0, 1] = np.nan  # NaN in a complex volume: comes back as -1 (PARITY, old reader)
    signal[0, 1, 0, 1] = -1 - 1.2246468e-16j  # magnitude 1, phase pi: real part exactly -1, kept
    satmask = np.zeros(shape + (n,), bool)
    satmask[1, 1, 1, 0] = True  # only image 0 has saturated voxels
    # opaque image names (D23): nothing is parsed from them
    table = {
        f"{name}_img{i}": {"idir": i + 1, "bvalue": 27.0 if i == 0 else 400.0, "bmatrix": [1.0, 0, 0, 1, 0, 1]}
        for i in range(n)
    }
    table[f"{name}_img0"]["satmask"] = f"mask_of_{name}_0"
    table[f"{name}_img2"]["satmask"] = f"mask_of_{name}_2"  # empty mask: not written
    return DwiSeries(
        name, tomio.Volume(signal, **GEOM), table, params={"mixtime": mixtime, "type": "STE"}, satmask=satmask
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
    data["labels"] = {"labels": tomio.labelfile.Labels({1: "muscle", 2: "fat"})}

    loaded = roundtrip(tmp_path, data)

    # files: 6 images, 2 non-empty masks, 2 maps, metadata, labels
    files = sorted(p.name for p in tmp_path.iterdir())
    assert "mask_of_protoA_0.mha" in files and "mask_of_protoA_2.mha" not in files
    assert len([f for f in files if f.endswith(".mha")]) == 10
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
        assert not np.isnan(new.signal).any()
        assert new.signal[0, 0, 0, 1] == -1
        assert new.signal[0, 1, 0, 1] == ref.signal[0, 1, 0, 1]
        finite = ~np.isnan(ref.signal)
        assert np.array_equal(new.signal[finite], ref.signal[finite])
        assert np.array_equal(new.satmask, ref.satmask)
        assert new.signal.spacing == GEOM["spacing"] and new.signal.origin == GEOM["origin"]

    assert sorted(others) == ["protoA_map", "protoA_mask"]
    assert others["protoA_mask"].dtype.kind in "biu"
    assert np.array_equal(np.asarray(others["protoA_mask"]) > 0, mask)
    assert np.isnan(others["protoA_map"][0, 1, 0]) and others["protoA_map"][0, 0, 0] == 1

    labels = loaded["labels"]["labels"]
    assert labels[1] == "muscle" and labels[2] == "fat"


def test_handler_no_satmask(tmp_path):
    s1 = make_series("protoA", 100)
    loaded = roundtrip(tmp_path, handlers.series_to_data([s1], satmask=False))
    assert not list(tmp_path.glob("mask_of*"))
    (series,), others = handlers.data_to_series(loaded)
    assert series.satmask is None and not others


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
