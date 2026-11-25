import numpy as np
import pytest

from mutools_dti import pipeline
from mutools_dti.readers import bruker as reader
from mutools_dti.toolbox import handlers

SHAPE = (6, 5, 3)  # x, y, slices
D_TRUE = np.diag([1.0e-3, 1.4e-3, 2.0e-3])  # mm²/s
S0 = 1000.0


# synthetic ParaVision study (JCAMP-DX text as ParaVision writes it)

def jcamp(value):
    if isinstance(value, str):
        return value
    elif isinstance(value, (int, float)):
        return str(value)
    elif isinstance(value, list):  # structs or strings
        if isinstance(value[0], tuple):
            return f"( {len(value)} )\n" + " ".join("(" + ", ".join(map(str, v)) + ")" for v in value)
        return f"( {len(value)}, 65 )\n" + " ".join(f"<{v}>" for v in value)
    array = np.asarray(value)
    return f"( {', '.join(map(str, array.shape))} )\n" + " ".join(map(str, array.ravel()))


def write_params(path, params):
    lines = ["##TITLE=Parameter List"] + [f"##${k}={jcamp(v)}" for k, v in params.items()] + ["##END="]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def bmatrices(bvals, ndir, na0, b_imaging=5.0):
    """effective b-matrices: A0 (imaging term only), then per direction each b-value"""
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(ndir, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    imaging = b_imaging * np.diag([0.2, 0.3, 0.5])
    mats = [imaging] * na0 + [imaging + b * np.outer(d, d) for d in dirs for b in bvals]
    return np.array(mats)


def make_dti_scan(root, number, mode, sep, *, bvals=(500, 1000), ndir=6, na0=2, tm=None, image=True, bf1=None):
    scan = root / str(number)
    name = f"DtiEpi_{mode}_{number}"
    acqp = {"ACQ_scan_name": f"( 64 )\n<{name} (E{number})>", "ACQ_method": "( 40 )\n<Bruker:DtiEpi>"}
    if bf1 is not None:
        acqp["BF1"] = bf1
    write_params(scan / "acqp", acqp)
    bmats = bmatrices(bvals, ndir, na0)
    nexp = len(bmats)
    method = {
        "PVM_DiffPrepMode": mode,
        "PVM_DwGradSep": np.array([sep]),
        "PVM_DwGradDur": np.array([3.0]),
        "PVM_DwNDiffDir": ndir,
        "PVM_DwNDiffExp": nexp,
        "PVM_DwAoImages": na0,
        "PVM_DwBvalEach": np.array(bvals),
        "PVM_DwBMat": bmats * np.array([1, 1, -1])[:, None] * np.array([1, 1, -1]),  # gradient frame: z mirrored
    }
    if tm is not None:
        method["PVM_DwTm"] = tm
    write_params(scan / "method", method)
    if not image:
        return scan, bmats

    # signal: S0 exp(-b:D), stored as int16 with slope 0.1
    signal = S0 * np.exp(-np.einsum("nij,ij->n", bmats, D_TRUE))
    stored = np.round(np.broadcast_to(signal, SHAPE + (nexp,)) / 0.1).astype("<i2")  # x, y, slice, exp
    pdata = scan / "pdata" / "1"
    pdata.mkdir(parents=True)
    stored.ravel(order="F").tofile(pdata / "2dseq")  # frames: slice fastest, then diffusion
    nslices = SHAPE[2]
    write_params(pdata / "visu_pars", {
        "VisuCoreFrameCount": nslices * nexp,
        "VisuCoreDim": 2,
        "VisuCoreSize": np.array(SHAPE[:2]),
        "VisuCoreDimDesc": np.array(["spatial", "spatial"]),
        "VisuCoreExtent": np.array([3.0, 2.5]),
        "VisuCoreFrameThickness": np.array([1.0]),
        "VisuCoreOrientation": np.array([[1, 0, 0, 0, 1, 0, 0, 0, 1]] * nslices),
        "VisuCorePosition": np.array([[-1.5, -1.25, z] for z in range(nslices)], dtype=float),
        "VisuCoreDataSlope": np.full(nslices * nexp, 0.1),
        "VisuCoreDataOffs": np.zeros(nslices * nexp),
        "VisuCoreWordType": "_16BIT_SGN_INT",
        "VisuCoreByteOrder": "littleEndian",
        "VisuFGOrderDescDim": 2,
        "VisuFGOrderDesc": [(nslices, "<FG_SLICE>", "<>", 0, 2), (nexp, "<FG_DIFFUSION>", "<diffusion>", 2, 2)],
        "VisuGroupDepVals": [("<VisuCoreOrientation>", 0), ("<VisuCorePosition>", 0),
                             ("<VisuFGElemComment>", 0), ("<VisuAcqDiffusionBMatrix>", 0)],
        "VisuFGElemComment": [f"exp {i}" for i in range(nexp)],
        "VisuAcqDiffusionBMatrix": bmats.reshape(nexp, 9),
    })
    return scan, bmats


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "study"
    make_dti_scan(root, 23, "StimulatedEcho", 40.0, tm=29.2, bf1=300.327807782089)
    make_dti_scan(root, 21, "SpinEcho", 10.5)
    make_dti_scan(root, 24, "StimulatedEcho", 40.0, tm=27.3, bvals=(0,), ndir=1)  # spoiler test: b = 0
    make_dti_scan(root, 25, "SpinEcho", 10.5, image=False)  # no reconstruction
    write_params(root / "2" / "acqp", {"ACQ_scan_name": "( 64 )\n<Localizer (E2)>", "ACQ_method": "( 40 )\n<Bruker:FLASH>"})
    write_params(root / "2" / "method", {"PVM_EchoTime": 3.0})
    return root


def test_select_scans(study):
    assert [s["number"] for s in reader.select_scans(study)] == [21, 23]
    assert [s["number"] for s in reader.select_scans(study, scans=[23])] == [23]
    assert [s["number"] for s in reader.select_scans(study, match="Spin")] == [21]
    assert [s["number"] for s in reader.select_scans(study, match="suffix:_23")] == [23]
    assert [s["number"] for s in reader.select_scans(study, match="prefix:DtiEpi_Stim")] == [23]
    with pytest.raises(ValueError, match="not a diffusion scan"):
        reader.select_scans(study, scans=[2])
    with pytest.raises(ValueError, match="not a diffusion scan"):
        reader.select_scans(study, scans=[24])
    with pytest.raises(ValueError, match="no reconstructed image"):
        reader.select_scans(study, scans=[25])
    with pytest.raises(ValueError, match="not found"):
        reader.select_scans(study, scans=[99])
    with pytest.raises(ValueError, match="No diffusion scan left"):
        reader.select_scans(study, match="nothing")


def test_read(study):
    series_list = reader.read(reader.select_scans(study))
    assert [s.name for s in series_list] == ["dwi_se_scan21", "dwi_ste_scan23"]
    se, ste = series_list
    assert se.params == {"type": "SE", "difftime": 10.5, "graddur": 3.0, "scan": 21}
    field = ste.params.pop("field_strength")  # BF1 / gamma (no BF1 in the SE scan's acqp)
    assert field == pytest.approx(7.0537, abs=1e-4)
    assert ste.params == {"type": "STE", "difftime": 40.0, "graddur": 3.0, "scan": 23, "mixtime": 29.2}

    assert ste.signal.shape == SHAPE + (14,)
    assert ste.signal.spacing == (0.5, 0.5, 1.0)
    assert ste.signal.origin == (-1.5, -1.25, 0.0)
    assert ste.images[0] == "dwi_ste_scan23_idir01" and ste.images[-1] == "dwi_ste_scan23_idir14"

    bmats = bmatrices((500, 1000), 6, 2)
    rows = list(ste.table.values())
    assert [r["idir"] for r in rows] == list(range(1, 15))
    assert {r["readout"] for r in rows} == {1}
    # visu b-matrices (subject frame), Siemens order [xx, xy, xz, yy, yz, zz]
    b = bmats[5]
    assert np.allclose(rows[5]["bmatrix"], [b[0, 0], b[0, 1], b[0, 2], b[1, 1], b[1, 2], b[2, 2]])
    assert np.allclose([r["bvalue"] for r in rows], np.trace(bmats, axis1=1, axis2=2))
    assert [r["bvalue_nominal"] for r in rows] == [0, 0] + [500, 1000] * 6
    assert rows[0]["bvalue"] == pytest.approx(5.0)  # A0: imaging term
    assert rows[3]["bruker"]["frame"] == "exp 3"
    assert rows[3]["mixtime"] == 29.2 and "mixtime" not in se.table[se.images[0]]
    assert se.bmin() == 0

    # signal values
    expected = S0 * np.exp(-np.einsum("nij,ij->n", bmats, D_TRUE))
    assert np.allclose(ste.signal[2, 3, 1], expected, atol=0.05)


def test_handler_roundtrip_and_tensor(study, tmp_path):
    series_list = reader.read(reader.select_scans(study))
    (tmp_path / "dti_parsed").mkdir()
    handlers.default_handler.save(None, tmp_path / "dti_parsed", handlers.series_to_data(series_list))
    loaded, _ = handlers.data_to_series(handlers.default_handler.load(None, tmp_path / "dti_parsed"))
    assert [s.name for s in loaded] == [s.name for s in series_list]
    assert loaded[1].params["mixtime"] == 29.2 and loaded[1].params["type"] == "STE"
    assert np.allclose(loaded[1].signal, series_list[1].signal)

    # tensor fit with the effective b-matrices recovers the tensor (b-matrix order and units consistent)
    maps = pipeline.fit_tensor(pipeline.first_readout(loaded))
    md = np.trace(D_TRUE) / 3 * 1e3  # maps in µm²/ms
    assert np.allclose(maps["dwi_ste_scan23_MD"], md, rtol=1e-3)
    assert np.allclose(maps["dwi_se_scan21_FA"], maps["dwi_ste_scan23_FA"], rtol=1e-3)
