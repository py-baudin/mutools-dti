"""Bruker ParaVision DTI (DtiEpi-like methods, `tomio.bruker`): one DwiSeries per scan.

Images: the `FG_DIFFUSION` frames of `pdata/1/2dseq` (magnitude, single readout), in ParaVision order
(`idir` = position in the frame group, A0 images first). Protocol from the scan's `method`:
    type:     "SE" (`PVM_DiffPrepMode` SpinEcho) or "STE" (StimulatedEcho)
    difftime: Δ = `PVM_DwGradSep` (ms); graddur: δ = `PVM_DwGradDur` (ms); mixtime: `PVM_DwTm` (ms, STE only)
    field_strength: `BF1` (acqp, MHz) / `GAMMA` (T), when present
b-matrices: `VisuAcqDiffusionBMatrix` (visu_pars, = `PVM_DwBMatPat` of the method), effective b-matrices in
the subject frame of the image geometry (LPS, as the Siemens `[Bmatrix]`); `PVM_DwBMat` is in the gradient
frame. Stored in Siemens order [xx, xy, xz, yy, yz, zz], s/mm². `bvalue` = trace (= `PVM_DwEffBval`: the A0
images have b > 0 from the imaging gradients), `bvalue_nominal` = protocol b-value (0 for the A0 images).
"""

import logging

import numpy as np
import tomio
from tomio import bruker

from .. import bmatrix as bm
from ..catalog import Formatter
from ..series import DwiSeries

LOGGER = logging.getLogger(__name__)

PROTOCOL_NAME = Formatter("dwi_{type}_scan{scan:02d}")
IMAGE_NAME = Formatter("dwi_{type}_scan{scan:02d}_idir{idir:02d}")
TYPES = {"SpinEcho": "SE", "StimulatedEcho": "STE"}
GAMMA = 42.577478  # MHz/T, proton gyromagnetic ratio / 2 pi


def is_dwi(method):
    """diffusion scan: b-matrices and at least one nominal b-value > 0"""
    return "PVM_DwBMat" in method and np.max(np.atleast_1d(method.get("PVM_DwBvalEach", 0))) > 0


def match_name(name, match):
    """`match`: substring of `name`, or `prefix:...` / `suffix:...` (as dicom_filter)"""
    if match.startswith("prefix:"):
        return name.startswith(match[7:])
    elif match.startswith("suffix:"):
        return name.endswith(match[7:])
    return match in name


def select_scans(study, scans=None, match=None):
    """scans of a ParaVision study (tomio.bruker.list_scans items) to parse

    scans: scan numbers (E<n>), each must be a diffusion scan with an image;
    match: filter on the scan name (`match_name`);
    default: every diffusion scan with an image.
    """
    available = bruker.list_scans(study)
    if not available:
        raise ValueError(f"No ParaVision scan found in: {study}")
    if scans:
        numbers = {scan["number"]: scan for scan in available}
        missing = sorted(set(scans) - set(numbers))
        if missing:
            raise ValueError(f"Scan(s) not found: {missing}")
        selected = [numbers[n] for n in sorted(set(scans))]
    else:
        selected = available
    if match is not None:
        selected = [scan for scan in selected if match_name(scan["name"], match)]

    dwi = []
    for scan in selected:
        is_diffusion = (scan["path"] / "method").is_file() and is_dwi(bruker.read_params(scan["path"] / "method"))
        if is_diffusion and scan["recos"]:
            dwi.append(scan)
        elif scans:
            reason = "no reconstructed image" if is_diffusion else "not a diffusion scan"
            raise ValueError(f"Scan {scan['number']} ({scan['name']}): {reason}")
    if not dwi:
        raise ValueError("No diffusion scan left after selection")
    return dwi


def read(scans):
    """list of DwiSeries (one per scan, sorted by type, diffusion time and scan number)"""
    series_list = [read_scan(scan) for scan in scans]
    return sorted(series_list, key=lambda s: (s.params["type"], s.params["difftime"], s.params["scan"]))


def read_scan(scan):
    """DwiSeries of one scan (a `tomio.bruker.list_scans` item)"""
    path = scan["path"]
    method = bruker.read_params(path / "method")
    mode = method["PVM_DiffPrepMode"]
    if mode not in TYPES:
        raise ValueError(f"Scan {scan['number']}: unsupported diffusion preparation {mode}")
    kind = TYPES[mode]
    LOGGER.info("Parsing %s data: scan %d (%s)", kind, scan["number"], scan["name"])

    signal = bruker.read(path)
    pdata = bruker.get_pdata(path)
    visu = bruker.read_params(pdata / "visu_pars")
    groups = bruker.frame_groups(visu)
    extra = [g for g in groups if "VisuCorePosition" not in g.params]
    if signal.ndim != 4 or len(extra) != 1 or extra[0].name != "FG_DIFFUSION":
        raise ValueError(f"Scan {scan['number']}: expected frames slices x FG_DIFFUSION, got {[g.name for g in groups]}")
    group = extra[0]
    nexp = int(method["PVM_DwNDiffExp"])
    if group.size != nexp:
        raise ValueError(f"Scan {scan['number']}: {group.size} diffusion frames for PVM_DwNDiffExp={nexp}")

    bmats = np.asarray(group.params["VisuAcqDiffusionBMatrix"], dtype=float).reshape(nexp, 3, 3)
    nominal = nominal_bvalues(method)
    comments = group.params.get("VisuFGElemComment", [""] * nexp)
    params = {
        "type": kind,
        "difftime": float(np.atleast_1d(method["PVM_DwGradSep"])[0]),
        "graddur": float(np.atleast_1d(method["PVM_DwGradDur"])[0]),
        "scan": scan["number"],
    }
    if kind == "STE":
        params["mixtime"] = float(method["PVM_DwTm"])
    acqp = bruker.read_params(path / "acqp") if (path / "acqp").is_file() else {}
    if "BF1" in acqp:
        params["field_strength"] = float(np.atleast_1d(acqp["BF1"])[0]) / GAMMA

    table = {}
    for i in range(nexp):
        idir = i + 1
        bmat = bmats[i]
        bmatrix = [float(bmat[r, c]) for r, c in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]]
        _, bvec = bm.inv_bmatrix(bmatrix)
        row = dict(params)
        row.update({
            "readout": 1,
            "idir": idir,
            "bmatrix": bmatrix,
            "bvalue": float(np.trace(bmat)),
            "bvalue_nominal": float(nominal[i]),
            "diffusion_direction": [float(v) for v in bvec],
            "bruker": {"scan_name": scan["name"], "frame": comments[i], "method": scan["method"]},
        })
        table[IMAGE_NAME(type=kind.lower(), scan=scan["number"], idir=idir)] = row

    signal = tomio.Volume(np.asarray(signal), **signal.header)
    name = PROTOCOL_NAME(type=kind.lower(), scan=scan["number"])
    return DwiSeries(name, signal, table, params=params)


def nominal_bvalues(method):
    """protocol b-value of each diffusion experiment: A0 images (0), then per direction each b-value"""
    bvals = [float(b) for b in np.atleast_1d(method["PVM_DwBvalEach"])]
    ndir = int(method["PVM_DwNDiffDir"])
    nominal = [0.0] * int(method.get("PVM_DwAoImages", 0)) + bvals * ndir
    if len(nominal) != int(method["PVM_DwNDiffExp"]):
        raise ValueError(f"Cannot assign the nominal b-values {bvals} x {ndir} directions to PVM_DwNDiffExp experiments")
    return nominal
