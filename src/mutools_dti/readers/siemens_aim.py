"""Siemens AIM STE DWI (DICOM, dicomstack 2): magnitude x phase series, saturation masks.

One DwiSeries per mixing time (series description `aim_ep2d_diff_TM<mixtime>`), images
`dwi_ste_tm<mixtime>_ro<readout>_idir<idir>`, rows sorted by (readout, idir). Saturated voxels: cause code
`saturated` in `DwiSeries.invalid`.
Protocol params: type, mixtime (ms), difftime = mixtime + `DIFFTIME_OFFSET` (ms), field_strength =
`ImagingFrequency` / `GAMMA` (T). Row field `echo_time`: echo time of the readout for the fat/water model
(`ECHO_TIMES`, ms; not in the standard DICOM tags).
"""

import logging
import re

import numpy as np
import tomio
from dicomstack import DICOM

from .. import bmatrix as bm
from .. import invalid as iv
from ..catalog import Formatter
from ..series import DwiSeries

LOGGER = logging.getLogger(__name__)

PREFIX = "aim_ep2d_diff_TM"
PROTOCOL_NAME = Formatter("dwi_ste_tm{mixtime}")
IMAGE_NAME = Formatter("dwi_ste_tm{mixtime}_ro{readout:02d}_idir{idir:02d}")
SATURATION = 4094.5  # magnitude values above: saturated (12-bit data)
PHASE_RANGE = 4096.0  # rescaled phase values in [-4096, 4096] <-> [-pi, pi]
GAMMA = 42.577478  # MHz/T, proton gyromagnetic ratio / 2 pi
ECHO_TIMES = [1.11, 3.33, 5.55, 7.76, 9.98, 12.19]  # ms, readouts 1..6 (AIM protocol)
DIFFTIME_OFFSET = 16.3  # ms, diffusion time = mixing time + offset (AIM protocol)


def is_aim(stack):
    return any(descr.startswith(PREFIX) for descr in stack.unique("SeriesDescription"))


def read(stack):
    """list of DwiSeries, one per mixing time (sorted)"""
    stack = stack(DICOM.SeriesDescription.startswith(PREFIX))
    series_list = []
    for descr in stack.unique("SeriesDescription"):
        LOGGER.info("Parsing STE data: %s", descr)
        mixtime = int(re.match(r"\w+_ep2d_diff_TM(\d+).*$", descr).group(1))
        series_list.append(read_protocol(stack(DICOM.SeriesDescription == descr), descr, mixtime))
    return sorted(series_list, key=lambda s: s.params["mixtime"])


def read_protocol(stack, descr, mixtime):
    series_numbers = stack.unique("SeriesNumber")
    ndir = len(stack.unique("[DiffusionGradientDirection]"))

    images = []
    for seq in stack.unique("SequenceName"):
        scan = int(re.search(r"#(\d+)", seq).group(1))
        readout = (scan - 1) // ndir + 1
        idir = scan % ndir if scan % ndir != 0 else ndir
        if readout > len(ECHO_TIMES):
            raise ValueError(f"{descr}: readout {readout}, echo times known for {len(ECHO_TIMES)} readouts")

        # product of the series (magnitude x phase), as the old code
        volume = 1
        for number in series_numbers:
            sub = stack((DICOM.SeriesNumber == number) & (DICOM.SequenceName == seq))
            part = sub.as_volume()
            if sub.has_field("RescaleSlope"):
                # phase
                part = np.exp(1j * np.pi * part / PHASE_RANGE)
            volume = volume * part

        bmatrix = list(sub.single("[Bmatrix]"))  # Siemens order (D23: kept until Phase 8)
        bvalue, bvec = bm.inv_bmatrix(bmatrix)
        satmask = np.abs(np.asarray(volume)) > SATURATION
        row = {
            "type": "STE",
            "mixtime": mixtime,
            "readout": readout,
            "echo_time": ECHO_TIMES[readout - 1],
            "idir": idir,
            "bmatrix": bmatrix,
            "bvalue": float(bvalue),
            "num_directions": ndir,
            "diffusion_direction": [float(v) for v in bvec],
            "scan_index": scan,
            "pixel_bandwidth": sub.single("PixelBandwidth"),
            "phase_encoding_direction": sub.single("InPlanePhaseEncodingDirection"),
            "dicom saturated voxels": int(satmask.sum()),
            "DICOM": {"SeriesDescription": descr, "SeriesNumber": list(series_numbers), "SequenceName": seq},
        }
        name = IMAGE_NAME(mixtime=mixtime, readout=readout, idir=idir)
        images.append(((readout, idir), name, row, volume, satmask))

    images.sort(key=lambda item: item[0])
    first = images[0][3]
    geometry = dict(spacing=first.spacing, origin=first.origin, transform=first.transform)
    signal = tomio.Volume(np.stack([np.asarray(item[3]) for item in images], axis=-1), **geometry)
    table = {item[1]: item[2] for item in images}
    params = {
        "type": "STE",
        "mixtime": mixtime,
        "difftime": mixtime + DIFFTIME_OFFSET,
        "field_strength": float(stack.single("ImagingFrequency")) / GAMMA,
    }
    series = DwiSeries(PROTOCOL_NAME(mixtime=mixtime), signal, table, params=params)
    series.flag(np.stack([item[4] for item in images], axis=-1), iv.Cause.SATURATED)
    return series
