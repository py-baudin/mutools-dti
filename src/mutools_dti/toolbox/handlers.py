"""machines file handler (tomio) and DwiSeries <-> handler data.

On-disk layout (D18): one 3d `.mha` per image (NaN written as -1), named by the table keys; `metadata.yml` =
{image name: row fields}; per protocol, `<protocol>_invalid.mha`: 4d uint8 cause codes of its images (D24,
`invalid.Cause`; ITK-SNAP labels in `labels_invalid.txt`). Links between files are explicit row fields
(D23), file names are never parsed:
    protocol: name of the DwiSeries the image belongs to
    satmask:  (old outputs only) name of the image's saturation-mask volume, read as code `saturated`
Protocol params are stored in every row; on load they are the fields constant over a protocol's rows.
"""

import logging
from pathlib import Path

import machines as ma
import numpy as np
import tomio
import yaml

from .. import catalog
from .. import invalid as iv
from ..catalog import NanoDB
from ..series import DwiSeries

LOGGER = logging.getLogger(__name__)

VOL_EXTS = [".mha", ".mhd", ".nii", ".nii.gz"]
NAN_AS = -1  # D14
LINK_FIELDS = ("protocol", "satmask")

default_handler = ma.MultiHandler()


# volumes


@default_handler.loader("volumes", ext=VOL_EXTS)
def load_volume(file):
    vol = tomio.read_volume(file, as_complex=True)
    if np.issubdtype(vol.dtype, np.floating):
        # PARITY: as the old reader (mutools.io): float values close to -1 -> NaN; complex data unchanged
        # (a complex NaN comes back as -1+0j; magnitude 1 with phase pi has a real part of exactly -1)
        vol[np.isclose(vol, NAN_AS)] = np.nan
    return vol


@default_handler.saver("volumes", ext=".mha")
def save_volume(file, vol):
    vol = tomio.asvolume(vol)
    if np.issubdtype(vol.dtype, np.inexact) and not np.all(np.isfinite(vol)):
        # PARITY: the old writer (mutools.io) wrote all non-finite values (NaN and Â±inf) as -1
        vol = tomio.Volume(np.where(np.isfinite(vol), vol, np.nan), **vol.header)
    tomio.write_volume(file, vol, nan_as=NAN_AS)


# info (yaml)


@default_handler.loader("info", ext=[".yml", ".json"])
def load_info(file):
    return tomio.read_config(file)


@default_handler.saver("info", ext=".yml")
def save_info(file, info):
    # yaml with insertion order kept (tomio.write_config sorts keys)
    with open(file, "w", encoding="utf-8") as fp:
        yaml.safe_dump(tomio.configfile.tame(info), fp, default_flow_style=False, sort_keys=False)


# labels (ITK-SNAP label files)


@default_handler.loader("labels", ext=".txt", pattern="labels*.txt")
def load_labels(file):
    return tomio.read_labels(file)


@default_handler.saver("labels", ext=".txt")
def save_labels(file, labels):
    tomio.write_labels(file, labels)


# figures and images (save only)


@default_handler.saver("figures")
def save_figure(file, fig):
    from matplotlib import pyplot as plt

    file = Path(file)
    if not file.suffix:
        file = file.with_suffix(".png")
    fig.savefig(file, dpi=200)
    plt.close(fig)


@default_handler.saver("images")
def save_image(file, image):
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise ValueError(f"Not a PIL Image: {image!r}")
    file = Path(file)
    if not file.suffix:
        file = file.with_suffix(".png")
    file.parent.mkdir(parents=True, exist_ok=True)
    image.save(file)


# DwiSeries <-> handler data


def invalid_name(protocol):
    """name of the cause-code volume of a protocol (derived name, D23)"""
    return f"{protocol}_invalid"


def series_to_data(series_list, volumes=None, *, images=True, metadata="metadata"):
    """handler data for a list of DwiSeries (+ other volumes, e.g. maps)

    images: write the images and their cause codes (False: table rows only, e.g. outputs storing derived maps)
    """
    vols = {}
    rows = {}
    for series in series_list:
        for i, (name, row) in enumerate(series.table.items()):
            if name in rows:
                raise ValueError(f"Duplicate image name: {name}")
            row = {k: v for k, v in row.items() if k != "satmask"}  # old link field (codes replace it)
            rows[name] = {**series.params, **row, "protocol": series.name}
            if images:
                vols[name] = series.signal[..., i]
        if images:
            vols[invalid_name(series.name)] = series.invalid
    for name, vol in (volumes or {}).items():
        if name in vols:
            raise ValueError(f"Volume name already used by a series: {name}")
        vols[name] = vol
    data = {"volumes": vols, "info": {metadata: rows}}
    if images and series_list:
        data["labels"] = {"labels_invalid": iv.labels()}
    return data


def data_to_series(data, *, metadata="metadata"):
    """list of DwiSeries (order of first appearance) and the other volumes, from handler data

    Rows whose image file is missing are skipped (e.g. outputs that only store derived maps).
    """
    volumes = data.get("volumes", {})
    rows = data_rows(data, metadata=metadata)

    protocols = {}
    for name, row in rows.items():
        if name in volumes:
            protocols.setdefault(row["protocol"], []).append(name)

    used = set()
    series_list = []
    for protocol, names in protocols.items():
        images = [volumes[name] for name in names]
        signal = tomio.Volume(np.stack(images, axis=-1), **images[0].header)
        table = NanoDB((name, {k: v for k, v in rows[name].items() if k != "protocol"}) for name in names)
        invalid = load_invalid(protocol, table, volumes, signal.shape)
        params = constant_fields(table.values())
        series_list.append(DwiSeries(protocol, signal, table, params=params, invalid=invalid))
        used |= set(names) | {invalid_name(protocol)}
        used |= {row["satmask"] for row in table.values() if row.get("satmask")}

    others = {name: volumes[name] for name in volumes if name not in used}
    return series_list, others


def load_invalid(protocol, table, volumes, shape):
    """4d cause codes of a protocol: `<protocol>_invalid`, else (old outputs) the saturation masks named by the
    rows' `satmask` fields (code `saturated`); None if neither is found"""
    name = invalid_name(protocol)
    if name in volumes:
        return np.asarray(volumes[name]).astype(iv.DTYPE)
    names = [row.get("satmask") for row in table.values()]
    if not any(n in volumes for n in names if n):
        return None
    codes = iv.empty(shape)
    for i, n in enumerate(names):
        if n and n in volumes:
            iv.flag(codes[..., i], np.asarray(volumes[n]) > 0, iv.Cause.SATURATED)
    return codes


def constant_fields(rows):
    """fields with the same value in all rows (link fields excluded)"""
    return catalog.constant_fields(rows, exclude=LINK_FIELDS)


def data_rows(data, *, metadata="metadata"):
    """{image name: row} of handler data, with the link fields (old AIM metadata completed)"""
    rows = dict(data["info"][metadata])
    if any("protocol" not in row for row in rows.values()):
        rows = legacy_aim_fields(rows)
    return rows


def legacy_aim_fields(rows):
    """PARITY (D23): add `protocol` and `satmask` to the rows of metadata written by the old mutools-dti
    (Siemens AIM STE, names `dwi_ste_tm..._ro.._idir..`, masks `saturation_mask_tm...`).
    The only place where AIM name rules are used on load; deleted once the old outputs are not read anymore.
    """
    LOGGER.info("metadata without `protocol` fields: old AIM layout assumed")
    new = {}
    for name, row in rows.items():
        row = dict(row)
        row.setdefault("protocol", f"dwi_ste_tm{row['mixtime']:03.0f}")
        if row.get("dicom saturated voxels"):
            row.setdefault("satmask", name.replace("dwi_ste", "saturation_mask", 1))
        new[name] = row
    return new
