"""machines file handler (tomio) and DwiSeries <-> handler data.

On-disk layout, format 2 (phase 8: D18, D14), marked by `format.yml`:
    <protocol>.mha          4d images of a protocol (channel i = its i-th row in `metadata.yml`)
    <protocol>_invalid.mha  4d uint8 cause codes of its images (D24, `invalid.Cause`; ITK-SNAP labels in
                            `labels_invalid.txt`)
    metadata.yml            {image name: row fields}, rows of a protocol in channel order
    other maps              one volume per map
    NaN written as NaN.
Folders without `format.yml` (old mutools-dti outputs, outputs written before phase 8) are not read: re-run
the programs.
Links between files are explicit row fields (D23), file names are never parsed (derived names: protocol
name + suffix):
    protocol: name of the DwiSeries the image belongs to
Protocol params are stored in every row; on load they are the fields constant over a protocol's rows.
"""

from pathlib import Path

import machines as ma
import numpy as np
import tomio
import yaml

from .. import catalog
from .. import invalid as iv
from ..catalog import NanoDB
from ..series import DwiSeries

VOL_EXTS = [".mha", ".mhd", ".nii", ".nii.gz"]
FORMAT = 2
FORMAT_FILE = "format.yml"
LINK_FIELDS = ("protocol",)

default_handler = ma.MultiHandler()


def format_info():
    """info entry marking an output folder as format 2 (written as `format.yml`)"""
    return {"format": {"mutools_dti_format": FORMAT}}


# volumes


@default_handler.loader("volumes", ext=VOL_EXTS)
def load_volume(file):
    return tomio.read_volume(file, as_complex=True)


@default_handler.saver("volumes", ext=".mha")
def save_volume(file, vol):
    vol = tomio.asvolume(vol)
    if np.issubdtype(vol.dtype, np.inexact) and not np.all(np.isfinite(vol)):
        # ±inf written as NaN (as the old writer, which wrote all non-finite values as -1)
        vol = tomio.Volume(np.where(np.isfinite(vol), vol, np.nan), **vol.header)
    tomio.write_volume(file, vol)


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

    images: write the images (4d, one volume per protocol) and their cause codes (False: table rows only, e.g.
        outputs storing derived maps)
    """
    vols = {}
    rows = {}
    for series in series_list:
        for name, row in series.table.items():
            if name in rows:
                raise ValueError(f"Duplicate image name: {name}")
            rows[name] = {**series.params, **row, "protocol": series.name}
        if images:
            vols[series.name] = series.signal
            vols[invalid_name(series.name)] = series.invalid
    for name, vol in (volumes or {}).items():
        if name in vols:
            raise ValueError(f"Volume name already used by a series: {name}")
        vols[name] = vol
    data = {"volumes": vols, "info": {metadata: rows, **format_info()}}
    if images and series_list:
        data["labels"] = {"labels_invalid": iv.labels()}
    return data


def data_to_series(data, *, metadata="metadata"):
    """list of DwiSeries (order of first appearance) and the other volumes, from handler data

    The 4d volume `<protocol>` holds the images of the protocol's rows, `<protocol>_invalid` their cause codes
    (all valid if absent). Protocols without images are skipped (e.g. outputs that only store derived maps).
    """
    volumes = data.get("volumes", {})
    rows = data_rows(data, metadata=metadata)

    protocols = {}
    for name, row in rows.items():
        protocols.setdefault(row["protocol"], []).append(name)

    used = set()
    series_list = []
    for protocol, names in protocols.items():
        if protocol not in volumes:
            continue
        signal = tomio.asvolume(volumes[protocol])
        if signal.ndim != 4 or signal.shape[3] != len(names):
            raise ValueError(f"{protocol}: volume of shape {signal.shape} for {len(names)} rows")
        table = NanoDB((name, {k: v for k, v in rows[name].items() if k != "protocol"}) for name in names)
        invalid = volumes.get(invalid_name(protocol))
        if invalid is not None:
            invalid = np.asarray(invalid).astype(iv.DTYPE)
        params = constant_fields(table.values())
        series_list.append(DwiSeries(protocol, signal, table, params=params, invalid=invalid))
        used |= {protocol, invalid_name(protocol)}

    others = {name: volumes[name] for name in volumes if name not in used}
    return series_list, others


def constant_fields(rows):
    """fields with the same value in all rows (link fields excluded)"""
    return catalog.constant_fields(rows, exclude=LINK_FIELDS)


def data_rows(data, *, metadata="metadata"):
    """{image name: row} of handler data (format 2: rows with a `protocol` field)"""
    if "format" not in data.get("info", {}):
        raise ValueError(f"No `{FORMAT_FILE}`: old output folder (not readable anymore), re-run the programs")
    rows = dict(data["info"][metadata])
    missing = [name for name, row in rows.items() if "protocol" not in row]
    if missing:
        raise ValueError(f"Rows without a `protocol` field: {missing[:3]}")
    return rows
