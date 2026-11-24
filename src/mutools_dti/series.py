"""DwiSeries: the images of one diffusion protocol and their acquisition table."""

from __future__ import annotations

import dataclasses

import numpy as np
import tomio

from . import invalid as iv
from .catalog import NanoDB


@dataclasses.dataclass
class DwiSeries:
    """One diffusion protocol (e.g. one mixing time).

    name:    protocol name, prefix of the derived output names (e.g. "dwi_ste_tm100")
    signal:  tomio.Volume (x, y, z, n), image i on the last axis
    table:   NanoDB {image name: fields}; row i <-> signal[..., i]. Image names are opaque
             keys chosen by the reader: select images on fields, never by parsing names.
    params:  protocol-level values (e.g. type, mixtime)
    invalid: uint8 volume (x, y, z, n), cause code of each image voxel (`invalid.Cause`, 0 = valid);
             default: all valid. Stages add causes (`invalid.flag`) and skip the flagged voxels (D24).
    """

    name: str
    signal: tomio.Volume
    table: NanoDB
    params: dict = dataclasses.field(default_factory=dict)
    invalid: tomio.Volume | None = None

    def __post_init__(self):
        self.signal = tomio.asvolume(self.signal)
        self.table = NanoDB(self.table)
        if self.signal.ndim != 4:
            raise ValueError(f"signal must be 4d (x, y, z, n), got shape {self.signal.shape}")
        if self.signal.shape[3] != len(self.table):
            raise ValueError(f"{self.signal.shape[3]} images for {len(self.table)} table rows")
        codes = iv.empty(self.signal.shape) if self.invalid is None else np.asarray(self.invalid)
        if codes.shape != self.signal.shape:
            raise ValueError(f"invalid shape {codes.shape} != signal {self.signal.shape}")
        self.invalid = tomio.Volume(codes.astype(iv.DTYPE), **self.signal.header)

    def __len__(self):
        return len(self.table)

    @property
    def images(self):
        """image names, in signal order"""
        return list(self.table)

    def index(self, image):
        """position of an image on the last axis"""
        return self.images.index(image)

    def image(self, image):
        """3d volume of one image (by name or position)"""
        index = image if isinstance(image, (int, np.integer)) else self.index(image)
        return self.signal[..., index]

    def take(self, indices):
        """sub-series with the images at the given positions, in that order"""
        indices = [int(i) for i in indices]
        names = self.images
        table = NanoDB((names[i], self.table[names[i]]) for i in indices)
        return dataclasses.replace(
            self,
            signal=self.signal[..., indices],
            table=table,
            invalid=self.invalid[..., indices],
        )

    def select(self, *queries):
        """sub-series of the images matching NanoDB queries, order kept:
        `series.select(series.table.bvalue == 0)`"""
        selected = set(self.table(*queries))
        return self.take([i for i, name in enumerate(self.table) if name in selected])

    def groupby(self, *fields):
        """yield (value, sub-series) per unique value of the field(s), sorted by value"""
        for key, group in self.table.groupby(*fields):
            yield key, self.take([i for i, name in enumerate(self.table) if name in group])

    def bmin(self, field="bvalue"):
        """position of the first image with the smallest b-value"""
        values = [row[field] for row in self.table.values()]
        return int(np.argmin(values))

    def with_signal(self, signal, invalid=None):
        """same series with a new signal (same shape), invalid codes kept (or replaced by `invalid`)"""
        return dataclasses.replace(self, signal=signal, invalid=self.invalid if invalid is None else invalid)

    def flag(self, mask, cause, images=None):
        """add a cause where `mask` (3d: every image, 4d: per image) is True and no cause is set;
        `images`: positions the mask applies to (default: all)"""
        codes = np.array(self.invalid)
        images = list(range(len(self))) if images is None else [int(i) for i in images]
        mask = np.asarray(mask, dtype=bool)
        sub = codes[..., images]
        iv.flag(sub, mask if mask.ndim == 4 else mask[..., np.newaxis], cause)
        codes[..., images] = sub
        self.invalid = tomio.Volume(codes, **self.signal.header)

    def valid(self):
        """3d bool: voxels valid in every image"""
        return iv.valid(self.invalid, axis=-1)

    def to_dict(self):
        """yaml-ready description (no image data)"""
        return {
            "name": self.name,
            "params": dict(self.params),
            "table": {name: dict(row) for name, row in self.table.items()},
        }

    @classmethod
    def from_dict(cls, dct, signal, invalid=None):
        """inverse of to_dict, given the image data"""
        return cls(
            name=dct["name"],
            signal=signal,
            table=NanoDB(dct["table"]),
            params=dict(dct.get("params", {})),
            invalid=invalid,
        )
