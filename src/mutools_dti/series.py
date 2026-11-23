"""DwiSeries: the images of one diffusion protocol and their acquisition table."""

from __future__ import annotations

import dataclasses

import numpy as np
import tomio

from .catalog import NanoDB


@dataclasses.dataclass
class DwiSeries:
    """One diffusion protocol (e.g. one mixing time).

    name:    protocol name, prefix of the derived output names (e.g. "dwi_ste_tm100")
    signal:  tomio.Volume (x, y, z, n), image i on the last axis
    table:   NanoDB {image name: fields}; row i <-> signal[..., i]. Image names are opaque
             keys chosen by the reader: select images on fields, never by parsing names.
    params:  protocol-level values (e.g. type, mixtime)
    satmask: optional bool volume (x, y, z, n), saturated voxels of each image
    """

    name: str
    signal: tomio.Volume
    table: NanoDB
    params: dict = dataclasses.field(default_factory=dict)
    satmask: tomio.Volume | None = None

    def __post_init__(self):
        self.signal = tomio.asvolume(self.signal)
        self.table = NanoDB(self.table)
        if self.signal.ndim != 4:
            raise ValueError(f"signal must be 4d (x, y, z, n), got shape {self.signal.shape}")
        if self.signal.shape[3] != len(self.table):
            raise ValueError(f"{self.signal.shape[3]} images for {len(self.table)} table rows")
        if self.satmask is not None:
            self.satmask = tomio.Volume(np.asarray(self.satmask, dtype=bool), **self.signal.header)
            if self.satmask.shape != self.signal.shape:
                raise ValueError(f"satmask shape {self.satmask.shape} != signal {self.signal.shape}")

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
            satmask=None if self.satmask is None else self.satmask[..., indices],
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

    def with_signal(self, signal):
        """same series with a new signal (same shape on the last axis)"""
        return dataclasses.replace(self, signal=signal)

    def to_dict(self):
        """yaml-ready description (no image data)"""
        return {
            "name": self.name,
            "params": dict(self.params),
            "table": {name: dict(row) for name, row in self.table.items()},
        }

    @classmethod
    def from_dict(cls, dct, signal, satmask=None):
        """inverse of to_dict, given the image data"""
        return cls(
            name=dct["name"],
            signal=signal,
            table=NanoDB(dct["table"]),
            params=dict(dct.get("params", {})),
            satmask=satmask,
        )
