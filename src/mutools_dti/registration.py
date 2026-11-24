"""Rigid in-plane registration (tomio.elastix).

Settings of the old `dti_register` (mutools.registration.elastix): rigid transform about axis 2 (in-plane: one
rotation, two translations), mean squares metric, Gaussian pyramid (5 levels), linear interpolation of the moving
image (edge values outside); the other components are tomio's defaults (random coordinates sampler, seeded:
deterministic; L-BFGS). Each moving image starts from the initial parameters (old `reset=True`).
"""

import numpy as np
import tomio
from tomio import elastix

CONFIG = {
    "transform": {"type": "rigid", "axis": 2},
    "metric": "mse",
    "pyramid": {"type": "gaussian", "maxlevel": 5},
    "interpolator": {"type": "linear", "mode": "nearest"},
}


def register(fixed, moving, config=None):
    """register moving volumes onto a fixed volume

    fixed: 3d volume; moving: list of 3d volumes (complex data: the metric uses the magnitude)
    Returns: registered volumes (tomio.Volume, fixed grid, 0 outside the moving image; see `resample`) and their
    serialized transformations (fixed -> moving).
    """
    if not moving:
        return [], []
    moving = list(moving)
    _, transforms = elastix.register(
        fixed, moving, CONFIG if config is None else config, return_transform=True, reset=True
    )
    transforms = [t.serialize() for t in transforms]
    return [resample(t, vol) for t, vol in zip(transforms, moving)], transforms


def resample(transform, volume):
    """registered image: cubic spline interpolation; complex data: magnitude (clipped at 0) and unit phasor
    interpolated separately (the phase of DW images may be unreliable: interpolating the real and imaginary
    parts would lower the magnitude where the phase varies quickly)"""
    volume = tomio.asvolume(volume)
    if not np.iscomplexobj(volume):
        return warp(transform, volume, method="spline3")
    values = np.asarray(volume)
    magnitude = np.abs(values)
    phasor = np.divide(values, magnitude, out=np.zeros_like(values), where=magnitude > 0)
    mag = warp(transform, tomio.Volume(magnitude, **volume.header), method="spline3")
    pha = np.asarray(warp(transform, tomio.Volume(phasor, **volume.header), method="spline3"))
    out = np.clip(np.asarray(mag), 0, None) * np.exp(1j * np.angle(pha))
    return tomio.Volume(out, **mag.header)


def warp(transform, volume, method=None):
    """apply a serialized transformation to a 3d volume (output: the fixed grid of the transformation)

    method: None (integer and bool data: nearest neighbour, otherwise cubic spline), or a `tomio.warp` method
    """
    return elastix.transform(transform, volume, method=method)


def field_of_view(transform, volume):
    """bool volume on the fixed grid: True where the transformation maps into the moving volume's grid"""
    volume = tomio.asvolume(volume)
    inside = tomio.Volume(np.ones(volume.shape, dtype=bool), **volume.header)
    return np.asarray(warp(transform, inside, method="nearest"), dtype=bool)
