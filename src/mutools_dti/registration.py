"""In-plane registration (tomio.elastix).

Default of the pipeline (`pipeline.register`, D26): preset `rigid`, rigid transform about axis 2 (in-plane: one
rotation, two translations), mutual information metric restricted to a foreground mask, Gaussian pyramid
(2 levels), linear interpolation of the moving image (edge values outside), one transformation per protocol
(`shot`). The other components are tomio's defaults (random coordinates sampler, seeded: deterministic;
L-BFGS). Each moving image starts from the initial parameters (`reset=True`).

`CONFIG` (preset `old`, also used when `config` is None here): settings of the old `dti_register`
(mutools.registration.elastix), same but mean squares metric, no mask, 5-level pyramid. Presets `affine` and `bspline` add a stage after the rigid one (phase 10 comparison).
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

# named settings (phase 10 comparison): stages after the rigid one start from its result.
# Pyramid 2 levels: deeper pyramids diverged on dataset 2 (0.17 mm voxels: the coarse levels are a few pixels
# wide); dataset 1 transformations identical for 2 to 5 levels.
_RIGID = {**CONFIG, "metric": "mi", "mask": "foreground", "pyramid": {"type": "gaussian", "maxlevel": 2}}
PRESETS = {
    "old": CONFIG,
    "rigid": _RIGID,
    "affine": [_RIGID, {**_RIGID, "transform": {"type": "affine", "axis": 2}}],
    "bspline": [_RIGID, {**_RIGID, "transform": {"type": "bspline", "grid_spacing": 40, "axis": 2}}],
}


def register(fixed, moving, config=None):
    """register moving volumes onto a fixed volume

    fixed: 3d volume; moving: list of 3d volumes (complex data: the metric uses the magnitude)
    config: tomio.elastix settings (dict, list of stages or file), or a `PRESETS` name; default: `CONFIG`
    Returns: registered volumes (tomio.Volume, fixed grid, 0 outside the moving image; see `resample`) and their
    serialized transformations (fixed -> moving).
    """
    moving = list(moving)
    transforms = estimate(fixed, moving, config=config)
    return [resample(t, vol) for t, vol in zip(transforms, moving)], transforms


def estimate(fixed, moving, config=None):
    """serialized transformations (fixed -> moving) registering each moving volume onto the fixed one (see
    `register`), without resampling"""
    if not moving:
        return []
    if isinstance(config, str) and config in PRESETS:
        config = PRESETS[config]
    _, transforms = elastix.register(
        fixed, list(moving), CONFIG if config is None else config, return_transform=True, reset=True
    )
    return [t.serialize() for t in transforms]


def resample(transform, volume):
    """registered image: cubic spline interpolation; complex data: magnitude (clipped at 0) and unit phasor
    interpolated separately (the phase of DW images may be unreliable: interpolating the real and imaginary
    parts would lower the magnitude where the phase varies quickly)

    The phasor is resampled as two real volumes (real and imaginary parts): same interpolator as the magnitude
    (tomio's fast path for real 3d data and global transforms; complex data would use a slow pure-numpy spline).
    """
    volume = tomio.asvolume(volume)
    if not np.iscomplexobj(volume):
        return warp(transform, volume, method="spline3")
    values = np.asarray(volume)
    magnitude = np.abs(values)
    phasor = np.divide(values, magnitude, out=np.zeros_like(values), where=magnitude > 0)
    header = volume.header
    mag = warp(transform, tomio.Volume(magnitude, **header), method="spline3")
    real = np.asarray(warp(transform, tomio.Volume(phasor.real, **header), method="spline3"))
    imag = np.asarray(warp(transform, tomio.Volume(phasor.imag, **header), method="spline3"))
    out = np.clip(np.asarray(mag), 0, None) * np.exp(1j * np.arctan2(imag, real))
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
