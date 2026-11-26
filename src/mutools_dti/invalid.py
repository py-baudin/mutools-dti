"""Invalid voxels: cause codes (D24).

Rule: invalid voxels are flagged by the stage that detects them, and every later stage excludes them. A volume
of cause codes (uint8, 0 = valid) travels with the data: per image in `DwiSeries.invalid` (x, y, z, n), per
voxel for the derived maps (tensor, RPBM). Codes follow the processing chain; a voxel keeps its first cause
(`flag` never overwrites a code), and reductions keep the first cause in chain order (smallest non-zero code).
"""

import enum

import numpy as np
import tomio


class Cause(enum.IntEnum):
    """why a voxel (of one image, or of a derived map) is invalid; values in chain order"""

    VALID = 0
    SATURATED = 1  # parse: magnitude above the ADC range
    BACKGROUND = 2  # denoise: foreground mask of the b-min image (per readout)
    OUTSIDE_FOV = 3  # register: mapped outside the moving image (no data)
    TWITCH = 4  # DOFS b0: muscle twitch (signal drop in one b-min readout)
    BACKGROUND_DOFS = 5  # DOFS b0: foreground mask of the b0 fat/water separation
    NO_DUALECHO = 6  # DOFS: no dual-echo water value for the echo pair
    CLIPPED = 7  # DOFS: water or fat value above the clipping limit
    SWAPPED = 8  # DOFS: water/fat swap in the echo pair (0 water, another pair has water; pair maps only)
    BAD_SIGNAL = 9  # tensor: signal negative, zero or non-finite in some image, no other cause
    BELOW_OTSU = 10  # tensor: b-min signal below the Otsu threshold (`--mask otsu`)
    NOT_CONVERGED = 11  # tensor: fit not converged (E6)
    NEGATIVE_EIGENVALUE = 12  # tensor: non-physical tensor
    RPBM_QC = 13  # RPBM `--QC`: radial diffusivity not decreasing with time
    RPBM_OUTLIER = 14  # RPBM: parameter above its limit


DTYPE = np.uint8

# ITK-SNAP colors (RGB), one per cause
COLORS = {
    Cause.SATURATED: (255, 0, 0),
    Cause.BACKGROUND: (80, 80, 80),
    Cause.OUTSIDE_FOV: (40, 40, 120),
    Cause.TWITCH: (255, 128, 0),
    Cause.BACKGROUND_DOFS: (160, 160, 160),
    Cause.NO_DUALECHO: (0, 128, 255),
    Cause.CLIPPED: (255, 0, 255),
    Cause.SWAPPED: (128, 0, 255),
    Cause.BAD_SIGNAL: (0, 200, 200),
    Cause.BELOW_OTSU: (120, 120, 0),
    Cause.NOT_CONVERGED: (255, 140, 140),
    Cause.NEGATIVE_EIGENVALUE: (255, 255, 0),
    Cause.RPBM_QC: (0, 160, 0),
    Cause.RPBM_OUTLIER: (0, 80, 0),
}


def empty(shape):
    """code volume with every voxel valid"""
    return np.zeros(shape, dtype=DTYPE)


def flag(codes, mask, cause):
    """set `cause` where `mask` is True and no cause is set yet (in place); returns `codes`

    `mask` broadcasts against `codes` (e.g. a 3d mask flags every image of a 4d code volume).
    """
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), codes.shape)
    codes[mask & (codes == 0)] = Cause(cause)
    return codes


def inherit(codes, causes):
    """set the codes `causes` (broadcast against `codes`) where no cause is set yet (in place); returns `codes`"""
    causes = np.broadcast_to(np.asarray(causes, dtype=DTYPE), codes.shape)
    unset = (codes == 0) & (causes != 0)
    codes[unset] = causes[unset]
    return codes


def first_cause(codes, axis=-1):
    """first cause in chain order along `axis` (0 where all codes are 0)"""
    codes = np.asarray(codes)
    big = np.iinfo(DTYPE).max
    first = np.min(np.where(codes == 0, big, codes), axis=axis)
    return np.where(first == big, 0, first).astype(DTYPE)


def valid(codes, axis=None):
    """True where no cause is set (along `axis`: True where all codes are 0)"""
    codes = np.asarray(codes)
    return codes == 0 if axis is None else np.all(codes == 0, axis=axis)


def counts(codes):
    """{cause name: number of voxels} for the causes present"""
    values, numbers = np.unique(np.asarray(codes), return_counts=True)
    return {Cause(v).name.lower(): int(n) for v, n in zip(values, numbers) if v}


def labels():
    """ITK-SNAP labels of the cause codes"""
    return tomio.labelfile.Labels(
        {int(c): {"LABEL": c.name.lower(), "RGBA": COLORS[c] + (1.0,)} for c in Cause if c != Cause.VALID}
    )
