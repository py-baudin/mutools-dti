"""Dual-echo magnitude fat/water separation (Eggers et al.), port of the used path of
mutools.fatwater.dualecho.dual_echo: single peak without decay, no phase unwrapping."""

import numpy as np


def dual_echo(echo_times, volumes, model, mask=None, B0=3):
    """the two magnitude solutions (A, B) of the dual-echo equations, unassigned to water/fat

    echo_times (ms), volumes: 2 images (complex or magnitude), model: single-peak FatModel without decay.
    Returns 2 float arrays (A >= B), 0 outside the mask.
    """
    s1 = np.asarray(volumes[0])
    s2 = np.asarray(volumes[1])
    c1, c2 = model(echo_times[:2], B0=B0)
    if not np.allclose(np.abs([c1, c2]), 1):
        raise NotImplementedError("dual_echo: only single-peak fat models without decay are ported")

    if mask is None:
        mask = (volumes[0].real * 0 + 1).astype(bool)
    mask = np.asarray(mask)
    mag1 = np.abs(s1[mask]) ** 2
    mag2 = np.abs(s2[mask]) ** 2

    cos1 = np.cos(np.angle(c1))
    cos2 = np.cos(np.angle(c2))
    d1 = (mag1 * (cos2 - 1) - mag2 * (cos1 - 1)) / (cos2 - cos1)
    d2 = (mag1 * (cos2 + 1) - mag2 * (cos1 + 1)) / (cos2 - cos1)
    d1 = np.clip(d1, 0, None)
    d2 = np.clip(d2, 0, None)
    d1[np.isclose(cos2 - cos1, 0)] = np.nan
    d2[np.isclose(cos2 - cos1, 0)] = np.nan
    W1 = 0.5 * (d1**0.5 + d2**0.5)
    W2 = 0.5 * (d1**0.5 - d2**0.5)

    # PARITY: maps built as `0 * volume.real` (NaN of the input kept outside the mask)
    amap = 0 * volumes[0].real
    bmap = 0 * volumes[0].real
    amap[mask] = W1
    bmap[mask] = W2
    return amap, bmap
