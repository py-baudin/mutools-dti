"""Processing stages on DwiSeries (plain functions; machines wrappers in toolbox/dti.py)."""

import logging

import numpy as np
import tomio

from . import denoise as dn
from . import plot
from .catalog import Formatter

LOGGER = logging.getLogger(__name__)


def denoise(series_list, coeff=1.3, overviews=True):
    """LPCA denoising, per protocol and readout (b-min image first).

    Returns: denoised series (same tables, satmask kept), maps {name: volume} and overview images
    {name.png: PIL image}; names `<protocol>_ro<readout>_<map>`.
    """
    group_name = Formatter("{protocol}_ro{readout:02d}")
    denoised_list, maps, images = [], {}, {}
    for series in series_list:
        signal = np.array(series.signal)
        for readout, group in series.groupby("readout"):
            title = group_name(protocol=series.name, readout=int(readout))
            LOGGER.info("Denoising: %s", title)
            bmin = group.bmin()
            order = [bmin] + [i for i in range(len(group)) if i != bmin]
            vols = [group.image(i) for i in order]

            mask = dn.foreground_mask(vols[0])
            sigma2, _, snr_b400 = dn.noise_estimation(vols[1:], spacing=series.signal.spacing)
            snr = np.abs(vols[0]) / np.sqrt(sigma2)
            vols_dn = dn.lpca_denoising(vols, sigma2, coeff=float(coeff))

            positions = [series.index(group.images[i]) for i in order]
            for pos, vol in zip(positions, vols_dn):
                signal[..., pos] = vol

            header = series.signal.header
            maps[title + "_mask"] = tomio.Volume(mask, **header)
            maps[title + "_sigma2"] = tomio.Volume(sigma2, **header)
            maps[title + "_mSNR_b0"] = tomio.Volume(snr, **header)
            maps[title + "_mSNR_b400"] = tomio.Volume(snr_b400, **header)
            if overviews:
                images[title + "-overview-original.png"] = plot.volumes_overview(vols, axis=2, n=4)
                images[title + "-overview-denoised.png"] = plot.volumes_overview(vols_dn, axis=2, n=4)

        denoised_list.append(series.with_signal(tomio.Volume(signal, **series.signal.header)))
    return denoised_list, maps, images
