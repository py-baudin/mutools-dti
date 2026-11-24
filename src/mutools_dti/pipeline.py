"""Processing stages on DwiSeries (plain functions; machines wrappers in toolbox/dti.py)."""

import logging
import sys

import numpy as np
import tomio

from . import denoise as dn
from . import invalid as iv
from . import plot
from .catalog import Formatter, NanoDB, constant_fields
from .series import DwiSeries

LOGGER = logging.getLogger(__name__)


def denoise(series_list, coeff=1.3, overviews=True):
    """LPCA denoising, per protocol and readout (b-min image first).

    Voxels invalid in any image of the readout (D24) are left out of the noise estimation and of the LPCA
    patches, and keep their values. Background (outside the foreground mask of the readout's b-min image) is
    flagged `background` in every image of the readout.
    Returns: denoised series (same tables, invalid codes completed), maps {name: volume} and overview images
    {name.png: PIL image}; names `<protocol>_ro<readout>_<map>`.
    """
    group_name = Formatter("{protocol}_ro{readout:02d}")
    denoised_list, maps, images = [], {}, {}
    for series in series_list:
        signal = np.array(series.signal)
        background = []
        for readout, group in series.groupby("readout"):
            title = group_name(protocol=series.name, readout=int(readout))
            LOGGER.info("Denoising: %s", title)
            bmin = group.bmin()
            order = [bmin] + [i for i in range(len(group)) if i != bmin]
            vols = [group.image(i) for i in order]
            exclude = ~group.valid()
            if exclude.any():
                LOGGER.info("Denoising: %d invalid voxel(s) left out (%s)", exclude.sum(), iv.counts(group.invalid))

            mask = dn.foreground_mask(vols[0])
            sigma2, _, snr_b400 = dn.noise_estimation(vols[1:], spacing=series.signal.spacing, exclude=exclude)
            snr = np.abs(vols[0]) / np.sqrt(sigma2)
            vols_dn = dn.lpca_denoising(vols, sigma2, coeff=float(coeff), exclude=exclude)

            positions = [series.index(group.images[i]) for i in order]
            for pos, vol in zip(positions, vols_dn):
                signal[..., pos] = vol
            background.append((~mask, positions))

            header = series.signal.header
            maps[title + "_mask"] = tomio.Volume(mask, **header)
            maps[title + "_sigma2"] = tomio.Volume(sigma2, **header)
            maps[title + "_mSNR_b0"] = tomio.Volume(snr, **header)
            maps[title + "_mSNR_b400"] = tomio.Volume(snr_b400, **header)
            if overviews:
                images[title + "-overview-original.png"] = plot.volumes_overview(vols, axis=2, n=4)
                images[title + "-overview-denoised.png"] = plot.volumes_overview(vols_dn, axis=2, n=4)

        denoised = series.with_signal(tomio.Volume(signal, **series.signal.header))
        for mask, positions in background:
            denoised.flag(mask, iv.Cause.BACKGROUND, images=positions)
        denoised_list.append(denoised)
    return denoised_list, maps, images


# DOFS defaults: AIM protocol (to be read from the data when available, overview P2)
ECHO_TIMES = [1.11, 3.33, 5.55, 7.76, 9.98, 12.19]  # ms
FIELD_STRENGTH = 2.89  # T
DOFS_PAIRS = [(0, 4), (2, 5), (1, 3)]  # echo indices
# names of the per-direction DOFS maps: <protocol>_idir<idir>_<map>
DOFS_DIR_NAME = Formatter("{protocol}_idir{idir:02d}")


def dofs(series_list, echo_times=ECHO_TIMES, field_strength=FIELD_STRENGTH, pairs=DOFS_PAIRS, method="fwqpbo"):
    """Dixon olefinic fat suppression of multi-readout STE series.

    B0 and R2* maps from the b-min images of the protocol with the smallest mixing time; then, for each
    protocol and direction (`idir`), water/fat maps of each echo pair and their (weighted) mean, saturated
    voxels excluded. Image i of a direction is the readout (echo) i (rows sorted by readout).

    Returns: water series (one per protocol: one image per direction, the weighted-mean water map; rows =
    the first-readout row of each direction) and maps {name: volume}, names `<protocol>_...` (old names).
    """
    from .fatwater import dofs as fw

    series_list = [s.select(s.table.type == "STE") for s in series_list]
    series_list = sorted([s for s in series_list if len(s)], key=lambda s: s.params["mixtime"])
    first = series_list[0]
    # b0 maps: geometry of the first protocol; per-protocol maps: geometry of their protocol (B1)
    def volume(arr, header=first.signal.header):
        return tomio.Volume(np.asarray(arr), **header)

    signals = {s.name: np.asarray(s.signal) for s in series_list}

    maps = {}
    # b=0 fat/water separation, first mixing time
    name = first.name
    LOGGER.info("Fat/water separation (b0): %s", name)
    bmin = min(first.table.unique("bvalue"))
    bmin_pos = [i for i, row in enumerate(first.table.values()) if row["bvalue"] == bmin]
    # copies: the twitch NaNs below are for the b0 maps only, not the per-direction DOFS (B4)
    bminvols = [np.array(signals[name][..., i]) for i in bmin_pos]
    mask = fw.foreground_mask(bminvols)
    # exclude muscle twitches
    bmin_median = np.median(np.abs(np.stack(bminvols, axis=-1)), axis=-1)
    for vol in bminvols:
        vol[np.abs(vol) < 0.65 * bmin_median] = np.nan
    nanmask = np.moveaxis(np.isnan(np.abs(np.stack(bminvols))), 0, -1)
    maps["nanmask"] = volume(nanmask)
    spacing = np.array(first.signal.spacing)
    b0res = fw.dofs_b0(echo_times, bminvols, mask=mask, B0=field_strength, spacing=spacing, method=method)
    maps[name + "_b0_mask"] = volume(mask)
    maps[name + "_b0_ffmap"] = volume(fw.make_ffmap(b0res["wmap"], b0res["fmap"], mask))
    maps[name + "_b0_wmap"] = volume(b0res["wmap"])
    maps[name + "_b0_fmap"] = volume(b0res["fmap"])
    maps[name + "_b0_B0map"] = volume(b0res["b0map"])
    maps[name + "_b0_r2star"] = volume(b0res["r2star"])
    maps[name + "_b0_resids"] = volume(b0res["resids"])

    pair_name = Formatter("{protocol}_pair{pair:1d}_idir{idir:02d}")
    dir_name = DOFS_DIR_NAME
    water_list = []
    for series in series_list:
        LOGGER.info("Fat/water separation: %s", series.name)
        header = series.signal.header
        spacing = np.array(series.signal.spacing)
        rows, wmeans = {}, []
        for idir, group in series.groupby("idir"):
            positions = [series.index(image) for image in group.images]
            vols = [signals[series.name][..., i] for i in positions]
            bvalue = min(group.table.unique("bvalue"))

            wmaps = []
            for p, pair in enumerate(pairs):
                wmap, fmap = fw.dofs(echo_times, vols, b0res, bvalue, pairs=[pair], B0=field_strength)
                ffmap = fw.make_ffmap(wmap, fmap, mask)  # foreground mask (B2)
                # clipping to avoid binning issues
                wmap[wmap > 5e4] = 0
                fmap[fmap > 5e4] = 0
                wmaps.append(wmap)
                prefix = pair_name(protocol=series.name, pair=p + 1, idir=int(idir))
                maps[prefix + "_wmap"] = volume(wmap, header)
                maps[prefix + "_fmap"] = volume(fmap, header)
                maps[prefix + "_ffmap"] = volume(ffmap, header)

            # invalid voxels of the two readouts of each pair
            readouts = [row["readout"] for row in group.table.values()]
            satmasks = []
            for pair in pairs:
                sat = np.zeros(wmaps[0].shape, dtype=bool)
                for echo in pair:
                    if echo + 1 in readouts:
                        sat |= np.asarray(series.invalid[..., positions[readouts.index(echo + 1)]]) > 0
                satmasks.append(sat)

            avg = fw.average_pairs(wmaps, satmasks, spacing)
            prefix = dir_name(protocol=series.name, idir=int(idir))
            maps[prefix + "_wmap_mean"] = volume(avg["mean"], header)
            for p, weight in enumerate(avg["weights"]):
                maps[prefix + f"_wmap_weights_{p + 1}"] = volume(weight, header)
            maps[prefix + "_wmap_weighted_mean"] = volume(avg["weighted_mean"], header)

            first_row = group.table[group.images[int(np.argmin(readouts))]]
            rows[prefix] = dict(first_row)
            wmeans.append(np.asarray(avg["weighted_mean"]))

        water = tomio.Volume(np.stack(wmeans, axis=-1), **header)
        water_list.append(DwiSeries(series.name, water, rows, params=dict(series.params)))
    return water_list, maps


def dofs_series(rows, maps, suffix="_wmap_weighted_mean"):
    """water series from stored DOFS maps (inverse of the naming in `dofs`).

    rows: {image name: row} of the DOFS input (all readouts and directions), with `protocol` fields
    maps: {name: volume} holding the `<protocol>_idir<idir><suffix>` maps
    Returns one series per protocol (STE rows only): one image per direction, rows = first-readout rows
    named `<protocol>_idir<idir>` (as `dofs` returns).
    """
    db = NanoDB(rows)
    water_list = []
    for protocol in dict.fromkeys(row["protocol"] for row in db.values()):
        table, vols = {}, []
        for idir, group in db(db.protocol == protocol, db.type == "STE").groupby("idir"):
            name = DOFS_DIR_NAME(protocol=protocol, idir=int(idir))
            first = min(group.values(), key=lambda row: row["readout"])
            table[name] = {k: v for k, v in first.items() if k != "protocol"}
            vols.append(tomio.asvolume(maps[name + suffix]))
        if not vols:
            continue
        signal = tomio.Volume(np.stack(vols, axis=-1), **vols[0].header)
        params = constant_fields(table.values(), exclude=("protocol", "satmask"))
        water_list.append(DwiSeries(protocol, signal, table, params=params))
    return water_list


TENSOR_MASKS = ("positive", "otsu")


def fit_tensor(series_list, return_lsq=False, mask="positive"):
    """Diffusion tensor fit and metrics, one fit per protocol (sorted by mixing time).

    series_list: magnitude series, one image per diffusion direction (e.g. the DOFS water series); the
        b-matrices are read from the table (field `bmatrix`, Siemens order).
    mask: voxels fitted, from the b-min image: "positive": voxels > 0 (enough when the background is zero or
        negative, e.g. DOFS water maps); "otsu": also above the Otsu threshold of its positive voxels (images
        with a positive noise background, e.g. ParaVision magnitude images).
    Returns maps {name: volume}, names `<protocol>_<map>` (old names); `_lsq` maps with `return_lsq`.
    """
    from . import tensor
    from .bmatrix import siemens_to_rows

    if mask not in TENSOR_MASKS:
        raise ValueError(f"Unknown tensor mask: {mask!r} (choices: {TENSOR_MASKS})")
    method = mask
    maps = {}
    for series in sorted(series_list, key=lambda s: s.params.get("mixtime", 0)):
        title = series.name
        LOGGER.info("Tensor fit: %s", title)
        header = series.signal.header

        def volume(arr):
            return tomio.Volume(np.asarray(arr), **header)

        vols = [np.asarray(series.image(i)) for i in range(len(series))]
        bmat = siemens_to_rows([row["bmatrix"] for row in series.table.values()])
        bmin = vols[series.bmin()]
        # exclude zero voxels (from saturation)
        mask = bmin > 0
        if method == "otsu":
            threshold = tensor.otsu_threshold(bmin[mask])
            mask &= bmin > threshold
            LOGGER.info("Tensor mask (Otsu): threshold %.4g, %d voxels", threshold, mask.sum())

        fit = tensor.tensor_calc(vols, bmat, mask=mask, return_lsq=return_lsq)
        S0, D, resid = fit[-3:]
        metrics, valid = tensor.dti_metrics(D, mask)
        if return_lsq:
            metrics_lsq, _ = tensor.dti_metrics(fit[1], mask)
            maps[title + "_S0_lsq"] = volume(fit[0])
            for name in ["MD", "FA", "e1", "e2", "e3"]:
                maps[title + f"_{name}_lsq"] = volume(metrics_lsq[name])

        maps[title + "_mask"] = volume(mask)
        maps[title + "_S0_fit"] = volume(S0)
        maps[title + "_tensor"] = volume(D)
        maps[title + "_resids"] = volume(resid)
        for name in ["MD", "e1", "e2", "e3"]:
            maps[title + f"_{name}"] = volume(metrics[name])
        maps[title + "_RD"] = volume(metrics["Drad"])
        maps[title + "_FA"] = volume(metrics["FA"])
        maps[title + "_valid_voxels"] = volume(valid)
    return maps


# RPBM default: diffusion time = mixing time + DIFFTIME_OFFSET (AIM protocol, old defaults 116.3 ... 416.3 ms)
DIFFTIME_OFFSET = 16.3  # ms
# names of the RPBM output maps (old names)
RPBM_NAMES = {
    "a_corr": "acorr",
    "kappa": "kappa",
    "SV": "SV",
    "tau": "tau",
    "zeta": "zeta",
    "tortuosity": "tortuosity",
    "TD": "Td",
    "TR": "Tr",
}


def rpbm(tensor_maps, mixtimes, mask, difftimes=None, method="dictionary", dictionary=None, seed=None, qc=False):
    """RPBM fit of the time-dependent radial diffusivity.

    tensor_maps: maps of `fit_tensor` ({name: volume}), holding `<protocol>_e1` and `<protocol>_RD`
    mixtimes: {protocol: mixing time}; the protocols used, sorted by mixing time
    mask: voxels to fit (e.g. the denoising foreground mask); holes filled slice by slice
    difftimes: diffusion times (ms), one per protocol; default: mixing time + `DIFFTIME_OFFSET`
    method, dictionary, seed: see `rpbm.fit_rpbm`
    qc: fit only voxels where RD (mostly) decreases with time, instead of the mask
    D0 = mean axial diffusivity (e1) of the protocols after the first; voxels with a non-finite RD or D0 are
    not fitted.
    Returns maps {name: volume}: `RPBM_<param>`, `RPBM_u<param>` and the masks (old names).
    """
    from scipy import ndimage

    from . import rpbm as rp

    protocols = sorted(mixtimes, key=lambda p: mixtimes[p])
    if difftimes is None:
        difftimes = [mixtimes[p] + DIFFTIME_OFFSET for p in protocols]
    LOGGER.info("RPBM: protocols %s, diffusion times %s", protocols, list(difftimes))
    header = tomio.asvolume(tensor_maps[protocols[0] + "_RD"]).header

    def volume(arr):
        return tomio.Volume(np.asarray(arr), **header)

    mask = ndimage.binary_fill_holes(np.asarray(mask) > 0, axes=(0, 1))
    AD = np.stack([np.asarray(tensor_maps[p + "_e1"]) for p in protocols], axis=-1)
    RD = np.stack([np.asarray(tensor_maps[p + "_RD"]) for p in protocols], axis=-1)
    D0 = np.nanmean(AD[..., 1:], axis=-1)
    uD0 = np.nanstd(AD[..., 1:], axis=-1, ddof=1)

    finite_mask = np.all(np.isfinite(RD), axis=-1) & np.isfinite(D0)
    if qc:
        # RD decreasing, up to 1 step increasing by more than 1% of its median
        RDmed = np.nanmedian(RD, axis=-1)
        viol = np.sum(np.diff(RD, axis=-1) > 0.01 * RDmed[..., np.newaxis], axis=-1)
        decreasing = RD[..., 0] >= RD[..., -1] - 0.005 * RDmed
        valid_mask = finite_mask & decreasing & (viol <= 1) & (RDmed > 0)
    else:
        valid_mask = finite_mask & mask

    params, errors = rp.fit_rpbm(RD, D0, uD0, valid_mask, difftimes, method=method, dictionary=dictionary, seed=seed)
    maps = {}
    for key, name in RPBM_NAMES.items():
        maps[f"RPBM_{name}"] = volume(params[key])
    for key, name in RPBM_NAMES.items():
        maps[f"RPBM_u{name}"] = volume(errors[key])
    maps["denoised_mask"] = volume(mask)
    maps["finite_mask"] = volume(finite_mask)
    maps["valid_mask"] = volume(valid_mask)
    return maps


def first_readout(series_list):
    """magnitude series of the first readout of each protocol (tensor input when DOFS is skipped)

    One image per direction for AIM data (rows of the first readout kept). Saturated voxels are not excluded.
    """
    out = []
    for series in series_list:
        readout = min(series.table.unique("readout"))
        group = series.select(series.table.readout == readout)
        signal = tomio.Volume(np.abs(np.asarray(group.signal)), **group.signal.header)
        out.append(group.with_signal(signal))
    return out


def rpbm_mask(series_list):
    """RPBM fit mask: foreground of the b-min image, first readout of the smallest mixing time

    (the `<protocol>_ro<readout>_mask` map of `denoise`, computed on the images before denoising)
    """
    series = min(series_list, key=lambda s: s.params.get("mixtime", 0))
    readout = min(series.table.unique("readout"))
    group = series.select(series.table.readout == readout)
    return dn.foreground_mask(group.image(group.bmin()))


def run(
    series_list,
    *,
    denoise=True,
    register=False,
    dofs=True,
    tensor=True,
    rpbm=False,
    coeff=1.3,
    dofs_params=None,
    tensor_params=None,
    rpbm_params=None,
):
    """chain the processing stages, with switches for the optional blocks (overview Â§3.3)

    series_list: parsed series (target `dwi`)
    dofs: skipped (with a message) when a protocol has a single readout; without DOFS the tensor is fitted on
        the magnitude of the first readout (`first_readout`)
    rpbm: needs `tensor`; mask from `rpbm_mask`
    coeff: LPCA coefficient; dofs_params, tensor_params, rpbm_params: keyword arguments of `dofs`,
        `fit_tensor` and `rpbm`
    Returns {stage: output}, stages run only:
        "denoise": (series list, maps, images), "dofs": (water series list, maps), "tensor": maps,
        "rpbm": maps
    """
    stages = sys.modules[__name__]  # the switches shadow the stage functions
    if register:
        raise NotImplementedError("registration is not ported yet (phase 10)")
    if rpbm and not tensor:
        raise ValueError("rpbm needs the tensor fit")

    results = {}
    current = series_list
    if denoise:
        results["denoise"] = stages.denoise(current, coeff=coeff)
        current = results["denoise"][0]

    if dofs and any(len(s.table.unique("readout")) < 2 for s in current):
        LOGGER.info("DOFS skipped: single-readout protocol(s)")
        dofs = False
    if dofs:
        results["dofs"] = stages.dofs(current, **(dofs_params or {}))
        water = results["dofs"][0]
    else:
        water = first_readout(current)

    if tensor:
        results["tensor"] = fit_tensor(water, **(tensor_params or {}))
    if rpbm:
        mixtimes = {s.name: s.params["mixtime"] for s in water}
        mask = rpbm_mask(series_list)
        results["rpbm"] = stages.rpbm(results["tensor"], mixtimes, mask, **(rpbm_params or {}))
    return results


def roi(series_list):
    """reference image for ROI drawing and an empty ROI volume (uint8, same geometry)

    Reference: magnitude of the b-min image, first readout, of the protocol with the smallest mixing time.
    Returns: reference volume, roi volume.
    """
    series = min(series_list, key=lambda s: s.params.get("mixtime", 0))
    readout = min(series.table.unique("readout"))
    group = series.select(series.table.readout == readout)
    header = series.signal.header
    vol = np.abs(np.asarray(group.image(group.bmin())))
    return tomio.Volume(vol, **header), tomio.Volume(np.zeros(vol.shape, dtype=np.uint8), **header)
