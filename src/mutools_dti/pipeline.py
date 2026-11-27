"""Processing stages on DwiSeries (plain functions; machines wrappers in toolbox/dti.py)."""

import dataclasses
import logging
import sys
import warnings

import numpy as np
import tomio

from . import denoise as dn
from . import invalid as iv
from . import plot
from .catalog import Formatter, NanoDB, constant_fields
from .series import DwiSeries

LOGGER = logging.getLogger(__name__)

# names of the per-readout maps: <protocol>_ro<readout>_<map>
READOUT_NAME = Formatter("{protocol}_ro{readout:02d}")
DENOISE_MAPS = ("mask", "sigma2", "mSNR_b0", "mSNR_b400")


def denoise(series_list, coeff=1.3, overviews=True):
    """LPCA denoising, per protocol and readout (b-min image first).

    Voxels invalid in any image of the readout (D24) are left out of the noise estimation and of the LPCA
    patches, and keep their values. Background (outside the foreground mask of the readout's b-min image) is
    flagged `background` in every image of the readout.
    Returns: denoised series (same tables, invalid codes completed), maps {name: volume} and overview images
    {name.png: PIL image}; names `<protocol>_ro<readout>_<map>`.
    """
    denoised_list, maps, images = [], {}, {}
    for series in series_list:
        signal = np.array(series.signal)
        background = []
        for readout, group in series.groupby("readout"):
            title = READOUT_NAME(protocol=series.name, readout=int(readout))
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


def protocol_key(series):
    """sort key of the protocols: diffusion time, then mixing time (missing values last)"""
    return tuple((series.params.get(k) is None, series.params.get(k) or 0) for k in ("difftime", "mixtime"))


def reference_group(series_list):
    """reference images: first protocol (`protocol_key`), its first readout.

    Returns (protocol series, first-readout sub-series, position of its b-min image in the sub-series). Used
    for the registration reference, the RPBM mask and the ROI reference.
    """
    series = min(series_list, key=protocol_key)
    readout = min(series.table.unique("readout"))
    group = series.select(series.table.readout == readout)
    return series, group, group.bmin()


def reference_image(series_list):
    """registration reference: (series, image name) of the b-min image of `reference_group`"""
    series, group, position = reference_group(series_list)
    return series, group.images[position]


def _shots(series, shot):
    """lists of image positions sharing one transformation: one per image, per value of the field `shot`, or
    all the images of the protocol ("protocol")"""
    if shot is None:
        return [[i] for i in range(len(series))]
    if shot == "protocol":
        return [list(range(len(series)))]
    values = [row[shot] for row in series.table.values()]
    return [[i for i, v in enumerate(values) if v == value] for value in dict.fromkeys(values)]


def _magnitude_sum(series, positions):
    """sum of the magnitudes of some images (3d volume, geometry of the series)"""
    total = np.sum(np.abs(np.asarray(series.signal)[..., positions]), axis=-1)
    return tomio.Volume(total, **series.image(positions[0]).header)


def register(series_list, maps=None, config="rigid", shot="protocol", overviews=True):
    """in-plane registration of every image onto the reference image (`reference_image`)

    shot: None (one transformation per image), "protocol" (one per protocol), or a table field (e.g. "idir"):
        the images of a protocol sharing its value (e.g. the readouts of one shot, which share the motion)
        share one transformation, estimated on their summed magnitude against the summed magnitude of the
        reference image's group (that group is not moved). Dataset 1: "protocol" is best (phase 10).
    Images are resampled on the reference grid (cubic spline), their cause codes by nearest neighbour; voxels
    mapped outside the moving image are flagged `outside_fov`. The per-readout maps of `denoise` found in `maps`
    (`<protocol>_ro<readout>_<map>`) follow the transformation of the readout's b-min image (the image they
    were computed from); other maps are dropped.
    config: tomio.elastix settings or `registration.PRESETS` name (default: "rigid", MI + foreground mask; "old": the old settings `registration.CONFIG`)
    Returns: registered series (same tables), warped maps, transformations {image name: serialized} (none for
    the images not moved), overview images {name.png: PIL image} and profile figures {name.png: figure}.
    """
    from . import registration as rg

    maps = maps or {}
    ref_series, ref_name = reference_image(series_list)
    ref = ref_series.image(ref_name)
    header = ref.header
    ref_shot = next(s for s in _shots(ref_series, shot) if ref_series.index(ref_name) in s)
    fixed = ref if shot is None else _magnitude_sum(ref_series, ref_shot)
    LOGGER.info("Registration reference: %s", ref_name)

    registered_list, warped, transforms, images, figures = [], {}, {}, {}, {}
    for series in series_list:
        names = series.images
        shots = [s for s in _shots(series, shot) if not (series is ref_series and s == ref_shot)]
        LOGGER.info("Registering: %s (%d images, %d transformations)", series.name, sum(map(len, shots)), len(shots))
        moving_vols = [series.image(s[0]) if shot is None else _magnitude_sum(series, s) for s in shots]
        trans = rg.estimate(fixed, moving_vols, config=config)

        shape = tuple(ref.shape) + (len(series),)
        signal = np.zeros(shape, dtype=series.signal.dtype)
        codes = iv.empty(shape)
        moving = []
        for positions, tr in zip(shots, trans):
            for i in positions:
                signal[..., i] = rg.resample(tr, series.image(i))
                codes[..., i] = rg.warp(tr, series.invalid[..., i])
                iv.flag(codes[..., i], ~rg.field_of_view(tr, series.image(i)), iv.Cause.OUTSIDE_FOV)
                transforms[names[i]] = tr
                moving.append(i)
        if series is ref_series:
            for index in ref_shot:
                signal[..., index] = series.image(index)
                codes[..., index] = series.invalid[..., index]
        moving.sort()
        new = dataclasses.replace(
            series, signal=tomio.Volume(signal, **header), invalid=tomio.Volume(codes, **header)
        )
        registered_list.append(new)

        # per-readout maps: transformation of the readout's b-min image
        for readout, group in series.groupby("readout"):
            bmin_name = group.images[group.bmin()]
            prefix = READOUT_NAME(protocol=series.name, readout=int(readout))
            for suffix in DENOISE_MAPS:
                name = f"{prefix}_{suffix}"
                if name not in maps:
                    continue
                if bmin_name in transforms:
                    warped[name] = rg.warp(transforms[bmin_name], maps[name])
                else:
                    warped[name] = maps[name]  # reference image: unchanged

        if overviews and moving:
            before = [np.abs(np.asarray(series.image(i))) for i in moving]
            after = [np.abs(np.asarray(new.image(i))) for i in moving]
            refmag = np.abs(np.asarray(ref))
            for label, vols_ in [("original", before), ("registered", after)]:
                boards = [plot.make_checkerboard(refmag, vol, size=10) for vol in vols_]
                images[f"{series.name}-overview-{label}.png"] = plot.volumes_overview(boards, axis=2, n=4)
                figures[f"{series.name}-profiles-{label}.png"] = plot.plot_profiles(
                    [refmag] + vols_, title=f"{series.name} {label}", locs=[0.25, 0.5, 0.75]
                )
    return registered_list, warped, transforms, images, figures


def snr_maps(series_list, maps):
    """SNR maps of `denoise` (`<protocol>_ro<readout>_mSNR_b0`, `_mSNR_b400`), NaN where the readout's b-min
    image is saturated, and their mean magnitude over the readouts, `<protocol>_mSNR_b0_mean` (old
    `dti-regmaskSNR`, `mSNR_b0_tm<mixtime>`)"""
    out = {}
    for series in series_list:
        b0_maps = []
        for readout, group in series.groupby("readout"):
            prefix = READOUT_NAME(protocol=series.name, readout=int(readout))
            saturated = np.asarray(group.invalid[..., group.bmin()]) == iv.Cause.SATURATED
            for suffix in ("mSNR_b0", "mSNR_b400"):
                name = f"{prefix}_{suffix}"
                if name not in maps:
                    continue
                vol = np.array(maps[name], dtype=float)
                vol[saturated] = np.nan
                out[name] = tomio.Volume(vol, **maps[name].header)
                if suffix == "mSNR_b0":
                    b0_maps.append(out[name])
        if b0_maps:
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN voxels
                mean = np.nanmean(np.abs(np.stack(b0_maps, axis=-1)), axis=-1)
            out[f"{series.name}_mSNR_b0_mean"] = tomio.Volume(mean, **b0_maps[0].header)
    return out


def protocol_param(series, key):
    """protocol parameter written by the readers (`series.params`); error naming it when missing"""
    value = series.params.get(key)
    if value is None:
        raise ValueError(f"{series.name}: protocol parameter {key!r} missing (older dti-parse output: re-run dti-parse)")
    return value


def row_values(rows, key, series_name):
    """values of a row field (e.g. `echo_time`); error naming it when missing"""
    if any(row.get(key) is None for row in rows):
        raise ValueError(f"{series_name}: field {key!r} missing (older dti-parse output: re-run dti-parse)")
    return [row[key] for row in rows]


# DOFS defaults (AIM protocol)
DOFS_PAIRS = [(0, 4), (2, 5), (1, 3)]  # echo indices (`dti-dofs --echoes pairs`, version 1 method)
DOFS_CLIP = 5e4  # pair water/fat values above: invalid (`clipped`)
MIN_B0_ECHOES = 3  # b0 fit: minimum number of valid b-min echoes (4 unknowns, 2 equations per complex echo)
# names of the per-direction DOFS maps: <protocol>_idir<idir>_<map>
DOFS_DIR_NAME = Formatter("{protocol}_idir{idir:02d}")


def dofs(series_list, echo_times=None, field_strength=None, pairs="all", method="ideal"):
    """Dixon olefinic fat suppression of multi-readout STE series.

    B0 and R2* maps from the b-min images of the first protocol (`protocol_key`); then, for each
    protocol and direction (`idir`), water/fat maps of each echo pair and their (weighted) mean. Echo i (index
    in `echo_times` and `pairs`) is the i-th readout in readout order, whatever the readout numbers; a pair
    index beyond the number of readouts is an error. All protocols must share one grid.
    pairs: "all" (default): one group of every readout of each direction, weighted least squares
    (`dofs.echo_weighted_ls`; the "pair" maps and the mean are that group's); or echo index groups (2 echoes:
    dual echo, e.g. `DOFS_PAIRS`, the version 1 method; more: weighted least squares).
    echo_times (ms, one per readout in readout order), field_strength (T): default from the data (row field
    `echo_time`, protocol param `field_strength`, written by the readers); an error if missing.

    Invalid voxels (D24): twitches (b-min readouts of the first protocol: `|v| < 0.65 median` over the
    readouts) and the DOFS foreground mask are flagged; the b0 fit skips the invalid echoes (NaN) and fits the
    foreground voxels with at least `MIN_B0_ECHOES` valid echoes (the others inherit the first cause of their
    echoes); a pair is invalid where one of its echoes is invalid, or clipped (`> DOFS_CLIP`); a
    direction is invalid where all its pairs are (first cause of the pairs).

    Returns: water series (one per protocol: one image per direction, the weighted-mean water map, NaN where
    invalid; rows = the first-readout row of each direction; `invalid` = codes of the directions) and maps
    {name: volume}, names `<protocol>_...` (old names).
    """
    series_list = [s.select(s.table.type == "STE") for s in series_list]
    series_list = sorted([s for s in series_list if len(s)], key=protocol_key)
    first = series_list[0]
    if any(s.signal.shape[:3] != first.signal.shape[:3] for s in series_list):
        raise ValueError("DOFS: all protocols must share one grid")

    codes = {s.name: np.array(s.invalid) for s in series_list}
    b0, maps = _dofs_b0(first, codes[first.name], echo_times, field_strength, method)
    # exclusions of the b0 step apply to every protocol
    for series in series_list:
        iv.flag(codes[series.name], ~b0["foreground"][..., np.newaxis], iv.Cause.BACKGROUND_DOFS)
        iv.inherit(codes[series.name], b0["unfitted"][..., np.newaxis])

    water_list = []
    for series in series_list:
        water, dir_maps = _dofs_directions(series, codes[series.name], b0, echo_times, field_strength, pairs)
        water_list.append(water)
        maps.update(dir_maps)
    return water_list, maps


def _dofs_b0(first, codes, echo_times, field_strength, method):
    """b=0 fat/water separation (b-min images of `first`): twitches, foreground mask, B0/R2* fit.

    codes: invalid codes of `first` (updated in place: `twitch`, `background_dofs`).
    Returns {"fit": `fw.dofs_b0` result, "foreground", "fitmask", "unfitted": cause of the foreground
    voxels not fitted (too few valid echoes; 0 where fitted)} and the b0 maps (geometry of `first`).
    """
    from .fatwater import dofs as fw

    def volume(arr):
        return tomio.Volume(np.asarray(arr), **first.signal.header)

    name = first.name
    LOGGER.info("Fat/water separation (b0): %s", name)
    signal = np.asarray(first.signal)
    bmin = min(first.table.unique("bvalue"))
    rows = list(first.table.values())
    # echo i = i-th b-min readout in readout order
    bmin_pos = sorted((i for i, row in enumerate(rows) if row["bvalue"] == bmin), key=lambda i: rows[i]["readout"])
    if echo_times is None:
        echo_times = row_values([rows[i] for i in bmin_pos], "echo_time", name)
    if field_strength is None:
        field_strength = protocol_param(first, "field_strength")
    LOGGER.info("b0: echo times %s ms, field strength %.4f T", list(echo_times), field_strength)
    # copies: the NaNs below are for the b0 maps only, not the per-direction DOFS (B4)
    bminvols = [np.array(signal[..., i]) for i in bmin_pos]
    foreground = fw.foreground_mask(bminvols)
    # muscle twitches: signal drop in one readout
    bmin_median = np.median(np.abs(np.stack(bminvols, axis=-1)), axis=-1)
    twitch = np.stack([np.abs(vol) < 0.65 * bmin_median for vol in bminvols], axis=-1)
    sub = codes[..., bmin_pos]
    iv.flag(sub, twitch, iv.Cause.TWITCH)
    codes[..., bmin_pos] = sub
    iv.flag(codes, ~foreground[..., np.newaxis], iv.Cause.BACKGROUND_DOFS)

    # b0 fit: invalid echoes skipped (NaN), voxels with too few valid echoes not fitted
    bmin_codes = codes[..., bmin_pos]
    for k, vol in enumerate(bminvols):
        vol[bmin_codes[..., k] != 0] = np.nan
    fitmask = foreground & (np.sum(bmin_codes == 0, axis=-1) >= MIN_B0_ECHOES)
    LOGGER.info("b0 fit: %d voxels (foreground: %d)", fitmask.sum(), foreground.sum())
    spacing = np.array(first.signal.spacing)
    fit = fw.dofs_b0(echo_times, bminvols, mask=fitmask, B0=field_strength, spacing=spacing, method=method)

    maps = {
        "nanmask": volume(twitch),
        name + "_b0_mask": volume(fitmask),
        name + "_b0_ffmap": volume(fw.make_ffmap(fit["wmap"], fit["fmap"], fitmask)),
        name + "_b0_wmap": volume(fit["wmap"]),
        name + "_b0_fmap": volume(fit["fmap"]),
        name + "_b0_B0map": volume(fit["b0map"]),
        name + "_b0_r2star": volume(fit["r2star"]),
        name + "_b0_ws": volume(fit["ws"]),
        name + "_b0_resids": volume(fit["resids"]),
    }
    unfitted = np.where(fitmask, 0, iv.first_cause(bmin_codes))
    b0 = {"fit": fit, "foreground": foreground, "fitmask": fitmask, "unfitted": unfitted}
    return b0, maps


DOFS_PAIR_NAME = Formatter("{protocol}_pair{pair:1d}_idir{idir:02d}")


def _dofs_directions(series, codes, b0, echo_times, field_strength, pairs):
    """water/fat maps of each echo pair and their (weighted) mean, for each direction of `series`.

    codes: invalid codes of `series` (after the b0 step); b0: first output of `_dofs_b0`.
    echo_times, field_strength: None: from the data (`dofs`).
    Returns the water series and the maps (geometry of `series`, B1).
    """
    from .fatwater import dofs as fw, dualecho

    LOGGER.info("Fat/water separation: %s", series.name)
    if field_strength is None:
        field_strength = protocol_param(series, "field_strength")
    header = series.signal.header

    def volume(arr):
        return tomio.Volume(np.asarray(arr), **header)

    signal = np.asarray(series.signal)
    spacing = np.array(series.signal.spacing)
    maps, rows, wmeans, dir_codes = {}, {}, [], []
    for idir, group in series.groupby("idir"):
        # echo i = i-th readout of the direction in readout order
        readouts = [row["readout"] for row in group.table.values()]
        positions = [series.index(group.images[k]) for k in np.argsort(readouts, kind="stable")]
        # echo groups: the given pairs, or one group of every readout of the direction ("all", least squares)
        groups = [tuple(range(len(positions)))] if pairs == "all" else pairs
        if max(max(pair) for pair in groups) >= len(positions):
            raise ValueError(f"DOFS: echo pairs {groups} need more readouts than {len(positions)} ({series.name})")
        vols = [signal[..., i] for i in positions]
        bvalue = min(group.table.unique("bvalue"))
        times = echo_times
        if times is None:
            times = row_values([series.table[series.images[i]] for i in positions], "echo_time", series.name)

        wmaps, fmaps, ffmaps, pair_codes = [], [], [], []
        valid = [codes[..., i] == 0 for i in positions]
        for pair in groups:
            wmap, fmap = fw.dofs(times, vols, b0["fit"], bvalue, pairs=[pair], B0=field_strength, valid=valid,
                                 spacing=spacing)
            ffmaps.append(fw.make_ffmap(wmap, fmap, b0["fitmask"]))  # foreground mask (B2)
            # invalid echoes of the pair (of a larger group: fewer than MIN_WEIGHTED_ECHOES valid), then clipping
            # (outliers, "binning issues")
            pcode = iv.first_cause(codes[..., [positions[echo] for echo in pair]])
            if len(pair) > 2:
                pcode[np.sum([valid[echo] for echo in pair], axis=0) >= dualecho.MIN_WEIGHTED_ECHOES] = 0
            iv.flag(pcode, (wmap > DOFS_CLIP) | (fmap > DOFS_CLIP), iv.Cause.CLIPPED)
            iv.flag(pcode, ~(np.isfinite(wmap) & np.isfinite(fmap)), iv.Cause.NO_DUALECHO)
            wmaps.append(wmap)
            fmaps.append(fmap)
            pair_codes.append(pcode)
        for p in range(len(groups)):
            wmaps[p][pair_codes[p] != 0] = np.nan
            fmaps[p][pair_codes[p] != 0] = np.nan
            prefix = DOFS_PAIR_NAME(protocol=series.name, pair=p + 1, idir=int(idir))
            maps[prefix + "_wmap"] = volume(wmaps[p])
            maps[prefix + "_fmap"] = volume(fmaps[p])
            maps[prefix + "_ffmap"] = volume(ffmaps[p])

        pair_codes = np.stack(pair_codes, axis=-1)
        avg = fw.average_pairs(wmaps, [pc != 0 for pc in np.moveaxis(pair_codes, -1, 0)], spacing)
        dcode = np.where(np.all(pair_codes != 0, axis=-1), iv.first_cause(pair_codes), 0).astype(iv.DTYPE)
        prefix = DOFS_DIR_NAME(protocol=series.name, idir=int(idir))
        maps[prefix + "_wmap_mean"] = volume(avg["mean"])
        for p, weight in enumerate(avg["weights"]):
            maps[prefix + f"_wmap_weights_{p + 1}"] = volume(weight)
        maps[prefix + "_wmap_weighted_mean"] = volume(avg["weighted_mean"])

        first_row = group.table[group.images[int(np.argmin(readouts))]]
        rows[prefix] = dict(first_row)
        wmeans.append(np.where(dcode == 0, avg["weighted_mean"], np.nan))
        dir_codes.append(dcode)
        LOGGER.debug("%s: %s", prefix, iv.counts(dcode))

    water = tomio.Volume(np.stack(wmeans, axis=-1), **header)
    invalid = np.stack(dir_codes, axis=-1)
    LOGGER.info("Water series %s, invalid voxels (any direction): %s", series.name, iv.counts(iv.first_cause(invalid)))
    return DwiSeries(series.name, water, rows, params=dict(series.params), invalid=invalid), maps


def dofs_series(rows, maps, suffix="_wmap_weighted_mean"):
    """water series from stored DOFS maps (inverse of the naming in `dofs`).

    rows: {image name: row} of the DOFS input (all readouts and directions), with `protocol` fields
    maps: {name: volume} holding the `<protocol>_idir<idir><suffix>` maps and `<protocol>_invalid` (codes of
        the directions, `idir` order, D24)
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
        params = constant_fields(table.values(), exclude=("protocol",))
        invalid = maps[f"{protocol}_invalid"]
        water_list.append(DwiSeries(protocol, signal, table, params=params, invalid=invalid))
    return water_list


TENSOR_MASKS = ("positive", "otsu")


def fit_tensor(series_list, return_lsq=False, mask="positive"):
    """Diffusion tensor fit and metrics, one fit per protocol (`protocol_key` order).

    series_list: magnitude series, one image per diffusion direction (e.g. the DOFS water series); the
        b-matrices are read from the table (field `bmatrix`, Siemens order).
    mask: voxels fitted, from the b-min image: "positive": voxels > 0 (enough when the background is zero or
        negative, e.g. DOFS water maps); "otsu": also above the Otsu threshold of its positive voxels (images
        with a positive noise background, e.g. ParaVision magnitude images).
    Invalid voxels (D24): a voxel is fitted only if all its images are valid (`series.invalid`) and positive
    (a zero signal: `bad_signal`, E6); `<protocol>_invalid` holds the first cause of each voxel (images, then
    `bad_signal`, `below_otsu`, `not_converged`, `negative_eigenvalue`); `_mask` = the fitted voxels (tensor,
    S0, residual maps there, converged or not); metrics NaN at every invalid voxel.
    Returns maps {name: volume}, names `<protocol>_<map>` (old names); `_lsq` maps with `return_lsq`.
    """
    from . import tensor
    from .bmatrix import siemens_to_rows

    if mask not in TENSOR_MASKS:
        raise ValueError(f"Unknown tensor mask: {mask!r} (choices: {TENSOR_MASKS})")
    maps = {}
    for series in sorted(series_list, key=protocol_key):
        title = series.name
        LOGGER.info("Tensor fit: %s", title)
        header = series.signal.header

        def volume(arr):
            return tomio.Volume(np.asarray(arr), **header)

        vols = [np.asarray(series.image(i)) for i in range(len(series))]
        bmat = siemens_to_rows([row["bmatrix"] for row in series.table.values()])
        bmin = vols[series.bmin()]
        codes = iv.first_cause(series.invalid)
        with np.errstate(invalid="ignore"):
            iv.flag(codes, ~tensor.fittable(np.stack(vols)), iv.Cause.BAD_SIGNAL)
        if mask == "otsu":
            threshold = tensor.otsu_threshold(bmin[codes == 0])
            iv.flag(codes, ~(bmin > threshold), iv.Cause.BELOW_OTSU)
            LOGGER.info("Tensor mask (Otsu): threshold %.4g", threshold)
        fitted = codes == 0
        LOGGER.info("Tensor fit: %d voxels; excluded: %s", fitted.sum(), iv.counts(codes))

        fit = tensor.tensor_calc(vols, bmat, mask=fitted, return_lsq=return_lsq)
        S0, D, resid, converged = fit[-4:]
        metrics, valid = tensor.dti_metrics(D, fitted)
        iv.flag(codes, fitted & ~converged, iv.Cause.NOT_CONVERGED)
        iv.flag(codes, fitted & ~valid, iv.Cause.NEGATIVE_EIGENVALUE)
        bad = codes != 0

        def masked(arr):
            arr = np.array(arr, dtype=float)
            arr[bad] = np.nan
            return volume(arr)

        if return_lsq:
            metrics_lsq, _ = tensor.dti_metrics(fit[1], fitted)
            maps[title + "_S0_lsq"] = volume(np.where(fitted, fit[0], np.nan))
            for name in ["MD", "FA", "e1", "e2", "e3"]:
                maps[title + f"_{name}_lsq"] = volume(np.where(fitted, metrics_lsq[name], np.nan))

        maps[title + "_mask"] = volume(fitted)
        maps[title + "_S0_fit"] = volume(np.where(fitted, S0, np.nan))
        maps[title + "_tensor"] = volume(np.where(fitted[..., np.newaxis], D, np.nan))
        maps[title + "_resids"] = volume(np.where(fitted, resid, np.nan))
        for name in ["MD", "e1", "e2", "e3"]:
            maps[title + f"_{name}"] = masked(metrics[name])
        maps[title + "_RD"] = masked(metrics["Drad"])
        maps[title + "_FA"] = masked(metrics["FA"])
        maps[title + "_valid_voxels"] = volume(~bad)
        maps[title + "_invalid"] = volume(codes)
    return maps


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


def rpbm(tensor_maps, protocols, mask, difftimes=None, method="dictionary", dictionary=None, seed=None, qc=False):
    """RPBM fit of the time-dependent radial diffusivity.

    tensor_maps: maps of `fit_tensor` ({name: volume}), holding `<protocol>_e1` and `<protocol>_RD`
    protocols: {protocol: diffusion time (ms, protocol param `difftime`)}; the protocols used, sorted by
        diffusion time
    mask: voxels to fit (e.g. the denoising foreground mask); holes filled slice by slice
    difftimes: diffusion times (ms) used instead, one per protocol in that order
    method, dictionary, seed: see `rpbm.fit_rpbm`
    qc: fit only voxels where RD (mostly) decreases with time, instead of the mask
    D0 = mean axial diffusivity (e1) of the protocols after the first.
    Invalid voxels (D24): voxels invalid in any protocol's tensor (`<protocol>_invalid`, when present; else a
    non-finite RD or D0) are not fitted; `RPBM_invalid` holds the first cause: tensor causes, `background`
    outside `mask`, `rpbm_qc`, `rpbm_outlier` (some parameter above its limit: that parameter is NaN).
    Returns maps {name: volume}: `RPBM_<param>`, `RPBM_u<param>`, the masks (old names) and `RPBM_invalid`.
    """
    from scipy import ndimage

    from . import rpbm as rp

    names = sorted(protocols, key=lambda p: protocols[p])
    if difftimes is None:
        difftimes = [protocols[p] for p in names]
    protocols = names
    LOGGER.info("RPBM: protocols %s, diffusion times %s", protocols, list(difftimes))
    header = tomio.asvolume(tensor_maps[protocols[0] + "_RD"]).header

    def volume(arr):
        return tomio.Volume(np.asarray(arr), **header)

    mask = ndimage.binary_fill_holes(np.asarray(mask) > 0, axes=(0, 1))
    AD = np.stack([np.asarray(tensor_maps[p + "_e1"]) for p in protocols], axis=-1)
    RD = np.stack([np.asarray(tensor_maps[p + "_RD"]) for p in protocols], axis=-1)
    D0 = np.nanmean(AD[..., 1:], axis=-1)
    uD0 = np.nanstd(AD[..., 1:], axis=-1, ddof=1)

    codes = iv.empty(mask.shape)
    for p in protocols:
        if p + "_invalid" in tensor_maps:
            iv.inherit(codes, np.asarray(tensor_maps[p + "_invalid"]))
    finite_mask = np.all(np.isfinite(RD), axis=-1) & np.isfinite(D0)
    iv.flag(codes, ~finite_mask, iv.Cause.BAD_SIGNAL)  # old tensor outputs (no codes): non-finite maps
    if qc:
        # RD decreasing, up to 1 step increasing by more than 1% of its median
        RDmed = np.nanmedian(RD, axis=-1)
        viol = np.sum(np.diff(RD, axis=-1) > 0.01 * RDmed[..., np.newaxis], axis=-1)
        decreasing = RD[..., 0] >= RD[..., -1] - 0.005 * RDmed
        iv.flag(codes, ~(decreasing & (viol <= 1) & (RDmed > 0)), iv.Cause.RPBM_QC)
    else:
        iv.flag(codes, ~mask, iv.Cause.BACKGROUND)
    valid_mask = codes == 0

    params, errors = rp.fit_rpbm(RD, D0, uD0, valid_mask, difftimes, method=method, dictionary=dictionary, seed=seed)
    maps = {}
    for key, name in RPBM_NAMES.items():
        maps[f"RPBM_{name}"] = volume(params[key])
    for key, name in RPBM_NAMES.items():
        maps[f"RPBM_u{name}"] = volume(errors[key])
    outlier = valid_mask & np.any([~np.isfinite(params[key]) for key in RPBM_NAMES], axis=0)
    iv.flag(codes, outlier, iv.Cause.RPBM_OUTLIER)
    maps["denoised_mask"] = volume(mask)
    maps["finite_mask"] = volume(finite_mask)
    maps["valid_mask"] = volume(valid_mask)
    maps["RPBM_invalid"] = volume(codes)
    return maps


def first_readout(series_list):
    """magnitude series of the first readout of each protocol (tensor input when DOFS is skipped)

    One image per direction for AIM data (rows of the first readout kept). The invalid codes are kept (saturated
    voxels are excluded by `fit_tensor`, D24).
    """
    out = []
    for series in series_list:
        readout = min(series.table.unique("readout"))
        group = series.select(series.table.readout == readout)
        signal = tomio.Volume(np.abs(np.asarray(group.signal)), **group.signal.header)
        out.append(group.with_signal(signal))
    return out


def rpbm_mask(series_list):
    """RPBM fit mask: foreground of the b-min image of `reference_group`

    (the `<protocol>_ro<readout>_mask` map of `denoise`, computed on the images before denoising)
    """
    _, group, position = reference_group(series_list)
    return dn.foreground_mask(group.image(position))


def run(
    series_list,
    *,
    denoise=True,
    register=True,
    dofs=True,
    tensor=True,
    rpbm=False,
    coeff=1.3,
    register_params=None,
    dofs_params=None,
    tensor_params=None,
    rpbm_params=None,
):
    """chain the processing stages, with switches for the optional blocks (overview §3.3)

    series_list: parsed series (target `dti_parsed`)
    dofs: skipped (with a message) when a protocol has a single readout; without DOFS the tensor is fitted on
        the magnitude of the first readout (`first_readout`)
    rpbm: needs `tensor`; mask from `rpbm_mask`
    coeff: LPCA coefficient; register_params, dofs_params, tensor_params, rpbm_params: keyword arguments of
        `register`, `dofs`, `fit_tensor` and `rpbm`
    Returns {stage: output}, stages run only:
        "denoise": (series list, maps, images), "register": (series list, maps, transforms, images, figures),
        "dofs": (water series list, maps), "tensor": maps, "rpbm": maps
    """
    stages = sys.modules[__name__]  # the switches shadow the stage functions
    if rpbm and not tensor:
        raise ValueError("rpbm needs the tensor fit")

    results = {}
    current = series_list
    if denoise:
        results["denoise"] = stages.denoise(current, coeff=coeff)
        current = results["denoise"][0]
    if register:
        maps = results["denoise"][1] if denoise else None
        results["register"] = stages.register(current, maps, **(register_params or {}))
        current = results["register"][0]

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
        protocols = {s.name: protocol_param(s, "difftime") for s in water}
        mask = rpbm_mask(series_list)
        results["rpbm"] = stages.rpbm(results["tensor"], protocols, mask, **(rpbm_params or {}))
    return results


def roi(series_list):
    """reference image for ROI drawing and an empty ROI volume (uint8, same geometry)

    Reference: magnitude of the b-min image of `reference_group`.
    Returns: reference volume, roi volume.
    """
    series, group, position = reference_group(series_list)
    header = series.signal.header
    vol = np.abs(np.asarray(group.image(position)))
    return tomio.Volume(vol, **header), tomio.Volume(np.zeros(vol.shape, dtype=np.uint8), **header)
