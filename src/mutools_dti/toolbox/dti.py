"""machines programs (thin wrappers: numerics in the library modules)."""

import machines as ma
import tomio

from .. import invalid as iv

from .dicom import dicom_filter, dicom_loader
from .handlers import (
    data_rows,
    data_to_series,
    default_handler,
    format_info,
    invalid_name,
    series_to_data,
)

# dicom filter for the DWI series
dicom_filter_dwi = ma.machine(dicom_filter, output="stack_dwi")


@ma.machine()
@ma.input("stack", "stack_dwi")
@ma.output("dti_parsed", handler=default_handler)
@ma.parameter("source", ma.Choice(["auto", "aim"]), default="auto", help="DWI data source")
def dti_parse(stack, source):
    """parse DWI DICOM data"""
    from ..readers import read_dwi

    series_list = read_dwi(stack["stack"], source=source)
    for series in series_list:
        print(f"Parsed {series.name}: {len(series)} images")
    return series_to_data(series_list)


prog_parse_dti = [dicom_loader, dicom_filter_dwi, dti_parse]


@ma.machine(output="bruker_scans")
@ma.parameter("path", type=ma.Path(), help="Path to the ParaVision study folder (required)")
@ma.parameter("scans", int, nargs=-1, default=None, help="Scan numbers (E<n>; default: every diffusion scan)")
@ma.parameter("match", default=None, help="Substring of the scan name (or prefix:..., suffix:...)")
def bruker_loader(path, scans, match):
    """select the diffusion scans of a ParaVision study"""
    from ..readers import bruker

    selected = bruker.select_scans(path, scans=list(scans) if scans else None, match=match)
    return {"scans": selected}


@ma.machine()
@ma.input("scans", "bruker_scans")
@ma.output("dti_parsed", handler=default_handler)
def dti_parse_bruker(scans):
    """parse Bruker ParaVision DWI data (2dseq, visu_pars, method)"""
    from ..readers import bruker

    series_list = bruker.read(scans["scans"])
    for series in series_list:
        print(f"Parsed {series.name}: {len(series)} images")
    return series_to_data(series_list)


prog_parse_bruker = [bruker_loader, dti_parse_bruker]


@ma.machine()
@ma.input("data", "dti_parsed", handler=default_handler)
@ma.parameter("coeff", float, default=1.3, help="LPCA threshold coefficient")
@ma.output("dti_denoised", handler=default_handler)
def dti_denoise(data, coeff):
    """denoise data with LPCA"""
    from .. import pipeline

    series_list, _ = data_to_series(data)
    denoised, maps, images = pipeline.denoise(series_list, coeff=coeff)
    out = series_to_data(denoised, maps)
    out["images"] = images
    return out


@ma.machine()
@ma.input("input", ["dti_denoised", "dti_parsed"], handler=default_handler, default="dti_denoised")
@ma.output("dti_registered", handler=default_handler)
@ma.parameter("preset", ma.Choice(["old", "rigid", "affine", "bspline"]), default="rigid", help="registration settings")
@ma.parameter("config", ma.Path(), default=None, help="tomio.elastix settings file (replaces the preset)")
@ma.parameter(
    "shot",
    default="protocol",
    help="images sharing one transformation: protocol, none (each image), or a table field (e.g. idir: readouts)",
)
def dti_register(input, preset, config, shot):
    """in-plane registration onto the b-min image of the first readout of the first protocol (tomio.elastix)"""
    from .. import pipeline

    series_list, maps = data_to_series(input)
    settings = str(config) if config else preset
    registered, warped, transforms, images, figures = pipeline.register(
        series_list, maps, config=settings, shot=None if shot in (None, "", "none") else shot
    )
    out = series_to_data(registered, warped)
    out["info"]["transform"] = transforms
    out["images"] = images
    out["figures"] = figures
    return out


@ma.machine()
@ma.input("input", ["dti_registered", "dti_denoised"], handler=default_handler, default="dti_registered")
@ma.output("dti_snr_masked", handler=default_handler)
def dti_regmaskSNR(input):
    """SNR maps of the denoising (registered by default), NaN where saturated, and their mean over readouts"""
    from .. import pipeline

    series_list, maps = data_to_series(input)
    snr = pipeline.snr_maps(series_list, maps)
    return {"volumes": snr, "info": {"metadata": input["info"]["metadata"], **format_info()}}


@ma.machine()
@ma.input(
    "input", ["dti_registered", "dti_denoised", "dti_parsed"], handler=default_handler, default="dti_registered"
)
@ma.output("dti_dofs", handler=default_handler)
@ma.parameter("method", ma.Choice(["ideal"]), default="ideal", help="b0 fat/water separation method")
@ma.parameter("echoes", ma.Choice(["all", "pairs"]), default="all",
              help="per-direction separation: all echoes (weighted least squares) or echo pairs (dual echo)")
def dti_dofs(input, method, echoes):
    """Dixon olefinic fat suppression"""
    from .. import pipeline

    series_list, _ = data_to_series(input)
    pairs = "all" if echoes == "all" else pipeline.DOFS_PAIRS
    water, maps = pipeline.dofs(series_list, method=method, pairs=pairs)
    for series in water:
        # codes of the water images (one channel per direction, `idir` order)
        maps[invalid_name(series.name)] = series.invalid
    # metadata: table rows of the input STE images; volumes: derived maps only (no images)
    stes = [s.select(s.table.type == "STE") for s in series_list]
    out = series_to_data([s for s in stes if len(s)], maps, images=False)
    out["labels"] = {"labels_invalid": iv.labels()}
    return out


@ma.machine()
@ma.input(
    "input", ["dti_dofs", "dti_registered", "dti_denoised", "dti_parsed"], handler=default_handler, default="dti_dofs"
)
@ma.output("dti_fit", handler=default_handler)
@ma.parameter("avg", default="_wmap_weighted_mean", help="suffix of the DOFS water maps to fit")
@ma.parameter("testing", bool, default=False, help="also write the log-linear (LSQ) estimates")
@ma.parameter(
    "mask",
    ma.Choice(["positive", "otsu"]),
    default="positive",
    help="fitted voxels of the b-min image: positive, or also above its Otsu threshold (noise background)",
)
def dti_tensorcalc(input, avg, testing, mask):
    """Estimate diffusion tensors (input other than dti_dofs: magnitude of the first readout)"""
    from .. import pipeline

    series_list, _ = data_to_series(input)
    if series_list:
        # input with images (not DOFS maps)
        water = pipeline.first_readout(series_list)
    else:
        water = pipeline.dofs_series(data_rows(input), input["volumes"], suffix=avg)
    for series in water:
        print(f"Compute tensor for: {series.name}")
    maps = pipeline.fit_tensor(water, return_lsq=testing, mask=mask)
    # metadata: the input rows, unchanged
    return {
        "volumes": maps,
        "info": {"metadata": input["info"]["metadata"], **format_info()},
        "labels": {"labels_invalid": iv.labels()},
    }


@ma.machine()
@ma.input("data", "dti_denoised", handler=default_handler)
@ma.output("roi_dti", handler=default_handler)
@ma.parameter("labels", ma.Path(), default=None, help="Label file (default: auto)")
@ma.parameter("no_labels", is_flag=True, help="Do not require a label file.")
def dti_roi(data, labels, no_labels):
    """Create empty ROI for segmentation from denoised DTI-b0 data."""
    import tomio

    from .. import pipeline
    from .labels import auto_labels

    series_list, _ = data_to_series(data)
    vol, roi = pipeline.roi(series_list)

    if no_labels:
        labels = None
    elif labels:
        labels = tomio.read_labels(labels)
    else:
        labels = auto_labels(ma.get_context().indices["roi_dti"], required=True)
    return {"volumes": {"vol": vol, "roi": roi}, "labels": {"labels": labels}, "info": format_info()}


@ma.machine()
@ma.input("data", "dti_fit", handler=default_handler)
@ma.input("mask", ["dti_denoised", "dti_parsed"], handler=default_handler, default="dti_denoised")
@ma.output("dti_rpbm", handler=default_handler)
@ma.parameter("difftimes", default=None, help="diffusion times in ms, comma-separated (default: protocol param difftime)")
@ma.parameter("QC", bool, default=False, help="fit voxels with a decreasing RD instead of the denoising mask")
@ma.parameter("fit_method", ma.Choice(["dictionary", "lsq"]), default="dictionary", help="fit method")
@ma.parameter("RPBM_dict", default="", help="dictionary file (.npz; default: generated, slow)")
@ma.parameter("seed", int, default=None, help="random seed (dictionary and matching noise)")
def dti_rpbm(data, mask, difftimes, QC, fit_method, RPBM_dict, seed):
    """Estimate RPBM parameters"""
    from .. import pipeline, rpbm

    if isinstance(difftimes, str):
        difftimes = [float(x) for x in difftimes.strip("[]").split(",")]

    rows = data_rows(data)
    protocols = {row["protocol"]: row.get("difftime") for row in rows.values()}
    missing = [p for p, t in protocols.items() if t is None]
    if missing:
        raise ValueError(f"{missing}: protocol parameter 'difftime' missing (older dti-parse output: re-run dti-parse)")
    first = min(protocols, key=lambda p: protocols[p])
    # denoising foreground mask: first protocol, first readout; computed if absent (e.g. `--mask dti_parsed`)
    mask_rows = data_rows(mask)
    readout = min(r["readout"] for r in mask_rows.values() if r["protocol"] == first)
    mask_name = pipeline.READOUT_NAME(protocol=first, readout=int(readout)) + "_mask"
    if mask_name in mask["volumes"]:
        mask_vol = mask["volumes"][mask_name]
    else:
        mask_vol = pipeline.rpbm_mask(data_to_series(mask)[0])

    dictionary = None
    if fit_method == "dictionary" and RPBM_dict:
        dictionary = rpbm.Dictionary.load(RPBM_dict)
        print(f"Dictionary loaded: {RPBM_dict}")
    elif fit_method == "dictionary":
        print("No RPBM dictionary provided: generating one (slow).")

    maps = pipeline.rpbm(
        data["volumes"],
        protocols,
        mask_vol,
        difftimes=difftimes,
        method=fit_method,
        dictionary=dictionary,
        seed=seed,
        qc=QC,
    )
    return {
        "volumes": maps,
        "info": {"metadata": data["info"]["metadata"], **format_info()},
        "labels": {"labels_invalid": iv.labels()},
    }
