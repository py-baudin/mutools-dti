"""machines programs (thin wrappers: numerics in the library modules)."""

import machines as ma

from .dicom import dicom_filter, dicom_loader
from .handlers import data_rows, data_to_series, default_handler, series_to_data

# dicom filter for dwi
dicom_filter_dwi = ma.machine(dicom_filter, output="stack_dwi")


@ma.machine()
@ma.input("stack", "stack_dwi")
@ma.output("dwi", handler=default_handler)
@ma.parameter("source", ma.Choice(["auto", "aim"]), default="auto", help="DWI data source")
def dti_parse(stack, source):
    """parse DWI DICOM data"""
    from ..readers import read_dwi

    series_list = read_dwi(stack["stack"], source=source)
    for series in series_list:
        print(f"Parsed {series.name}: {len(series)} images")
    return series_to_data(series_list)


prog_parse_dti = [dicom_loader, dicom_filter_dwi, dti_parse]


@ma.machine()
@ma.input("data", "dwi", handler=default_handler)
@ma.parameter("coeff", float, default=1.3, help="LPCA threshold coefficient")
@ma.output("dti_denoised", handler=default_handler)
def dti_denoise(data, coeff):
    """denoise data with LPCA"""
    from .. import pipeline

    series_list, _ = data_to_series(data)
    denoised, maps, images = pipeline.denoise(series_list, coeff=coeff)
    # saturation masks stay in `dwi` (as the old layout)
    out = series_to_data(denoised, maps, satmask=False)
    out["images"] = images
    return out


@ma.machine()
@ma.input("data", "dti_registered", handler=default_handler)
@ma.output("dti_dofs", handler=default_handler)
@ma.parameter("method", ma.Choice(["fwqpbo"]), default="fwqpbo", help="b0 fat/water separation method")
def dti_dofs(data, method):
    """Dixon olefinic fat suppression"""
    from .. import pipeline

    series_list, _ = data_to_series(data)
    _, maps = pipeline.dofs(series_list, method=method)
    # old layout: table rows of the input (STE images), derived maps only
    stes = [s.select(s.table.type == "STE") for s in series_list]
    return series_to_data([s for s in stes if len(s)], maps, images=False)


@ma.machine()
@ma.input("data", "dti_dofs", handler=default_handler)
@ma.output("dti_fit", handler=default_handler)
@ma.parameter("avg", default="_wmap_weighted_mean", help="suffix of the DOFS water maps to fit")
@ma.parameter("testing", bool, default=False, help="also write the log-linear (LSQ) estimates")
def dti_tensorcalc(data, avg, testing):
    """Estimate diffusion tensors"""
    from .. import pipeline

    water = pipeline.dofs_series(data_rows(data), data["volumes"], suffix=avg)
    for series in water:
        print(f"Compute tensor for: {series.name}")
    maps = pipeline.fit_tensor(water, return_lsq=testing)
    # old layout: the input rows, unchanged
    return {"volumes": maps, "info": {"metadata": data["info"]["metadata"]}}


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
    return {"volumes": {"vol": vol, "roi": roi}, "labels": {"labels": labels}}


@ma.machine()
@ma.input("data", "dti_fit", handler=default_handler)
@ma.input("mask", "dti_denoised", handler=default_handler)
@ma.output("dti_rpbm", handler=default_handler)
@ma.parameter("difftimes", default=None, help="diffusion times in ms, comma-separated (default: mixtime + 16.3)")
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
    mixtimes = {row["protocol"]: row["mixtime"] for row in rows.values()}
    first = min(mixtimes, key=lambda p: mixtimes[p])
    # denoising foreground mask: first protocol, first readout
    mask_rows = data_rows(mask)
    mask_name = f"{first}_ro{min(r['readout'] for r in mask_rows.values() if r['protocol'] == first):02d}_mask"

    dictionary = None
    if fit_method == "dictionary" and RPBM_dict:
        dictionary = rpbm.Dictionary.load(RPBM_dict)
        print(f"Dictionary loaded: {RPBM_dict}")
    elif fit_method == "dictionary":
        print("No RPBM dictionary provided: generating one (slow).")

    maps = pipeline.rpbm(
        data["volumes"],
        mixtimes,
        mask["volumes"][mask_name],
        difftimes=difftimes,
        method=fit_method,
        dictionary=dictionary,
        seed=seed,
        qc=QC,
    )
    return {"volumes": maps, "info": {"metadata": data["info"]["metadata"]}}
