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
