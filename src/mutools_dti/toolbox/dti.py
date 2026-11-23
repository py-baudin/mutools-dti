"""machines programs (thin wrappers: numerics in the library modules)."""

import machines as ma

from .dicom import dicom_filter, dicom_loader
from .handlers import default_handler, series_to_data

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
