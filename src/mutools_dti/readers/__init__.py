"""DWI readers: data source -> list[DwiSeries] (one per protocol).

Each reader chooses the image names (opaque keys, D23) and fills the table fields used by the stages:
type, mixtime, readout, idir, bvalue, bmatrix (+ reader-specific fields).
"""

SOURCES = ("auto", "aim")


def read_dwi(stack, source="auto"):
    """list of DwiSeries from a dicomstack.DicomStack"""
    from . import siemens_aim

    if source == "auto":
        if siemens_aim.is_aim(stack):
            source = "aim"
        else:
            raise ValueError("Unknown DWI data source (no AIM series found): use --source")
    if source == "aim":
        return siemens_aim.read(stack)
    raise ValueError(f"Unknown source: {source} (choices: {SOURCES})")
