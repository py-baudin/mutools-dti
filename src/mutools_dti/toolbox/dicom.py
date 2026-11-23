"""DICOM loading machines (port of mutools.toolbox.common.dicom, dicomstack 2)."""

import machines as ma

AUTHORIZED_CLASS_UID = {
    "1.2.840.10008.5.1.4.1.1.4",  # MR Image Storage
    "1.2.840.10008.5.1.4.1.1.4.1",  # Enhanced MR Image Storage
}


@ma.machine(output="stack")
@ma.parameter("path", type=ma.Path(), help="Path to DICOM folder (required)")
def dicom_loader(path):
    """load dicom data"""
    import dicomstack

    stack = dicomstack.DicomStack(path)
    if not stack:
        raise ValueError("No DICOM data found")
    # keep only image data
    if not set(stack.unique("SOPClassUID")) & AUTHORIZED_CLASS_UID:
        raise ma.ExpectedError("No valid SOPClassUID found")
    stack = stack(stack.SOPClassUID.is_in(AUTHORIZED_CLASS_UID))
    return {"stack": stack}


@ma.machine(inputs="stack", output="")
@ma.parameter("series", int, nargs=-1, default=None, help="Filter by series number")
@ma.parameter("study", int, default=None, help="Filter by study number")
@ma.parameter("match", default=None, help="Substring of 'Series Description' (or prefix:..., suffix:...)")
def dicom_filter(stack, series, study, match):
    """Filter dicom data by series description, series and study numbers"""
    filters = {}
    stack = stack["stack"]
    if series is not None:
        filters["SeriesNumber"] = list(series)
    if study is not None:
        filters["StudyID"] = str(study)
    if match is not None:
        descr = stack.unique("SeriesDescription")
        if match.startswith("prefix:"):
            descr = [s for s in descr if s.startswith(match[7:])]
        elif match.startswith("suffix:"):
            descr = [s for s in descr if s.endswith(match[7:])]
        else:
            descr = [s for s in descr if match in s]
        filters["SeriesDescription"] = descr

    stack = stack(**filters)
    if not stack:
        raise ValueError("No DICOM data left after filtering")
    if len(stack.unique("StudyID")) > 1:
        print("Warning! Multiple DICOM studies found, this may cause errors.")
    return {"stack": stack}
