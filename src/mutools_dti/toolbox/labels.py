"""Label files shipped with the package (copied from mutools.toolbox.common.labels)."""

from pathlib import Path

import tomio

DIR_LABELS = Path(__file__).parent / "label_files"


def list_labels():
    """label files `labels_<name>.txt`"""
    return sorted(DIR_LABELS.glob("labels_*.txt"))


def auto_labels(expr, required=False):
    """labels of the file `labels_<name>.txt` whose name equals `expr` (or one of `expr`), case-insensitive"""
    names = [expr.lower()] if isinstance(expr, str) else [e.lower() for e in expr]
    for path in list_labels():
        if path.stem[len("labels_"):].lower() in names:
            return tomio.read_labels(path)
    if required:
        raise RuntimeError(f"No matching label file found for: {names} (available: {available()})")
    return None


def available():
    return [path.stem[len("labels_"):] for path in list_labels()]
