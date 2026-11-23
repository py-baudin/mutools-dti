"""TEMPORARY adapter to mutools.fatwater.fwqpbo (compiled QPBO library), until Phase 10b (D3).

The only module importing mutools. Install with `pip install mutools-dti[fwqpbo]`.
"""

import numpy as np


def import_fwqpbo():
    try:
        from mutools.fatwater import fatmodel, fwqpbo
    except ImportError as exc:
        raise ImportError(
            "DOFS with method 'fwqpbo' needs mutools (temporary): pip install 'mutools-dti[fwqpbo]'"
        ) from exc
    return fwqpbo, fatmodel


def mutools_fat_model(model, fatmodel):
    """the mutools fat model with the same name and peaks as `model` (a mutools_dti FatModel)"""
    ref = fatmodel.get_fat_model(type(model).__name__)
    same = (
        np.allclose(ref.cshifts, model.cshifts)
        and np.allclose(ref.fractions(), model.fractions())
        and (ref.decays is None) == (model.decays is None)
    )
    if not same:
        raise ValueError(f"Fat model {model} differs from mutools' model of the same name")
    return ref


def reconstruct(echo_times, images, *, mask, fat_model, field_strength, pixel_spacing, return_arguments, **kwargs):
    """mutools.fatwater.fwqpbo.reconstruct on plain arrays; returns plain arrays"""
    fwqpbo, fatmodel = import_fwqpbo()
    return fwqpbo.reconstruct(
        echo_times,
        [np.asarray(image) for image in images],
        mask=np.asarray(mask),
        field_strength=field_strength,
        fat_model=mutools_fat_model(fat_model, fatmodel),
        pixel_spacing=pixel_spacing,
        return_arguments=return_arguments,
        **kwargs,
    )
