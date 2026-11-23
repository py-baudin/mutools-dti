"""Overview images and QC figures (port of the used paths of mutools.utils.imageutils/arrayutils)."""

import numpy as np
from PIL import Image


def volumes_overview(volumes, n=10, axis=None):
    """PIL image: n regularly spaced slices of each volume (columns), stacked horizontally"""
    return stack_images([volume_overview(vol, n=n, axis=axis) for vol in volumes], how="horizontally")


def volume_overview(volume, n=10, axis=None):
    """PIL image: n regularly spaced slices of a 3d volume, stacked vertically.
    Magnitude of complex data; gray levels between the 1st and 99th percentiles (NaN: black)."""
    volume = np.asarray(volume)
    if np.iscomplexobj(volume):
        volume = np.abs(volume)
    if volume.ndim == 2:
        volume = volume[:, :, np.newaxis]
    elif volume.ndim != 3:
        raise ValueError("Only 2d/3d volumes are accepted")

    if axis is None:
        axis = int(np.argmin(volume.shape))
    finite = volume[~np.isnan(volume)]
    vmin, vmax = np.percentile(finite, 1), np.percentile(finite, 99)

    nslice = volume.shape[axis]
    nimg = min(nslice, int(n))
    step = nslice // nimg
    indices = (np.arange(nimg) - (nimg - 1) // 2) * step + (nslice - 1) // 2

    images = [gray_image(volume.take(i, axis=axis).swapaxes(0, 1), vmin, vmax) for i in indices]
    return stack_images(images, how="vertically")


def gray_image(arr, vmin, vmax):
    """RGBA PIL image of a 2d array, linear gray scale in [vmin, vmax]"""
    if vmin >= vmax:
        raise ValueError("Cannot have vmin >= vmax")
    rarr = (np.clip(arr, vmin, vmax) - vmin) / (vmax - vmin)
    rarr[np.isnan(rarr)] = 0
    return Image.fromarray((255 * rarr).astype(np.uint8)).convert("RGBA")


def stack_images(images, how="horizontally", background=(0, 0, 0, 255)):
    """stack PIL images (centered) horizontally or vertically"""
    if how == "horizontally":
        size = (sum(im.width for im in images), max(im.height for im in images))
        out = Image.new("RGBA", size, color=background)
        pos = 0
        for im in images:
            out.paste(im, (pos, (out.height - im.height) // 2))
            pos += im.width
    elif how == "vertically":
        size = (max(im.width for im in images), sum(im.height for im in images))
        out = Image.new("RGBA", size, color=background)
        pos = 0
        for im in images:
            out.paste(im, ((out.width - im.width) // 2, pos))
            pos += im.height
    else:
        raise ValueError(f"Unknown direction: {how}")
    return out


def make_checkerboard(im1, im2, *, size=10):
    """array with alternating cubes of side `size` from im1 and im2"""
    out = np.array(im1)
    im2 = np.asarray(im2)
    indices = np.indices(out.shape)
    mask = np.mod(np.sum(np.mod(indices, 2 * size) < size, axis=0), 2) > 0
    out[mask] = im2[mask]
    return out


def plot_profiles(images, locs=(0.5,), axis=1, title=""):
    """matplotlib figure: intensity profiles along `axis` for each image, and relative difference to the
    first image (registration QC)"""
    from matplotlib import pyplot as plt

    shape = images[0].shape
    indices = [tuple(int(shape[i] * loc) if i != axis else ... for i in range(len(shape))) for loc in locs]
    fig, axes = plt.subplots(nrows=len(locs), ncols=2, sharex=True, sharey=True, figsize=(10, 8), squeeze=False)
    for i, loc in enumerate(indices):
        profiles = np.stack([np.abs(np.asarray(im)[loc]) for im in images], axis=1)
        ax = axes[i, 0]
        ax.set_title(f"Profile location: {loc}")
        ax.imshow(profiles, aspect="auto", interpolation="nearest")
        ax.set_ylabel(f"Axis {axis + 1}")

        ax = axes[i, 1]
        ax.set_title("Difference from first image")
        im = ax.imshow(profiles / profiles[:, 0:1] - 1, aspect="auto", interpolation="nearest", vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set_ylabel(f"Axis {axis + 1}")
    for ax in axes[-1]:
        ax.set_xlabel("image index")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
