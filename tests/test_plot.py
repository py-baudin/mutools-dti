import numpy as np

from mutools_dti import plot


def test_volumes_overview():
    rng = np.random.default_rng(0)
    vols = [rng.random((6, 5, 9)) + 1j * rng.random((6, 5, 9)), rng.random((6, 5, 9))]
    vols[1][0, 0, 0] = np.nan
    image = plot.volumes_overview(vols, axis=2, n=4)
    # 4 slices (x: 6, y: 5) per column (transposed), 2 columns
    assert image.size == (2 * 6, 4 * 5)
    assert image.mode == "RGBA"
    # bright values (> 127) are not wrapped around (old int8 cast)
    assert np.asarray(image)[..., 0].max() == 255


def test_checkerboard():
    a, b = np.zeros((4, 4, 2)), np.ones((4, 4, 2))
    cb = plot.make_checkerboard(a, b, size=2)
    assert cb[0, 0, 0] == 1 and cb[2, 0, 0] == 0 and cb[2, 2, 0] == 1  # as the old code: im2 at the origin
    assert cb.sum() == 16  # half of the voxels
    assert a.sum() == 0  # input unchanged


def test_plot_profiles():
    import matplotlib

    matplotlib.use("Agg")
    rng = np.random.default_rng(0)
    fig = plot.plot_profiles([rng.random((5, 6, 3)) + 1 for _ in range(3)], locs=[0.5], axis=1)
    assert len(fig.axes) == 3  # 2 panels + colorbar
