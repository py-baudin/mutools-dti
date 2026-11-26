import numpy as np
import pytest

from mutools_dti import denoise


def phantom(shape=(24, 24, 8), nvol=7, seed=0):
    """smooth positive images with different contrasts (b-min first)"""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    base = 300 * np.exp(-(x**2 + y**2) / 0.5) + 50
    decay = [1.0] + list(rng.uniform(0.4, 0.8, nvol - 1))
    return np.array([base * d * (1 + 0.2 * x * (i % 3 - 1)) for i, d in enumerate(decay)])


def add_noise(signal, sigma, rician, seed=1):
    rng = np.random.default_rng(seed)
    if rician:
        return np.abs(signal + sigma * rng.normal(size=signal.shape) + 1j * sigma * rng.normal(size=signal.shape))
    return signal + sigma * rng.normal(size=signal.shape)


@pytest.mark.parametrize("rician", [False, True])
def test_noise_estimation(rician):
    sigma = 10.0
    noisy = add_noise(phantom(), sigma, rician)
    sigma2, _, _ = denoise.noise_estimation(noisy[1:], spacing=(1, 1, 1), rician=rician)
    # median over the volume within 10 %
    assert np.median(sigma2) == pytest.approx(sigma**2, rel=0.1)


def test_rician_correction():
    # exact Rice moments -> Gaussian variance and SNR; per-voxel stop: a voxel's result does not depend on the others
    from scipy import stats

    sigma, snr = 3.0, np.array([1.5, 3.0, 8.0, 25.0])
    mean, var = stats.rice(snr, scale=sigma).stats(moments="mv")
    var2, snr2 = denoise.rician_correction(mean, var)
    assert np.allclose(snr2, snr, rtol=1e-3) and np.allclose(var2, sigma**2, rtol=1e-3)
    for i in range(snr.size):
        v, s = denoise.rician_correction(mean[i : i + 1], var[i : i + 1])
        assert v[0] == var2[i] and s[0] == snr2[i]
    v, s = denoise.rician_correction(np.array([5.0, 0.0]), np.array([0.0, 0.0]))  # zero variance: 0
    assert np.all(v == 0) and np.all(s == 0)


def test_foreground_mask():
    vol = np.zeros((10, 10, 4))
    vol[3:7, 3:7] = 100
    vol += np.linspace(0, 1, 400).reshape(vol.shape)  # unique values
    mask = denoise.foreground_mask(vol, pc=90)
    assert mask[5, 5, 2] and not mask[0, 0, 0]


def loop_patches(mags, sigma2, patch=4, coeff=2.3, exclude=None):
    """reference: per-patch loop of mutools.noise.lpca (select_patches, pca_denoise, merge_patches);
    `exclude`: voxels dropped from every patch"""
    nvol, shape = mags.shape[0], np.array(mags.shape[1:])
    flat = mags.reshape(nvol, -1)
    offsets = np.indices((patch,) * 3).reshape(3, -1).T - (patch - 1) // 2
    size = int(np.prod(shape))
    out = np.zeros((nvol, size))
    norm = np.zeros(size)
    for center in np.indices(shape).reshape(3, -1).T:
        coords = center + offsets
        coords = coords[np.all((coords >= 0) & (coords < shape), axis=1)]
        if exclude is not None:
            coords = coords[~exclude[tuple(coords.T)]]
        if not len(coords):
            continue
        idx = np.ravel_multi_index(coords.T, shape)
        values = flat[:, idx]
        d, w = np.linalg.eigh(values @ values.T / values.shape[1])
        keep = d > coeff**2 * sigma2.flat[np.ravel_multi_index(center, shape)]
        w = w[:, keep]
        weight = 1 / (1 + keep.sum())
        norm[idx] += weight
        out[:, idx] += (w @ (w.T @ values)) * weight
    with np.errstate(invalid="ignore"):
        return (out / norm).reshape(mags.shape)


def test_lpca_patches_vs_loop():
    mags = add_noise(phantom(shape=(9, 8, 5)), 10.0, rician=True)
    sigma2 = np.full(mags.shape[1:], 100.0)
    sigma2[:4] = 400.0  # spatially varying threshold
    ref = loop_patches(mags, sigma2, coeff=1.3)
    new = denoise.lpca_patches(mags, sigma2, coeff=1.3)
    assert np.allclose(new, ref, rtol=1e-12, atol=0)


def test_lpca_patches_chunks_identical():
    # E2: chunking and threads do not change the result (bitwise)
    mags = add_noise(phantom(shape=(9, 8, 5)), 10.0, rician=True)
    sigma2 = np.full(mags.shape[1:], 100.0)
    sigma2[:4] = 400.0
    ref = denoise.lpca_patches(mags, sigma2, coeff=1.3, workers=1, chunk=10**6)
    for workers, chunk in [(1, 1), (4, 1), (4, 80), (3, 100)]:
        new = denoise.lpca_patches(mags, sigma2, coeff=1.3, workers=workers, chunk=chunk)
        assert np.array_equal(new, ref, equal_nan=True)


@pytest.mark.parametrize("complex_data", [False, True])
def test_lpca_reduces_error(complex_data):
    truth = phantom()
    sigma = 15.0
    noisy = add_noise(truth, sigma, rician=True)
    if complex_data:
        noisy = noisy * np.exp(0.3j)
    sigma2 = np.full(truth.shape[1:], sigma**2)
    out = denoise.lpca_denoising(list(noisy), sigma2, coeff=1.3)
    assert len(out) == len(noisy) and np.iscomplexobj(out[0]) == complex_data
    if complex_data:
        assert np.allclose(np.angle(out[0]), 0.3)
    err_noisy = np.sqrt(np.mean((np.abs(noisy) - truth) ** 2))
    err_dn = np.sqrt(np.mean((np.abs(np.array(out)) - truth) ** 2))
    assert err_dn < 0.6 * err_noisy


def test_lpca_patches_exclude_vs_loop():
    mags = add_noise(phantom(shape=(9, 8, 5)), 10.0, rician=True)
    sigma2 = np.full(mags.shape[1:], 100.0)
    exclude = np.zeros(mags.shape[1:], bool)
    exclude[4, 4, 2] = exclude[0, 0, 0] = exclude[5, 4, 2] = True
    ref = loop_patches(mags, sigma2, coeff=1.3, exclude=exclude)
    new = denoise.lpca_patches(mags, sigma2, coeff=1.3, exclude=exclude)
    assert np.all(np.isnan(new[:, exclude]))
    assert np.allclose(new[:, ~exclude], ref[:, ~exclude], rtol=1e-12, atol=0)


def test_excluded_voxels_do_not_corrupt():
    # D24: the value of an excluded voxel has no effect on the other voxels
    noisy = add_noise(phantom(), 15.0, rician=True)
    exclude = np.zeros(noisy.shape[1:], bool)
    exclude[12, 12, 4] = exclude[3, 20, 1] = True
    corrupt = noisy.copy()
    corrupt[:, exclude] = 1e6
    results = []
    for data in (noisy, corrupt):
        sigma2, _, _ = denoise.noise_estimation(data[1:], spacing=(1, 1, 1), exclude=exclude)
        out = np.array(denoise.lpca_denoising(list(data), sigma2, coeff=1.3, exclude=exclude))
        results.append((sigma2, out))
    (s_a, out_a), (s_b, out_b) = results
    assert np.allclose(s_a, s_b, rtol=1e-10)
    assert np.allclose(out_a[:, ~exclude], out_b[:, ~exclude], rtol=1e-10)
    assert np.all(out_b[:, exclude] == 1e6)  # excluded voxels unchanged
    # no exclusion: same as before
    sigma2, _, _ = denoise.noise_estimation(noisy[1:], spacing=(1, 1, 1))
    s_none, _, _ = denoise.noise_estimation(noisy[1:], spacing=(1, 1, 1), exclude=np.zeros_like(exclude))
    assert np.array_equal(sigma2, s_none)
