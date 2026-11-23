"""Random permeable barrier model (RPBM): fit of the time-dependent radial diffusivity.

Following:
    Novikov DS, Fieremans E, Jensen JH, Helpern JA. Random walks with barriers. Nature Physics 7, 508-514, 2011.
    Fieremans E, Lemberskiy G, Veraart J, Sigmund EE, Gyftopoulos S, Novikov DS. In vivo measurement of membrane
    permeability and myofiber size in human muscle using time-dependent diffusion tensor imaging and the random
    permeable barrier model. NMR in Biomedicine, 2016.

Adapted from the Matlab code https://github.com/NYU-DiffusionMRI/RPBM.

Units: times in ms, diffusivities as in the tensor maps (10^-3 mm^2/s).
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

LOGGER = logging.getLogger(__name__)

# dictionary defaults (old values)
GRID_SIZE = 1000  # (tau, zeta) pairs per sub-dictionary
NUM_DICT = 500  # sub-dictionaries
TAU_MAX = 1000  # ms
ZETA_MAX = 5
SNR = 30  # noise added to the dictionary when matching

# parameter maps: values above these are set to NaN (outliers)
CLIP = {
    "a_corr": 500,
    "kappa": 1,
    "SV": 1,
    "tau": 10000,
    "zeta": 10,
    "tortuosity": 20,
    "TD": 100000,
    "TR": 100000,
}


def rpbm_calc_dt(t, zeta):
    """normalized diffusivity D(t)/D0 of the RPBM, at the reduced time t (= time / tau)

    Limits: 1 for t -> 0, 1 / (1 + zeta) for t -> inf. Numerically wrong for t < 1e-5 (cancellation).
    """
    lambda_ = 1 + zeta
    sqrt_lambda = np.sqrt(lambda_)
    A = 2 * (sqrt_lambda - 1) / lambda_**2
    B = 2 * (sqrt_lambda - 1) * (sqrt_lambda - 2) / lambda_**3
    C = (8 * (sqrt_lambda - 1) ** 2 - zeta * sqrt_lambda) / lambda_**4

    def integrand(y):
        sqrt_y = np.sqrt(y)
        i_sqrt_y = 1j * sqrt_y
        denominator = (i_sqrt_y - 1) ** 2
        sqrt_inner = np.sqrt(1 + zeta / denominator)
        complex_term = 1 / (1 + zeta + 2j * sqrt_y * (i_sqrt_y - 1) * (1 - sqrt_inner))
        term3 = np.imag(complex_term)
        return (A * sqrt_y + C * y ** (3 / 2) + term3) * np.exp(-t * y) / y**2

    integral, _ = quad(integrand, 0, np.inf, limit=100, epsabs=1e-10, epsrel=1e-10)

    return (
        integral / (np.pi * t)
        + 1 / lambda_
        + 2 * A / np.sqrt(np.pi * t)
        + B / t
        - C * t ** (-3 / 2) / np.sqrt(np.pi)
    )


@dataclass
class Dictionary:
    """RPBM dictionary: `ndict` random sub-dictionaries of (tau, zeta) pairs and their D(t)/D0 curves

    tau, zeta: (gridsize, ndict); signal: (len(difftimes), gridsize, ndict)
    """

    difftimes: np.ndarray
    tau: np.ndarray
    zeta: np.ndarray
    signal: np.ndarray

    @property
    def ndict(self):
        return self.tau.shape[1]

    def save(self, file):
        np.savez(file, difftimes=self.difftimes, tau=self.tau, zeta=self.zeta, signal=self.signal)

    @classmethod
    def load(cls, file):
        """load a `.npz` dictionary (also the old files, which store `RD_signal` and no `difftimes`)"""
        with np.load(file) as data:
            signal = data["signal"] if "signal" in data else data["RD_signal"]
            difftimes = data["difftimes"] if "difftimes" in data else None
            return cls(difftimes, data["tau"], data["zeta"], signal)


def make_dictionary(difftimes, rng, gridsize=GRID_SIZE, ndict=NUM_DICT):
    """random RPBM dictionary (tau drawn first, then zeta, as the old code). Slow: about 1 ms per value."""
    tau = rng.rand(gridsize, ndict) * TAU_MAX
    zeta = rng.rand(gridsize, ndict) * ZETA_MAX
    signal = np.zeros([len(difftimes), gridsize, ndict])
    LOGGER.info("Generating RPBM dictionary: %d x %d x %d values", *signal.shape)
    for g in range(gridsize):
        for j in range(ndict):
            for i, t in enumerate(difftimes):
                signal[i, g, j] = rpbm_calc_dt(t / tau[g, j], zeta[g, j])
    return Dictionary(np.asarray(difftimes, dtype=float), tau, zeta, signal)


def match_robust(rd, dfix, dictionary, rng, snr=SNR):
    """best (tau, zeta) of each sub-dictionary for the RD curve `rd` (scaled by D0 = `dfix`, noise added)

    Returns: tau, zeta, arrays of size `ndict`.
    """
    noisy = dictionary.signal * dfix + rng.randn(*dictionary.signal.shape) * (3 / snr)
    diff = noisy - rd[:, np.newaxis, np.newaxis]
    sse = np.sum(diff * diff, axis=0)
    best = np.argmin(sse, axis=0)
    cols = np.arange(dictionary.ndict)
    return dictionary.tau[best, cols], dictionary.zeta[best, cols]


def rpbm_params(D0, tau, zeta, uD0, tau_bounds, zeta_bounds):
    """RPBM parameters and their uncertainties (element-wise, any array shape)

    uD0: uncertainty of D0; tau_bounds, zeta_bounds: (low, high) confidence bounds of tau and zeta.
    Returns two dicts {name: values}: parameters, uncertainties.
    """
    L = np.sqrt(D0 * tau)
    a = 2 * L / zeta
    kappa = D0 / (2 * L)
    SV = zeta * 2 / L
    TD = a**2 / (2 * D0)
    TR = a / (2 * kappa)
    a_corr = 6.29 / SV
    params = {
        "D0": D0,
        "tau": tau,
        "zeta": zeta,
        "tortuosity": 1 + zeta,
        "L": L,
        "a": a,
        "a_corr": a_corr,
        "kappa": kappa,
        "SV": SV,
        "TD": TD,
        "TR": TR,
    }

    tau_err = (tau_bounds[1] - tau) / 2
    zeta_err = (zeta_bounds[1] - zeta) / 2
    rel_D0 = uD0 / D0
    rel_tau = tau_err / tau
    rel_zeta = zeta_err / zeta

    L_err = 0.5 * np.sqrt(rel_D0**2 + rel_tau**2) * L
    a_err = 2 * np.sqrt((L_err / L) ** 2 + rel_zeta**2)
    kappa_err = 0.5 * np.sqrt((L_err / L) ** 2 + rel_D0**2)
    SV_err = 0.5 * np.sqrt((L_err / L) ** 2 + rel_zeta**2)
    # PARITY: as the old code (not the propagated error of a_corr = 6.29 / SV)
    a_corr_err = 6.29 / SV_err
    TD_err = 0.5 * np.sqrt((2 * a_err / a) ** 2 + rel_D0**2)
    TR_err = 0.5 * np.sqrt((a_err / a) ** 2 + (kappa_err / kappa) ** 2)
    errors = {
        "D0": uD0,
        "tau": tau_err,
        "zeta": zeta_err,
        "tortuosity": zeta_err,
        "L": L_err,
        "a": a_err,
        "a_corr": a_corr_err,
        "kappa": kappa_err,
        "SV": SV_err,
        "TD": TD_err,
        "TR": TR_err,
    }
    return params, errors


def fit_lsq(rd, dfix, difftimes):
    """least-squares (tau, zeta) of one RD curve, and their 95% confidence half-widths"""
    from scipy import stats
    from scipy.optimize import curve_fit

    def model(t, tau, zeta):
        return dfix * np.array([rpbm_calc_dt(ti / tau, zeta) for ti in t])

    params, pcov = curve_fit(
        model, difftimes, rd, p0=[300, 2], bounds=([0, 0], [np.inf, np.inf]), maxfev=10000
    )
    dof = max(0, len(rd) - 2)
    tval = stats.t.ppf(1 - 0.05 / 2, dof) if dof > 0 else 1.96
    return params[0], params[1], tval * np.sqrt(np.diag(pcov))


def fit_rpbm(RD, D0, uD0, mask, difftimes, method="dictionary", dictionary=None, seed=None):
    """RPBM fit of each voxel of `mask`

    RD: (..., T) radial diffusivity at the diffusion times `difftimes` (T values, ms)
    D0, uD0: (...) free diffusivity (e.g. the mean axial diffusivity) and its uncertainty
    method: 'dictionary' (median of the matches of the sub-dictionaries, bounds = 2.5 / 97.5 percentiles)
        or 'lsq' (non-linear least squares, 95% confidence intervals)
    dictionary: `Dictionary` (method 'dictionary'); generated if None (slow, see `make_dictionary`)
    seed: seed (or `np.random.RandomState`) of the random generator (dictionary generation, then matching
        noise; voxels in C order).
        PARITY (D6): legacy `RandomState`, so that `seed=0` reproduces the old code run after
        `np.random.seed(0)`.
    Returns two dicts {name: float32 array of shape RD.shape[:-1]}: parameters and uncertainties
    (keys of `CLIP`), NaN outside the mask; parameters above `CLIP` are set to NaN (not the uncertainties).
    """
    RD = np.asarray(RD)
    shape = RD.shape[:-1]
    if RD.shape[-1] != len(difftimes):
        raise ValueError(f"{len(difftimes)} diffusion times for {RD.shape[-1]} RD values")
    idx = np.flatnonzero(np.asarray(mask).reshape(-1))
    rd = RD.reshape(-1, RD.shape[-1])[idx]
    d0 = np.asarray(D0).reshape(-1)[idx]
    ud0 = np.asarray(uD0).reshape(-1)[idx]

    tau = np.empty(len(idx))
    zeta = np.empty(len(idx))
    tau_bounds = np.empty((2, len(idx)))
    zeta_bounds = np.empty((2, len(idx)))
    if method == "dictionary":
        rng = seed if isinstance(seed, np.random.RandomState) else np.random.RandomState(seed)
        if dictionary is None:
            dictionary = make_dictionary(difftimes, rng)
        elif dictionary.difftimes is not None and not np.allclose(dictionary.difftimes, difftimes):
            raise ValueError(f"Dictionary diffusion times {dictionary.difftimes} differ from {difftimes}")
        LOGGER.info("RPBM dictionary matching: %d voxels", len(idx))
        for k in range(len(idx)):
            taus, zetas = match_robust(rd[k], d0[k], dictionary, rng)
            tau[k], zeta[k] = np.median(taus), np.median(zetas)
            tau_bounds[:, k] = np.percentile(taus, [2.5, 97.5])
            zeta_bounds[:, k] = np.percentile(zetas, [2.5, 97.5])
    elif method == "lsq":
        LOGGER.info("RPBM least-squares fit: %d voxels", len(idx))
        for k in range(len(idx)):
            tau[k], zeta[k], conf = fit_lsq(rd[k], d0[k], difftimes)
            tau_bounds[:, k] = tau[k] - conf[0], tau[k] + conf[0]
            zeta_bounds[:, k] = zeta[k] - conf[1], zeta[k] + conf[1]
    else:
        raise ValueError(f"Unknown RPBM fit method: {method}")

    params, errors = rpbm_params(d0, tau, zeta, ud0, tau_bounds, zeta_bounds)

    def to_map(values):
        arr = np.full(int(np.prod(shape)), np.nan, dtype=np.float32)
        arr[idx] = values
        return arr.reshape(shape)

    maps = {name: to_map(params[name]) for name in CLIP}
    for name, vmax in CLIP.items():
        maps[name][maps[name] > vmax] = np.nan
    umaps = {name: to_map(errors[name]) for name in CLIP}
    return maps, umaps
