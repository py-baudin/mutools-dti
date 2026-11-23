"""Fat models (port of the used paths of mutools.fatwater.fatmodel)."""

import numpy as np

# 1H gyromagnetic constant [Hz/T]
GAMMA_1H = 42.58e6
# chemical shift of water in 1H MRS [ppm]
CS_WATER = 4.7


def cshift_to_frequency(cshifts, ref=CS_WATER, B0=3, gamma=GAMMA_1H):
    """chemical shifts (ppm) -> frequency offsets from `ref` (kHz)"""
    return 1e-3 * gamma * B0 * 1e-6 * (np.asarray(cshifts) - ref)


class FatModel:
    """fat spectrum: peaks with chemical shifts (ppm), weights and optional decays (1/ms)"""

    B0 = 3
    CS_REF = CS_WATER
    GAMMA_1H = GAMMA_1H

    weights = None
    cshifts = None
    decays = None

    def __len__(self):
        return len(self.cshifts)

    def __repr__(self):
        return type(self).__name__

    def fractions(self):
        """normalized weights"""
        return np.asarray(self.weights) / np.sum(self.weights)

    def frequencies(self, B0=None, ref=None, gamma=None):
        """frequency offsets of the peaks (kHz)"""
        return cshift_to_frequency(
            self.cshifts, ref=ref or self.CS_REF, B0=B0 or self.B0, gamma=gamma or self.GAMMA_1H
        )

    def components(self, times, **kwargs):
        times = np.asarray(times)[:, np.newaxis]
        theta = 2j * np.pi * self.frequencies(**kwargs)
        if self.decays is not None:
            theta -= self.decays
        return np.exp(times * theta)

    def __call__(self, times, **kwargs):
        """fat signal at the given times (ms), phase relative to water"""
        return np.sum(self.components(times, **kwargs) * self.fractions(), axis=1)


class FatOlefinic(FatModel):
    """single olefinic peak, for fat-suppressed acquisitions"""

    weights = [1]
    cshifts = [5.3]
