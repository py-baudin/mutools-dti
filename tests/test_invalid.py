import numpy as np

from mutools_dti import invalid as iv
from mutools_dti.invalid import Cause


def test_flag_keeps_first_cause():
    codes = iv.empty((3, 2))
    iv.flag(codes, [[1, 0], [0, 0], [1, 1]], Cause.TWITCH)
    iv.flag(codes, [[1, 1], [0, 0], [0, 0]], Cause.SATURATED)
    assert codes.dtype == np.uint8
    assert codes.tolist() == [[Cause.TWITCH, 1], [0, 0], [Cause.TWITCH, Cause.TWITCH]]


def test_flag_broadcast():
    codes = iv.empty((2, 2, 3))
    iv.flag(codes, np.array([[True, False], [False, False]])[..., np.newaxis], Cause.BACKGROUND)
    assert codes[0, 0].tolist() == [2, 2, 2] and not codes[1].any()


def test_first_cause_and_valid():
    codes = np.array([[0, 0, 0], [5, 0, 2], [8, 8, 0]], np.uint8)
    assert iv.first_cause(codes).tolist() == [0, 2, 8]
    assert iv.valid(codes, axis=-1).tolist() == [True, False, False]
    assert iv.valid(codes)[1].tolist() == [False, True, False]


def test_counts_labels():
    codes = np.array([0, 1, 1, Cause.NEGATIVE_EIGENVALUE], np.uint8)
    assert iv.counts(codes) == {"saturated": 2, "negative_eigenvalue": 1}
    labels = iv.labels()
    assert labels[int(Cause.SATURATED)] == "saturated"
    assert set(labels) == {int(c) for c in Cause if c}
    # chain order: the parse cause comes first, RPBM last
    assert list(Cause)[1] == Cause.SATURATED and max(Cause) == Cause.RPBM_OUTLIER
