import pytest

from mutools_dti.toolbox import labels


def test_auto_labels():
    assert "legs" in labels.available() and len(labels.available()) == 7
    leg = labels.auto_labels("LEGS")
    assert leg[1] == "NOISE" and len(leg) == 36
    assert labels.auto_labels(["foo", "thighs"]) is not None
    assert labels.auto_labels("aim.pat001") is None
    with pytest.raises(RuntimeError):
        labels.auto_labels("aim.pat001", required=True)
