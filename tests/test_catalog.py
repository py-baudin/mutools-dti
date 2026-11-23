import pytest

from mutools_dti.catalog import Formatter, NanoDB


@pytest.fixture
def db():
    # deliberately not sorted by any field, to check that order is preserved
    return NanoDB(
        {
            "i3": {"a": "foo", "b": "baz", "n": 3},
            "i1": {"a": "foo", "b": "bar", "n": 1},
            "i2": {"a": "qux", "b": "bar", "n": 2},
            "i0": {"a": "foo", "b": "bar"},
        }
    )


def test_nanodb_filter(db):
    assert db["i1"] == {"a": "foo", "b": "bar", "n": 1}
    sub = db(db.a == "foo")
    assert isinstance(sub, NanoDB)
    assert list(sub) == ["i3", "i1", "i0"]
    assert list(db(db.a == "foo", db.b == "bar")) == ["i1", "i0"]
    assert list(db(db.b != "bar")) == ["i3"]
    assert list(db(db.n == None)) == ["i0"]  # noqa: E711, missing field
    assert db(db.a == "nope") == {}
    # chained filters
    assert list(db(db.a == "foo")(db.b == "bar")) == ["i1", "i0"]


def test_nanodb_first_single(db):
    assert db.first() == "i3"
    assert db(db.a == "qux").single() == "i2"
    with pytest.raises(ValueError):
        db.single()
    with pytest.raises(ValueError):
        db(db.a == "nope").first()


def test_nanodb_unique(db):
    assert db.unique("a") == ["foo", "qux"]
    assert db.unique("n") == [1, 2, 3]  # row without "n" skipped
    assert db.unique("a", "b") == [("foo", "bar"), ("foo", "baz"), ("qux", "bar")]
    assert db.unique("a", "n") == [("foo", 1), ("foo", 3), ("qux", 2)]


def test_nanodb_groupby(db):
    groups = list(db.groupby("b"))
    assert [key for key, _ in groups] == ["bar", "baz"]
    assert list(groups[0][1]) == ["i1", "i2", "i0"]  # order kept within group
    assert list(groups[1][1]) == ["i3"]

    groups = dict(db.groupby("a", "b"))
    assert list(groups) == [("foo", "bar"), ("foo", "baz"), ("qux", "bar")]
    assert list(groups["foo", "bar"]) == ["i1", "i0"]


def test_nanodb_attributes(db):
    # dict methods are not shadowed; private names are not selectors
    assert list(db.keys()) == ["i3", "i1", "i2", "i0"]
    with pytest.raises(AttributeError):
        db._private
    assert list(db(NanoDB.Selector("keys") == 1)) == []


def test_formatter():
    fmt = Formatter("dwi_ste_tm{mixtime:03.0f}_ro{readout:02d}")
    assert fmt.keys == ["mixtime", "readout"]
    assert fmt(100.0, 3) == "dwi_ste_tm100_ro03"
    assert fmt(100, readout=3) == "dwi_ste_tm100_ro03"
    assert fmt(mixtime=20, readout=1) == "dwi_ste_tm020_ro01"
    with pytest.raises(TypeError):
        fmt(1, 2, 3)

    # trailing literal text is allowed
    assert Formatter("tm{mixtime}_mask")(5) == "tm5_mask"
    assert Formatter("no_fields")() == "no_fields"

    with pytest.raises(ValueError):
        Formatter("dwi_{}_{readout}")
