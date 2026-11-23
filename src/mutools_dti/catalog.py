"""Small tabular helpers: NanoDB (name -> fields table) and Formatter (fields -> name)."""

import string


class NanoDB(dict):
    """Minimal query layer over a `{name: {field: value}}` dictionary.

    Insertion order is the row order and is preserved by every filter and group
    (row i of a `DwiSeries.table` <-> image i of its signal).

        db = NanoDB({"a": {"bvalue": 0}, "b": {"bvalue": 500}})
        db(db.bvalue == 0)                 # -> NanoDB({"a": {...}})
        for bvalue, group in db.groupby("bvalue"): ...

    Field selectors are attribute accesses (`db.bvalue`); fields shadowed by dict
    methods (`keys`, `items`...) or starting with `_` need `NanoDB.Selector(name)`.
    """

    class Selector:
        def __init__(self, field):
            self.field = field

        def __eq__(self, value):
            return lambda item: item.get(self.field) == value

        def __ne__(self, value):
            return lambda item: item.get(self.field) != value

        __hash__ = None

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self.Selector(name)

    def __call__(self, *queries):
        """rows matching all queries, in order"""
        return NanoDB(
            (key, value)
            for key, value in self.items()
            if all(query(value) for query in queries)
        )

    def first(self):
        """name of the first row"""
        if not self:
            raise ValueError("Empty dataset")
        return next(iter(self))

    def single(self):
        """name of the only row"""
        if len(self) != 1:
            raise ValueError(f"Expected a single row, found {len(self)}")
        return self.first()

    def unique(self, *fields):
        """sorted unique values of a field (or tuples of values of several fields);
        rows missing a field are skipped"""
        if len(fields) == 1:
            (field,) = fields
            return sorted({row[field] for row in self.values() if field in row})
        return sorted(
            {
                tuple(row[field] for field in fields)
                for row in self.values()
                if all(field in row for field in fields)
            }
        )

    def groupby(self, *fields):
        """yield (value, group) for each unique value, sorted by value; rows keep
        their order within a group"""
        for key in self.unique(*fields):
            keys = (key,) if len(fields) == 1 else key
            yield key, self(
                *(self.Selector(field) == value for field, value in zip(fields, keys))
            )


def constant_fields(rows, exclude=()):
    """fields with the same value in all rows (except the `exclude` fields)"""
    rows = list(rows)
    if not rows:
        return {}
    first = rows[0]
    return {
        key: value
        for key, value in first.items()
        if key not in exclude and all(key in row and row[key] == value for row in rows[1:])
    }


class Formatter:
    """Build a name from field values, e.g.
    `Formatter("dwi_ste_tm{mixtime:03.0f}_ro{readout:02.0f}")(100, readout=3)`.
    Positional arguments fill the fields in order."""

    def __init__(self, fmt):
        fields = [item[1] for item in string.Formatter().parse(fmt) if item[1] is not None]
        if not all(fields):
            raise ValueError(f"All format fields must have a field name: {fmt!r}")
        self.fmt = fmt
        self.keys = fields

    def __repr__(self):
        return f"Formatter({self.fmt!r})"

    def __call__(self, *args, **kwargs):
        if len(args) > len(self.keys):
            raise TypeError(f"Too many positional values for {self.fmt!r}")
        return self.fmt.format(**{**kwargs, **dict(zip(self.keys, args))})
