"""Random lazy plans over tables with missing values, for the tests of ``to_query``."""

import numpy as np

import pandas as pd
from pandas.lazy import (
    coalesce,
    col,
    concat,
    lit,
    when,
)

STORAGES = ("numpy", "masked", "arrow")


def random_table(rng, n, p, storage):
    """``n`` rows, in columns whose names start with ``p``; ``id`` is unique."""

    def some(values):
        return np.where(rng.random(n) < 0.2, None, values)

    times = pd.date_range("2024-01-30", periods=n, freq="17h")
    df = pd.DataFrame(
        {
            f"{p}id": rng.permutation(n),
            f"{p}i": rng.integers(-5, 6, n),
            f"{p}f": pd.Series(some(rng.integers(-8, 9, n) / 4), dtype="float64"),
            f"{p}s": pd.Series(
                some(rng.choice(["a", "ab", "b", " Ab", "", "b%_\\", "é\nb"], n)),
                dtype="str",
            ),
            f"{p}m": pd.Series(some(rng.integers(-3, 4, n)), dtype="Int64"),
            f"{p}t": pd.to_datetime(pd.Series(some(times))),
            f"{p}b": rng.random(n) < 0.5,
        }
    )
    if storage == "arrow":
        return df.convert_dtypes(dtype_backend="pyarrow")
    if storage == "masked":
        whole = {f"{p}i": "Int64", f"{p}f": "Float64", f"{p}b": "boolean"}
        df = df.astype(whole)
        df.loc[rng.random(n) < 0.2, f"{p}b"] = pd.NA
    return df


def number(r, p, deep=2):
    pick = r.randrange(8 if deep else 2)
    if pick < 2:
        return col(p + r.choice("ifm"))
    if pick == 2:
        return lit(r.choice([2, 3, -1, 0.5]))
    a, b = number(r, p, deep - 1), number(r, p, deep - 1)
    if pick == 3:
        return a + b
    if pick == 4:
        return a * b - 1
    if pick == 5:
        return r.choice([col(p + "i"), col(p + "m")]) // r.choice([2, -3])
    if pick == 6:
        return r.choice([col(p + "i"), col(p + "m")]) % r.choice([2, -3])
    return r.choice(
        [
            a - b,
            a.fill_null(0),
            when(condition(r, p, 0)).then(a).otherwise(b),
            a / 4,
            -a,
            abs(a),
            a.clip(-1, 2),
            coalesce(a, b),
            a.cast("float64"),
            col(p + "s").str.len(),
            col(p + "t").dt.day,
            col(p + "t").dt.weekday,
            col(p + "t").dt.hour,
        ]
    )


def condition(r, p, deep=2):
    pick = r.randrange(9 if deep else 6)
    a, b = number(r, p, 0), number(r, p, 0)
    s, t = col(p + "s"), col(p + "t")
    if pick == 0:
        return r.choice([a < b, a >= b, a > 0, a.between(-1, 2, "left")])
    if pick == 1:
        return r.choice([a == b, a != b, a != 1])
    if pick == 2:
        return r.choice([a.is_null(), a.is_not_null(), col(p + "b")])
    if pick == 3:
        return r.choice([col(p + r.choice("im")).isin([0, 1, 2]), s.isin(["a", "b"])])
    if pick == 4:
        return r.choice(
            [
                s == "a",
                s != "a",
                s.str.startswith("a"),
                s.str.contains("b"),
                s.str.contains("a|é."),
                s.str.contains("%_\\", regex=False),
                s.str.endswith("_\\"),
            ]
        )
    if pick == 5:
        return r.choice([t > pd.Timestamp("2024-02-05"), t.dt.month == 2])
    x, y = condition(r, p, deep - 1), condition(r, p, deep - 1)
    return x & y if pick == 6 else x | y if pick == 7 else ~x


def text(r, p):
    s = col(p + "s")
    return r.choice(
        [
            s.str.upper(),
            s.str.strip(),
            s.str.lstrip(),
            s.str.slice(1, 3),
            s.str.replace("b", "x", regex=False),
            s.str.reverse(),
            s + "-" + s,
            col(p + "t").dt.strftime("%Y-%m"),
            col(p + "i").cast("str"),
        ]
    )


def aggregates(r, p, n=3):
    def c():
        return col(p + r.choice("ifm"))

    found = [
        c().sum(),
        c().mean(),
        c().min(),
        c().max(),
        c().count(),
        c().n_unique(),
        c().median(),
        c().quantile(0.3),
        c().std(),
        c().var(),
        number(r, p).sum() - c().min(),
        col(p + "b").any(),
        col(p + "b").all(),
        col(p + "b").sum(),
        col(p + "s").n_unique(),
        col(p + "s").count(),
        col(p + "t").max(),
    ]
    return [e.alias(f"a{i}") for i, e in enumerate(r.sample(found, n))]


def ordered(r, p):
    """What depends on the order of the rows."""
    c = col(p + r.choice("ifm"))
    e = r.choice(
        [
            c.lag(r.choice([1, 2])),
            c.lead(1),
            c.cum_sum(),
            c.cum_max(),
            c.ffill(),
            c.bfill(),
            c.rolling_sum(3),
            c.rolling_mean(3, min_periods=1),
        ]
    )
    if r.random() < 0.5:
        return e.over(p + r.choice("is"))
    return r.choice([e, c.shift(-1), c.diff()])


def random_plan(r, x, y):
    """A few steps over ``x``, and at most one join with ``y``."""
    q, steps, in_order = x.lazy(), r.randrange(1, 6), False
    for _ in range(steps):
        k = r.randrange(12)
        if k <= 1:
            q = q.filter(condition(r, "x"))
        elif k == 2:
            q = q.with_columns(
                number(r, "x").alias("n"),
                condition(r, "x").alias("c"),
                text(r, "x").alias("z"),
            )
        elif k == 3 and "yid" not in q.columns:
            key = r.choice(["i", "f", "s", "m", "b"])
            other = y.lazy()
            if r.random() < 0.4:
                other = other.filter(condition(r, "y"))
            how = r.choice(["inner", "left", "right", "outer"])
            q = q.join(other, left_on="x" + key, right_on="y" + key, how=how)
            in_order = False
        elif k == 4:
            c = r.choice([col("xf").sum(), col("xi").mean(), col("xm").max()])
            q = q.with_columns(c.over(r.choice(["xi", "xs"])).alias("w"))
        elif k == 5:
            # (the engine cannot rank Arrow text within groups)
            within = r.random() < 0.5
            c = col(r.choice(["xf", "xm"] if within else ["xf", "xs", "xm"]))
            c = c.rank(r.choice(["min", "max", "average", "dense"]), r.random() < 0.5)
            q = q.with_columns((c.over("xi") if within else c).alias("k"))
        elif k <= 7 and "yid" not in q.columns:
            key = r.choice(["xi", "xf", "xs"])
            q = q.sort(key, "xid", descending=[r.random() < 0.5, r.random() < 0.5])
            in_order = True
            if r.random() < 0.5:
                n = r.randrange(5, 25)
                q = r.choice([q.head(n), q.tail(n), q.group_by("xm").head(2)])
        elif k == 8 and in_order:
            q = q.with_columns(ordered(r, "x").alias("o"))
        elif k == 9 and "yid" not in q.columns:
            q = concat([q, q.filter(condition(r, "x"))])
            in_order = False
        elif k == 10:
            keys = r.sample(["xi", "xs", "xm", "xb"], r.randrange(1, 3))
            found = aggregates(r, "x")
            if in_order:
                found.append(col("xf").first().alias("first"))
                found.append(col("xs").last().alias("last"))
            q = q.group_by(*keys).agg(*found)
            return q.filter(col("a0") == col("a0")) if r.random() < 0.5 else q
        elif k == 11:
            if r.random() < 0.5:
                return q.agg(*aggregates(r, "x"))
            return q.select("xi", "xs").distinct()
    return q


def cell(value):
    """A value as text: equal ones are, whatever library made them."""
    if value is None or value is pd.NA or value is pd.NaT or value != value:
        return ""
    if isinstance(value, str):
        return f"'{value}'"
    if hasattr(value, "isoformat"):
        return str(pd.Timestamp(value))
    return f"{round(float(value), 9) + 0.0:.8g}"


def rows(df):
    return [tuple(map(cell, row)) for row in df.astype(object).itertuples(index=False)]
