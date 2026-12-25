"""Random plans over columns with missing values: collect() against the exported SQL."""

import random
import sys
import warnings
from collections import Counter
import duckdb
import numpy as np
import pyarrow as pa
import pandas as pd
from exporter import CannotExport, to_sql
from pandas.lazy import col, lit, when

warnings.simplefilter("ignore")


def table(rng, n, prefix, storage):
    miss = lambda v: np.where(rng.random(n) < 0.2, None, v)
    df = pd.DataFrame(
        {
            f"{prefix}id": np.arange(n),
            f"{prefix}i": rng.integers(-5, 6, n),
            f"{prefix}f": pd.Series(miss(rng.integers(-8, 9, n) / 4), dtype="float64"),
            f"{prefix}s": pd.Series(
                miss(rng.choice(["a", "ab", "b", "Ab", ""], n)), dtype="str"
            ),
            f"{prefix}m": pd.Series(miss(rng.integers(-3, 4, n)), dtype="Int64"),
            f"{prefix}t": pd.to_datetime(
                pd.Series(miss(pd.date_range("2024-01-30", periods=n, freq="17h")))
            ),
            f"{prefix}b": rng.random(n) < 0.5,
        }
    )
    if storage == "arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow")
    return df


def number(r, p, deep=2):
    pick = r.randrange(6 if deep else 2)
    if pick < 2:
        return col(p + r.choice("ifm"))
    if pick == 2:
        return lit(r.choice([2, 3, -1, 0.5]))
    a, b = number(r, p, deep - 1), number(r, p, deep - 1)
    if pick == 3:
        return a + b
    if pick == 4:
        return a * b - 1
    return r.choice(
        [a - b, a.fill_null(0), when(test(r, p, 0)).then(a).otherwise(b), a / 4, -a]
    )


def test(r, p, deep=2):
    pick = r.randrange(9 if deep else 6)
    a, b = number(r, p, 0), number(r, p, 0)
    if pick == 0:
        return r.choice([a < b, a >= b, a > 0])
    if pick == 1:
        return r.choice([a == b, a != b, a != 1])
    if pick == 2:
        return r.choice([a.is_null(), a.is_not_null(), col(p + "b")])
    if pick == 3:
        return col(p + r.choice("im")).isin([0, 1, 2])
    if pick == 4:
        return r.choice(
            [
                col(p + "s") == "a",
                col(p + "s") != "a",
                col(p + "s").str.startswith("a"),
                col(p + "s").str.contains("b"),
            ]
        )
    if pick == 5:
        return r.choice(
            [col(p + "t") > pd.Timestamp("2024-02-05"), col(p + "t").dt.month == 2]
        )
    x, y = test(r, p, deep - 1), test(r, p, deep - 1)
    return x & y if pick == 6 else x | y if pick == 7 else ~x


def aggs(r, p):
    c = lambda: col(p + r.choice("ifm"))
    out = [
        c().sum(),
        c().mean(),
        c().min(),
        c().max(),
        c().count(),
        c().n_unique(),
        c().median(),
        c().std(),
        col(p + "b").any(),
        col(p + "b").all(),
        col(p + "s").n_unique(),
        col(p + "s").count(),
        col(p + "t").max(),
    ]
    return [e.alias(f"a{i}") for i, e in enumerate(r.sample(out, 3))]


def plan(r, x, y):
    q, p, have = x.lazy(), "x", "rows"
    for _ in range(r.randrange(1, 5)):
        k = r.randrange(8)
        if k <= 1:
            q = q.filter(test(r, p))
        elif k == 2:
            q = q.with_columns(number(r, p).alias("n"), test(r, p).alias("c"))
        elif k == 3 and "yid" not in q.columns:
            key = r.choice(["i", "f", "s", "m"])
            other = y.lazy()
            if r.random() < 0.4:
                other = other.filter(test(r, "y"))
            q = q.join(
                other,
                left_on="x" + key,
                right_on="y" + key,
                how=r.choice(["inner", "left", "right", "outer"]),
            )
        elif k == 4:
            q = q.with_columns(
                r.choice([col("xf").sum(), col("xi").mean(), col("xm").max()])
                .over(r.choice(["xi", "xs"]))
                .alias("w")
            )
        elif k == 5 and "yid" not in q.columns:
            q = q.sort(
                r.choice(["xi", "xf", "xs"]),
                "xid",
                descending=[r.random() < 0.5, False],
            ).head(r.randrange(5, 25))
        elif k == 6:
            keys = r.sample(["xi", "xs", "xm", "xb"], r.randrange(1, 3))
            q = q.group_by(*keys).agg(*aggs(r, p))
            if r.random() < 0.5:
                q = q.filter(col("a0") == col("a0"))
            return q
        elif k == 7:
            return (
                q.agg(*aggs(r, p))
                if r.random() < 0.5
                else q.select("xi", "xs").distinct()
            )
    return q


def cell(v):
    if v is None or v is pd.NA or v is pd.NaT or v != v:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(float(v))
    if isinstance(v, (int, float, np.number)):
        return (
            f"{float(v) + 0.0:.8g}".replace("-0", "0") if v == 0 else f"{float(v):.8g}"
        )
    if hasattr(v, "isoformat"):
        return str(pd.Timestamp(v))
    return "'" + str(v)


def bag(df):
    return sorted(
        tuple(map(cell, row)) for row in df.astype(object).itertuples(index=False)
    )


def main(first, last, dialect="duckdb"):
    count, notes = Counter(), Counter()
    for seed in range(first, last):
        r, rng = random.Random(seed), np.random.default_rng(seed)
        storage = r.choice(["numpy", "arrow"])
        x, y = table(rng, 30, "x", storage), table(rng, 20, "y", storage)
        try:
            q = plan(r, x, y)
            want = q.collect()
        except Exception as err:
            count[f"lazy itself: {type(err).__name__}"] += 1
            continue
        con = duckdb.connect()
        for name, df in (("x", x), ("y", y)):
            con.register(name, pa.Table.from_pandas(df))
        text = None
        try:
            text = to_sql(q, {"x": x, "y": y}, notes=notes)
            got = con.execute(text).df()
            if bag(got) == bag(want):
                count["same"] += 1
                continue
            state = "WRONG"
        except CannotExport as err:
            count[f"cannot: {err}"] += 1
            continue
        except Exception as err:
            state = f"ERROR {str(err)[:200]}"
        count[state[:60]] += 1
        if count[state[:60]] <= 2:
            print("seed", seed, storage, state)
            print(text)
            if state == "WRONG":
                a, b = bag(got), bag(want)
                print(
                    len(a),
                    len(b),
                    [t for t in a if t not in b][:2],
                    [t for t in b if t not in a][:2],
                )
    print(dict(count), dict(notes))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
