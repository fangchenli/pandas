"""Random queries over NumPy, masked and Arrow columns: filters (between,
modulo, empty), windows (rank kinds, cumulative sums, counts), group-bys
(first/last/n_unique/quantile and others), joins (semi, anti, a selection
between two joins), distinct, sort and top rows, selections and
``x - agg(x)``. Every evaluator, with and without the optimizer, gives the
same frame as plain ``collect()``: values, types and row order.

``LAZY_QUERY_SEEDS`` sets the number of seeds (default 30); a failure
names its seed and the steps of its query.
"""

import os
import random

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

N = 600


def frames(storage, rng):
    k = rng.integers(0, 15, N)
    x = rng.integers(-4, 5, N) / 2.0
    x[rng.random(N) < 0.1] = np.nan
    x[rng.random(N) < 0.05] = -0.0
    s = rng.choice(["a", "b", "c", None], N).astype(object)
    t = pd.to_datetime(rng.integers(0, 50, N) * 86400 * 10**9)
    df = pd.DataFrame(
        {
            "k": k,
            "j": rng.integers(0, 4, N),
            "x": x,
            "y": rng.integers(-20, 20, N),
            "s": pd.array(s, dtype="str"),
            "b": rng.random(N) < 0.4,
            "t": t,
        }
    )
    df.loc[rng.random(N) < 0.05, "t"] = pd.NaT
    dim = pd.DataFrame(
        {
            "k": np.arange(0, 20),
            "name": [f"n{i % 7}" for i in range(20)],
            "w": rng.random(20).round(2),
        }
    )
    if storage == "masked":
        df = df.convert_dtypes(dtype_backend="numpy_nullable")
        dim = dim.convert_dtypes(dtype_backend="numpy_nullable")
    elif storage == "arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow")
        dim = dim.convert_dtypes(dtype_backend="pyarrow")
    return df, dim


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.desc = []

    def pick(self, xs):
        return self.r.choice(xs)

    def predicate(self, cols):
        r = self.r
        options = []
        if "x" in cols:
            a = r.choice([-1.0, -0.0, 0.0, 0.5])
            options += [
                (col("x") > a, f"x>{a}"),
                (
                    col("x").between(
                        a,
                        a + 1.5,
                        inclusive=r.choice(["both", "left", "right", "neither"]),
                    ),
                    f"x.between({a})",
                ),
            ]
        if "y" in cols:
            options += [(col("y") % 3 == 0, "y%3==0"), (col("y") > 1000, "empty")]
        if "s" in cols:
            options += [(col("s").isin(["a", "c"]), "s in a,c")]
        if "b" in cols:
            options += [(col("b"), "b")]
        if "k" in cols:
            options += [(col("k") < r.randint(1, 14), "k<")]
        return r.choice(options) if options else None

    def aggs(self, cols, keys):
        r = self.r
        out = []
        values = [
            c for c in cols if c not in keys and c in ("x", "y", "b", "t", "w", "s")
        ]
        for i in range(r.randint(1, 4)):
            if not values:
                break
            c = r.choice(values)
            numeric = c in ("x", "y", "w")
            funcs = ["count", "first", "last", "n_unique"]
            if c != "s":
                funcs += ["min", "max"]
            if numeric:
                funcs += ["sum", "mean", "median", "std", "quantile"]
            f = r.choice(funcs)
            if f == "quantile":
                e = col(c).quantile(r.choice([0.0, 0.25, 1.0]))
            else:
                e = getattr(col(c), f)()
            out.append((e.alias(f"a{i}"), f"{f}({c})"))
        return out

    @staticmethod
    def joined(cols, dim):
        # a column of the dimension already here (also after a select
        # dropped its name): joining again would suffix it
        return bool(set(cols) & (set(dim.columns) - {"k"}))

    def build(self, df, dim):
        r = self.r
        lf = df.lazy()
        cols = list(df.columns)
        for _ in range(r.randint(1, 5)):
            step = r.choice(
                [
                    "filter",
                    "filter",
                    "window",
                    "group",
                    "join",
                    "join2",
                    "distinct",
                    "sort",
                    "select",
                    "minus",
                ]
            )
            if step == "filter":
                p = self.predicate(cols)
                if p is None:
                    continue
                lf = lf.filter(p[0])
                self.desc.append(f"filter {p[1]}")
            elif step == "window" and "k" in cols:
                v = r.choice([c for c in ("x", "y", "t", "w") if c in cols] or ["k"])
                kind = r.choice(["rank", "cum_sum", "count", "dense"])
                if kind == "rank":
                    m = r.choice(["min", "max", "average", "dense"])
                    d = r.random() < 0.5
                    e = col(v).rank(m, descending=d)
                    tag = f"rank({v},{m},{d})"
                elif kind == "dense":
                    e, tag = col(v).dense_rank(), f"dense_rank({v})"
                elif kind == "cum_sum" and v != "t":
                    e, tag = col(v).cum_sum(), f"cum_sum({v})"
                else:
                    e, tag = col(v).count(), f"count({v})"
                keys = r.choice([["k"], ["k", "j"]] if "j" in cols else [["k"]])
                lf = lf.with_columns(e.over(keys).alias("win"))
                cols = [*cols, "win"] if "win" not in cols else cols
                self.desc.append(f"{tag}.over({keys})")
            elif step == "group":
                keys = r.choice(
                    [
                        k
                        for k in (["k"], ["k", "j"], ["s"], ["j"])
                        if all(c in cols for c in k)
                    ]
                    or [None]
                )
                if keys is None:
                    continue
                a = self.aggs(cols, keys)
                if not a:
                    continue
                lf = lf.group_by(*keys).agg(*[e for e, _ in a])
                cols = keys + [f"a{i}" for i in range(len(a))]
                self.desc.append(f"group_by({keys}).agg({[t for _, t in a]})")
            elif step == "join" and "k" in cols and not self.joined(cols, dim):
                how = r.choice(["inner", "left", "semi", "anti"])
                lf = lf.join(dim.lazy(), on="k", how=how)
                if how in ("inner", "left"):
                    cols = cols + [c for c in dim.columns if c != "k"]
                self.desc.append(f"join dim {how}")
            elif step == "join2" and "k" in cols and not self.joined(cols, dim):
                # selection between two joins, eager style
                keep = [c for c in cols if r.random() < 0.6 or c == "k"]
                lf = (
                    lf.join(dim.lazy(), on="k")
                    .select(*keep, "name")
                    .join(
                        dim.lazy().select("name", "w").distinct("name"),
                        on="name",
                        how=r.choice(["inner", "left"]),
                    )
                )
                cols = [*keep, "name", "w"]
                self.desc.append(f"join2 keep={keep}")
            elif step == "distinct":
                sub = r.choice(
                    [None, [c for c in cols if c in ("k", "j", "s")][:2] or None]
                )
                lf = lf.distinct(*(sub or []))
                self.desc.append(f"distinct({sub})")
            elif step == "sort":
                by = [c for c in cols if c in ("k", "j", "x", "y", "a0")][:2]
                if not by:
                    continue
                lf = lf.sort(*by, descending=r.random() < 0.5)
                if r.random() < 0.5:
                    lf = lf.head(r.randint(0, 20))
                    self.desc.append(f"sort({by}).head")
                else:
                    self.desc.append(f"sort({by})")
            elif step == "select":
                keep = [c for c in cols if r.random() < 0.7] or cols[:1]
                lf = lf.select(*keep)
                cols = keep
                self.desc.append(f"select {keep}")
            elif step == "minus":
                v = r.choice([c for c in ("x", "y", "w") if c in cols] or [None])
                if v is None:
                    continue
                f = r.choice(["min", "max", "sum", "mean", "first", "last"])
                lf = lf.with_columns((col(v) - getattr(col(v), f)()).alias("dev"))
                cols = [*cols, "dev"] if "dev" not in cols else cols
                self.desc.append(f"{v}-{f}({v})")
        return lf


MODES = [
    {"use_physical_planner": True},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True, "optimize": False},
]


def run(seed, storage):
    rng = np.random.default_rng(seed)
    df, dim = frames(storage, rng)
    g = Gen(seed)
    try:
        lf = g.build(df, dim)
    except (TypeError, ValueError):  # a query the planner refuses
        return None
    try:
        base = lf.collect(use_physical_planner=False)
    except Exception as e:
        base = e
    problems = []
    for m in MODES:
        try:
            other = lf.collect(**m)
        except Exception as e:
            other = e
        if isinstance(base, Exception) or isinstance(other, Exception):
            if type(base) is not type(other):
                problems.append(
                    (
                        m,
                        f"error differs: {type(base).__name__}: {str(base)[:120]}"
                        f" | {type(other).__name__}: {str(other)[:120]}",
                    )
                )
            continue
        try:
            tm.assert_frame_equal(other, base, check_dtype=True, rtol=1e-9, atol=1e-12)
        except AssertionError as e:
            try:
                tm.assert_frame_equal(
                    other, base, check_dtype=False, rtol=1e-9, atol=1e-12
                )
                kind = "dtype"
            except AssertionError:
                try:
                    cols = list(base.columns)
                    tm.assert_frame_equal(
                        other.sort_values(cols).reset_index(drop=True),
                        base.sort_values(cols).reset_index(drop=True),
                        check_dtype=False,
                        rtol=1e-9,
                        atol=1e-12,
                    )
                    kind = "order"
                except Exception:
                    kind = "values"
            problems.append((m, kind + ": " + str(e).replace("\n", " ")[:300]))
    if problems:
        return (seed, storage, g.desc, problems)
    return None


SEEDS = int(os.environ.get("LAZY_QUERY_SEEDS", "30"))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("storage", ["numpy", "masked", "arrow"])
@pytest.mark.parametrize("seed", range(SEEDS))
def test_random_query(seed, storage):
    found = run(seed, storage)
    assert found is None, found
