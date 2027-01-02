"""Random programs give eager's answer when they are captured.

``CAPTURE_SEEDS=600`` for a long run.
"""

import os
import warnings

import numpy as np
import pytest

from pandas.errors import Pandas4Warning

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    capture,
)
from pandas.lazy.capture.rows import with_new_numbers
from pandas.tests.lazy.capture_cases import (
    KINDS,
    capture_concat,
    example,
)

# eager's query says that numexpr, where it is installed, cannot read a type
pytestmark = pytest.mark.filterwarnings("ignore:Engine has switched:RuntimeWarning")


def _as_float(text):
    return text.astype(float)


def _random_program(seed):
    """A program of random steps with results taken along the way."""

    def program(df, other):
        # the functions of pandas for these frames
        captured = hasattr(df, "_session")
        pd_ = df._session.pandas if captured else pd
        rng = np.random.default_rng(seed)
        results = []
        frames = [df]
        for _ in range(rng.integers(3, 9)):
            df = frames[rng.integers(len(frames))]
            numbers = [c for c in ("w", "v", "x", "w_x", "k") if c in df.columns]
            c = numbers[rng.integers(len(numbers))]
            bound = int(rng.integers(-30, 30))
            step = rng.integers(77)
            if step <= 2:
                df = df[df[c] > bound]
            elif step == 3:
                mask = df[c] <= bound
                df = df.assign(x=df[c] * 2 + bound)
                df = df[mask]
            elif step == 4:
                df = df.copy()
                df[c] = df[c] - df["k"]
            elif step == 5:
                by = [c, *(name for name in ("k", "t", "n") if name in df.columns)]
                by = list(dict.fromkeys(by))
                # one key alone may have ties, which only this keeps in order
                df = df.sort_values(by, ascending=bound > 0, kind="stable")
            elif step == 6:
                df = df.head(abs(bound))
            elif step == 7:
                df = df.drop_duplicates(subset=["k", c][: 1 + (c != "k")])
            elif step == 8 and "name" not in df.columns:
                df = df.merge(other, on="k", how=["inner", "left"][bound % 2])
            elif step == 9:
                df = df.groupby("k", as_index=False).agg({c: "max", "k": "first"})
                df = df if c == "w" else df.assign(w=df["k"] * 5)
            elif step == 10:
                df = df.reset_index(drop=True)
            elif step == 11:
                results.append(df[c].sum())
                results.append(len(df))
            elif step == 12:
                method = ["average", "min", "max", "dense"][bound % 4]
                by = df[c].groupby(df["k"].rename("by"))
                df = df.assign(x=by.rank(method, ascending=bound > 0))
            elif step == 13:
                df = df.assign(x=df.groupby("k")["w"].shift(bound % 3 - 1))
            elif step == 14:
                df = df.assign(x=df.groupby("k")["w"].cumsum())
            elif step == 16:
                spread = df.groupby("k")[c].agg(lambda s: (s.max() - s.min()) * 2)
                results.append(spread)
            elif step == 17:
                x = df.groupby("k")[c].transform(lambda s: s - s.mean())
                df = df.assign(x=x)
            elif step == 18:
                results.append(df.groupby(np.arange(len(df)) % 3)[c].max())
            elif step == 20:
                grouped = df.groupby([c, "k"][: 1 + bound % 2], dropna=False)
                results.append(grouped["w"].count())
                df = df.assign(x=grouped["w"].cumsum())
            elif step == 21:
                last = df.duplicated(["k", c], keep=["last", False][bound % 2])
                df = df[~last] if bound > 0 else df.assign(m=last)
            elif step == 22:
                known = df["k"].astype(pd.CategoricalDtype([5, 1, 0, 9, 2, 4, 3]))
                keys = ["q", "k"][: 1 + bound % 2]
                grouped = df.assign(q=known).groupby(keys, observed=False)["w"]
                results.append(grouped.agg(["sum", "count"]))
                results.append(grouped.max())
            elif step == 23:
                counts = df.groupby("k")[c if c != "k" else "w"].value_counts(
                    normalize=bound > 0, dropna=bound % 2 == 0
                )
                results.append(counts.sort_index())
            elif step == 24:
                df = df[abs(bound) // 4 :].reset_index(drop=True)
                df = df[: 40 + bound]
            elif step == 25:
                df = capture_concat([df, df[df[c] > bound].head(20)])
                df = df.reset_index(drop=True) if bound > 0 else df
            elif step == 26:
                part = df.drop(columns=[n for n in ("g", "name") if n in df.columns])
                df = capture_concat([part.tail(7), df], ignore_index=True)
            elif step == 27:
                results.append(df[["k", "w"]].sum())
                results.append(df[["k", "w"]].agg(["count", "max"]))
            elif step == 28:
                df = df.query(f"{c} > {bound} or not k == [1, 3]")
            elif step == 29:
                df = df.assign(x=df["w"].replace({1: 2, bound: 0, 2: 1}))
            elif step == 30:
                sums = df.groupby("k")["w"].sum()
                labels = pd.Index([4, 9, 0], dtype=sums.index.dtype)
                results.append(sums.reindex(labels, fill_value=-1))
                if len(sums):
                    results.append(sums.iloc[-1])
                    results.append(sums.loc[sums.index[0]])
            elif step == 31:
                df = df.iloc[:-3] if bound > 0 else df.iloc[-abs(bound) - 1 :]
            elif step == 32:
                df = df[["k", "w"]].mask(df[["k", "w"]] > bound, 5)
            elif step == 33:
                columns = [name for name in ("k", "w", c) if name in df.columns]
                df = df.loc[df[c] > bound, list(dict.fromkeys(columns))]
            elif step == 34:
                df = df.copy()
                taken = df.pop("w")
                df.insert(0, "w", taken + 1)
            elif step == 35:
                # the same labels, but rows of another plan
                results.append(df["k"] + df[df["k"] > -1]["w"])
            elif step == 36:
                df = df.assign(x=np.log1p(df[c].abs()))
            elif step == 37:
                df = df.groupby([c, "k"][: 1 + bound % 2]).head(abs(bound) % 4)
            elif step == 38 and "g" in df.columns and c != "k":
                func = ["sum", "mean", "count", "max"][bound % 4]
                results.append(df.pivot_table(c, "k", "g", func))
            elif step == 39:
                results.append(df.groupby("k").mean(numeric_only=True))
            elif step == 40 and "t" in df.columns:
                df = df.assign(gap=df.groupby("k")["t"].diff())
            elif step == 41:
                numbers = df[["k", "w"]]
                results.append((numbers - numbers.mean()) / numbers.std())
            elif step == 42:
                df = df.assign(x=df["w"].map(lambda value: value * 2))
            elif step == 43:
                df = df.copy()
                df["x"] = np.arange(len(df))
            elif step == 44 and df.index.is_unique:
                # takes its places by label
                df = df.assign(x=df["w"].tail(50))
            elif step in (45, 46, 47) and df.get("t", df["k"]).notna().any():
                if "t" not in df.columns or df["t"].dtype.kind != "M":
                    continue
                freq = ["D", "12h"][bound % 2]
                func = ["sum", "mean", "count", "max"][abs(bound) % 4]
                times = pd.Grouper(key="t", freq=freq)
                if step == 45:
                    results.append(df.groupby(["k", times])["w"].agg(func))
                    df = df.assign(x=df.groupby([times, "k"])["w"].transform("sum"))
                elif step == 46:
                    results.append(df.groupby(times)[["w"]].agg(func))
                    results.append(df[["t", "w"]].resample(freq, on="t").agg(func))
                elif isinstance(df["t"].dtype, np.dtype):  # eager raises for Arrow's
                    binned = df.set_index("t")[["k", "w"]].groupby("k").resample(freq)
                    results.append(binned["w"].agg(func))
            elif step in (48, 49, 50):
                window, least = 1 + abs(bound) % 5, [None, 1][bound % 2]
                func = ["sum", "mean", "min", "max", "std", "median"][abs(bound) % 6]
                grouped = df.groupby("k")["w"]
                if step == 48:
                    results.append(grouped.rolling(window, least).agg(func))
                    results.append(df["w"].rolling(window, least).agg(func))
                elif step == 49 and df.index.is_unique:
                    rolled = grouped.rolling(window, least).agg(func)
                    df = df.assign(x=rolled.droplevel(0))
                elif step == 50:
                    df = df.assign(
                        x=grouped.transform(
                            lambda s: s - getattr(s.rolling(window, least), func)()
                        )
                    )
            elif step == 52 and "g" in df.columns:
                label = df["g"].str.upper().str.strip()
                counts = label.value_counts()
                common = counts[counts > 3].index
                results.append(label.where(label.isin(common), "other").value_counts())
                df = df[label != "A"]
            elif step == 53 and len(df) > 1:
                results.append(df.corr(numeric_only=True))
            elif step == 54:
                text = df["k"].astype(str)
                text = text if bound % 2 else text + ".5"
                df = df.assign(x=[pd_.to_numeric, _as_float][bound % 3 > 0](text))
            elif step == 55 and "t" in df.columns:
                text = df["t"].dt.strftime(["%Y-%m-%d", "%d/%m/%Y"][bound % 2])
                form = [None, "%d/%m/%Y"][bound % 2]
                if text.dtype == "str" and text.notna().any():
                    df = df.assign(t2=pd_.to_datetime(text, format=form))
            elif step == 56 and "t" in df.columns:
                if isinstance(df["t"].dtype, np.dtype):
                    df = df.assign(month=df["t"].dt.to_period("M").astype(str))
                    df = df[df["month"] != "2024-02"]
            elif step == 57:
                # made by eager, but still beside the rows
                near = np.sqrt(df["w"].abs())
                df = df.assign(x=near.round(1))[near > 2]
            elif step == 58 and "g" in df.columns:
                sums = df.groupby(["k", "g"])["w"].sum()
                wide = sums.unstack() if bound % 2 else sums.unstack(fill_value=0)
                results.append(wide - wide.mean())
                wide = wide.rename(columns=lambda name: f"of {name}")
                results.append(wide[wide.isna().sum(axis=0).index].fillna(1))
                results.append(wide.reset_index().merge(df[["k", "w"]], on="k"))
            elif step == 59 and "t" in df.columns:
                since = df["t"] - pd.Timestamp("2024-01-15")
                if isinstance(since.dtype, np.dtype):
                    df = df.assign(x=since.dt.total_seconds() / 60)
                    df = df[since.dt.days != bound]
            elif step == 60:
                df = df.assign(x=df.groupby("k")["w"].cumsum())
                middle = [df["x"].mean(), df["x"].quantile(0.4)][bound % 2]
                results.append(df[df["x"] > middle]["w"].sum())
                df = df[df["x"] <= middle]
            elif step == 61 and isinstance(df[c].dtype, np.dtype):
                funcs = [
                    lambda x: x * 2 if x > bound else -x,
                    lambda x: 0 if pd.isna(x) else x / 4,
                    lambda x: "low" if x < bound else "high" if x > 0 else None,
                    lambda x: max(x, bound, 1) % 7,
                    lambda x: round(x / 3, 2) if x != bound else x,
                    lambda x: bound < x <= bound + 9,
                    lambda x: 10 // x if x else bound,
                ]
                made = df[c].map(funcs[abs(bound) % len(funcs)])
                if len(df):  # of no value it has the type of the column
                    results.append(made)
                    if made.dtype.kind in "if" and isinstance(made.dtype, np.dtype):
                        df = df.assign(x=made)
            elif step == 62 and len(df) and isinstance(df["w"].dtype, np.dtype):
                rows = df[numbers]
                funcs = [
                    lambda row: row[c] * 2 if row["k"] > 2 else row["w"],
                    lambda row: row["w"] - row["k"] / 2,
                    lambda row: min(row["w"], row["k"]) > bound,
                ]
                results.append(rows.apply(funcs[bound % len(funcs)], axis=1))
                results.append(rows.apply(lambda column: column.max() - column.min()))
            elif step == 63 and "g" in df.columns and df["g"].notna().any():
                text = df["g"].str.cat(df["g"], sep="-", na_rep="?")
                results.append(text.str.split("-", expand=True))
                results.append(text.str.extract(r"(\w)-(?P<last>\w)$"))
                results.append(df["g"].map(lambda x: x.upper() + "!", "ignore"))
                df = df.assign(g=text.str.split("-", expand=True)[bound % 2])
            elif step == 64 and len(df):
                values = [name for name in ("w", "v") if name in df.columns]
                long = df.melt("k", values, var_name="what", value_name="much")
                results.append(long[long["much"] > bound])
                results.append(long.groupby(["what", "k"])["much"].agg("max"))
            elif step == 65 and len(df) and df[c].notna().any():
                edges = [-100, bound, bound + 5, 100]
                df = df.assign(bin=pd_.cut(df[c], edges, labels=[1, 2, 3]))
                results.append(df.groupby("bin", observed=True)["w"].sum())
                results.append(pd_.qcut(df[c], 3, labels=False, duplicates="drop"))
                df = df.assign(x=pd_.cut(df[c], edges, labels=False)).drop(
                    columns="bin"
                )
                df = df.assign(q=pd_.cut(df[c], edges))
                results.append(df[df["w"] > bound]["q"].value_counts())
                results.append(df.groupby(["q", "k"], observed=bound > 0)["w"].sum())
                least = df.groupby("q", observed=True)["w"].min().reset_index(name="m")
                results.append(df.merge(least, on="q"))
            elif step == 66 and len(df) and "g" in df.columns and df["g"].notna().any():
                how = {"margins": bound > 0, "normalize": [False, "index"][bound % 2]}
                results.append(pd_.crosstab(df["k"], df["g"], **how))
                results.append(pd_.crosstab(df["g"], df["k"] > 2))
            elif step == 67 and "g" in df.columns:
                how = {"drop_first": bound > 0, "dtype": [None, int][bound % 2]}
                wide = pd_.get_dummies(df[["k", "g", "w"]], columns=["g"], **how)
                results.append(wide)
                results.append(wide[wide["w"] > bound].groupby("k").sum())
                results.append(pd_.get_dummies(df["g"], prefix="is", dummy_na=True))
            elif step == 68 and "g" in df.columns and df["g"].dtype == "str":
                order = pd.CategoricalDtype(["z", "x", "y", "a-b"], ordered=True)
                q = df["g"].astype([order, "category"][bound % 2])
                results.append(q.cat.rename_categories(str.upper))
                results.append(q[df["w"] > bound].value_counts(normalize=bound > 0))
                results.append(q.cat.remove_unused_categories().astype(str))
                results.append(df.assign(q=q).groupby("q", observed=True)["w"].sum())
                df = df.assign(x=q.cat.codes, q=q).sort_values("q", kind="stable")
                df = df.drop(columns="q")
            elif step == 69 and df.index.is_unique and df["w"].notna().all():
                some = df[df["w"] > bound]
                grouped = some.groupby(["k", "g"][bound % 2 and "g" in df.columns])
                at = [grouped["w"].idxmax, grouped["w"].idxmin][bound % 3 > 0]()
                results.append(at)
                results.append(some.loc[at])
                results.append(some.loc[at, ["w", "k"]].reset_index(drop=True))
            elif step == 70 and df[c].dtype.kind in "if":
                results.append(df[[c, "k"]].round(-1))
                df = df.assign(x=(df[c] / 3).round(2))
                results.append(df[df["w"] > bound].groupby("k")["x"].max().round(1))
                whole = df[c].fillna(bound).astype("int64")
                df = df.assign(x=np.maximum(whole, bound) + np.sign(whole))
            elif step == 71 and isinstance(df[c].dtype, np.dtype):
                pair = df[["w", "k"]]
                results.append(pair.div(pair.sum(axis=1), axis=0))
                df = df.assign(x=pair.mean(axis=1), least=pair.min(axis=1))
                results.append(df[df["least"] > bound]["x"].sum())
                df = df.drop(columns="least")
            elif step == 72 and df.index.is_unique:
                gone = df[df[c] > bound].index
                df = df.drop(gone)
                results.append(df["w"].count())
                if len(df) and "t" in df and isinstance(df["t"].dtype, np.dtype):
                    month = df["t"].dt.to_period("M").astype(str)
                    results.append(df.assign(month=month).groupby("month")["w"].sum())
            elif step == 73:
                # windows of a whole frame, and steps that leave some rows
                pair = df[["w", "k"]]
                moved = [pair.shift(bound % 3 - 1), pair.diff(), pair.cumsum()]
                moved = moved[abs(bound) % 3]
                results.append(moved.dropna())
                results.append(moved[moved["w"] > bound])
                results.append(moved.head(abs(bound) % 9)["k"].dropna())
                results.append(moved["w"].dropna().tail(3))
                results.append(moved.dropna(how="all").iloc[1:4])
                results.append(df["w"].diff()[df["k"] > 1].sum())
            elif step == 74:
                df = df.copy()
                df["x"] = df["w"].where(df["w"] > bound)
                results.append(df.dropna(axis=1))
                results.append(df.dropna(thresh=len(df.columns) - 1))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", Pandas4Warning)
                    how = ["any", "all"][bound % 2]
                    df.dropna(subset=["x"], how=how, inplace=True)
                    df.sort_values(["x", "k", "w"], inplace=True, kind="stable")
                results.append(df.take(np.arange(len(df))[::-2]))
            elif step == 75 and df.get("t", df["k"]).notna().any():
                if "t" not in df.columns or df["t"].dtype.kind != "M":
                    continue
                if not isinstance(df["t"].dtype, np.dtype):
                    continue
                freq = ["W", "ME", "MS", "QE", "7h", "3D", "W-TUE"][abs(bound) % 7]
                where = [{}, {"closed": "right"}, {"label": "right"}][bound % 3]
                func = ["sum", "mean", "count", "first", "last"][abs(bound) % 5]
                times = pd.Grouper(key="t", freq=freq, **where)
                results.append(df[["t", "w"]].resample(freq, on="t", **where).agg(func))
                results.append(df.groupby(["k", times])["w"].agg(func))
                df = df.assign(x=df.groupby([times, "k"])["w"].transform("sum"))
                results.append(df.groupby(times)["w"].agg(["min", "count", "last"]))
            elif step == 76:
                long = df[["w", "k"]].stack()
                results.append(long.reset_index())
                results.append(long[long > bound].groupby(level=-1).agg(["sum", "max"]))
                cells = df.groupby(["k", df["w"] > bound])["w"].sum().unstack()
                results.append(cells.stack())
                results.append(cells.unstack())
            elif step == 51:
                name = ["ffill", "bfill"][bound % 2]
                limit = [None, 1, 2][abs(bound) % 3]
                gaps = df.assign(x=df["w"].where(df["w"] > 0))
                df = df.assign(x=getattr(gaps.groupby("k")["x"], name)(limit=limit))
            elif step == 15 and "label" not in df.columns:
                table = other.rename(columns={"name": "label"}).set_index("k")
                # eager names the labels "k" where an inner join has no rows
                df = df.join(table, on="k", how="inner" if len(df) else "left")
            else:
                results.append(df.groupby("k")[c].agg("sum" if c != "k" else "count"))
            frames.append(df)
        return [*results, *frames[1:]]

    return program


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(int(os.environ.get("CAPTURE_SEEDS", "25"))))
def test_random_programs(monkeypatch, kind, seed):
    if seed % 2:  # small frames too find the labels of top rows by counting
        monkeypatch.setattr("pandas.lazy.capture.top_rows._MIN_GROUPS_TO_RANK", 0)
    # results are compared after the whole program, so later steps may not
    # change what an earlier one gives
    df = example(kind)
    other = pd.DataFrame({"k": [0, 1, 2, 3, 3], "name": list("abcde")})
    if kind in ("masked", "arrow"):
        backend = "numpy_nullable" if kind == "masked" else "pyarrow"
        other = other.convert_dtypes(dtype_backend=backend)
    program = _random_program(seed)
    expected = program(df, other)
    # every other pair of programs without the numbers that rows had
    renumber = seed % 4 > 1
    got = Session(ignore_index=renumber).run(program, df, other)
    if renumber:
        expected = [
            with_new_numbers(b) if isinstance(b, (pd.DataFrame, pd.Series)) else b
            for b in expected
        ]
    loose = {"check_dtype": False, "check_freq": False}
    for a, b in zip(got, expected, strict=True):
        if isinstance(b, (pd.DataFrame, pd.Series)):
            # a type may depend on the values in eager: here, on having none
            labels = "equiv" if len(b) else False
            tm.assert_equal(a, b, **loose, check_index_type=labels)
        else:
            tm.assert_almost_equal(a, b)
