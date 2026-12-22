"""
Typical scripts, written as people write pandas and not for capture.

    cd /tmp && python <repo>/lazy_dev/capture/typical_scripts.py [--rows N] [NAME ...]

Each runs with pandas and with ``Capture().pandas``. The answers are compared,
and every line that left the plan is listed with the time it took.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
import sys
import time
import warnings

import numpy as np

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.lazy.capture.proxies import unwrap

# --- data ---


def make_data(n):
    rng = np.random.default_rng(0)
    cities = np.array(["Paris", " paris", "LONDON", "London ", "Oslo", "N/A"])
    start = np.datetime64("2023-01-01", "us")
    orders = pd.DataFrame(
        {
            "order_id": rng.permutation(n),
            "customer_id": rng.integers(0, n // 20 + 1, n),
            "product_id": rng.integers(0, 500, n),
            "City": cities[rng.integers(0, 6, n)],
            "amount": [f"${x:.2f}" for x in rng.gamma(2, 40, n)],
            "quantity": np.where(rng.random(n) < 0.05, np.nan, rng.integers(1, 9, n)),
            "ordered": (start + rng.integers(0, 730 * 86400, n).astype("m8[s]")).astype(
                str
            ),
            "status": rng.choice(["paid", "open", "void"], n, p=[0.8, 0.15, 0.05]),
        }
    )
    orders = pd.concat([orders, orders.sample(n // 50, random_state=1)])
    products = pd.DataFrame(
        {
            "product_id": range(500),
            "category": rng.choice(["toys", "books", "food", "garden"], 500),
            "cost": rng.uniform(1, 60, 500).round(2),
        }
    )
    m = n // 10
    sensors = pd.DataFrame(
        {
            "time": np.tile(start + np.arange(m).astype("m8[m]"), 10),
            "sensor": np.repeat([f"s{i}" for i in range(10)], m),
            "temp": rng.normal(20, 3, m * 10).round(2),
            "load": rng.integers(0, 100, m * 10),
        }
    )
    sensors.loc[rng.random(len(sensors)) < 0.02, "temp"] = np.nan
    clicks = pd.DataFrame(
        {
            "user": rng.integers(0, n // 50 + 1, n),
            "time": np.sort(start + rng.integers(0, 90 * 86400, n).astype("m8[s]")),
            "page": rng.choice(
                ["home", "item", "cart", "pay"], n, p=[0.5, 0.3, 0.15, 0.05]
            ),
            "ms": rng.exponential(300, n),
        }
    )
    people = pd.DataFrame(
        {
            "age": np.where(rng.random(n) < 0.1, np.nan, rng.integers(18, 90, n)),
            "income": rng.lognormal(10, 1, n),
            "job": rng.choice(["clerk", "nurse", "driver", "teacher", "other"], n),
            "city": rng.choice(["Oslo", "Paris", "London"], n),
            "children": rng.integers(0, 5, n),
            "joined": start + rng.integers(0, 700, n).astype("m8[D]"),
            "bought": rng.random(n) < 0.3,
        }
    )
    return {
        "orders": orders,
        "products": products,
        "sensors": sensors,
        "clicks": clicks,
        "people": people,
    }


# --- cleaning ---


def clean_orders(pd, t):
    df = t["orders"].copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop_duplicates(subset="order_id")
    df["city"] = df["city"].str.strip().str.title().replace("N/A", np.nan)
    df["amount"] = df["amount"].str.replace("$", "").astype(float)
    df["ordered"] = pd.to_datetime(df["ordered"])
    df["quantity"] = df["quantity"].fillna(1).astype(int)
    df = df[df["status"] != "void"]
    df = df.rename(columns={"ordered": "date"})
    return df.sort_values(["date", "order_id"]).reset_index(drop=True)


def monthly_sales(pd, t):
    df = clean_orders(pd, t)
    df = df.merge(t["products"], on="product_id", how="left")
    df["profit"] = df["amount"] - df["cost"] * df["quantity"]
    df["month"] = df["date"].dt.to_period("M").astype(str)
    out = df.groupby(["month", "category"])["profit"].sum().unstack(fill_value=0)
    out["total"] = out.sum(axis=1)
    return out.round(2)


def sales_pivot(pd, t):
    df = t["orders"].dropna(subset=["quantity"])
    df = df.merge(t["products"], on="product_id")
    df["value"] = df["quantity"] * df["cost"]
    return df.pivot_table(
        index="category", columns="status", values="value", aggfunc="sum"
    )


def quality_report(pd, t):
    df = t["orders"]
    return pd.DataFrame(
        {
            "missing": df.isna().sum(),
            "share": df.isna().mean().round(3),
            "distinct": df.nunique(),
        }
    )


def outliers(pd, t):
    df = t["people"]
    q1, q3 = df["income"].quantile([0.25, 0.75])
    spread = q3 - q1
    inside = df["income"].between(q1 - 1.5 * spread, q3 + 1.5 * spread)
    kept = df[inside]
    kept = kept.assign(age=kept["age"].fillna(kept["age"].median()))
    return kept.groupby("job")[["age", "income"]].mean().round(1)


def customers(pd, t):
    df = t["orders"].copy()
    df["amount"] = df["amount"].str[1:].astype(float)
    df["ordered"] = pd.to_datetime(df["ordered"])
    out = df.groupby("customer_id").agg(
        orders=("order_id", "nunique"),
        spent=("amount", "sum"),
        first=("ordered", "min"),
        last=("ordered", "max"),
    )
    out["days"] = (out["last"] - out["first"]).dt.days
    out["level"] = pd.cut(
        out["spent"], [0, 500, 2000, np.inf], labels=["low", "mid", "high"]
    )
    out["average"] = np.where(out["orders"] > 0, out["spent"] / out["orders"], 0)
    return out.nlargest(100, "spent")


# --- time series ---


def hourly(pd, t):
    df = t["sensors"].set_index("time")
    return df.groupby("sensor").resample("h")["temp"].mean().reset_index()


def daily_total(pd, t):
    df = t["sensors"]
    day = df.set_index("time")["load"].resample("D").sum()
    return pd.DataFrame({"load": day, "week": day.rolling(7).mean()})


def by_grouper(pd, t):
    df = t["sensors"]
    keys = ["sensor", pd.Grouper(key="time", freq="D")]
    return df.groupby(keys)["temp"].agg(["mean", "max"]).reset_index()


def smooth(pd, t):
    df = t["sensors"].sort_values(["sensor", "time"])
    df["temp"] = df.groupby("sensor")["temp"].ffill()
    df["mean_60"] = df.groupby("sensor")["temp"].transform(
        lambda s: s.rolling(60, min_periods=1).mean()
    )
    df["change"] = df.groupby("sensor")["temp"].diff()
    alarm = df[(df["temp"] - df["mean_60"]).abs() > 8]
    return alarm.groupby("sensor").size().sort_values(ascending=False)


def by_hour(pd, t):
    df = t["sensors"].copy()
    df["hour"] = df["time"].dt.hour
    df["weekend"] = df["time"].dt.dayofweek >= 5
    return df.pivot_table(index="hour", columns="weekend", values="load")


def year_over_year(pd, t):
    df = t["orders"][["ordered", "quantity"]].copy()
    df["ordered"] = pd.to_datetime(df["ordered"])
    df["year"] = df["ordered"].dt.year
    df["month"] = df["ordered"].dt.month
    out = df.groupby(["year", "month"])["quantity"].sum().unstack("year")
    out["growth"] = out[2024] / out[2023] - 1
    return out


def sessions(pd, t):
    df = t["clicks"].sort_values(["user", "time"])
    gap = df.groupby("user")["time"].diff() > pd.Timedelta(minutes=30)
    df["session"] = gap.groupby(df["user"]).cumsum()
    out = df.groupby(["user", "session"]).agg(
        start=("time", "min"), end=("time", "max"), pages=("page", "count")
    )
    out["minutes"] = (out["end"] - out["start"]).dt.total_seconds() / 60
    return out.describe()[["pages", "minutes"]]


# --- features for a model ---


def features(pd, t):
    df = t["people"].copy()
    df["age"] = df["age"].fillna(df["age"].median())
    df["log_income"] = np.log1p(df["income"])
    df["age_group"] = pd.cut(df["age"], bins=[0, 30, 45, 60, 120], labels=False)
    df["is_parent"] = (df["children"] > 0).astype(int)
    df["days"] = (pd.Timestamp("2025-01-01") - df["joined"]).dt.days
    df = pd.get_dummies(df, columns=["job", "city"])
    y = df.pop("bought").astype(int)
    x = df.drop(columns=["joined"])
    x = (x - x.mean()) / x.std()
    return x.assign(y=y).corr()["y"].sort_values()


def target_encoding(pd, t):
    df = t["people"]
    overall = df["bought"].mean()
    stats = df.groupby("job")["bought"].agg(["mean", "count"])
    weight = stats["count"] / (stats["count"] + 100)
    encoded = weight * stats["mean"] + (1 - weight) * overall
    out = df[["job", "income"]].copy()
    out["job_rate"] = out["job"].map(encoded)
    out["rank"] = out.groupby("job")["income"].rank(pct=True)
    return out.groupby("job").mean(numeric_only=True)


def lags(pd, t):
    df = t["sensors"].sort_values(["sensor", "time"]).reset_index(drop=True)
    for k in (1, 2, 3):
        df[f"lag_{k}"] = df.groupby("sensor")["temp"].shift(k)
    df["roll"] = (
        df.groupby("sensor")["temp"].rolling(24).mean().reset_index(level=0, drop=True)
    )
    df = df.dropna()
    train = df[df["time"] < df["time"].quantile(0.8)]
    test = df.drop(train.index)
    return pd.Series(
        {"train": len(train), "test": len(test), "mean": train.roll.mean()}
    )


def funnel(pd, t):
    df = t["clicks"]
    counts = df.pivot_table(
        index="user", columns="page", values="ms", aggfunc="count", fill_value=0
    )
    seen = (counts > 0).sum()
    return (seen / len(counts)).reindex(["home", "item", "cart", "pay"])


def top_products(pd, t):
    df = t["orders"].merge(t["products"], on="product_id")
    df["value"] = df["cost"] * df["quantity"]
    sums = df.groupby(["category", "product_id"], as_index=False)["value"].sum()
    top = sums.sort_values("value", ascending=False).groupby("category").head(3)
    share = sums["value"] / sums.groupby("category")["value"].transform("sum")
    top = top.assign(share=share)
    return top.sort_values(["category", "value"], ascending=[True, False])


def word_counts(pd, t):
    text = t["orders"]["City"].str.lower().str.strip()
    counts = text.value_counts()
    common = counts[counts > 10].index
    return text.where(text.isin(common), "other").value_counts(normalize=True)


SCRIPTS = [
    *(clean_orders, monthly_sales, sales_pivot, quality_report, outliers, customers),
    *(hourly, daily_total, by_grouper, smooth, by_hour, year_over_year, sessions),
    *(features, target_encoding, lags, funnel, top_products, word_counts),
]


class Timed(Capture):
    """Also notes the script's line of each event, and how long lines take."""

    def __init__(self):
        super().__init__()
        self.lines = collections.defaultdict(list)

    def _record(self, kind, what, why):
        super()._record(kind, what, why)
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_filename != __file__:
            frame = frame.f_back
        if frame is not None and kind != "run":
            self.lines[frame.f_lineno].append((kind, what, why))


def line_times(func, *args):
    """The result, and the seconds spent on each line of the script."""
    spent = collections.Counter()
    last = {}

    def trace(frame, event, arg):
        if frame.f_code.co_filename != __file__:
            return None
        now = time.perf_counter()
        if frame in last:
            line, since = last[frame]
            spent[line] += now - since
        last[frame] = frame.f_lineno, time.perf_counter()
        if event == "return":
            last.pop(frame)
        return trace

    sys.settrace(trace)
    try:
        out = unwrap(func(*args))
    finally:
        sys.settrace(None)
    return out, spent


def compare(got, expected):
    try:
        if isinstance(expected, pd.DataFrame):
            tm.assert_frame_equal(got, expected, check_freq=False)
        else:
            tm.assert_series_equal(got, expected, check_freq=False)
    except AssertionError as err:
        try:
            loose = {"check_dtype": False, "check_index_type": False}
            check = getattr(
                tm, f"assert_{'frame' if expected.ndim == 2 else 'series'}_equal"
            )
            check(got, expected, check_freq=False, check_categorical=False, **loose)
        except AssertionError:
            return "WRONG " + " ".join(str(err).split())[:200]
        return "other type"
    return "same"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--rows", type=int, default=500_000)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    data = make_data(args.rows)
    source = Path(__file__).read_text().split("\n")
    total = collections.Counter()
    for script in SCRIPTS:
        name = script.__name__
        if args.names and name not in args.names:
            continue
        best = {"eager": 9e9, "captured": 9e9}
        for _ in range(3):
            start = time.perf_counter()
            expected = script(pd, dict(data))
            best["eager"] = min(best["eager"], time.perf_counter() - start)
            session = Timed()
            start = time.perf_counter()
            tables = {key: session.frame(df) for key, df in data.items()}
            try:
                got = unwrap(script(session.pandas, tables))
            except Exception as err:
                got = err
            best["captured"] = min(best["captured"], time.perf_counter() - start)
        answer = (
            f"RAISES {type(got).__name__}: {got}"[:200]
            if isinstance(got, Exception)
            else compare(got, expected)
        )
        total.update(best)
        print(
            f"\n{name:16} eager {best['eager'] * 1e3:7.0f} ms  captured "
            f"{best['captured'] * 1e3:7.0f} ms  {answer}"
        )
        if isinstance(got, Exception):
            continue
        session = Timed()
        tables = {key: session.frame(df) for key, df in data.items()}
        _, spent = line_times(script, session.pandas, tables)
        for line, events in sorted(session.lines.items()):
            code = source[line - 1].strip()[:60]
            print(f"   {spent[line] * 1e3:6.0f} ms  {code}")
            for kind, what, why in dict.fromkeys(events):
                print(f"              {kind}: {what}: {why}")
    print({key: round(value * 1e3) for key, value in total.items()})


if __name__ == "__main__":
    main()
