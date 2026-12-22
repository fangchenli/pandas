"""
Run unchanged eager pandas functions twice: on DataFrames and on captured
proxies. Check the answers agree and time both.

    python lazy_dev/capture/run_capture.py [rows]
"""

from __future__ import annotations

import sys
import time

import numpy as np

import pandas as pd

from pandas.lazy.capture import capture


def make_data(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame(
        {
            "order_id": np.arange(n),
            "cust": rng.integers(0, max(n // 20, 2), n),
            "status": rng.choice(["F", "O", "P"], n),
            "price": rng.uniform(1, 1000, n).round(2),
            "qty": rng.integers(1, 50, n),
            "disc": rng.uniform(0, 0.1, n).round(2),
            "comment": rng.choice(["fast ship", "special request", "none", "gift"], n),
        }
    )
    n_cust = max(n // 20, 2)
    customers = pd.DataFrame(
        {
            "cust": np.arange(n_cust),
            "segment": rng.choice(["AUTO", "BUILD", "MACH", "HOUSE"], n_cust),
            "balance": rng.uniform(-1000, 10000, n_cust).round(2),
        }
    )
    return orders, customers


# --- unchanged eager-style user code -----------------------------------------


def revenue_by_status(orders, customers):
    df = orders[orders["qty"] > 10]
    df["revenue"] = df["price"] * df["qty"] * (1 - df["disc"])
    return df.groupby("status")["revenue"].sum()


def top_segments(orders, customers):
    big = customers[customers["balance"] > 0]
    joined = orders.merge(big, on="cust")
    joined = joined[joined["comment"].str.contains("special")]
    out = joined.groupby(["segment", "status"]).agg({"price": "mean", "qty": "sum"})
    return out


def projection_heavy(orders, customers):
    df = orders.assign(net=lambda d: d["price"] * (1 - d["disc"]))
    df = df[(df["status"] == "F") & (df["net"] > 500)]
    df = df[["order_id", "cust", "net"]]
    return df.sort_values("net", ascending=False).head(10)


def with_scalar_branch(orders, customers):
    # Data-dependent Python control flow: a forced materialization.
    mean = orders["price"].mean()
    df = orders[orders["price"] > mean]
    if len(df) > len(orders) // 3:
        df = df[df["qty"] < 25]
    return df.groupby("status")["qty"].sum()


def uses_unsupported(orders, customers):
    df = orders[orders["status"] != "P"]
    df = df.pivot_table(index="status", columns="comment", values="qty", aggfunc="sum")
    return df


def filter_after_groupby(orders, customers):
    per_cust = orders.groupby("cust", as_index=False).agg({"price": "sum"})
    rich = per_cust[per_cust["price"] > 5000]
    return rich.merge(customers, on="cust", how="left")


def several_results(orders, customers):
    # What a notebook does: one prepared frame, several looks at it.
    df = orders.merge(customers[customers["balance"] > 0], on="cust")
    df["net"] = df["price"] * (1 - df["disc"])
    total = df["net"].sum()
    if df.groupby("status")["net"].mean().max() > total / len(df):
        df = df[df["qty"] > 5]
    return df.groupby("segment")["net"].sum() / total


PROGRAMS = [
    revenue_by_status,
    top_segments,
    projection_heavy,
    with_scalar_branch,
    uses_unsupported,
    filter_after_groupby,
    several_results,
]


def best_of_three(program, *frames):
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        result = program(*frames)
        times.append(time.perf_counter() - t0)
    return result, min(times)


def run(n: int) -> None:
    orders, customers = make_data(n)
    for program in PROGRAMS:
        run_captured = capture(program)
        expected, t_eager = best_of_three(program, orders, customers)
        got, t_cap = best_of_three(run_captured, orders, customers)
        try:
            if isinstance(expected, pd.Series):
                pd.testing.assert_series_equal(got, expected)
            else:
                pd.testing.assert_frame_equal(got, expected)
            verdict = "same"
        except AssertionError as err:
            verdict = "DIFF: " + str(err).replace("\n", " ")[:300]
        print(
            f"{program.__name__:22s} eager {t_eager * 1e3:8.1f} ms  "
            f"captured {t_cap * 1e3:8.1f} ms  {verdict}"
        )
        print("    " + run_captured.last_capture.report().replace("\n", "\n    "))


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
