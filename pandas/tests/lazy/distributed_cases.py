"""What several tests of distributed plans use."""

import numpy as np

import pandas as pd
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.distributed.simulate import (
    simulate,
    simulate_keep,
)


class Simulated:
    """Workers that are this process, and refuse queries when told to."""

    def __init__(self, n=3):
        self.n = n
        self.plans = []
        self.refuses = False

    def steady(self):
        return self

    def run(self, plan):
        return self._simulated(simulate, plan)

    def keep(self, plan):
        return self._simulated(simulate_keep, plan)

    def _simulated(self, function, plan):
        if self.refuses:
            raise NotImplementedError("today")
        self.plans.append(plan)
        return function(plan, self.n)


def two_tables(path):
    """Scans of a large and a small table, for ``QUERIES``."""
    rng = np.random.default_rng(5)
    n = 3000
    fact = pd.DataFrame(
        {
            "id": np.arange(n),
            "k": rng.integers(0, 40, n),
            "s": rng.choice(["ab", "cd", "ef", None], n),
            "x": rng.normal(size=n),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(n), "h"),
        }
    )
    dim = pd.DataFrame({"k": np.arange(0, 40, 2), "name": list("abcdefghij") * 2})
    fact.to_parquet(path / "fact.parquet", row_group_size=500)
    dim.to_parquet(path / "dim.parquet", row_group_size=7)
    return scan(path / "fact.parquet"), scan(path / "dim.parquet")


# every way of moving rows
QUERIES = {
    "filter": lambda f, d: f.filter(col("x") > 0),
    "hash": lambda f, d: (
        f.join(d, on="k").group_by("s").agg(col("x").median().alias("m"))
    ),
    "join": lambda f, d: f.join(d, on="k", how="left"),
    "range": lambda f, d: f.sort("s", "x", descending=[True, False]),
    "range_of_dates": lambda f, d: f.sort("t"),
    "limit": lambda f, d: f.sort("x").head(7),
    "shared": lambda f, d: f.join(
        f.group_by("k").agg(col("x").max().alias("x")), on=["k", "x"]
    ),
    "summary": lambda f, d: f.select("id", col("x").cum_max().alias("m")),
    "consecutive": lambda f, d: f.join(d, on="k").select(
        "id", col("x").shift(1).alias("before")
    ),
    "nothing": lambda f, d: f.filter(col("x") > 1000).sort("x"),
}
