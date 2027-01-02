"""Random queries, simulated on several partitions and run by the engine.

Each query is a few random steps over three small files of many parts.
The two results have to be equal, rows in the same order, or the simulator has
to refuse.
"""

import random

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    cost,
    csv_pieces,
    scan,
)

pytest.importorskip("pyarrow")

from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.simulate import simulate

STEPS = {
    "join": 2,
    "semi_join": 1,
    "group": 2,
    "distinct": 1,
    "sort": 1,
    "slice": 1,
    "tail": 1,
    "top_k": 1,
    "group_head": 1,
    "filter": 1,
    "concat": 1,
    "window": 1,
    "compute": 1,
    "neighbours": 1,
    "whole_column": 1,
}
# those that do not need a column of numbers
FOR_ANY_COLUMNS = {"join", "semi_join", "distinct", "sort", "slice", "tail"}


@pytest.fixture(scope="module", params=["parquet", "sorted parquet", "csv"])
def files(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("random")
    rng = np.random.default_rng(5)
    for value, n in (("x", 90), ("y", 60), ("z", 40)):
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 12, n),
                "j": rng.integers(0, 6, n),
                "g": rng.choice(["a", "b", None, "c"], n),
                value: rng.normal(size=n).round(1),
            }
        )
        if request.param == "sorted parquet":
            # partitions can be cut where a value of k ends
            df = df.sort_values("k", ignore_index=True)
        df.loc[::5, value] = np.nan
        if request.param == "csv":
            df.to_csv(path / f"{value}.csv", index=False)
        else:
            df.to_parquet(path / f"{value}.parquet", row_group_size=2)
    return [str(path / f"{value}.{request.param.split()[-1]}") for value in "xyz"]


class _RandomQuery:
    def __init__(self, files, seed):
        self.rng = random.Random(seed)
        self.sources = [scan(file) for file in files]
        self.n_names = 0
        self.steps = []
        self.frame = self.sources[0]
        for _ in range(self.rng.randint(1, 5)):
            (step,) = self.rng.choices(list(STEPS), STEPS.values())
            if step not in FOR_ANY_COLUMNS and not self.numbers(self.frame):
                continue
            self.steps.append(step)
            self.frame = getattr(self, step)(self.frame)

    def name(self):
        self.n_names += 1
        return f"new{self.n_names}"

    def numbers(self, frame):
        return [n for n in frame.columns if frame.schema[n].is_numeric()]

    def number(self, frame):
        return self.rng.choice(self.numbers(frame))

    def key(self, frame):
        names = [n for n in frame.columns if n in ("k", "j")]
        return self.rng.choice(names) if names else None

    def join(self, frame):
        key = self.key(frame)
        if key is None:
            return frame
        how = self.rng.choice(["inner", "left", "right"])
        other = self.rng.choice(self.sources[1:])
        other = other.select(key, col("g").alias(self.name()))
        if self.rng.random() < 0.5:
            return frame.join(other, on=key, how=how)
        renamed = self.name()
        other = other.select(col(key).alias(renamed), other.columns[1])
        joined = frame.join(other, left_on=key, right_on=renamed, how=how)
        return joined.filter(col(key) < 7) if self.rng.random() < 0.5 else joined

    def semi_join(self, frame):
        key = self.key(frame)
        if key is None:
            return frame
        other = self.sources[1].filter(col("y") > 0.5)
        return frame.join(other, on=key, how=self.rng.choice(["semi", "anti"]))

    def group(self, frame):
        keys = {self.key(frame) or self.number(frame)}
        if self.rng.random() < 0.3:
            keys.add(self.rng.choice(frame.columns))
        function = self.rng.choice("first last sum max median count".split())
        value = getattr(col(self.number(frame)), function)()
        return frame.group_by(*sorted(keys)).agg(value.alias(self.name()))

    def distinct(self, frame):
        names = self.rng.sample(frame.columns, self.rng.randint(1, len(frame.columns)))
        if self.rng.random() < 0.5:
            return frame.distinct(names[0])
        return frame.select(*names).distinct()

    def sort(self, frame):
        by = self.rng.choice(frame.columns)
        if frame.schema[by].is_numeric() and self.rng.random() < 0.5:
            by = (col(by) - 3) ** 2
        return frame.sort(by, descending=self.rng.random() < 0.5)

    def slice(self, frame):
        return frame.slice(self.rng.randint(0, 5), self.rng.randint(5, 60))

    def tail(self, frame):
        return frame.tail(self.rng.randint(5, 60))

    def top_k(self, frame):
        return frame.top_k(self.rng.randint(3, 30), by=self.number(frame))

    def group_head(self, frame):
        return frame.group_by(self.number(frame)).head(2)

    def filter(self, frame):
        return frame.filter(col(self.number(frame)) > 0)

    def concat(self, frame):
        return concat([frame, frame.filter(col(self.number(frame)) < 5)])

    def window(self, frame):
        total = col(self.number(frame)).cum_sum().over(self.number(frame))
        return frame.with_columns(total.alias(self.name()))

    def compute(self, frame):
        return frame.with_columns((col(self.number(frame)) * 2).alias(self.name()))

    def neighbours(self, frame):
        value = col(self.number(frame))
        choices = [
            value.cum_sum(),
            value.cum_max(),
            value.ffill(),
            value.bfill(),
            value.shift(self.rng.choice([-3, 1, 12])),
            value.diff(),
            value.rolling_sum(self.rng.randint(2, 9), min_periods=1),
        ]
        computed = self.rng.choice(choices)
        if self.rng.random() < 0.3:
            return frame.filter(computed > 0)
        return frame.with_columns(computed.alias(self.name()))

    def whole_column(self, frame):
        value = col(self.number(frame))
        whole = getattr(value, self.rng.choice("mean min sum first last".split()))()
        if self.rng.random() < 0.5:
            return frame.filter(value >= whole)
        return frame.with_columns((value - whole).alias(self.name()))


@pytest.mark.parametrize("largest_small_input", [0, 20, 45])
@pytest.mark.parametrize("first_seed", range(0, 100, 10))
def test_random_query(files, first_seed, largest_small_input, monkeypatch):
    monkeypatch.setattr(csv_pieces, "MIN_BYTES_TO_CUT", 0)
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", largest_small_input)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", largest_small_input)
    if largest_small_input < 45:
        # look up the rows of every join that may lose some before they move
        monkeypatch.setattr(cost, "KEYS_FIRST_MIN_ROWS", 0)
        monkeypatch.setattr(cost, "MATCHES_MOST", 1)
        monkeypatch.setattr(cost, "KEYS_SENT_MOST", 1_000)
    refused = 0
    for seed in range(first_seed, first_seed + 10):
        query = _RandomQuery(files, seed)
        whole = query.frame.collect(use_physical_planner=True)
        plan = plan_distributed(query.frame._get_optimized_plan())
        for n in (1, 4):
            try:
                result = simulate(plan, n)
            except NotImplementedError:
                refused += 1
                continue
            message = f"seed {seed}, {n} partitions: {', '.join(query.steps)}"
            try:
                tm.assert_frame_equal(result, whole, rtol=1e-9, atol=1e-9)
            except AssertionError as err:
                raise AssertionError(message) from err
    assert refused <= 4
