"""Random plans of all operations, several levels deep, over small tables of many
types (narrow integers, float32, infinities, large whole numbers, categories, times
with a zone, missing values; NumPy, masked and Arrow). The plan as written, the
optimized one, and the one with every size gate low give the same frame.

``LAZY_PLAN_SEEDS`` sets the number of seeds (default 300); a failure names its seed
and the steps of its plan. ``test_random_queries.py`` goes over more functions, a few
steps deep.
"""

import contextlib
import os
import random

import numpy as np
import pytest

import pandas as pd
from pandas.lazy import (
    col,
    concat,
    lit,
    when,
)
from pandas.tests.lazy import test_differential

pytest.importorskip("pyarrow")

WORDS = ["a", "b", "", "aa", "B", "é", "text of more than sixteen bytes", "teb"]
# kinds: integer, float, number of an unknown type, text, time, boolean
KINDS = dict(zip("idkjsuvbqxt", "iiinssfbift", strict=True))
FUNCTIONS = {
    "i": ["sum", "min", "max", "mean", "count", "n_unique", "first", "last", "std"],
    "n": ["sum", "min", "max", "mean", "count", "median"],
    "f": ["sum", "min", "max", "mean", "count", "first"],
    "s": ["count", "n_unique", "first"],
    "t": ["min", "max", "count", "n_unique"],
    "b": ["sum", "count", "any", "all"],
}
# messages of errors that depend on the values a plan happens to compute first
VALUE_ERRORS = ("not in range", "truncated", "overflow", "out of bounds")


def make_table(draw, rng):
    n = draw.choice([0, 3, 20, 60, 100, 300])
    distinct, unit = draw.choice([1, 3, 9, 40]), draw.choice(["D", "h"])
    days = pd.to_timedelta(rng.integers(0, 6, n), unit=unit)
    quarters = (rng.normal(size=(2, n)) * 4).round() / 4
    df = pd.DataFrame(
        {
            "i": rng.integers(-9, 9, n),
            "d": rng.permutation(n) - n // 3,
            "k": rng.integers(0, distinct, n),
            "j": rng.integers(-3, 5, n).astype(draw.choice(["i8", "i4", "f8", "f4"])),
            "s": np.array(WORDS, object)[rng.integers(0, draw.choice([1, 3, 8]), n)],
            "u": np.array([f"id{x:03}" for x in rng.permutation(n)], object),
            "v": quarters[0] * draw.choice([1, 1, 1e6]),
            "b": rng.random(n) < 0.4,
            "q": rng.integers(0, 100, n).astype(draw.choice(["i8", "i8", "i2", "i1"])),
            "x": quarters[1].astype("f4"),
            "t": (pd.Timestamp("2020-02-28") + days).astype("M8[us]"),
        }
    )
    if draw.random() < 0.3:
        df["i"] *= 2 ** draw.choice([40, 53])
    if draw.random() < 0.25:
        df["t"] = df["t"].dt.tz_localize("America/New_York")
    if draw.random() < 0.2:
        df["s"] = df["s"].astype("category")
    missing = draw.choice([0, 0.05, 0.4])
    for name in draw.sample("kjsvitx", draw.randint(1, 4)) if missing else ():
        df[name] = df[name].mask(rng.random(n) < missing)
    storage = draw.choice([None, None, "pyarrow", "pyarrow", "numpy_nullable"])
    if storage:
        texts = df["s"]
        df = df.convert_dtypes(dtype_backend=storage)
        if texts.dtype == "category":
            df["s"] = texts
    elif draw.random() < 0.2 and df["s"].dtype != "category":
        df["s"] = df["s"].astype(object)
    if draw.random() < 0.3 and n > 2:
        # an Arrow column of two chunks
        at = draw.randrange(n)
        df = pd.concat([df[:at], df[at:]], ignore_index=True)
    return df


class PlanMaker:
    """Draws lazy frames; ``steps`` names what was drawn."""

    def __init__(self, draw, tables):
        self.draw, self.tables = draw, tables
        self.steps = []
        self.n_names = 0
        self.rows = 1  # (the most that the last frame can have)

    def name(self):
        self.n_names += 1
        return f"c{self.n_names}"

    def column(self, kinds, of):
        """The name of a column of one of the ``of`` kinds, or None."""
        names = [name for name, kind in kinds.items() if kind in of]
        return self.draw.choice(names) if names else None

    def number(self, kinds, depth=0):
        draw = self.draw
        name, chance = self.column(kinds, "ifn"), draw.random()
        text = self.column(kinds, "s")
        if text and draw.random() < 0.1:
            return col(text).str.len()
        if name is None:
            return lit(draw.choice([1, 2.5]))
        if chance < 0.45 or depth > 1:
            return col(name)
        first = self.number(kinds, depth + 1)
        if chance < 0.6:
            return first + self.number(kinds, depth + 1)
        if chance < 0.7:
            return first * draw.choice([2, 0.5])
        if chance < 0.78:
            return first - self.number(kinds, depth + 1)
        if chance < 0.9:
            other = draw.choice([lit(None), lit(0), self.number(kinds, depth + 1)])
            return when(self.test(kinds, depth + 1)).then(first).otherwise(other)
        return first.fill_null(draw.choice([0, 1]))

    def test(self, kinds, depth=0):
        draw = self.draw
        name = draw.choice(list(kinds))
        column, kind, chance = col(name), kinds[name], draw.random()
        if depth < 2 and chance < 0.2:
            left, right = self.test(kinds, depth + 1), self.test(kinds, depth + 1)
            return left & right if draw.random() < 0.6 else left | right
        if depth < 2 and chance < 0.27:
            return ~self.test(kinds, depth + 1)
        if chance < 0.35 or kind == "t":
            return column.is_null() if draw.random() < 0.5 else column.is_not_null()
        if kind == "b":
            return column
        if kind == "s":
            word = draw.choice(WORDS)
            tests = column == word, column != word, column.isin(draw.sample(WORDS, 2))
            return draw.choice([*tests, column.str.contains("te")])
        if draw.random() < 0.2:
            return column <= col(self.column(kinds, "ifn"))
        value = draw.choice([-1, 0, 1, 2, 3])
        tests = column > value, column <= value, column != value
        return draw.choice([*tests, column.isin([value, value + 2])])

    def source(self):
        table = self.draw.choice(self.tables)
        self.rows = max(len(table), 1)
        chosen = {*self.draw.sample(list(KINDS), self.draw.randint(3, 8)), "k"}
        names = {name: f"{self.name()}_{name}" for name in KINDS if name in chosen}
        frame = table.lazy().select(*(col(a).alias(b) for a, b in names.items()))
        return frame, {b: KINDS[a] for a, b in names.items()}

    def frame(self, depth):
        """A lazy frame and the kinds of its columns."""
        if depth <= 0:
            return self.source()
        frame, kinds = self.frame(depth - 1)
        steps = {
            self.filtered: 17,
            self.computed: 10,
            self.selected: 6,
            self.joined: 25,
            self.grouped: 22,
            self.distinct: 6,
            self.sorted: 7,
            self.halves: 7,
        }
        (step,) = self.draw.choices(list(steps), list(steps.values()))
        self.steps.append(step.__name__)
        return step(frame, kinds, depth)

    def filtered(self, frame, kinds, depth):
        return frame.filter(self.test(kinds)), kinds

    def computed(self, frame, kinds, depth):
        name, number = self.name(), self.column(kinds, "ifn")
        if number is None or self.draw.random() < 0.7:
            value = self.number(kinds)
        else:
            function = self.draw.choice(["sum", "max", "mean", "count", "cum_sum"])
            value = getattr(col(number), function)()
            value = value.over(self.draw.choice(list(kinds)))
        return frame.with_columns(value.alias(name)), {**kinds, name: "n"}

    def selected(self, frame, kinds, depth):
        kept = self.draw.sample(list(kinds), self.draw.randint(1, len(kinds)))
        names = {name: self.name() for name in kept}
        frame = frame.select(*(col(a).alias(b) for a, b in names.items()))
        return frame, {b: kinds[a] for a, b in names.items()}

    def joined(self, frame, kinds, depth):
        rows = self.rows
        other, others = self.frame(self.draw.randint(0, max(0, depth - 2)))
        pairs = {}
        for of in self.draw.sample(["in", "s", "t"], self.draw.choice([1, 1, 2])):
            a, b = self.column(kinds, of), self.column(others, of)
            if a and b:
                pairs[a] = b
        how = self.draw.choice(
            ["inner"] * 4 + ["left"] * 3 + ["semi", "anti", "outer", "right"]
        )
        keeps_rows = how in ("semi", "anti")
        if not pairs or (not keeps_rows and rows * self.rows > 100_000):
            self.rows = rows
            return frame, kinds
        self.rows = rows if keeps_rows else rows * self.rows
        left_on, right_on = list(pairs), list(pairs.values())
        frame = frame.join(other, left_on=left_on, right_on=right_on, how=how)
        return frame, kinds if keeps_rows else {**kinds, **others}

    def grouped(self, frame, kinds, depth):
        keys = self.draw.sample(list(kinds), min(len(kinds), self.draw.randint(1, 3)))
        values = [name for name in kinds if name not in keys] or keys
        aggregates, of = [], {key: kinds[key] for key in keys}
        for _ in range(self.draw.randint(1, 4)):
            value, name = self.draw.choice(values), self.name()
            function = self.draw.choice(FUNCTIONS[kinds[value]])
            aggregates.append(getattr(col(value), function)().alias(name))
            same = function in ("min", "max", "first", "last")
            counts = {"count": "i", "n_unique": "i", "any": "b", "all": "b"}
            of[name] = kinds[value] if same else counts.get(function, "n")
        return frame.group_by(*keys).agg(*aggregates), of

    def distinct(self, frame, kinds, depth):
        subset = self.draw.sample(list(kinds), self.draw.choice([0, 1, 1]))
        return frame.distinct(*subset), kinds

    def sorted(self, frame, kinds, depth):
        by = self.draw.sample(list(kinds), min(len(kinds), self.draw.randint(1, 3)))
        frame = frame.sort(*by, descending=[self.draw.random() < 0.4 for _ in by])
        n = self.draw.choice([None, None, 3, 10])
        return (frame if n is None else frame.head(n)), kinds

    def halves(self, frame, kinds, depth):
        self.rows *= 2
        first, second = self.test(kinds), self.test(kinds)
        return concat([frame.filter(first), frame.filter(second)]), kinds


def _outcome(run):
    try:
        return run()
    except Exception as err:
        return err


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", range(int(os.environ.get("LAZY_PLAN_SEEDS", "300"))))
def test_random_plan(seed):
    draw = random.Random(seed)
    tables = [
        make_table(draw, np.random.default_rng(seed + i))
        for i in range(draw.randint(1, 3))
    ]
    maker = PlanMaker(draw, tables)
    query, _ = maker.frame(draw.randint(1, 7))

    def low_gates():
        with pytest.MonkeyPatch.context() as patch, contextlib.ExitStack() as stack:
            test_differential.CONFIGS["all_low"](patch, stack)
            return query.collect(use_physical_planner=True)

    as_written = _outcome(
        lambda: query.collect(use_physical_planner=True, optimize=False)
    )
    results = {
        "optimized": _outcome(lambda: query.collect(use_physical_planner=True)),
        "low gates": _outcome(low_gates),
    }
    for name, result in results.items():
        what = f"seed {seed}, {name}, {maker.steps}"
        errors = [e for e in (result, as_written) if isinstance(e, Exception)]
        if errors:
            by_value = any(part in str(errors[0]) for part in VALUE_ERRORS)
            assert len(errors) == 2 or by_value, f"{what}: {errors[0]!r}"
            continue
        test_differential._assert_same(
            result, as_written, ordered=True, what=what, values_only=True
        )
