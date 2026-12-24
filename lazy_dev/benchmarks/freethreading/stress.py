"""usage: stress.py eager|lazy|write [SECONDS] [THREADS]

Threads share frames whose caches are cold: every round builds a fresh frame,
releases all threads on it together, and checks each answer against the one
computed alone on an equal frame. ``write`` is the unsafe case, one thread
changing a frame others read; it only looks for crashes and torn results.
Prints failures by operation."""

import collections
import sys
import threading
import time

from common import build_name
import numpy as np

import pandas as pd
from pandas.lazy import col
import pandas.testing as tm

kind = sys.argv[1]
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 30
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8


def frame(seed, n=3000):
    r = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "k": r.permutation(n),
            "g": r.integers(0, 40, n),
            "v": r.random(n).round(3),
            "s": pd.Series([f"t{i}" for i in r.integers(0, 200, n)], dtype="str"),
            "o": pd.Series([f"o{i}" for i in r.integers(0, 200, n)], dtype=object),
            "c": pd.Categorical([f"c{i}" for i in r.integers(0, 9, n)]),
            "d": pd.Timestamp("2020") + pd.to_timedelta(r.integers(0, 9999, n), "h"),
            "i": pd.array(r.integers(0, 50, n), dtype="Int64"),
        },
        index=pd.Index(r.permutation(n) * 3, name="ix"),
    )


EAGER = {
    "loc": lambda f: f.loc[[f.index[5], f.index[77]]],
    "loc one": lambda f: f.loc[f.index[9]],
    "get_indexer": lambda f: pd.Series(f.index.get_indexer(f.index[::-1])),
    "is_unique": lambda f: pd.Series([f.index.is_unique, f.index.is_monotonic_increasing]),
    "reindex": lambda f: f[["v"]].reindex(range(0, 9000, 7)),
    "align add": lambda f: f["v"] + f["v"].iloc[::-1],
    "groupby int": lambda f: f.groupby("g")["v"].sum(),
    "groupby text": lambda f: f.groupby("s")["v"].agg(["sum", "max"]),
    "groupby obj": lambda f: f.groupby("o")["v"].mean(),
    "groupby cat": lambda f: f.groupby("c", observed=True)["v"].sum(),
    "merge": lambda f: f[["k", "v"]].merge(f[["k", "g"]], on="k"),
    "merge obj": lambda f: f[["o"]].drop_duplicates().merge(f[["o", "g"]], on="o"),
    "join index": lambda f: f[["v"]].join(f[["g"]]),
    "sort": lambda f: f.sort_values(["g", "k"]),
    "value_counts": lambda f: f["o"].value_counts().sort_index(),
    "dt": lambda f: f["d"].dt.strftime("%Y-%m"),
    "dt parts": lambda f: f["d"].dt.isocalendar(),
    "resample": lambda f: f.set_index("d")["v"].resample("7D").sum(),
    "tz": lambda f: f["d"].dt.tz_localize("US/Pacific", ambiguous="NaT", nonexistent="NaT"),
    "Int64": lambda f: f.groupby("i")["g"].sum(),
    "multiindex": lambda f: f.set_index(["g", "k"]).sort_index().loc[3][["v"]],
    "pivot": lambda f: f.pivot_table(index="g", columns="c", values="v", observed=True),
    "stack": lambda f: f[["g", "k"]].stack(),
    "repr": lambda f: pd.Series([repr(f)]),
    "query": lambda f: f.query("g > 5 and v < 0.5"),
    "describe": lambda f: f.describe(),
    "to_datetime": lambda f: pd.to_datetime(f["d"].astype(str)),
    "option": lambda f: _option(f),
    "period": lambda f: f["d"].dt.to_period("M").astype(str),
    "rolling": lambda f: f["v"].rolling(7).mean(),
}


def _option(f):
    with pd.option_context("display.max_rows", 10):
        return pd.Series([repr(f["v"])])


d2 = pd.DataFrame({"k": range(0, 3000, 2), "w": np.arange(1500.0)})
LAZY = {
    "filter": lambda f: f.lazy().filter(col("v") > 0.5).collect(),
    "group": lambda f: f.lazy().group_by("g").agg(col("v").sum().alias("t")).collect(),
    "group text": lambda f: f.lazy().group_by("s").agg(col("v").mean().alias("t"), col("k").max().alias("m")).collect(),
    "group text, date": lambda f: f.lazy().group_by("s", "g").agg(col("v").count().alias("t")).collect(),
    "join": lambda f: f.lazy().join(d2.lazy(), on="k").group_by("g").agg(col("w").sum().alias("t")).collect(),
    "topk": lambda f: f.lazy().sort("v", "k").limit(20).collect(),
    "contains": lambda f: f.lazy().filter(col("s").str.contains("9")).collect(),
    "expr": lambda f: f.lazy().with_columns((col("v") * 2 + col("g")).alias("z")).collect(),
    "over": lambda f: f.lazy().with_columns(col("v").sum().over("g").alias("z")).collect(),
    "n_unique": lambda f: f.lazy().group_by("g").agg(col("s").n_unique().alias("z")).collect(),
    "categorical": lambda f: f.lazy().group_by("c").agg(col("v").max().alias("z")).collect(),
}


def same(a, b):
    if isinstance(a, pd.DataFrame):
        tm.assert_frame_equal(a, b)
    else:
        tm.assert_series_equal(a, b)


def main():
    if kind == "lazy":
        # reach the threaded paths with small frames
        import pandas.tests.lazy.conftest  # noqa: F401
        pd.set_option("compute.lazy.threads", 4)
    ops = LAZY if kind == "lazy" else EAGER
    fails = collections.Counter()
    first = {}
    calls = 0
    end = time.time() + seconds
    seed = 0
    lock = threading.Lock()
    while time.time() < end:
        seed += 1
        big = 150_000 if kind == "lazy" and seed % 4 == 0 else 3000
        names = list(ops)
        np.random.default_rng(seed).shuffle(names)
        # half the rounds run one operation in every thread (cold-cache race)
        picks = [names[i % 6] for i in range(threads)] if seed % 2 else [names[0]] * threads
        alone = frame(seed, big)
        want = {p: ops[p](alone.copy()) for p in set(picks)}
        shared = frame(seed, big)
        gate = threading.Barrier(threads)

        def work(p, shared=shared, want=want, gate=gate):
            gate.wait()
            for _ in range(3):
                try:
                    got = ops[p](shared)
                    if kind != "write":
                        same(got, want[p])
                except Exception as err:
                    with lock:
                        fails[p, type(err).__name__] += 1
                        first.setdefault((p, type(err).__name__), str(err)[:300])

        ts = [threading.Thread(target=work, args=(p,)) for p in picks]
        if kind == "write":

            def change(shared=shared):
                for j in range(200):
                    shared[f"n{j % 5}"] = j
                    shared.loc[shared.index[j], "v"] = 0.0
                    if j % 5 == 4:
                        del shared["n1"]

            ts.append(threading.Thread(target=change))
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        calls += 3 * threads
    print(f"{build_name()} {kind}: {seed} rounds, {calls} checked calls, {sum(fails.values())} failures")
    for key, n in fails.most_common():
        print("  ", key, n, "|", first[key].replace("\n", " "))


main()
