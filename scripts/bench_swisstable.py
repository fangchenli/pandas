"""
Compare khash with the Swiss table in pandas, through public functions.

Needs a build of the branch feature/swisstable-prototype. Both tables are in
the same build and are switched with the option compute.use_swisstable.

    python bench_swisstable.py OUT.csv [shapes|dtypes|sizes|isin|memory ...]

Each case alternates between the two tables. The time is the fastest of at
least 5 samples (3 if slow), a sample being a loop of at least 1 ms. Run it
several times: rows are appended, with the number of the run.

memory needs Linux with glibc. It gives the peak memory of the call in MB, in
the columns for the times.
"""

import csv
import ctypes
import os
import sys
import time

import numpy as np

import pandas as pd

N = 10**6
rng = np.random.default_rng(0)
OPTION = "compute.use_swisstable"

OPS = {
    "factorize": lambda s, v: pd.factorize(s),
    "unique": lambda s, v: s.unique(),
    "duplicated": lambda s, v: s.duplicated(),
    "value_counts": lambda s, v: s.value_counts(),
    "isin": lambda s, v: s.isin(v),
    "groupby.sum": lambda s, v: v[1].groupby(s, sort=False).sum(),
}


def distinct(n):
    """n distinct random integers of up to 52 bits, exact as float64"""
    x = np.unique(rng.integers(0, 2**52, n + n // 50 + 10))
    rng.shuffle(x)
    return x[:n]


def pick(d, n):
    return distinct(d)[rng.integers(0, d, n)]


def shapes():
    hours = np.arange(N) * 3600 * 10**9
    yield "consecutive", np.arange(N)
    yield "hourly timestamps", hours.view("M8[ns]")
    yield "shuffled range", rng.permutation(N)
    yield "sorted, 10 of each", np.repeat(np.arange(N // 10), 10)
    yield "range, 100k distinct", rng.integers(0, 100_000, N)
    for d, name in (
        (100, "100"),
        (10_000, "10k"),
        (100_000, "100k"),
        (300_000, "300k"),
    ):
        yield f"random, {name} distinct", pick(d, N)
    yield "random, all distinct", distinct(N)
    zipf = rng.zipf(1.3, N)
    yield "skewed (Zipf)", np.where(zipf < 2**40, zipf, 0)


def dtypes():
    # 10,000 distinct values spread over the range of the dtype, for which
    # 8-bit dtypes have too few
    base = rng.integers(0, 10_000, N)
    spread = distinct(10_000)
    for dtype in (
        "bool int8 uint8 int16 uint16 int32 uint32 int64 uint64 float32 float64 "
        "complex64 complex128 datetime64[ns] Int64 Float64 boolean"
    ).split():
        low = dtype.lower()
        d = 2 if low.startswith("bool") else 100 if low.endswith("int8") else 10_000
        bits = int("".join(c for c in dtype if c.isdigit()) or 0)
        x = base % d
        if bits >= 32:
            # 52 bits, or 31 for int32 and uint32, or 24 for float32, complex64
            shift = 28 if low in ("float32", "complex64") else 21 if bits == 32 else 0
            x = spread[x] >> shift
        if dtype[0] in "IFb" and dtype != "bool":
            x = pd.array(x.astype(bool) if dtype == "boolean" else x, dtype=dtype)
            x[::20] = pd.NA
        elif dtype == "datetime64[ns]":
            x = x.view(dtype)
        else:
            x = x.astype(dtype)
        yield dtype, x


def cases(group):
    if group in ("shapes", "dtypes"):
        for name, x in globals()[group]():
            s = pd.Series(x)
            u = s.drop_duplicates()
            values = u.iloc[rng.permutation(len(u))[: max(1, len(u) // 2)]]._values
            yield from ((name, N, op, s, values) for op in OPS)
    elif group == "sizes":
        for n in (100, 1000, 10_000, 100_000, 10**6, 10**7):
            for name, x in (
                ("10% distinct", pick(n // 10, n)),
                ("all distinct", distinct(n)),
            ):
                s = pd.Series(x)
                values = np.unique(x)[::2].copy()
                rng.shuffle(values)
                yield from ((name, n, op, s, values) for op in OPS)
    elif group == "isin":
        for m in (10, 100, 1000, 10_000, 50_000, 100_000, 300_000, 10**6, 3 * 10**6):
            keys = distinct(2 * m)
            s = pd.Series(keys[rng.integers(0, 2 * m, N)])
            yield "half are in values", m, "isin", s, keys[:m]
            f = pd.Series(s.to_numpy().astype("f8"))
            yield "half are in values, float64", m, "isin", f, keys[:m].astype("f8")


def sample(f, s, v, loops):
    start = time.perf_counter()
    for _ in range(loops):
        f(s, v)
    return (time.perf_counter() - start) / loops


def check(f, s, v):
    results = []
    for swiss in (False, True):
        with pd.option_context(OPTION, swiss):
            results.append(f(s, v))
    left, right = ([r] if not isinstance(r, tuple) else r for r in results)
    for a, b in zip(left, right, strict=True):
        if isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b)
        else:
            assert pd.Series(a).equals(pd.Series(b))


def compare(f, s, v):
    loops = max(1, int(0.001 / max(sample(f, s, v, 1), 1e-7)))
    best = [np.inf, np.inf]
    start = time.perf_counter()
    done = 0
    while done < 5 or (done < 15 and time.perf_counter() - start < 0.4):
        for i in (0, 1):
            pd.set_option(OPTION, bool(i))
            best[i] = min(best[i], sample(f, s, v, loops))
        done += 1
        if done >= 3 and time.perf_counter() - start > 8:
            break
    pd.set_option(OPTION, False)
    return best


def peak_mb(f, s, v, swiss):
    """Peak memory of a call, in a child process"""
    read, write = os.pipe()
    if os.fork() == 0:
        # give free memory back, and get large arrays straight from the system
        libc = ctypes.CDLL(None)
        libc.mallopt(-3, 65536)
        libc.malloc_trim(0)
        pd.set_option(OPTION, swiss)
        f(s.iloc[:100], v if isinstance(v, tuple) else v[:50])

        def status(key):
            with open("/proc/self/status") as file:
                return next(int(x.split()[1]) for x in file if x.startswith(key))

        with open("/proc/self/clear_refs", "w") as file:
            file.write("5")  # resets the peak
        before = status("VmRSS")
        f(s, v)
        os.write(write, str((status("VmHWM") - before) / 1024).encode())
        os._exit(0)
    os.wait()
    os.close(write)
    with os.fdopen(read) as file:
        return float(file.read())


def main():
    out, groups = sys.argv[1], sys.argv[2:] or ["shapes", "dtypes", "sizes", "isin"]
    new = not os.path.exists(out)
    run = 1 if new else 1 + max(int(r["run"]) for r in csv.DictReader(open(out)))
    with open(out, "a", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow("run group case n op khash_ms swiss_ms".split())
        for group in groups:
            source = "shapes" if group == "memory" else group
            for name, n, op, s, v in cases(source):
                if op == "groupby.sum":
                    v = (None, pd.Series(np.ones(len(s))))
                if group == "memory":
                    a, b = (peak_mb(OPS[op], s, v, x) / 1000 for x in (False, True))
                else:
                    if len(s) <= N:
                        check(OPS[op], s, v)
                    a, b = compare(OPS[op], s, v)
                writer.writerow(
                    [run, group, name, n, op, f"{a * 1e3:.5g}", f"{b * 1e3:.5g}"]
                )
                file.flush()


if __name__ == "__main__":
    main()
