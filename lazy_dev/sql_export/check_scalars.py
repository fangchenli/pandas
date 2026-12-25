"""Experiment: numbers that captured code computes stay queries in the exported SQL.

``x.sum()`` has to give a number at once. Here that number is a float that also
remembers its query, so a later plan that uses it can say (SELECT ...) for it.
"""

import operator
import sys
from pathlib import Path

for d in ("benchmarks", "capture"):
    sys.path.insert(0, str(Path(__file__).parents[1] / d))
import bench_tpch as B
import duckdb
import queries_tpch
import exporter as X
from sqlglot import exp
from pandas.lazy.capture import capture, rows


class Remembered(float):
    def __new__(cls, value, query):
        self = float.__new__(cls, value)
        self.query = query
        return self


def arithmetic(name, kind):
    f = getattr(operator, name)

    def forward(a, b):
        return Remembered(f(float(a), float(b)), (kind, a, b))

    def backward(a, b):
        return Remembered(f(float(b), float(a)), (kind, b, a))

    setattr(Remembered, f"__{name}__", forward)
    setattr(Remembered, f"__r{name}__", backward)


for n, k in (
    ("add", exp.Add),
    ("sub", exp.Sub),
    ("mul", exp.Mul),
    ("truediv", exp.Div),
):
    arithmetic(n, k)

old_aggregate = rows.Rows.aggregate


def aggregate(self, exprs, **kw):
    values = old_aggregate(self, exprs, **kw)
    return [
        Remembered(v, (self.reading([e]).agg(e.alias("value")),))
        if isinstance(v, float)
        else v
        for v, e in zip(values, exprs)
    ]


rows.Rows.aggregate = aggregate

old_literal, current = X.literal, []


def as_sql(v):
    if not isinstance(v, Remembered):
        return old_literal(v).sql
    if len(v.query) == 3:
        kind, a, b = v.query
        return exp.Paren(this=X.both(kind, as_sql(a), as_sql(b)))
    e = current[0]
    q = v.query[0]
    e.refs = X.Counter()
    e.count(q._plan)
    return exp.Subquery(this=e.select(e.visit(q._plan)))


def literal(v):
    raw = X.strip(v).value if isinstance(v, (X.Literal, X.Alias)) else v
    return (
        X.Column(as_sql(raw), False) if isinstance(raw, Remembered) else old_literal(v)
    )


X.literal = literal
init = X.Exporter.__init__


def remember(self, *a, **k):
    init(self, *a, **k)
    current[:] = [self]


X.Exporter.__init__ = remember

data, show = Path(sys.argv[1]), [int(a) for a in sys.argv[2:]]
con = duckdb.connect()
for name in B.TABLES:
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM '{data}/{name}.parquet'")
tables = B.load_tables(con)
mem = duckdb.connect()
for name, df in tables.items():
    mem.register(name, df)
ran = []
real = rows.run


def spy(query, *, of=None):
    ran.append(query)
    return real(query, of=of)


rows.run = spy
for n in (11, 14, 15, 22):
    ran.clear()
    result = capture(queries_tpch.QUERIES[n])(tables)
    try:
        text = X.to_sql(ran[-1], tables)
        got = mem.execute(text).df()
        got.columns = list(result.columns)[: got.shape[1]]
        print(
            n,
            len(ran),
            "queries ran; last one alone:",
            B.validate(got, result),
            len(got),
            "rows;",
            text.count("(\n    SELECT"),
            "inner queries",
        )
        if n in show:
            print(text)
    except Exception as err:
        print(n, type(err).__name__, str(err)[:300])
