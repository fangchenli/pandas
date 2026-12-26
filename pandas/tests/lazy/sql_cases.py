"""Tables, queries and a generator of random queries for the tests of SQL, which
compare the lazy engine with DuckDB."""

from __future__ import annotations

import datetime
from decimal import Decimal
import math

import numpy as np

import pandas as pd
from pandas.lazy import sql

NUMBERS = {"int": ["i", "j"], "float": ["f", "g"]}
KINDS = {**NUMBERS, "text": ["s", "u"], "time": ["d"], "bool": ["b"]}
STORAGES = ["numpy", "masked", "arrow", "parquet"]
MASKED = {
    "i": "Int64",
    "j": "Int64",
    "f": "Float64",
    "g": "Float64",
    "s": "string",
    "u": "string",
    "d": "datetime64[us]",
    "b": "boolean",
    "n": "Int64",
}


# --------------------------------------------------------------------------
# comparison with DuckDB
# --------------------------------------------------------------------------


def cell(value):
    """A value of either engine in one form."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating, Decimal)):
        number = float(value)
        return None if math.isnan(number) else float(f"{number:.9g}") + 0.0
    if isinstance(value, (datetime.timedelta, np.timedelta64)):
        return pd.Timedelta(value).total_seconds()
    if isinstance(value, (datetime.date, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    return value


def lazy_rows(query, tables):
    result = sql(query, tables).collect()
    columns = [result.iloc[:, i].astype(object) for i in range(result.shape[1])]
    return [tuple(map(cell, row)) for row in zip(*columns, strict=True)]


def duckdb_rows(query, tables):
    import duckdb

    with duckdb.connect() as con:
        con.execute("SET threads = 1; SET error_on_division_by_zero = false")
        for name, table in tables.items():
            con.register(name, table)
        rows = con.execute(query).fetchall()
    return [tuple(map(cell, row)) for row in rows]


def in_any_order(rows):
    def key(row):
        return tuple((value is None, type(value).__name__, str(value)) for value in row)

    return sorted(rows, key=key)


def sets_the_order(query):
    return "order by" in query.lower().rsplit(")", 1)[-1]


# --------------------------------------------------------------------------
# written queries
# --------------------------------------------------------------------------


def written_tables():
    times = [
        *("2020-01-31", None, "2021-05-03 10:11:12", "2021-05-03", "2020-02-29"),
        *("2019-12-31 23:59:59", "2021-08-15"),
    ]
    t = pd.DataFrame(
        {
            "i": [1, 2, 3, 4, 0, -7, 5],
            "f": [1.5, np.nan, 2.0, 2.0, np.nan, -3.25, 0.0],
            "s": ["a", None, "b", "b", None, "Abc", "a_c%d"],
            "d": pd.to_datetime(times, format="mixed"),
            "b": [True, False, True, True, False, False, True],
            "k": pd.array([1, None, 3, 3, None, -7, 0], dtype="Int64"),
            "a": pd.array([1, None, 3, 3, None, -7, 0], dtype="int64[pyarrow]"),
            "n": np.array([1, 2, 3, 100, -100, 7, 8], dtype="int8"),
            "ab": pd.array([True, None, False, True, None, False, True], "boolean"),
        }
    )
    u = pd.DataFrame(
        {
            "x": [1, 2, 2, 9, 3],
            "y": [1.5, np.nan, 2.0, 7.0, 2.0],
            "s": ["a", "b", None, "zz", "b"],
            "w": [10, 20, 30, 40, 50],
        }
    )
    return {"t": t, "u": u}


QUERIES = [
    "select * from t",
    (
        "select s, count(*) n, sum(f), avg(f), min(s), max(d), count(f), "
        "count(distinct f) from t group by s order by n desc, s"
    ),
    "select d, count(*) from t group by d",
    "select k, sum(i) from t group by k",
    "select a, sum(i), max(f) from t group by a",
    "select ab, count(*) from t group by ab",
    "select f, s, count(*) from t group by f, s",
    "select i+1 as j from t where not (f>1.7)",
    "select i from t where f<>2",
    "select i from t where k<>3",
    "select i from t where a<>3",
    "select i from t where not (k=3 or f>1.7)",
    "select i from t where not (k=3 and f>1.7)",
    (
        "select i, f>1.7, k=3, a=3, not (f>1.7), f>1.7 or k=3, f>1.7 and a=3, "
        "s='b', s<>'b', s like '%b%', s not like 'a%' from t"
    ),
    "select i from t where s not in ('a','b')",
    "select i from t where s not in ('a',null)",
    "select i from t where s in ('a',null)",
    (
        "select i, s in ('a',null), s not in ('a','b'), f in (2,1.5), k in (1,3), i"
        " in (1,2) from t"
    ),
    "select i from t where k between 1 and 3",
    "select i from t where k not between 1 and 2",
    "select i from t where f not between 1 and 1.7",
    (
        "select i, row_number() over (partition by s order by i desc) r, rank() "
        "over (order by f) rk, dense_rank() over (order by f desc) dr, sum(i) over "
        "(partition by s) si, sum(f) over (partition by s) sf, count(*) over () c "
        "from t"
    ),
    (
        "select i, sum(i) over (order by i) a, sum(f) over (order by i) b, avg(f) "
        "over (order by i rows between 1 preceding and current row) c, min(f) over "
        "(order by i) d, max(i) over (order by i rows 2 preceding) e, count(f) over"
        " (order by f) g, sum(i) over (order by f) h from t"
    ),
    (
        "select i, lag(i) over (order by i) a, lead(f,2,-1) over (order by i) b, "
        "first_value(s) over (partition by b order by i) c, last_value(s) over "
        "(partition by b order by i) e, last_value(i) over (partition by b order by"
        " i rows between unbounded preceding and unbounded following) g, ntile(3) "
        "over (order by i) h, percent_rank() over (order by f) p, cume_dist() over "
        "(order by f) q from t"
    ),
    (
        "select s, sum(i) si, rank() over (order by sum(i) desc) r, sum(sum(i)) "
        "over () tot from t group by s"
    ),
    ("select s, i from t qualify row_number() over (partition by s order by i) = 1"),
    (
        "select sum(i), sum(f), min(i), max(s), avg(f), count(*), count(i), max(d),"
        " min(b), max(k) from t where i>99"
    ),
    (
        "select sum(i), sum(f), min(i), max(s), avg(f), count(*), max(d), max(k), "
        "sum(n), stddev(f), var_pop(i), median(f), quantile_cont(i,0.25) from t"
    ),
    "select count(*) from t having count(*) > 100",
    (
        "select 1+1 as x, 'a' y, 1.5*2, 7/2, 7//2, -7//2, -7%3, 2>1, null, null is "
        "null, 'a'||'b'"
    ),
    ("select i/2, i//2, i%3, i//i, i%i, i*0.5, -i, n%7, n/2, f/2 from t where i<>0"),
    "select i/0, f/0 from t",
    "select i//n, f%2, 10//(i+100), i//(-2), i%(-3) from t",
    (
        "select i from t where i in (select i+1 from t) union all select 9 order by"
        " 1 limit 3"
    ),
    "select a.i,b.i from t a left join t b on a.i=b.i+1 and b.f>1.7",
    "select a.i,b.i from t a left join t b on a.i=b.i+1 and a.f>1.7",
    "select a.i,b.i from t a left join t b on a.i<b.i",
    "select a.i,b.x from t a right join u b on a.i=b.x",
    "select a.i,b.x,a.f,b.y from t a full join u b on a.i=b.x",
    "select a.i,b.x,a.f,b.y from t a full join u b on a.f=b.y",
    "select a.i,b.x,a.f,b.y from t a full join u b on a.i=b.x and b.w>20",
    "select a.i,b.x,a.s from t a join u b on a.s=b.s",
    "select a.i,b.x,a.s from t a left join u b on a.s=b.s",
    "select a.i,b.x from t a join u b on a.f=b.y and a.i<b.w",
    "select a.i,b.x from t a, u b where a.f=b.y and a.i<b.x",
    "select a.i,b.x from t a cross join u b where a.i>b.x",
    "select * from t join u using (s)",
    "select s, i, w from t left join u using (s)",
    "select s, i, w from t right join u using (s)",
    "select * from u natural join t",
    "select i from t where exists (select 1 from u where x=i)",
    "select i from t where not exists (select 1 from u where x=i)",
    "select i from t where not exists (select 1 from u where u.s=t.s)",
    "select i from t where exists (select 1 from u where u.s=t.s and u.x<>t.i)",
    ("select i from t where not exists (select 1 from u where u.s=t.s and u.x<>t.i)"),
    ("select i from t where not exists (select 1 from u where u.s=t.s and u.y>t.f)"),
    (
        "select i from t where exists (select 1 from u where u.s=t.s and u.y>t.f "
        "and u.x<t.i)"
    ),
    "select i from t where exists (select 1 from u where u.x<t.i)",
    "select i from t where not exists (select 1 from u where u.x<t.i)",
    "select i from t where exists (select 1 from u where x>100)",
    "select i from t where i in (select x from u)",
    "select i from t where i not in (select x from u)",
    "select i from t where f not in (select y from u)",
    "select i from t where f not in (select y from u where y is not null)",
    "select i from t where f not in (select y from u where x>100)",
    "select i from t where i in (select x from u where u.s=t.s)",
    (
        "select i, i in (select x from u), f in (select y from u), exists (select 1"
        " from u where u.s=t.s), f not in (select y from u) from t"
    ),
    "select i from t where i=1 or exists (select 1 from u where u.s=t.s)",
    "select i from t where i=1 or f in (select y from u)",
    "select i from t where f > (select avg(y) from u)",
    (
        "select i, (select max(w) from u where u.x=t.i) m, (select count(*) from u "
        "where u.x=t.i) c, (select sum(w)+count(*) from u where u.s=t.s) z from t"
    ),
    "select i from t where i < (select sum(w) from u where u.x=t.i)",
    "select i from t where i < (select sum(w) from u where u.x<t.i)",
    "select i, (select max(w) from u where u.x<t.i) from t",
    "select (select w from u order by w desc limit 1) as m, i from t",
    "select (select w from u where w>1000 limit 1) as m, i from t",
    "select i from t where i = (select max(x) from u)",
    "select distinct s from t order by s",
    "select distinct s, f from t",
    "select s from t union select s from u",
    "select s from t intersect select s from u",
    "select s from t except select s from u",
    "select i, f from t except select x, y from u",
    (
        "with a as (select i, f from t where i>1), b(z) as (select max(i) from a) "
        "select a.i, b.z from a, b where a.i<b.z"
    ),
    ("with a as (select i, s from t) select p.i, q.i from a p join a q on p.s=q.s"),
    (
        "select case when f>1.7 then 'hi' when f<0 then 'neg' end c, case s when "
        "'b' then 1 else 0 end, case when i>2 then i end, case when i>2 then null "
        "else s end, case when i>2 then f else i end from t"
    ),
    (
        "select coalesce(f,i,0), coalesce(s,'none'), nullif(i,3), nullif(s,'b'), "
        "greatest(i,f), least(i,k,2), ifnull(k,-1), if(i>2,'x','y') from t"
    ),
    (
        "select upper(s), lower(s), length(s), substring(s,1,1), substr(s,2), "
        "substring(s from 2 for 1), substr(s,-2), substr(s,0,2), left(s,1), "
        "right(s,2), s||'x', concat(s,'x',i), replace(s,'b','zz'), strpos(s,'c'), "
        "reverse(s), trim(' a '), trim(s) from t"
    ),
    (
        "select s like 'a%', s like '_b_', s like '%c', s like '%b%c%', s ilike "
        "'A%', s like 'a_c%d', s like 'b', starts_with(s,'a'), ends_with(s,'c'), "
        "contains(s,'b'), regexp_matches(s,'^[ab]') from t"
    ),
    (
        "select year(d), month(d), day(d), hour(d), minute(d), second(d), "
        "quarter(d), dayofweek(d), isodow(d), dayofyear(d), extract(year from d), "
        "date_part('month',d) from t"
    ),
    (
        "select date_trunc('month',d), date_trunc('year',d), "
        "date_trunc('quarter',d), date_trunc('week',d), date_trunc('day',d), "
        "date_trunc('hour',d), d::date from t"
    ),
    (
        "select d + interval 1 day, d - interval '2' hour, strftime(d,'%Y-%m'), "
        "datediff('day', d, timestamp '2021-01-01'), datediff('month', timestamp "
        "'2019-01-01', d), datediff('year', timestamp '2019-06-01', d) from t"
    ),
    (
        "select i from t where d >= date '2020-02-01' and d < date '2020-02-01' + "
        "interval '18' month"
    ),
    "select i from t where d >= '2020-02-01'",
    (
        "select date '2020-01-31' + interval 1 month, date '2020-03-01' - interval "
        "'1' year"
    ),
    (
        "select round(f,1), round(f), round(-2.5), round(2.345,2), floor(f), "
        "ceil(f), abs(i), abs(f), sqrt(abs(i)), i^2, pow(f,2), sign(f) from t"
    ),
    (
        "select cast(f as int), cast(i as varchar), cast(k as double), cast('12' as"
        " int), cast(b as varchar), cast(b as int), cast(f as bigint), cast(n as "
        "smallint), cast(i as decimal(10,2)) from t"
    ),
    "select i from t order by f desc nulls last, i",
    "select i from t order by f nulls first, i",
    "select i from t order by f desc nulls first, i desc",
    "select i, s from t order by s, f, i limit 3 offset 2",
    "select i as x from t order by x desc limit 2",
    "select i from t order by -i",
    "select s, count(*) from t group by all order by all",
    "select b, s, sum(i) from t group by rollup(b, s)",
    "select b, s, sum(i) from t group by cube(b, s) order by b, s, 3",
    "select b, s, d, sum(i) from t group by grouping sets ((b,s),(d),())",
    (
        "select sum(i) filter (where f>1.7), count(*) filter (where s='b'), "
        "count(f) filter (where b), sum(f) filter (where i>99), count_if(i>2) from "
        "t"
    ),
    (
        "select b, sum(i) filter (where f>1.7), count(*) filter (where s='b'), "
        "sum(case when s='b' then 1 else 0 end) from t group by b"
    ),
    "select i % 2 as p, count(*) from t group by p",
    "select i % 2 as p, count(*) from t group by 1 having count(*)>2",
    "select i+1, (i+1)*2, count(*) from t group by i+1",
    "select upper(s) q, count(*) from t group by upper(s)",
    (
        "select x.p, y.p from (select i p from t) x join (select i+1 p from t) y on"
        " x.p=y.p"
    ),
    "select t.* exclude (d, ab), u.w from t join u on t.i=u.x",
    "select * replace (i+1 as i) from t",
    "select * from (values (1,'a'),(2,null)) v(p,q)",
    "select t.i, t.i from t",
    "select count(*), 5 from t group by 2",
    "select i from t where ab",
    "select i from t where not ab",
    "select i from t where ab is null",
    (
        "select i, ab is true, ab is not true, ab is false, f is null, f is "
        "distinct from 2, k is not distinct from a, i is null from t"
    ),
    "select i from t where b and i > 1",
    "select i from t where s is not null and (f=1.5 or f=2) and i<4",
    ("select bool_or(b), bool_and(b), bool_or(ab), any_value(s) is not null from t"),
    "select corr(i,f) from t",
    "select s, bool_or(b), min(b), max(ab) from t group by s",
    "select x, (select count(*) from t where t.s = u.s and t.i > u.x) from u",
    "select i from t where (i, f) in (select x, y from u)",
    (
        "select a.i, b.x, c.w from t a join u b on a.i=b.x left join u c on c.x=b.x"
        " and c.w>10 where a.f>0"
    ),
    "select i from t semi join u on t.i=u.x",
    "select i from t anti join u on t.i=u.x",
    "select i from t limit 0",
    "select sum(i) from t limit 0",
    "select i from (select * from t order by i limit 3) z order by i desc",
    ("select max(i) + min(i) * 2 as z, sum(i)/count(*) from t where s is not null"),
    (
        "select t.i from t where t.i > (select min(x) from u) and t.f < (select "
        "max(y) from u) order by i"
    ),
    (
        "select d.i from (select i, row_number() over (order by i) rn from t) d "
        "where rn between 2 and 4"
    ),
    "select 'x' as l, i from t union all select s, x from u",
    "select null as l, i from t union all select s, x from u",
    "select sum(b::int) from t",
    "select f from t group by f having f > 1",
    "select s from t group by s having s is null",
    "select s, (select max(w) from u where u.s=t.s) from t group by s",
    "select i from t where i = any(select x from u)",
    "select interval '1' day + d from t",
    "select d - d from t",
    "select count(distinct s), count(distinct k), count(distinct d) from t",
    "select k+1, k*2, k/2, k//2, a+1, a/2, a//2, a%2, k%2 from t",
    "select dayofweek(d) from t",
    (
        "select s like 'a!_c!%d' escape '!', s not like '%!%%' escape '!', s ilike "
        "'A#_C%' escape '#', s like 'a_c%' escape '', 'a%b' like 'a!%b' escape '!', "
        "'axb' like 'a!%b' escape '!' from t"
    ),
    "select i from t where s like '%b%d'",
    "select x from u full join t on u.x = t.i where t.i is not null",
    (
        "select t.i, a.x from t left join u a on t.i = a.x right join u b on t.i = "
        "b.x where t.f is not null"
    ),
    "select u.x from u full join t on u.x = t.i and u.y > t.f",
    "select b, count(*) from t where s = 'b' group by b having count(*) > 0",
    "select coalesce(i, 0) c, count(*) from t group by 1",
    # another row of the same table
    (
        "select a.i from t a where exists (select 1 from t b where b.s = a.s and "
        "b.i <> a.i)"
    ),
    (
        "select a.i from t a where not exists (select 1 from t b where b.s = a.s "
        "and b.i <> a.i)"
    ),
    (
        "select a.x from u a where exists (select 1 from u b where b.x = a.x and "
        "a.w <> b.w)"
    ),
    (
        "select a.x from u a where not exists (select 1 from u b where b.x = a.x "
        "and a.w <> b.w)"
    ),
    (
        "select a.x, a.w from u a where exists (select 1 from u b where b.x = a.x "
        "and a.y <> b.y)"
    ),
    (
        "select a.x, a.w from u a where not exists (select 1 from u b where b.x = "
        "a.x and a.y <> b.y)"
    ),
    (
        "select a.x from u a where a.w > 20 and exists (select 1 from u b where b.x"
        " = a.x and a.w <> b.w)"
    ),
    (
        "select a.x from u a where a.w > 20 and not exists (select 1 from u b where"
        " b.x = a.x and a.w <> b.w)"
    ),
    (
        "select a.x from u a where exists (select 1 from u b where b.x = a.x and "
        "a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a where not exists (select 1 from u b where b.x = a.x "
        "and a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a where a.w > 20 and exists (select 1 from u b where b.x"
        " = a.x and a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a where a.w > 20 and not exists (select 1 from u b where"
        " b.x = a.x and a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a where a.w < 30 and exists (select 1 from u b where b.x"
        " = a.x and a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a where a.w < 30 and not exists (select 1 from u b where"
        " b.x = a.x and a.w <> b.w and b.w > 20)"
    ),
    (
        "select a.x from u a left join u c on c.x = a.w where exists (select 1 from"
        " u b where b.x = c.x and c.w <> b.w)"
    ),
    (
        "select a.x from u a left join u c on c.x = a.w where not exists (select 1 "
        "from u b where b.x = c.x and c.w <> b.w)"
    ),
    (
        "select a.x, t.i from t join u a on a.w > t.i where a.w < 40 and exists "
        "(select 1 from u b where b.x = a.x and a.w <> b.w and b.w < 40)"
    ),
    (
        "select a.x, t.i from t join u a on a.w > t.i where a.w < 40 and not exists"
        " (select 1 from u b where b.x = a.x and a.w <> b.w and b.w < 40)"
    ),
    (
        "select a.x from u a where exists (select 1 from u b where b.x = a.x and "
        "a.w <> b.x)"
    ),
    (
        "select a.x from u a where not exists (select 1 from u b where b.x = a.x "
        "and a.w <> b.x)"
    ),
    (
        "select a.x from u a where exists (select 1 from u b semi join t on t.i = "
        "b.x where b.x = a.x and a.w <> b.w)"
    ),
    (
        "select a.x from u a where not exists (select 1 from u b semi join t on t.i"
        " = b.x where b.x = a.x and a.w <> b.w)"
    ),
    # distinct values, groups
    (
        "select sum(distinct f), avg(distinct k), count(distinct f), stddev(distinct "
        "i), median(distinct f) from t"
    ),
    (
        "select b, sum(distinct k), avg(distinct f), max(distinct s), sum(i) from t "
        "group by b"
    ),
    "select sum(distinct f) filter (where i > 1) from t",
    "select x, (select sum(distinct i) from t where k = x) from u",
    "select count(distinct i), sum(distinct i) from t where false",
    "select distinct on (s) s, i from t order by s, i desc",
    "select distinct on (b, s) b, i from t order by b, s, i limit 3",
    "select s, b, sum(i), grouping(s), grouping(s, b) from t group by rollup(s, b)",
    (
        "select s, b, count(*) from t group by cube(s, b) order by grouping(s), s, b, "
        "sum(i) * 2"
    ),
    (
        "select s, sum(i), rank() over (order by sum(i)), sum(sum(i)) over () from t "
        "group by rollup(s)"
    ),
    "select distinct grouping(s) from t group by rollup(s, b) order by 1",
    (
        "select s, count(*) from t group by grouping sets ((), (s)) having s like "
        "'a%' or grouping(s) = 1"
    ),
    "select count(*), sum(i) from t where false group by grouping sets (())",
    "select b, k, avg(i), avg(f), count(f), min(s), max(d) from t group by cube(b, k)",
    (
        "select s, k, sum(f) filter (where i > 1), avg(k), count(*) filter (where b) "
        "from t group by rollup(s, k)"
    ),
    "select s, k, sum(distinct f), stddev(i), sum(i) from t group by rollup(s, k)",
    (
        "select s, count(*), count(k), avg(i), sum(f), min(i) from t where i > 99 "
        "group by rollup(s)"
    ),
    "select s, b, sum(i) from t group by grouping sets ((s), (b), (s, b), (s, b), ())",
    "select d::date, max(d::date)::varchar, sum(i) from t group by rollup(1)",
    (
        "select t.i, u.w from t, u where (t.i = u.x and u.w > 15) or (t.i = u.x and "
        "t.f < 2)"
    ),
    (
        "select i, (select count(*) from u where (u.x = t.i and w > 15) or (u.x = t.i "
        "and y < 2)) from t"
    ),
    # windows
    (
        "select i, count(*) over (order by k groups between unbounded preceding and "
        "current row), sum(i) over (order by k groups unbounded preceding) from t"
    ),
    "select i, sum(i) filter (where f > 1) over (partition by b) from t",
    (
        "select i, sum(f) over (order by i range between 2 preceding and 1 following) "
        "a, count(*) over (partition by b order by i desc range 3 preceding) c, min(f) "
        "over (order by k range between current row and 4 following) m, avg(i) over "
        "(order by k nulls first range 1 preceding) v, stddev(i) over (order by i "
        "range 3 preceding) e from t"
    ),
    (
        "select i, sum(i) over (order by d range interval 1 year preceding) a, "
        "count(f) over (order by d desc range between interval 40 days preceding and "
        "interval 1 day following) c, max(i) over (order by d::date range between "
        "current row and interval 1 day following) m from t"
    ).replace("1 year", "365 days"),
    (
        "select i, sum(f) over (order by i rows between 1 preceding and 1 following) "
        "a, avg(f) over (order by i rows between 2 preceding and 1 preceding) b, "
        "max(i) over (order by i rows between 1 following and 2 following) c, "
        "count(f) over (partition by b order by i rows between current row and "
        "unbounded following) e, min(f) over (order by i rows between unbounded "
        "preceding and 1 following) g, sum(i) over (order by i rows 0 preceding) h, "
        "sum(i) over (order by k range between current row and unbounded following) j,"
        " sum(i) over (order by k range between current row and current row) l from t"
    ),
    (
        "select i, stddev(i) over (order by i rows 2 preceding) a, median(f) over "
        "(order by i rows 2 preceding) b, variance(f) over (partition by b order by i)"
        " c, max(d) over (order by i) e, min(d) over (partition by b order by i) g "
        "from t"
    ),
    (
        "select i, count(distinct f) over () a, sum(distinct f) over (partition by b) "
        "c, avg(distinct f) over (order by i) e, count(distinct s) filter (where i > 0)"
        " over (order by k) g, max(distinct i) over (order by i rows 1 preceding) h, "
        "count(distinct s) over (partition by b order by i rows unbounded preceding) j"
        " from t"
    ),
    (
        "select i, first_value(i) over (order by i rows between current row and 2 "
        "following) a, last_value(i) over (order by i rows between 1 preceding and "
        "unbounded following) b, first_value(i) over (order by i rows between "
        "unbounded preceding and 1 following) c from t"
    ),
    # a conversion of only the rows that a branch is for
    "select i, case when s = '7' then s::int when i > 100 then 1 end from t",
    (
        "select case when x like '%-%' then x::date end, case when x like '%-%' then "
        "null when x = '' then 0 else x::int end from (values ('12'), (''), (null), "
        "('2020-01-05')) v(x)"
    ),
    "select case when i < 9 then i::tinyint else 0 end from (values (999), (7)) v(i)",
    "select coalesce(case when s = 'a' then 1 end, length(s), s::int) from t",
    "select s, strlen(s || 'é'), length(s || 'é'), strlen('né'), length('né') from t",
    # conversions that give NULL for what they cannot convert
    (
        "select x, try_cast(x as int), try_cast(x as bigint), try_cast(x as tinyint), "
        "try_cast(x as double), try_cast(x as decimal(4, 1)), try_cast(x as date), "
        "try_cast(x as timestamp), try_cast(x as boolean) from (values ('12'), (''), "
        "(null), ('2020-1-05'), ('2021-02-29'), ('-2.5'), (' +7 '), ('1_000'), "
        "('1e3'), ('9223372036854775807'), ('9223372036854775808'), "
        "('-9223372036854775808'), "
        "('2020/02/29 10:11:12.5'), ('2020-01-05 25:00'), ('yes'), ('F'), ('1__0'), "
        "('2020-01-05T10:11Z'), ('999.96')) v(x)"
    ),
    (
        "select try_cast(f as tinyint), try_cast(i * 100 as utinyint), try_cast(i * "
        "50.0 as tinyint), try_cast(k as varchar), try_cast(f * 500 as decimal(4, 1)) "
        "from t"
    ),
    (
        "select try_cast('x' as int), try_cast('300' as tinyint), try_cast(300 as "
        "tinyint), try_cast('2020-02-30' as date), try_cast('no' as boolean)"
    ),
    "select sum(try_cast(s as int)), count(*) from t where try_cast(s as date) is null",
    # joins in parentheses
    "select t.i, x, z.w from t left join (u join u z using (x)) on t.i = x",
    "select i, x, s from t full join (u a left join (select 1 q) on q = x) using (s)",
    "select * from ((t a join u on a.i = u.x) join t b on a.i = b.i)",
    "select z.* from t join (u a cross join u b) z(m, n) on t.i = z.m",
    ("select i, (select count(*) from (u join u z using (w)) where u.x = t.i) from t"),
    # the nearest row
    "select * from t asof join u on t.i * 10 >= u.w",
    "select * from t asof left join u on t.s = u.s and t.i * 10 > u.w",
    "select * from t asof left join u on u.w >= t.i * 10 and t.s = u.s",
    "select t.i, w from t asof left join u on t.i * 10 < u.w and u.s = 'b'",
    "select t.i, w from t asof left join u on t.i * 10 <= u.w and t.i > 2",
    "select i, a.f, b.f from t a asof join (select i + 1 i, f from t) b using (i)",
    (
        "select s, i, a.f, b.f from t a asof left join (select s, i - 1 i, f from t) b "
        "using (s, i) where b.f is null or a.i > 1"
    ),
    "select a.i, b.i from t a asof join t b on a.d > b.d + interval 1 hour",
    "select a.i, b.i, w from t a asof left join t b on a.f + 0.1 >= b.i, u",
    (
        "select a.i, b.i, c.w from t a asof join t b on a.i > b.i left join u c "
        "on c.x = b.i where a.i < 4 and b.i > 0"
    ),
    (
        "select a.i, b.k from t a asof left join t b on a.ab = b.ab and a.k = b.a "
        "and a.n >= b.n"
    ),
    # windows of months
    (
        "select i, sum(i) over (order by d range interval 3 month preceding) a, "
        "count(*) over (order by d desc range between interval 1 month preceding and "
        "interval 1 year following) b, avg(f) over (partition by b order by d::date "
        "range between current row and interval 2 quarter following) c from t"
    ),
    (
        "select i, max(i) over (order by d range between interval 1 year preceding and "
        "interval 1 month preceding) a, min(i) over (order by d desc range between "
        "interval 1 month following and interval 20 month following) b, stddev(i) over "
        "(order by d range between interval 1 year preceding and current row) c from t"
    ),
    (
        "select i, sum(k) over (order by d nulls first range between unbounded "
        "preceding and interval 5 month following) a, count(k) over (order by i range "
        "between 5 preceding and 1 preceding) b, sum(i) over (order by i range between "
        "unbounded preceding and 2 preceding) c from t"
    ),
    # intervals of a length that differs by row
    "select d + interval (i) day, d - interval (k) week, interval (a) hour + d from t",
    "select d + i * interval '1' day, d - interval 2 minute * k from t",
    "select i, interval (i) day, -interval (k) hour, to_seconds(f) from t",
    (
        "select d + interval (i) month, d - interval (n) month, d + interval (a) year, "
        "d - interval (k) quarter, d + to_months(i), date_add(d, to_years(k)) from t"
    ),
    (
        "select d + interval 1 month, d - interval 3 month, d + interval 2 year, "
        "d::date + interval 13 month, d - interval 25 quarter from t"
    ),
    (
        "select date '2020-01-31' + interval (x) month, timestamp '2000-02-29 12:30' - "
        "interval (w) year, date '2020-03-01' - interval (x) day from u"
    ),
    (
        "select d + (interval (i) month - interval (i) day), d - (interval 1 month + "
        "interval (k) hour), d + -interval (i) month, d + 2 * interval (i) month from t"
    ),
    "select i from t where d + interval (i) month > timestamp '2020-03-01'",
    "select a.i, b.i from t a join t b on a.d < b.d + interval (b.i) day",
    "select d + case when i > 2 then interval (i) day else interval 1 hour end from t",
    (
        "select d + interval (f) day, d - interval (f) month, d + interval (f) second, "
        "d + f * interval 1 day, d - f * interval 2 month, d + f * interval (i) year "
        "from t"
    ),
    "select max(d + interval (i) month), min(d - interval (i) day) from t group by b",
    "select interval (i) day > interval 36 hour, d + interval (null) day from t",
    # queries that read their own rows
    (
        "with recursive r(n) as (select 1 union all select n + 1 from r where n < 5) "
        "from r"
    ),
    (
        "with recursive r(n, p) as (select x, s from u union all select n - 1, p || n "
        "from r where n > 1) select n, p, count(*) over (partition by n) from r"
    ),
    (
        "with recursive r as (select x as a, w as b from u union select u.x, r.b + 1 "
        "from r join u on u.x = r.a - 1) select a, count(*), sum(b) from r group by a"
    ),
    "with recursive r(x) as (select 1 union select x % 4 + 1 from r) select x from r",
    (
        "with recursive r(d) as (select date '2020-01-30' union all select d + 1 from "
        "r where d < date '2020-02-02') select r.d, i from r left join t on t.d = r.d"
    ),
    (
        "with recursive r(n, x) as (select 1, null::int union all select n + 1, n from "
        "r where n < 4) select a.n, b.x from r a left join r b on a.n = b.x"
    ),
    (
        "with recursive a(n) as (select 1 union all select n + 1 from a where n < 3), "
        "b(m) as (select n * 10 from a union all select m + 1 from b where m < 12) "
        "select * from b"
    ),
    "with recursive r(n) as (select 1 where 1 > 2 union all from r) from r",
    # tables
    "select * from t full join u on t.i = u.x full join u v on v.x = u.x",
    "select s, t.s, u.s, w from t full join u using (s)",
    "select s, count(*) from t full join u using (s) group by s",
    "select s from t intersect all select s from u",
    "select s from t except all select s from u",
    "select k from t except all select 3",
    "select s, i from t union all by name select w as i, y from u",
    "select s, i from t union by name select s, 1 as i from u",
    "select * from range(4) r(z)",
    "select sum(range) from range(2, 10, 3)",
    "select g from generate_series(3, 1, -1) g",
    (
        "select * from range(timestamp '2020-01-01', timestamp '2020-05-01', interval "
        "1 month)"
    ),
    (
        "select * from generate_series(date '2020-01-01', date '2020-01-03', interval "
        "1 day) r(z)"
    ),
    "select i, i in (select range from range(3)) from t",
    # subqueries that happen to have one row
    "select i from t where i > (select x from u where w = 20)",
    "select i, (select w from u where x = 77) from t",
    "select i from t where i = (select distinct x from u where y = 2 and s = 'b')",
    "select (select max(i) from t group by b having b)",
    # dates and times
    "select i, d::date + 5, d::date - 1, (d::date)::varchar from t",
    "select max(d::date) - min(d::date), max(d)::varchar from t",
    (
        "select (date '2020-03-01')::varchar, date '2020-03-01' - date '2020-02-01', "
        "date '2020-03-01' + 1"
    ),
    "select i, d::varchar, epoch(d) from t",
    "select i, (select max(d::date) from t)::varchar from t",
    "select i from t where d + interval 1 day > timestamp '2021-05-04 05:00:00'",
    (
        "select interval 1 month > interval 29 days, 3 * interval 2 hours > interval "
        "5 hours"
    ),
    "select '2020-01-01 10:00:00+02'::timestamp",
    # numbers and texts
    (
        "select f::int, (f * 3)::int, 2.5::int, 3.5::int, (-2.5)::int, "
        "0.5::double::int, 2.5::double::int from t"
    ),
    "select trunc(f), trunc(-2.7), exp(f), pow(f, 0.5) from t where f >= 0",
    "select i from t where i",
    "select 1 from t where 1",
    "select 't'::boolean, 'f'::boolean, '1'::boolean, '0'::boolean",
    "select greatest(2, '4'), least(10, '9'), greatest(i, '2') from t",
    (
        "select split_part(s, 'b', 1), split_part(s, 'b', 2), lpad(s, 2, '-'), "
        "rpad(s, 4, '-') from t"
    ),
    "select concat_ws('-', s, i, b), concat_ws(',', 'a', null, 'b') from t",
    "select upper(null), lpad(null, 2, '-'), round(null), concat('a', null)",
    "select i, nullif(i, case i when 5 then 9 when 6 then null end) from t",
    "select nullif(count(*), case count(*) when 5 then 1 when 6 then null end) from t",
    "select i, case i when 1 then null when 2 then i > 1 end is null from t",
    "select 42 having 42 > 20",
    "select -7 // 2, -7 % 2, 7 % -2, 7.5 % 2",
    "select (170141183460469231731687303715884105727 % 1000)::int",
    "select i, i % 2 as i from t order by i, 1",
    # functions that to_query writes
    "select round_even(f, 0), round_even(f * 0.25, 1), round_even(2.5, 0) from t",
    "select trim(s, 'ac'), ltrim(s, 'aA'), rtrim(s, 'cd%') from t",
    "select trim(s, ''), ltrim(s, ']^-a'), trim('xxaxx', 'x') from t",
    "select regexp_extract(s, '([a-z])(_?)', 2), regexp_extract(s, 'z') from t",
    "select epoch(d - timestamp '2020-01-01'), epoch(interval 90 minute) from t",
    "select extract(year from d) || 'Q' || extract(quarter from d) from t",
    "select time_bucket(interval 7 day, d) from t",
    (
        "select time_bucket(interval 36 hour, d, timestamp '2021-01-01 01:00'), "
        "time_bucket(interval 250 millisecond, d) from t"
    ),
    "select ln(w), log(w), log2(w), log(10, w), ln(5), log(100.0) from u",
    "select substring(s, strpos(s, 'b') + 1), substring(s, strpos(s, 'bc') + 2) from t",
    (
        "select array_to_string(list_transform(regexp_extract_all(s, "
        "'\\p{L}+|\\P{L}+'), lambda w : upper(w[1]) || lower(w[2:])), '') from t"
    ),
    # the first and last rows, and quantiles, in an order
    "select b, first(f order by i), last(f order by i) from t group by b",
    "select first(s order by i desc), last(s order by i desc) from t",
    "select b, any_value(f order by i desc), any_value(s order by i) from t group by b",
    (
        "select b, first(f order by i) filter (where f is not null), "
        "last(s order by f nulls first, i) filter (where s is not null), "
        "first(d order by i) filter (where i > 1), sum(i) from t group by b"
    ),
    (
        "select b, first(s order by i) filter (where s is not null), "
        "first(f * 2 order by i desc) filter (where f * 2 is not null), "
        "last(s || 'x' order by n) filter (where s || 'x' is not null) "
        "from t group by b"
    ),
    "select b, first(cast(d as date) order by i) from t group by b",
    (
        "select b, quantile_cont(f, 0.3 order by f), "
        "quantile_cont(i, 0.3 order by i desc) from t group by b"
    ),
    (
        "select quantile_cont(f + (select min(y) from u), 0.5 "
        "order by f + (select min(y) from u)) from t"
    ),
    "select b, quantile_cont(d, 0.5 order by d), count(*) from t group by b",
    (
        "select i, quantile_cont(f, 0.3 order by f) over (partition by b), "
        "quantile_cont(i, 0.75) over () from t"
    ),
    # the nearest value that is not missing
    "select i, last_value(f ignore nulls) over (order by i) from t",
    (
        "select i, last_value(s ignore nulls) over (order by i rows between "
        "unbounded preceding and current row), first_value(f ignore nulls) over "
        "(order by i rows between current row and unbounded following) from t"
    ),
    (
        "select i, first_value(f ignore nulls) over (partition by b order by i), "
        "last_value(d ignore nulls) over (partition by b order by i rows between "
        "unbounded preceding and unbounded following) from t"
    ),
    # a row for each value of a series
    "select i, unnest(generate_series(i, 5)) x from t",
    "select s, unnest(range(w, w + 30, 10)) + 1 x from u",
    "select unnest(generate_series(3, i, -2)) x, i from t",
    (
        "select i, unnest(generate_series(cast('2021-01-15' as timestamp), d, "
        "interval 1 month)) x from t"
    ),
    (
        "select x, count(*) from (select unnest(generate_series(k, 4)) x from t) "
        "group by x order by x"
    ),
    "select min(i) m, unnest(generate_series(min(i), max(i), 4)) x from t",
]


# --------------------------------------------------------------------------
# random queries
# --------------------------------------------------------------------------


def random_table(r, share_missing):
    """A small table with few values, so that rows match, tie and repeat."""
    n = r.choice([0, 5, 12, 20, 20])
    times = ["2020-01-31", "2020-02-01 10:30:00", "2021-12-31 23:59:59", "2019-03-04"]

    def column(options, missing=True):
        return [
            None if missing and r.random() < share_missing else r.choice(options)
            for _ in range(n)
        ]

    return {
        "i": column(range(-3, 7)),
        "j": column(range(5), missing=False),
        "f": column([-1.5, 0.0, 0.5, 1.0, 2.0, 3.25]),
        "g": column([1.0, 2.0, 2.5], missing=False),
        "s": column(["a", "b", "ab", "", "B c"]),
        "u": column(["a", "b", "x"], missing=False),
        "d": column([pd.Timestamp(time) for time in times]),
        "b": column([True, False]),
        "n": r.sample(range(-3, 20), n),
    }


def stored(data, storage, path):
    """The table for DuckDB, and as ``storage`` for the lazy engine."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pandas.lazy import scan

    types = {
        "i": pa.int64(),
        "j": pa.int64(),
        "f": pa.float64(),
        "g": pa.float64(),
        "s": pa.string(),
        "u": pa.string(),
        "d": pa.timestamp("us"),
        "b": pa.bool_(),
        "n": pa.int64(),
    }
    table = pa.table({k: pa.array(v, types[k]) for k, v in data.items()})
    if storage == "arrow":
        return table, table.to_pandas(types_mapper=pd.ArrowDtype)
    if storage == "masked":
        columns = {k: pd.array(v, dtype=MASKED[k]) for k, v in data.items()}
        return table, pd.DataFrame(columns)
    if storage == "parquet":
        pq.write_table(table, path, row_group_size=7)
        return table, scan(str(path))
    return table, table.to_pandas()


class Expressions:
    """Random expressions over the tables ``names`` (and ``around``, those of the
    query around a subquery). ``depth`` limits how far they nest."""

    def __init__(self, r, names, around=()):
        self.r = r
        self.names = names
        self.around = around

    def column(self, kind):
        inside = not self.around or self.r.random() < 0.7
        table = self.r.choice(self.names if inside else self.around)
        return f"{table}.{self.r.choice(KINDS[kind])}"

    def number(self, depth=2):
        return self.r.choice([self.int, self.float])(depth)

    def int(self, depth=2):
        r, d = self.r, depth - 1
        if depth <= 0 or r.random() < 0.45:
            return self.column("int") if r.random() < 0.6 else str(r.randint(0, 5))
        otherwise = f"else {self.int(d)}" if r.random() < 0.6 else ""
        divisor = r.choice(["2", "3", "(-2)", self.column("int")])
        return r.choice(
            [
                f"({self.int(d)} {r.choice('+-*')} {self.int(d)})",
                f"({self.int(d)} {r.choice('+-*')} {self.int(d)})",
                f"({self.int(d)} {r.choice(['//', '%'])} {divisor})",
                f"case when {self.condition(d)} then {self.int(d)} {otherwise} end",
                f"coalesce({self.int(d)}, {self.int(d)})",
                f"nullif({self.int(d)}, {self.int(0)})",
                f"length({self.text(d)})",
                f"{r.choice(['year', 'month'])}({self.time(d)})",
                f"abs({self.int(d)})",
                f"{r.choice(['greatest', 'least'])}({self.int(d)}, {self.int(d)})",
                f"cast({self.column('bool')} as int)",
            ]
        )

    def float(self, depth=2):
        r, d = self.r, depth - 1
        if depth <= 0 or r.random() < 0.45:
            constant = r.choice(["0.5", "1.0", "2.25"])
            return self.column("float") if r.random() < 0.75 else constant
        case = f"case when {self.condition(d)} then {self.float(d)}"
        return r.choice(
            [
                f"({self.number(d)} {r.choice('+-*')} {self.float(d)})",
                f"({self.number(d)} / 4)",
                f"{case} else {self.number(d)} end",
                f"coalesce({self.float(d)}, {self.float(d)})",
                f"floor({self.float(d)})",
            ]
        )

    def text(self, depth=2):
        r, d = self.r, depth - 1
        if depth <= 0 or r.random() < 0.5:
            constant = r.choice(["'a'", "'b'", "''"])
            return self.column("text") if r.random() < 0.8 else constant
        case = f"case when {self.condition(d)} then {self.text(d)}"
        return r.choice(
            [
                f"upper({self.text(d)})",
                f"({self.text(d)} || {self.text(d)})",
                f"substring({self.text(d)}, 1, 1)",
                f"coalesce({self.text(d)}, 'zz')",
                f"{case} else {self.text(d)} end",
            ]
        )

    def time(self, depth=2):
        r = self.r
        if depth <= 0 or r.random() < 0.6:
            return self.column("time")
        unit = r.choice(["year", "month", "week", "day", "day", "hour", "minute"])
        size = r.choice(
            [
                f"interval ({self.int(0)}) {unit}",
                f"{self.int(0)} * interval 2 {unit}",
                f"interval {r.randint(1, 40)} {unit}",
            ]
        )
        return f"({self.time(depth - 1)} {r.choice('+-')} {size})"

    def any(self, depth=2):
        if self.r.random() < 0.8:
            return self.r.choice([self.int, self.float, self.text])(depth)
        return self.r.choice(
            [self.time(depth), self.column("bool"), f"({self.condition(depth - 1)})"]
        )

    def condition(self, depth=2):
        r, d = self.r, depth - 1
        op = r.choice(["=", "<>", "<", "<=", ">", ">="])
        no = r.choice(["", "not "])
        if depth > 0 and r.random() < 0.3:
            if r.random() < 0.25:
                return f"not ({self.condition(d)})"
            both = r.choice(["and", "or"])
            return f"({self.condition(d)} {both} {self.condition(d)})"
        options = ", ".join(r.sample(["1", "2", "3", "0", "null"], r.randint(1, 3)))
        pattern = r.choice(["%a%", "a%", "%b", "_", "a_"])
        time = r.choice([self.column("time"), "'2020-02-01'", "date '2020-01-31'"])
        something = r.choice([self.int, self.float, self.text])(d)
        return r.choice(
            [
                f"{self.int(d)} {op} {self.number(d)}",
                f"{self.float(d)} {op} {self.number(d)}",
                f"{self.text(d)} {op} {self.text(d)}",
                f"{something} is {no}null",
                f"{self.int(d)} {no}in ({options})",
                f"{self.text(d)} {no}like '{pattern}'",
                f"{self.number(d)} {no}between {self.number(0)} and {self.number(0)}",
                self.column("bool"),
                f"{self.time(d)} {op} {time}",
            ]
        )

    def with_subquery(self):
        """A condition with a subquery, most of which read this query."""
        r = self.r
        name, table = f"q{r.randint(100, 999)}", r.choice("tuv")
        here = Expressions(r, [name])
        both = Expressions(r, [name], self.names).condition(1)
        plain = f"where {here.condition(1)}" if r.random() < 0.5 else ""
        more = f"and {here.condition(1)}" if r.random() < 0.5 else ""
        no, op = r.choice(["", "not "]), r.choice(["<", ">", "=", "<>"])
        key = r.choice(["i", "j", "s", "f"])
        same = f"{name}.{key if key == 's' else r.choice('ijf')} = ?.{key}"
        x = r.choice(self.names)
        same = same.replace("?", x)
        column = f"{name}.{r.choice('ijf')}"
        total = f"{r.choice(['max', 'min', 'sum', 'avg', 'count'])}({column})"
        found = "s" if key == "s" else r.choice("ijf")
        rows = f"from {table} {name}"
        other = f"{name}.i {r.choice(['<>', '<', '>', '<=', '>='])} {x}.j"
        return r.choice(
            [
                f"{x}.{key} {no}in (select {name}.{found} {rows} {plain})",
                f"{no}exists (select 1 {rows} where {same} {more})",
                f"{no}exists (select 1 {rows} where {same} and {other} {more})",
                f"{no}exists (select 1 {rows} where {both} {more})",
                f"{x}.i {op} (select {total} {rows} {plain})",
                f"{x}.i {op} (select {total} {rows} where {same} {more})",
                f"{x}.f + 1 > (select 0.5 * {total} {rows} where {both})",
            ]
        )

    def aggregate(self):
        r = self.r
        rows = f" filter (where {self.condition(1)})" if r.random() < 0.2 else ""
        return r.choice(
            [
                f"count(*){rows}",
                f"count({self.any(1)}){rows}",
                f"sum({self.number(1)}){rows}",
                f"avg({self.number(1)}){rows}",
                f"min({self.any(1)}){rows}",
                f"max({self.any(1)}){rows}",
                f"count(distinct {self.any(1)}){rows}",
                f"sum(case when {self.condition(1)} then 1 else 0 end)",
                f"sum({self.int(1)}) + count(*)",
            ]
        )

    def window(self):
        r = self.r
        by = f"partition by {self.any(0)} " if r.random() < 0.6 else ""
        order = f"order by {r.choice(self.names)}.{r.choice('ijfsd')}"
        order += r.choice(["", " desc"]) + r.choice(["", " nulls first"])
        extreme = r.choice(["min", "max"])
        return r.choice(
            [
                f"{r.choice(['rank', 'dense_rank'])}() over ({by}{order})",
                f"count({self.any(1)}) over ({by})",
                f"sum({self.number(1)}) over ({by})",
                f"sum({self.number(1)}) over ({by}{order})",
                f"count(*) over ({by}{order})",
                f"{extreme}({self.number(1)}) over ({by}{order})",
                f"{r.choice(['count', 'sum'])}(distinct {self.int(1)}) over ({by})",
                f"count(distinct {self.any(1)}) over ({by}{order})",
                self.window_by_value(by),
                self.window_by_value(by),
            ]
        )

    def window_by_value(self, by):
        r = self.r
        column, unit = r.choice(
            [
                *(("i", "{}"), ("j", "{}"), ("d", "interval {} day")),
                *(("d", "interval {} month"), ("d", "interval {} year")),
            ]
        )
        order = f"order by {r.choice(self.names)}.{column}"
        order += r.choice(["", " desc"]) + r.choice(["", " nulls first"])
        function = r.choice(["sum", "count", "avg", "min", "max"])
        frame = f"range between {self.bounds(unit)}"
        if r.random() < 0.2:
            side = r.choice(["preceding", "following"])
            near, far = unit.format(1), unit.format(r.randint(2, 9))
            ends = [f"{far} {side}", f"{near} {side}"][:: -1 if side[0] == "f" else 1]
            frame = f"range between {' and '.join(ends)}"
        return f"{function}({self.number(1)}) over ({by}{order} {frame})"

    def bounds(self, unit):
        r = self.r
        start = r.choice([f"{unit} preceding", "unbounded preceding", "current row"])
        end = r.choice([f"{unit} following", "unbounded following", "current row"])
        return f"{start.format(r.randint(1, 3))} and {end.format(r.randint(1, 3))}"


def _joined(r, names):
    """FROM with a join for each name after the first."""
    text = f"{r.choice('tuv')} a"
    pairs = [
        *(("i", "i"), ("j", "i"), ("s", "s"), ("f", "i"), ("i", "f")),
        *(("u", "s"), ("d", "d"), ("b", "b")),
    ]
    if len(names) > 2 and r.random() < 0.2:
        # a JOIN (b JOIN c ...) ...
        inner = _joined(r, names[1:]).replace("a", names[1], 1)
        on = Expressions(r, names).condition(1)
        x, y = r.choice(pairs)
        how = r.choice(["", "left ", "right ", "full "])
        return f"{text} {how}join ({inner}) on a.{x} = {names[-1]}.{y} and {on}"
    for at, name in enumerate(names[1:], 1):
        if r.random() < 0.15:
            # (n is unlike in all rows, so only one is the nearest)
            other = r.choice(names[:at])
            nearest = r.choice(["i >= {}.n", "j > {}.n", "f <= {}.n", "n < {}.n"])
            on = f"{other}.{nearest.format(name)}"
            if r.random() < 0.6:
                x, y = r.choice(
                    [("i", "j"), ("s", "u"), ("b", "b"), ("f", "i"), ("s", "s")]
                )
                on += f" and {other}.{x} = {name}.{y}"
            text += (
                f" asof {r.choice(['', 'left '])}join {r.choice('tuv')} {name} on {on}"
            )
            continue
        how = r.choice(["", "", "left ", "left ", "right ", "full "])
        on = [
            f"{r.choice(names[:at])}.{x} = {name}.{y}"
            for x, y in r.sample(pairs, r.choice([1, 1, 2]))
        ]
        if r.random() < 0.3:
            on.append(Expressions(r, names[: at + 1]).condition(1))
        text += f" {how}join {r.choice('tuv')} {name} on {' and '.join(on)}"
    return text


def random_query(r):
    names = ["a", "b", "c"][: r.choice([1, 1, 2, 2, 3])]
    some = Expressions(r, names)
    conditions = [some.condition() for _ in range(r.choice([0, 1, 1, 2]))]
    if r.random() < 0.35:
        nested = some.with_subquery()
        if r.random() < 0.25:
            nested = f"({nested} or {some.condition(0)})"
        conditions.append(nested)
    rows = f"from {_joined(r, names)}"
    if conditions:
        rows += f" where {' and '.join(conditions)}"
    if r.random() < 0.4:
        # (a number would be the position of a column)
        keys = [some.any(1) for _ in range(r.choice([0, 1, 1, 2]))]
        keys = [key for key in keys if not key.replace(".", "").isdigit()]
        items = [*keys, *(some.aggregate() for _ in range(r.randint(1, 3)))]
        if keys:
            rows += f" group by {', '.join(str(n + 1) for n in range(len(keys)))}"
        if r.random() < 0.25:
            rows += f" having {some.aggregate()} is not null"
        distinct = ""
    else:
        items = [some.any() for _ in range(r.randint(1, 3))]
        if r.random() < 0.25:
            items.append(some.window())
        if r.random() < 0.1:
            items.append(f"({some.with_subquery()})")
        distinct = "distinct " if r.random() < 0.15 else ""
    selected = ", ".join(f"{item} as c{n}" for n, item in enumerate(items))
    query = f"select {distinct}{selected} {rows}"
    if r.random() < 0.1:
        query = f"select c0, count(*) as n from ({query}) z group by c0"
    return query
