"""
The 22 TPC-H queries as ordinary eager pandas code.

Nothing here is written for capture: these are the merges, group-bys, masks and
scalars that a pandas user would write. ``t`` maps table names to DataFrames.
Names of the result columns are those of ``lazy_dev/benchmarks/bench_tpch.py``.
"""

from __future__ import annotations

import pandas as pd


def _date(text):
    return pd.Timestamp(text)


def q1(t):
    li = t["lineitem"]
    li = li[li["l_shipdate"] <= _date("1998-09-02")].copy()
    li["disc_price"] = li["l_extendedprice"] * (1 - li["l_discount"])
    li["charge"] = li["disc_price"] * (1 + li["l_tax"])
    return li.groupby(["l_returnflag", "l_linestatus"], as_index=False).agg(
        sum_qty=("l_quantity", "sum"),
        sum_base_price=("l_extendedprice", "sum"),
        sum_disc_price=("disc_price", "sum"),
        sum_charge=("charge", "sum"),
        avg_qty=("l_quantity", "mean"),
        avg_price=("l_extendedprice", "mean"),
        avg_disc=("l_discount", "mean"),
        count_order=("l_quantity", "count"),
    )


def q2(t):
    part, nation, region = t["part"], t["nation"], t["region"]
    part = part[(part["p_size"] == 15) & part["p_type"].str.endswith("BRASS")]
    offers = (
        region[region["r_name"] == "EUROPE"]
        .merge(nation, left_on="r_regionkey", right_on="n_regionkey")
        .merge(t["supplier"], left_on="n_nationkey", right_on="s_nationkey")
        .merge(t["partsupp"], left_on="s_suppkey", right_on="ps_suppkey")
        .merge(part, left_on="ps_partkey", right_on="p_partkey")
    )
    cheapest = offers.groupby("p_partkey")["ps_supplycost"].transform("min")
    best = offers[offers["ps_supplycost"] == cheapest]
    columns = ["s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr"]
    return (
        best[[*columns, "s_address", "s_phone", "s_comment"]]
        .sort_values(
            ["s_acctbal", "n_name", "s_name", "p_partkey"],
            ascending=[False, True, True, True],
        )
        .head(100)
    )


def q3(t):
    customer, orders, li = t["customer"], t["orders"], t["lineitem"]
    cut = _date("1995-03-15")
    df = (
        customer[customer["c_mktsegment"] == "BUILDING"]
        .merge(
            orders[orders["o_orderdate"] < cut],
            left_on="c_custkey",
            right_on="o_custkey",
        )
        .merge(li[li["l_shipdate"] > cut], left_on="o_orderkey", right_on="l_orderkey")
    )
    df["revenue"] = df["l_extendedprice"] * (1 - df["l_discount"])
    return (
        df.groupby(["l_orderkey", "o_orderdate", "o_shippriority"], as_index=False)[
            "revenue"
        ]
        .sum()
        .sort_values(["revenue", "o_orderdate"], ascending=[False, True])
        .head(10)
    )


def q4(t):
    orders, li = t["orders"], t["lineitem"]
    late = li.loc[li["l_commitdate"] < li["l_receiptdate"], "l_orderkey"]
    quarter = orders["o_orderdate"].between(
        _date("1993-07-01"), _date("1993-10-01"), inclusive="left"
    )
    return (
        orders[quarter & orders["o_orderkey"].isin(late)]
        .groupby("o_orderpriority")
        .size()
        .reset_index(name="order_count")
    )


def q5(t):
    orders, region = t["orders"], t["region"]
    year = (orders["o_orderdate"] >= _date("1994-01-01")) & (
        orders["o_orderdate"] < _date("1995-01-01")
    )
    df = (
        region[region["r_name"] == "ASIA"]
        .merge(t["nation"], left_on="r_regionkey", right_on="n_regionkey")
        .merge(t["customer"], left_on="n_nationkey", right_on="c_nationkey")
        .merge(orders[year], left_on="c_custkey", right_on="o_custkey")
        .merge(t["lineitem"], left_on="o_orderkey", right_on="l_orderkey")
        .merge(
            t["supplier"],
            left_on=["l_suppkey", "n_nationkey"],
            right_on=["s_suppkey", "s_nationkey"],
        )
    )
    df["revenue"] = df["l_extendedprice"] * (1 - df["l_discount"])
    return (
        df.groupby("n_name")["revenue"]
        .sum()
        .reset_index()
        .sort_values("revenue", ascending=False)
    )


def q6(t):
    li = t["lineitem"]
    li = li[
        (li["l_shipdate"] >= _date("1994-01-01"))
        & (li["l_shipdate"] < _date("1995-01-01"))
        & li["l_discount"].between(0.05, 0.07)
        & (li["l_quantity"] < 24)
    ]
    revenue = (li["l_extendedprice"] * li["l_discount"]).sum()
    return pd.DataFrame({"revenue": [revenue]})


def q7(t):
    nation, li = t["nation"][["n_nationkey", "n_name"]], t["lineitem"]
    pair = nation[nation["n_name"].isin(["FRANCE", "GERMANY"])]
    suppliers = t["supplier"].merge(
        pair.rename(columns={"n_name": "supp_nation"}),
        left_on="s_nationkey",
        right_on="n_nationkey",
    )
    customers = t["customer"].merge(
        pair.rename(columns={"n_name": "cust_nation"}),
        left_on="c_nationkey",
        right_on="n_nationkey",
    )
    li = li[li["l_shipdate"].between(_date("1995-01-01"), _date("1996-12-31"))]
    df = (
        li.merge(
            suppliers[["s_suppkey", "supp_nation"]],
            left_on="l_suppkey",
            right_on="s_suppkey",
        )
        .merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(
            customers[["c_custkey", "cust_nation"]],
            left_on="o_custkey",
            right_on="c_custkey",
        )
    )
    df = df[df["supp_nation"] != df["cust_nation"]]
    df = df.assign(
        l_year=df["l_shipdate"].dt.year,
        revenue=df["l_extendedprice"] * (1 - df["l_discount"]),
    )
    return df.groupby(["supp_nation", "cust_nation", "l_year"], as_index=False).agg(
        {"revenue": "sum"}
    )


def q8(t):
    part, orders, region, nation = t["part"], t["orders"], t["region"], t["nation"]
    orders = orders[
        orders["o_orderdate"].between(_date("1995-01-01"), _date("1996-12-31"))
    ]
    america = nation.merge(
        region[region["r_name"] == "AMERICA"],
        left_on="n_regionkey",
        right_on="r_regionkey",
    )["n_nationkey"]
    customer = t["customer"]
    df = (
        t["lineitem"]
        .merge(
            part[part["p_type"] == "ECONOMY ANODIZED STEEL"],
            left_on="l_partkey",
            right_on="p_partkey",
        )
        .merge(orders, left_on="l_orderkey", right_on="o_orderkey")
        .merge(
            customer[customer["c_nationkey"].isin(america)],
            left_on="o_custkey",
            right_on="c_custkey",
        )
        .merge(t["supplier"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(nation, left_on="s_nationkey", right_on="n_nationkey")
    )
    df["o_year"] = df["o_orderdate"].dt.year
    df["volume"] = df["l_extendedprice"] * (1 - df["l_discount"])
    df["brazil"] = df["volume"].where(df["n_name"] == "BRAZIL", 0.0)
    totals = df.groupby("o_year")[["brazil", "volume"]].sum()
    share = totals["brazil"] / totals["volume"]
    return share.rename("mkt_share").reset_index()


def q9(t):
    part = t["part"]
    df = (
        part[part["p_name"].str.contains("green")]
        .merge(t["partsupp"], left_on="p_partkey", right_on="ps_partkey")
        .merge(
            t["lineitem"],
            left_on=["ps_partkey", "ps_suppkey"],
            right_on=["l_partkey", "l_suppkey"],
        )
        .merge(t["supplier"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(t["nation"], left_on="s_nationkey", right_on="n_nationkey")
        .rename(columns={"n_name": "nation"})
    )
    df["o_year"] = df["o_orderdate"].dt.year
    df["sum_profit"] = (
        df["l_extendedprice"] * (1 - df["l_discount"])
        - df["ps_supplycost"] * df["l_quantity"]
    )
    return (
        df.groupby(["nation", "o_year"])["sum_profit"]
        .sum()
        .reset_index()
        .sort_values(["nation", "o_year"], ascending=[True, False])
    )


def q10(t):
    orders, li = t["orders"], t["lineitem"]
    quarter = (orders["o_orderdate"] >= _date("1993-10-01")) & (
        orders["o_orderdate"] < _date("1994-01-01")
    )
    df = (
        t["customer"]
        .merge(orders[quarter], left_on="c_custkey", right_on="o_custkey")
        .merge(
            li[li["l_returnflag"] == "R"], left_on="o_orderkey", right_on="l_orderkey"
        )
        .merge(t["nation"], left_on="c_nationkey", right_on="n_nationkey")
    )
    df["revenue"] = df["l_extendedprice"] * (1 - df["l_discount"])
    keys = ["c_custkey", "c_name", "c_acctbal", "c_phone"]
    keys += ["n_name", "c_address", "c_comment"]
    return (
        df.groupby(keys, as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
        .head(20)
    )


def q11(t):
    nation = t["nation"]
    df = (
        t["partsupp"]
        .merge(t["supplier"], left_on="ps_suppkey", right_on="s_suppkey")
        .merge(
            nation[nation["n_name"] == "GERMANY"],
            left_on="s_nationkey",
            right_on="n_nationkey",
        )
    )
    df["value"] = df["ps_supplycost"] * df["ps_availqty"]
    value = df.groupby("ps_partkey")["value"].sum()
    value = value[value > df["value"].sum() * 0.0001]
    return value.sort_values(ascending=False).reset_index()


def q12(t):
    li = t["lineitem"]
    li = li[
        li["l_shipmode"].isin(["MAIL", "SHIP"])
        & (li["l_commitdate"] < li["l_receiptdate"])
        & (li["l_shipdate"] < li["l_commitdate"])
        & (li["l_receiptdate"] >= _date("1994-01-01"))
        & (li["l_receiptdate"] < _date("1995-01-01"))
    ]
    df = t["orders"].merge(li, left_on="o_orderkey", right_on="l_orderkey")
    high = df["o_orderpriority"].isin(["1-URGENT", "2-HIGH"])
    df["high_line_count"] = high.astype(int)
    df["low_line_count"] = (~high).astype(int)
    counts = ["high_line_count", "low_line_count"]
    return df.groupby("l_shipmode")[counts].sum().reset_index()


def q13(t):
    orders = t["orders"]
    orders = orders[~orders["o_comment"].str.contains("special.*requests")]
    df = t["customer"].merge(
        orders, left_on="c_custkey", right_on="o_custkey", how="left"
    )
    per_customer = df.groupby("c_custkey")["o_orderkey"].count()
    return (
        per_customer.value_counts()
        .rename_axis("c_count")
        .reset_index(name="custdist")
        .sort_values(["custdist", "c_count"], ascending=[False, False])
    )


def q14(t):
    li = t["lineitem"]
    month = (li["l_shipdate"] >= _date("1995-09-01")) & (
        li["l_shipdate"] < _date("1995-10-01")
    )
    df = li[month].merge(t["part"], left_on="l_partkey", right_on="p_partkey")
    revenue = df["l_extendedprice"] * (1 - df["l_discount"])
    promo = revenue[df["p_type"].str.startswith("PROMO")]
    return pd.DataFrame({"promo_revenue": [100 * promo.sum() / revenue.sum()]})


def q15(t):
    li = t["lineitem"]
    li = li[
        (li["l_shipdate"] >= _date("1996-01-01"))
        & (li["l_shipdate"] < _date("1996-04-01"))
    ].copy()
    li["total_revenue"] = li["l_extendedprice"] * (1 - li["l_discount"])
    revenue = li.groupby("l_suppkey", as_index=False)["total_revenue"].sum()
    top = revenue[revenue["total_revenue"] == revenue["total_revenue"].max()]
    return t["supplier"].merge(top, left_on="s_suppkey", right_on="l_suppkey")[
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ]


def q16(t):
    part, supplier, partsupp = t["part"], t["supplier"], t["partsupp"]
    part = part[
        (part["p_brand"] != "Brand#45")
        & ~part["p_type"].str.startswith("MEDIUM POLISHED")
        & part["p_size"].isin([49, 14, 23, 45, 19, 3, 36, 9])
    ]
    complaints = supplier["s_comment"].str.contains("Customer.*Complaints")
    bad = supplier.loc[complaints, "s_suppkey"]
    df = partsupp[~partsupp["ps_suppkey"].isin(bad)].merge(
        part, left_on="ps_partkey", right_on="p_partkey"
    )
    return (
        df.groupby(["p_brand", "p_type", "p_size"])["ps_suppkey"]
        .nunique()
        .reset_index(name="supplier_cnt")
        .sort_values(
            ["supplier_cnt", "p_brand", "p_type", "p_size"],
            ascending=[False, True, True, True],
        )
    )


def q17(t):
    part = t["part"]
    part = part[(part["p_brand"] == "Brand#23") & (part["p_container"] == "MED BOX")]
    df = t["lineitem"].merge(part, left_on="l_partkey", right_on="p_partkey")
    average = df.groupby("l_partkey")["l_quantity"].transform("mean")
    small = df[df["l_quantity"] < 0.2 * average]
    return pd.DataFrame({"avg_yearly": [small["l_extendedprice"].sum() / 7.0]})


def q18(t):
    li = t["lineitem"]
    per_order = li.groupby("l_orderkey", as_index=False)["l_quantity"].sum()
    big = per_order[per_order["l_quantity"] > 300]
    keys = ["c_name", "c_custkey", "o_orderkey", "o_orderdate", "o_totalprice"]
    return (
        big.merge(t["orders"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(t["customer"], left_on="o_custkey", right_on="c_custkey")
        .rename(columns={"l_quantity": "sum_qty"})[[*keys, "sum_qty"]]
        .sort_values(["o_totalprice", "o_orderdate"], ascending=[False, True])
        .head(100)
    )


def q19(t):
    df = t["lineitem"].merge(t["part"], left_on="l_partkey", right_on="p_partkey")
    df = df[
        df["l_shipmode"].isin(["AIR", "AIR REG"])
        & (df["l_shipinstruct"] == "DELIVER IN PERSON")
    ]

    def branch(brand, containers, quantity, size):
        return (
            (df["p_brand"] == brand)
            & df["p_container"].isin(containers)
            & df["l_quantity"].between(quantity, quantity + 10)
            & df["p_size"].between(1, size)
        )

    kept = df[
        branch("Brand#12", ["SM CASE", "SM BOX", "SM PACK", "SM PKG"], 1, 5)
        | branch("Brand#23", ["MED BAG", "MED BOX", "MED PKG", "MED PACK"], 10, 10)
        | branch("Brand#34", ["LG CASE", "LG BOX", "LG PACK", "LG PKG"], 20, 15)
    ]
    revenue = (kept["l_extendedprice"] * (1 - kept["l_discount"])).sum()
    return pd.DataFrame({"revenue": [revenue]})


def q20(t):
    part, li, nation, supplier = t["part"], t["lineitem"], t["nation"], t["supplier"]
    forest = part.loc[part["p_name"].str.startswith("forest"), "p_partkey"]
    year = (li["l_shipdate"] >= _date("1994-01-01")) & (
        li["l_shipdate"] < _date("1995-01-01")
    )
    shipped = (
        li[year & li["l_partkey"].isin(forest)]
        .groupby(["l_partkey", "l_suppkey"], as_index=False)["l_quantity"]
        .sum()
    )
    df = t["partsupp"].merge(
        shipped,
        left_on=["ps_partkey", "ps_suppkey"],
        right_on=["l_partkey", "l_suppkey"],
    )
    excess = df[df["ps_availqty"] > 0.5 * df["l_quantity"]]
    canada = nation.loc[nation["n_name"] == "CANADA", "n_nationkey"].iloc[0]
    out = supplier[
        (supplier["s_nationkey"] == canada)
        & supplier["s_suppkey"].isin(excess["ps_suppkey"].unique())
    ]
    return out[["s_name", "s_address"]].sort_values("s_name")


def q21(t):
    li, orders, nation = t["lineitem"], t["orders"], t["nation"]
    suppliers = li.groupby("l_orderkey")["l_suppkey"].nunique()
    late = li[li["l_receiptdate"] > li["l_commitdate"]]
    late_suppliers = late.groupby("l_orderkey")["l_suppkey"].nunique()
    df = (
        late.merge(
            orders[orders["o_orderstatus"] == "F"],
            left_on="l_orderkey",
            right_on="o_orderkey",
        )
        .merge(suppliers.rename("suppliers").reset_index(), on="l_orderkey")
        .merge(late_suppliers.rename("late").reset_index(), on="l_orderkey")
    )
    df = df[(df["suppliers"] > 1) & (df["late"] == 1)]
    df = df.merge(t["supplier"], left_on="l_suppkey", right_on="s_suppkey").merge(
        nation[nation["n_name"] == "SAUDI ARABIA"],
        left_on="s_nationkey",
        right_on="n_nationkey",
    )
    return (
        df.groupby("s_name")
        .size()
        .reset_index(name="numwait")
        .sort_values(["numwait", "s_name"], ascending=[False, True])
        .head(100)
    )


def q22(t):
    customer = t["customer"].copy()
    customer["cntrycode"] = customer["c_phone"].str[:2]
    codes = ["13", "31", "23", "29", "30", "18", "17"]
    customer = customer[customer["cntrycode"].isin(codes)]
    average = customer.loc[customer["c_acctbal"] > 0, "c_acctbal"].mean()
    idle = customer[
        (customer["c_acctbal"] > average)
        & ~customer["c_custkey"].isin(t["orders"]["o_custkey"])
    ]
    return (
        idle.groupby("cntrycode")
        .agg(numcust=("c_custkey", "count"), totacctbal=("c_acctbal", "sum"))
        .reset_index()
    )


QUERIES = {n: globals()[f"q{n}"] for n in range(1, 23)}
