SELECT o_year,
    SUM(CASE WHEN supplier_nation = 'BRAZIL' THEN volume ELSE 0 END)
        / SUM(volume) AS mkt_share
FROM (
    SELECT EXTRACT(YEAR FROM o_orderdate) AS o_year,
        sn.n_name AS supplier_nation,
        l_extendedprice * (1 - l_discount) AS volume
    FROM part, supplier, lineitem, orders, customer, nation AS cn, nation AS sn, region
    WHERE o_custkey = c_custkey
        AND c_nationkey = cn.n_nationkey
        AND cn.n_regionkey = r_regionkey
        AND o_orderkey = l_orderkey
        AND l_suppkey = s_suppkey
        AND s_nationkey = sn.n_nationkey
        AND l_partkey = p_partkey
        AND r_name = 'AMERICA'
        AND o_orderdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
        AND p_type = 'ECONOMY ANODIZED STEEL'
) AS regional_orders
GROUP BY o_year
ORDER BY o_year
