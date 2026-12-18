SELECT supp_nation, cust_nation, l_year, SUM(volume) AS revenue
FROM (
    SELECT sn.n_name AS supp_nation, cn.n_name AS cust_nation,
        EXTRACT(YEAR FROM l_shipdate) AS l_year,
        l_extendedprice * (1 - l_discount) AS volume
    FROM supplier, lineitem, orders, customer, nation AS sn, nation AS cn
    WHERE l_suppkey = s_suppkey
        AND s_nationkey = sn.n_nationkey
        AND l_orderkey = o_orderkey
        AND o_custkey = c_custkey
        AND c_nationkey = cn.n_nationkey
        AND l_shipdate BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
        AND (
            (sn.n_name = 'FRANCE' AND cn.n_name = 'GERMANY')
            OR (sn.n_name = 'GERMANY' AND cn.n_name = 'FRANCE')
        )
) AS shipping
GROUP BY supp_nation, cust_nation, l_year
ORDER BY supp_nation, cust_nation, l_year
