SELECT n_name, SUM(l_extendedprice * (1 - l_discount)) AS revenue
FROM customer, orders, lineitem, supplier, nation, region
WHERE r_regionkey = n_regionkey
    AND n_nationkey = c_nationkey
    AND c_custkey = o_custkey
    AND o_orderkey = l_orderkey
    AND l_suppkey = s_suppkey AND c_nationkey = s_nationkey
    AND r_name = 'ASIA'
    AND o_orderdate >= DATE '1994-01-01'
    AND o_orderdate < DATE '1994-01-01' + INTERVAL '1' YEAR
GROUP BY n_name
ORDER BY revenue DESC
