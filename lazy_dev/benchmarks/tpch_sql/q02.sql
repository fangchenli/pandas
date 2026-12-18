SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment
FROM part, supplier, partsupp, nation, region
WHERE ps_partkey = p_partkey
    AND s_suppkey = ps_suppkey
    AND n_nationkey = s_nationkey
    AND r_regionkey = n_regionkey
    AND r_name = 'EUROPE' AND p_size = 15 AND p_type LIKE '%BRASS'
  AND ps_supplycost = (
    SELECT MIN(cost.ps_supplycost)
    FROM partsupp cost, supplier s, nation n, region r
    WHERE s.s_suppkey = cost.ps_suppkey
        AND n.n_nationkey = s.s_nationkey
        AND r.r_regionkey = n.n_regionkey
        AND cost.ps_partkey = p_partkey AND r.r_name = 'EUROPE'
  )
ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
LIMIT 100
