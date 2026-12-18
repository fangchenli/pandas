SELECT s_name, COUNT(*) AS numwait
FROM supplier, lineitem AS delayed, orders, nation
WHERE s_nationkey = n_nationkey
    AND s_suppkey = delayed.l_suppkey
    AND delayed.l_orderkey = o_orderkey
    AND n_name = 'SAUDI ARABIA'
    AND o_orderstatus = 'F'
    AND delayed.l_receiptdate > delayed.l_commitdate
    AND EXISTS (
        SELECT 1 FROM lineitem AS peers
        WHERE peers.l_orderkey = delayed.l_orderkey AND peers.l_suppkey <> delayed.l_suppkey
    )
    AND NOT EXISTS (
        SELECT 1 FROM lineitem AS other_late
        WHERE other_late.l_orderkey = delayed.l_orderkey
            AND other_late.l_suppkey <> delayed.l_suppkey
            AND other_late.l_receiptdate > other_late.l_commitdate
    )
GROUP BY s_name
ORDER BY numwait DESC, s_name
LIMIT 100
