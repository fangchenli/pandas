SELECT cntrycode, COUNT(*) AS numcust, SUM(c_acctbal) AS totacctbal
FROM (
  SELECT SUBSTRING(c_phone FROM 1 FOR 2) AS cntrycode, c_acctbal
  FROM customer c
  WHERE SUBSTRING(c_phone FROM 1 FOR 2) IN ('13','31','23','29','30','18','17')
    AND c_acctbal > (
      SELECT AVG(peer.c_acctbal) FROM customer peer
      WHERE peer.c_acctbal > 0 AND SUBSTRING(peer.c_phone FROM 1 FOR 2)
        IN ('13','31','23','29','30','18','17')
    )
    AND NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c.c_custkey)
) eligible
GROUP BY cntrycode
ORDER BY cntrycode
