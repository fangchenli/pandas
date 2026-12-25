"""References to columns, made once for each name.

A step on a wide table refers to every column of it again.
"""

import functools

from pandas.lazy import expr

col = functools.lru_cache(maxsize=4096)(expr.col)
