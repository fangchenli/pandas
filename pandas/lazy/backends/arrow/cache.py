"""
Arrow compute function cache.

Provides cached PyArrow compute function references to reduce Python overhead.
Arrow compute is already highly optimized (SIMD, multi-threading, columnar),
but caching function references avoids repeated lookups in pc.get_function().
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Self,
)

if TYPE_CHECKING:
    import pyarrow as pa

# IR function names whose bare PyArrow compute function has eager pandas'
# semantics, to that function's name. This is an allowlist: any other IR name
# goes to its registered kernel, because a same-named Arrow function can
# differ from pandas (``pc.rank`` ranks nulls and breaks ties by position,
# ``pc.divide`` truncates int / int, ``pc.sum`` counts NaN as present).
ARROW_FUNC_MAP: dict[str, str] = {
    # Arithmetic. divide, floor_divide and modulo are absent: PyArrow's
    # integer divide truncates toward zero, and the registered kernels
    # implement pandas' true division and round-toward--inf semantics.
    "add": "add",
    "subtract": "subtract",
    "multiply": "multiply",
    "power": "power",
    "negate": "negate",
    "abs": "abs",
    # Comparisons are absent: a ``str`` or categorical comparison is a NumPy
    # bool in eager (a missing value compares False), which the registered
    # kernels apply.
    # Logical: pandas' & and | on nullable booleans are Kleene
    "and_": "and_kleene",
    "or_": "or_kleene",
    "invert": "invert",
}


class ArrowFunctionCache:
    """
    Cache for PyArrow compute function references.

    Caching function references avoids repeated lookups in pc.get_function(),
    providing ~10% speedup for expression evaluation.
    """

    _instance: Self | None = None
    _cache: dict[str, object]

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._cache = {}
        return cls._instance

    def get_function(self, func_name: str) -> pa.compute.Function | None:
        """
        Get cached PyArrow compute function.

        Parameters
        ----------
        func_name : str
            IR function name (e.g., "add", "multiply").

        Returns
        -------
        pyarrow.compute.Function or None
            The cached function, or None if not found.
        """
        if func_name in self._cache:
            return self._cache[func_name]

        import pyarrow.compute as pc

        pa_name = ARROW_FUNC_MAP.get(func_name)
        if pa_name is None:
            return None

        try:
            fn = pc.get_function(pa_name)
            self._cache[func_name] = fn
            return fn
        except KeyError:
            return None

    def clear(self) -> None:
        """Clear the function cache."""
        self._cache.clear()


# Global cache instance
_arrow_func_cache = ArrowFunctionCache()


def get_arrow_function(func_name: str) -> pa.compute.Function | None:
    """
    Get cached PyArrow compute function for an IR function name.

    Parameters
    ----------
    func_name : str
        The IR function name.

    Returns
    -------
    pyarrow.compute.Function or None
        The PyArrow function, or None if not available.
    """
    return _arrow_func_cache.get_function(func_name)


def call_arrow_function(func_name: str, *args, **kwargs):
    """
    Call a PyArrow compute function using cached reference.

    Parameters
    ----------
    func_name : str
        The IR function name.
    *args
        Positional arguments for the function.
    **kwargs
        Keyword arguments for the function.

    Returns
    -------
    pyarrow.Array or pyarrow.ChunkedArray
        The result of the computation.

    Raises
    ------
    ValueError
        If the function is not available.
    """
    fn = get_arrow_function(func_name)
    if fn is None:
        raise ValueError(f"No Arrow function for '{func_name}'")
    return fn.call(list(args), **kwargs)


def is_arrow_fuseable(func_name: str) -> bool:
    """
    Check if an IR function can use Arrow optimizations.

    Parameters
    ----------
    func_name : str
        The IR function name.

    Returns
    -------
    bool
        True if the function has an Arrow compute equivalent.
    """
    return func_name in ARROW_FUNC_MAP or get_arrow_function(func_name) is not None
