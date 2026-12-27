"""
The kernels: what computes one operation on arrays of one storage.

A kernel is registered under the operation's name (that of the IR function) and the
storage that it reads, "arrow" or "numpy". The modules of ``backends/arrow`` and
``backends/numpy`` register theirs when they are imported:

    @register_kernel("str_lower", "arrow")
    def arrow_str_lower(arr): ...

    dispatch_kernel("str_lower", "arrow", arr)
"""

from collections.abc import Callable
from typing import (
    Any,
    Literal,
)

from pandas._typing import F

from pandas.lazy.backends.types import (
    ArrayDict,
    ArrayLike,
    PyArrowArray,
)

# =============================================================================
# Kernel Registry
# =============================================================================

# Registry mapping (function_name, backend) -> implementation
_KERNELS: dict[tuple[str, str], Callable[..., Any]] = {}


class KernelUnavailable(Exception):
    """
    Raised by a kernel for arguments it cannot handle in its own format.

    A kernel never converts its input to the other backend to finish the
    job (storage decides); it raises this instead and the caller hands the
    operation to eager pandas.
    """


def register_kernel(
    func_name: str, backend: Literal["arrow", "numpy"]
) -> Callable[[F], F]:
    """Decorator that registers a kernel."""

    def decorator(fn: F) -> F:
        _KERNELS[(func_name, backend)] = fn
        return fn

    return decorator


def get_kernel(
    func_name: str, backend: Literal["arrow", "numpy"]
) -> Callable[..., Any] | None:
    """The kernel of a function for a storage, None if it has none."""
    return _KERNELS.get((func_name, backend))


def has_kernel(func_name: str, backend: Literal["arrow", "numpy"]) -> bool:
    """Whether a function has a kernel for a storage."""
    return (func_name, backend) in _KERNELS


def dispatch_kernel(
    func_name: str,
    backend: Literal["arrow", "numpy"],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """The result of a function's kernel. NotImplementedError if there is none."""
    kernel = get_kernel(func_name, backend)
    if kernel is None:
        raise NotImplementedError(
            f"No {backend} kernel registered for '{func_name}'. "
            f"Available kernels: {list_kernels(backend)}"
        )
    return kernel(*args, **kwargs)


def list_kernels(backend: Literal["arrow", "numpy"] | None = None) -> list[str]:
    """The names of the functions with a kernel (for ``backend``, or for any)."""
    if backend is None:
        return sorted({name for name, _ in _KERNELS.keys()})
    return sorted(name for name, b in _KERNELS.keys() if b == backend)


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "ArrayDict",
    "ArrayLike",
    "KernelUnavailable",
    "PyArrowArray",
    "dispatch_kernel",
    "get_kernel",
    "has_kernel",
    "list_kernels",
    "register_kernel",
]


# Import kernel modules to register the kernels
# This must be done after the registry functions are defined
from pandas.lazy.backends import (  # noqa: F401
    arrow,
    numpy,
)
