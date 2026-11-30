"""
Backend routing logic for lazy pandas execution.

Storage decides: an expression runs on the kernels of the format its inputs
are stored in. The engine never converts a column to the other format to
reach a kernel; when the input's own format has no kernel (or the inputs mix
formats), the expression is evaluated by eager pandas instead (see
``ArrayEvaluator._eager_call``).
"""

from typing import Literal


def decide_expr_backend(
    input_backend: Literal["arrow", "numpy", "mixed", "none"],
) -> Literal["arrow", "numpy", "eager"]:
    """
    Decide where a single expression/operation runs.

    No operation overrides storage, so the decision depends on the inputs
    alone.

    Parameters
    ----------
    input_backend : {"arrow", "numpy", "mixed", "none"}
        Storage of the expression's array inputs. ``"none"`` means every input
        is a scalar.

    Returns
    -------
    {"arrow", "numpy", "eager"}
        The kernel family matching the inputs' storage, or ``"eager"`` when
        the inputs mix formats (pandas' own binary-op semantics decide the
        result format there, not the engine). An all-scalar call has no
        storage to follow and runs on NumPy.
    """
    if input_backend == "mixed":
        return "eager"
    if input_backend == "arrow":
        return "arrow"
    return "numpy"
