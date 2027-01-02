"""
Run code written for eager pandas on lazy plans.

``capture(function, tables)`` makes one lazy query of a function, and runs nothing.
``check(function, tables)`` tells on a sample which lines stand in the way. In a
``Session``, pandas code runs step by step, on plans where it can.

An experiment: see ``lazy_dev/docs/EAGER_CAPTURE.md``. It sits on top of the
lazy API; nothing in the engine knows of it.
"""

from pandas.lazy.capture.checking import (
    Check,
    check,
)
from pandas.lazy.capture.one_plan import (
    CaptureError,
    capture,
)
from pandas.lazy.capture.session import Session

__all__ = ["CaptureError", "Check", "Session", "capture", "check"]
