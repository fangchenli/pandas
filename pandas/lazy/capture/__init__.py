"""
Run code written for eager pandas on lazy plans.

>>> from pandas.lazy.capture import capture

An experiment: see ``lazy_dev/docs/EAGER_CAPTURE.md``. It sits on top of the
lazy API; nothing in the engine knows of it.
"""

from pandas.lazy.capture.session import (
    Capture,
    capture,
)
from pandas.lazy.capture.writing import to_query

__all__ = ["Capture", "capture", "to_query"]
