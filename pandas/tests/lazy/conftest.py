"""Shared fixtures and setup for lazy pandas tests."""

from collections import Counter
import contextlib
import importlib.util
import os
import warnings

import pytest

# Pre-import pyarrow.acero (used by the arrow groupby backend) so the
# protobuf gencode/runtime version mismatch UserWarning emitted by the
# third-party substrait package on first import does not escalate to an
# error inside tests (pandas runs pytest with -W error). Once imported
# here, the module is cached and the warning is not raised again.
with contextlib.suppress(ImportError):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        import pyarrow.acero  # noqa: F401

if importlib.util.find_spec("pyarrow") is None:
    # pandas.lazy needs pyarrow (pandas/tests/frame/methods/test_lazy.py)
    collect_ignore_glob = ["test_*.py"]
else:
    from pandas.lazy.backends.convert import conversion_ledger

# Every lazy test runs under a conversion ledger and fails if ``to_arrow`` or
# ``to_numpy`` of backends/convert.py converts a column; tests of those helpers
# opt out with ``@pytest.mark.allow_conversion``. The engine does not call
# them, and the copies its operators make by direct calls are not seen here
# (lazy_dev/docs/STORAGE_DECIDES.md). Eager fallbacks (no kernel for a
# column's storage) are allowed: their LazyFallbackWarning is ignored here and
# tallied for the end-of-run summary (non-xdist runs).
_FALLBACKS: Counter[tuple[str, str, str]] = Counter()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "allow_conversion: test may convert a column between NumPy and Arrow",
    )


def pytest_collection_modifyitems(items):
    ignore = pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    here = os.path.dirname(__file__)
    for item in items:  # (of the whole run, not of this folder alone)
        if str(item.path).startswith(here):
            item.add_marker(ignore)


@pytest.fixture(autouse=True)
def _fallback_warnings():
    """Hand-offs to eager pandas warn in the lazy tests (off by default), so
    tests can check that a query has none, or which it has."""
    from pandas import option_context

    with option_context("compute.lazy.fallback_warnings", True):
        yield


@pytest.fixture(autouse=True)
def _threaded_inputs(monkeypatch):
    """Test frames are small: give every input of a multi-input sink its own
    thread, as inputs with real work over many rows get (the row floor
    would leave concurrent execution untested)."""
    from pandas.lazy.engine import pipeline

    monkeypatch.setattr(pipeline, "_CONCURRENT_INPUT_MIN_ROWS", 0)


@pytest.fixture(autouse=True)
def _plans_of_small_tables(monkeypatch):
    """Captured code leaves small tables to eager pandas, which would be all of the
    tests. ``CAPTURE_SMALL_ROWS=10000`` runs them as users get it."""
    from pandas.lazy.capture import small

    monkeypatch.setattr(
        small, "SMALL_ROWS", int(os.environ.get("CAPTURE_SMALL_ROWS", "0"))
    )


@pytest.fixture(autouse=True)
def _storage_decides(request):
    with conversion_ledger() as ledger:
        yield
    for event in ledger.fallback_events:
        _FALLBACKS[(event.kind, event.op, event.reason)] += 1
    if ledger.data and "allow_conversion" not in request.keywords:
        sites = sorted({e.site for e in ledger.data})
        pytest.fail(
            f"{len(ledger.data)} NumPy<->Arrow data conversion(s) inside the "
            f"engine: {sites}",
            pytrace=False,
        )


def pytest_terminal_summary(terminalreporter):
    if not _FALLBACKS:
        return
    terminalreporter.section("lazy eager fallbacks: count  kind  op  (reason)")
    terminalreporter.write_line(
        "coercion = mixed NumPy/Arrow inputs (needs a coercion rule); "
        "coverage = no kernel for the inputs' own storage"
    )
    for (kind, op, reason), n in _FALLBACKS.most_common(25):
        terminalreporter.write_line(f"{n:6d}  {kind:8s}  {op}  ({reason})")
