"""The layers of pandas.lazy import downwards only.

Bottom up: ``backends`` (kernels), ``physical`` (operators), ``engine``
(pipelines), then the planner and the frame. A lower layer that needs the
engine at run time goes through ``pandas.lazy.engine_entry``.
"""

import ast
from pathlib import Path

import pytest

import pandas.lazy

ROOT = Path(pandas.lazy.__file__).parent
# layer -> the layers it may not import, in a function body either
FORBIDDEN = {
    "backends": ("pandas.lazy.physical", "pandas.lazy.engine."),
    "physical": ("pandas.lazy.engine.",),
}
# the planner turns a logical plan into operators AND pipelines: it sits
# above the engine although it lives in the physical package
ABOVE_ITS_PACKAGE = {"physical/planner.py"}


def _modules(layer):
    return sorted(
        path
        for path in (ROOT / layer).rglob("*.py")
        if str(path.relative_to(ROOT)) not in ABOVE_ITS_PACKAGE
    )


def _imports(path):
    """Every pandas.lazy module ``path`` imports at run time."""
    tree = ast.parse(path.read_text())
    typing_only = set()
    for node in tree.body:
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            typing_only.update(id(n) for n in ast.walk(node))
    found = set()
    for node in ast.walk(tree):
        if id(node) in typing_only:
            continue
        if isinstance(node, ast.ImportFrom) and node.module:
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name + "." for alias in node.names)
    return {name for name in found if name.startswith("pandas.lazy")}


@pytest.mark.parametrize("layer", list(FORBIDDEN))
def test_layer_imports_nothing_above_it(layer):
    upward = {
        str(path.relative_to(ROOT)): sorted(
            name for name in _imports(path) if name.startswith(FORBIDDEN[layer])
        )
        for path in _modules(layer)
    }
    assert {path: names for path, names in upward.items() if names} == {}


def test_engine_entry_points_are_set():
    from pandas.lazy import engine_entry

    for name in (
        "execute_plan",
        "run_chain",
        "hash_build",
        "lookup_bytes",
        "kept_tables",
    ):
        assert getattr(engine_entry, name) is not engine_entry._not_loaded
