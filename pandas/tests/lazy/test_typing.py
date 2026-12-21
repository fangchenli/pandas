"""A ceiling on untyped signatures in pandas.lazy.

A parameter or return annotated with a bare ``Any`` tells the reader and
mypy nothing. The ones that remain are values of any scalar type (a
literal, a fill value, the other operand of an operator) and results that
are a scalar or a column depending on the call. New code should not add
more: lower ``CEILING`` when the count drops.
"""

import ast
from pathlib import Path

import pandas.lazy

ROOT = Path(pandas.lazy.__file__).parent
CEILING = 206


def _bare_any(annotation):
    return isinstance(annotation, ast.Name) and annotation.id == "Any"


def _untyped_signature_slots():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            found.extend(
                f"{path.relative_to(ROOT)}:{node.name}({arg.arg})"
                for arg in args.posonlyargs + args.args + args.kwonlyargs
                if _bare_any(arg.annotation)
            )
            if _bare_any(node.returns):
                found.append(f"{path.relative_to(ROOT)}:{node.name} -> Any")
    return found


def test_bare_any_in_signatures_stays_under_the_ceiling():
    found = _untyped_signature_slots()
    assert len(found) <= CEILING, (
        f"{len(found)} parameters or returns are annotated with a bare Any "
        f"(ceiling {CEILING}); give the new ones a real type"
    )
