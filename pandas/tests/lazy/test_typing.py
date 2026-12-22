"""A ceiling on untyped signatures in pandas.lazy.

A parameter or return annotated with a bare ``Any`` tells the reader and
mypy nothing. The ones that remain are values of any scalar type (a
literal, a fill value, the other operand of an operator) and results that
are a scalar or a column depending on the call. New code should not add
more: lower ``CEILING`` when the count drops.

``capture`` is left out: its methods take what the pandas methods of the same
name take, and give a captured or an ordinary object.
"""

import ast
from pathlib import Path

import pandas.lazy

ROOT = Path(pandas.lazy.__file__).parent
CEILING = 206
NESTED_CEILING = 136


def _bare_any(annotation):
    return isinstance(annotation, ast.Name) and annotation.id == "Any"


def _holds_any(annotation):
    """``Any`` inside a container: ``list[Any]``, ``dict[str, Any]``."""
    return (
        annotation is not None
        and not _bare_any(annotation)
        and any(_bare_any(node) for node in ast.walk(annotation))
    )


def _untyped_signature_slots(untyped=_bare_any):
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        if path.is_relative_to(ROOT / "capture"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            found.extend(
                f"{path.relative_to(ROOT)}:{node.name}({arg.arg})"
                for arg in args.posonlyargs + args.args + args.kwonlyargs
                if untyped(arg.annotation)
            )
            if untyped(node.returns):
                found.append(f"{path.relative_to(ROOT)}:{node.name} -> Any")
    return found


def test_bare_any_in_signatures_stays_under_the_ceiling():
    found = _untyped_signature_slots()
    assert len(found) <= CEILING, (
        f"{len(found)} parameters or returns are annotated with a bare Any "
        f"(ceiling {CEILING}); give the new ones a real type"
    )


def test_any_inside_containers_stays_under_the_ceiling():
    # what is left: the evaluated arguments of a call (columns and scalars
    # together), keyword dicts, ``Callable[..., Any]`` and tuples whose
    # layout depends on a tag in their first item
    found = _untyped_signature_slots(_holds_any)
    assert len(found) <= NESTED_CEILING, (
        f"{len(found)} parameters or returns hold an Any inside a container "
        f"(ceiling {NESTED_CEILING}); name the element type of the new ones"
    )
