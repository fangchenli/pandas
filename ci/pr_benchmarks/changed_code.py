"""
Find the functions that differ between two commits of pandas.

Python files are compared by syntax tree, so edits to comments, docstrings and
annotations do not count. Cython and C files have no parser here, so they are
compared by text, and a changed function also marks the functions that use it,
up to the ones Python can call.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import PurePosixPath
import re
import subprocess

LIBS = "pandas/_libs/"
CYTHON_SUFFIXES = (".pyx", ".pxd", ".pxi", ".pxi.in")
C_SUFFIXES = (".c", ".h", ".cpp", ".hpp")

FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
CYTHON_HEADER = re.compile(
    r"^(?P<indent>[ \t]*)(?:(?:cdef|cpdef)\b(?!\s+(?:class|extern|struct|enum))"
    r"|(?:async\s+)?def\b)[^(=#]*?(?P<name>(?:\w|\{\{[^}]*\}\})+)\s*\("
)


def git(repo: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True, text=True
    ).stdout


def read(repo: str, commit: str, path: str) -> str:
    """The file at a commit, or an empty string if it is not there."""
    try:
        return git(repo, "show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return ""


class _Strip(ast.NodeTransformer):
    """Drop what has no effect on speed: docstrings and annotations."""

    def _function(self, node):
        self.generic_visit(node)
        node.returns = None
        args = node.args
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            args.vararg,
            args.kwarg,
        ):
            if arg is not None:
                arg.annotation = None
        if ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:] or [ast.Pass()]
        return node

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function


def python_parts(source: str) -> tuple[dict[str, ast.AST], dict[str, str]]:
    """Functions by qualified name, and other assignments by the name they set."""
    functions: dict[str, ast.AST] = {}
    values: dict[str, str] = {}

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, FUNCTION_NODES):
                # Overloads and property setters share a name: keep them all.
                name = prefix + node.name
                if name in functions:
                    node = ast.Module(body=[functions[name], node], type_ignores=[])
                functions[name] = node
            elif isinstance(node, ast.ClassDef):
                values[node.name] = ast.dump(
                    ast.Tuple(elts=[*node.bases, *node.decorator_list])
                )
                walk(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                if node.value is None:
                    continue
                targets = getattr(node, "targets", None) or [node.target]
                for target in targets:
                    for leaf in ast.walk(target):
                        if isinstance(leaf, ast.Name):
                            values[leaf.id] = ast.dump(node.value)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                for field in ("body", "orelse", "finalbody"):
                    walk(getattr(node, field, []), prefix)

    walk(_Strip().visit(ast.parse(source)).body, "")
    return functions, values


def changed_python(old: str, new: str) -> set[str]:
    """Qualified names of the functions in ``new`` that a change can reach."""
    old_functions, old_values = python_parts(old)
    new_functions, new_values = python_parts(new)
    changed = {
        name
        for name, node in new_functions.items()
        if name not in old_functions or ast.dump(node) != ast.dump(old_functions[name])
    }
    names = {k for k, v in new_values.items() if old_values.get(k) != v}
    if names:
        for name, node in new_functions.items():
            used = {
                getattr(leaf, "id", None) or getattr(leaf, "attr", None)
                for leaf in ast.walk(node)
                if isinstance(leaf, (ast.Name, ast.Attribute))
            }
            if used & names:
                changed.add(name)
    return changed


def cython_functions(source: str) -> dict[str, str]:
    """Function bodies by name, without comments and blank lines."""
    functions: dict[str, str] = defaultdict(str)
    # Docstrings do not change speed, and their text can start at any column.
    source = re.sub(r'("""|\'\'\').*?\1', '""', source, flags=re.DOTALL)
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        match = CYTHON_HEADER.match(lines[i])
        if match is None:
            i += 1
            continue
        indent = len(match["indent"].expandtabs())
        body = [lines[i]]
        i += 1
        while i < len(lines):
            text = lines[i].strip()
            depth = len(lines[i].expandtabs()) - len(lines[i].expandtabs().lstrip())
            if text and depth <= indent and text[0] not in ")#{":
                break
            body.append(lines[i])
            i += 1
        clean = (re.sub(r"\s#.*$|^#.*$", "", line).rstrip() for line in body)
        functions[match["name"]] += "\n".join(line for line in clean if line)
    return dict(functions)


def name_pattern(name: str) -> str:
    """A pattern for a function name, with template fields as wildcards."""
    return re.sub(r"\{\{[^}]*\}\}", r"\\w*", name)


class CythonSources:
    """The compiled sources of one commit, and which functions use which."""

    def __init__(self, repo: str, commit: str) -> None:
        listing = git(repo, "ls-tree", "-r", "--name-only", commit, LIBS)
        self.text = {
            path: read(repo, commit, path)
            for path in listing.splitlines()
            if path.endswith(CYTHON_SUFFIXES)
        }
        self.functions = {p: cython_functions(t) for p, t in self.text.items()}
        self._modules: dict[str, set[str]] = {}

    def modules(self, path: str) -> set[str]:
        """The extension modules a file is compiled into."""
        if path not in self._modules:
            self._modules[path] = self._find_modules(path)
        return self._modules[path]

    def _find_modules(self, path: str) -> set[str]:
        name = PurePosixPath(path).name.removesuffix(".in")
        if name.endswith(".pxi"):
            including = re.compile(rf'^\s*include\s+"{re.escape(name)}"', re.M)
            return {
                self.module(p)
                for p, text in self.text.items()
                if including.search(text)
            }
        return {self.module(path)}

    @staticmethod
    def module(path: str) -> str:
        return re.sub(r"\.(pyx|pxd)$", "", path).replace("/", ".")

    def users(self, module: str, name: str) -> list[str]:
        """Files that may use a function: its module, and files that import it."""
        short = module.rsplit(".", 1)[1]
        statement = re.compile(
            rf"^\s*from\s+[\w.]*\b{short}\s+c?import\s*(\([^)]*\)|[^\n]*)", re.M
        )
        uses = re.compile(rf"\b{name}\b")
        return [
            path
            for path, text in self.text.items()
            if module in self.modules(path)
            or any(uses.search(m[1]) for m in statement.finditer(text))
        ]

    def externs(self, stem: str) -> list[tuple[str, str]]:
        """Names each file declares from a C header with this file name."""
        found = []
        block = re.compile(
            rf'^cdef extern from "[^"]*\b{re.escape(stem)}\.h(?:pp)?"[^\n]*\n'
            r"((?:[ \t]+[^\n]*\n|\s*\n)*)",
            re.M,
        )
        for path, text in self.text.items():
            for match in block.finditer(text):
                found += [(path, n) for n in re.findall(r"(\w+)\s*\(", match[1])]
        return found

    def is_def(self, module: str, name: str) -> bool:
        return any(
            re.match(r"\s*def\b", body)
            for path, functions in self.functions.items()
            if module in self.modules(path)
            for other, body in functions.items()
            if re.fullmatch(name, other)
        )

    def unseen(self, reached: dict[str, set[str]]) -> list[str]:
        """
        Modules with a changed operator or property.

        Python runs those without a call that the benchmark watcher can see.
        """
        header = re.compile(r"^[ \t]*@property\s+(?:cp)?def\s+(?:\w+\s+)?(\w+)", re.M)
        found = set()
        for path, text in self.text.items():
            hidden = {"__init__", "__cinit__", "__new__"}
            properties = set(header.findall(text))
            for module in self.modules(path):
                names = reached.get(module, set()) - hidden
                if names & properties or any(n.startswith("__") for n in names):
                    found.add(module)
        return sorted(found)

    def reach(self, start: set[tuple[str, str]]) -> dict[str, set[str]]:
        """Name patterns by module, for all functions that lead to ``start``."""
        todo, seen = list(start), set(start)
        result: dict[str, set[str]] = defaultdict(set)
        while todo:
            module, name = todo.pop()
            result[module].add(name)
            if name.startswith("__") or self.is_def(module, name):
                # Python calls it directly, so the watcher sees the calls that
                # matter most. Going on would mark most of the time zone code.
                continue
            uses = re.compile(rf"\b{name}\b")
            for path in self.users(module, name):
                for other, body in self.functions[path].items():
                    if not uses.search(body):
                        continue
                    for target in self.modules(path):
                        item = (target, name_pattern(other))
                        if item not in seen:
                            seen.add(item)
                            todo.append(item)
        return result


def changed_code(repo: str, base: str, head: str) -> dict:
    """
    The functions changed between two commits.

    Returns
    -------
    dict
        ``python`` and ``benchmarks`` map files to qualified function names, and
        ``cython`` maps modules to patterns of function names. ``unseen`` lists the
        modules with changed functions that Python can run without calling them.
    """
    python, benchmarks = {}, {}
    start: set[tuple[str, str]] = set()
    sources = None
    diff = git(repo, "diff", "--name-only", "--no-renames", base, head)
    for path in diff.splitlines():
        old, new = read(repo, base, path), read(repo, head, path)
        if path.startswith("asv_bench/benchmarks/") and path.endswith(".py"):
            if names := changed_python(old, new):
                benchmarks[path.removeprefix("asv_bench/benchmarks/")] = sorted(names)
        elif path.startswith("pandas/tests/"):
            continue
        elif path.startswith("pandas/") and path.endswith(".py"):
            if names := changed_python(old, new):
                python[path] = sorted(names)
        elif path.startswith(LIBS) and path.endswith(CYTHON_SUFFIXES + C_SUFFIXES):
            sources = sources or CythonSources(repo, head)
            if path.endswith(C_SUFFIXES):
                stem = PurePosixPath(path).name.split(".")[0]
                for user, name in sources.externs(stem):
                    start |= {(m, name) for m in sources.modules(user)}
                continue
            before, after = cython_functions(old), cython_functions(new)
            for name, body in after.items():
                if before.get(name) != body:
                    pattern = name_pattern(name)
                    start |= {(m, pattern) for m in sources.modules(path)}
    cython = sources.reach(start) if sources else {}
    return {
        "python": python,
        "benchmarks": benchmarks,
        "cython": {k: sorted(v) for k, v in sorted(cython.items())},
        "unseen": sources.unseen(cython) if sources else [],
    }
