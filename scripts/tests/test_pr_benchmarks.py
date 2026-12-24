from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "ci" / "pr_benchmarks"))

from changed_code import (
    changed_code,
    changed_python,
)
from related import choose
from report import (
    compare,
    write_comment,
)


def test_changed_python_ignores_what_does_not_run():
    old = """
    def same(x):
        return x

    def edited(x):
        return x
    """
    new = """
    def same(x: int) -> int:
        '''Docs.'''
        # Comment
        return x

    def edited(x):
        return x + 1
    """
    assert changed_python(dedent(old), dedent(new)) == {"edited"}


def test_changed_python_follows_constants():
    old = "LIMIT = 1\ndef uses():\n    return LIMIT\ndef other():\n    return 2\n"
    assert changed_python(old, old.replace("= 1", "= 5")) == {"uses"}


@pytest.fixture
def commit(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
        command = ["git", "-C", str(tmp_path), *identity, *args]
        return subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(files):
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dedent(text))
        git("add", "--all")
        git("commit", "--quiet", "--message", "commit")
        return git("rev-parse", "HEAD")

    git("init", "--quiet")
    return commit


def test_changed_cython_reaches_what_python_calls(tmp_path, commit):
    helper = """
    cdef int inner(int x):
        '''
    A line of text at the margin.
        '''
        return x

    def outer(int x):
        return inner(x)

    def unrelated(int x):
        return x
    """
    user = """
    from pandas._libs.helper cimport inner

    def imports_it(x):
        return inner(x)
    """
    files = {"pandas/_libs/helper.pyx": helper, "pandas/_libs/user.pyx": user}
    base = commit(files)
    files["pandas/_libs/helper.pyx"] = helper.replace(
        "return x\n\n    def o", "return x + 1\n\n    def o"
    )
    head = commit(files)
    result = changed_code(str(tmp_path), base, head)
    assert result["cython"] == {
        "pandas._libs.helper": ["inner", "outer"],
        "pandas._libs.user": ["imports_it"],
    }


def test_changed_tests_and_docs_need_no_benchmarks(tmp_path, commit):
    base = commit({"pandas/a.py": "x = 1\n"})
    head = commit({"pandas/tests/test_a.py": "def test(): pass\n", "doc/a.rst": "a"})
    assert not any(changed_code(str(tmp_path), base, head).values())


def test_choose_takes_turns_between_benchmarks():
    found = [("a(1)", 0.9), ("a(2)", 0.8), ("b", 0.1), ("a(3)", 0.7)]
    assert choose(found, 3) == ["a(1)", "b", "a(2)"]


@pytest.mark.parametrize(
    "head, group",
    [
        ([1.5, 1.6, 1.7], "slower"),
        ([0.5, 0.6, 0.7], "faster"),
        ([1.05, 1.05, 1.05], "same"),
        # The middle value is far off, but the runs overlap
        ([1.0, 1.5, 1.6], "same"),
        ([], "failed"),
        ([float("nan"), "1", None], "failed"),
    ],
)
def test_compare(head, group):
    groups = compare([{"name": "a", "base": [0.99, 1.0, 1.01], "head": head}])
    assert [name for name, rows in groups.items() if rows] == [group]


def test_comment_is_safe():
    name = "a`|\n@everyone <img src=x> [x](https://example.com)"
    timing = {"name": name, "unit": "seconds", "base": [1.0], "head": [2.0]}
    results = {"timings": [timing], "rounds": 1, "machine": "`@someone"}
    comment = write_comment(results, "b" * 40, "h" * 40, "https://url", "")
    (row,) = (line for line in comment.splitlines() if "a?" in line)
    assert row.count("`") == 2
    assert row.count("|") == 5
    assert "@" not in comment


@pytest.mark.parametrize(
    "results", [{}, {"timings": 3}, {"timings": [3], "rounds": "x"}]
)
def test_comment_without_results(results):
    assert write_comment(results, "b" * 40, "h" * 40, "https://url", "")
