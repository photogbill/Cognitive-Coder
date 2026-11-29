# SPDX-License-Identifier: Apache-2.0
"""Shrinking the failure (shrink.py, docs/NEXT_PLAN_20261129.md §3).

Real runs, in the scratch copy: a long test file with one relevant
assertion comes down to a few lines and still fails with the same keys; a
flaky test is caught by its repeat run and left whole; a cut that changes
the failure is never kept; the project is never touched; and the repair
prompt is shown the shrunk test in place of the whole file.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_loop import _host, _loop  # noqa: E402

from cognitive_coder import debugrepair as dr  # noqa: E402
from cognitive_coder import shrink  # noqa: E402
from cognitive_coder.journal import Journal  # noqa: E402
from cognitive_coder.ports import LocalFileSystem, SubprocessExec  # noqa: E402
from cognitive_coder.types import Diagnostic, Task  # noqa: E402

CALC = '''\
def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    return s[(len(s) - 1) // 2]


def mode(xs):
    return max(set(xs), key=xs.count)
'''
#: sixty-odd lines; the only failure is median's even case
LONG_TEST = '''\
"""Tests for calc."""
import os
import unittest

from calc import mean, median, mode

TABLE = [
    (1, 2, 3),
    (4, 5, 6),
    (7, 8, 9),
]


def total(rows):
    return sum(sum(r) for r in rows)


class TestMean(unittest.TestCase):
    def test_mean_small(self):
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_mean_table(self):
        flat = [x for row in TABLE for x in row]
        self.assertEqual(mean(flat), 5)

    def test_total(self):
        self.assertEqual(total(TABLE), 45)


class TestMedian(unittest.TestCase):
    # the odd case first, then the even one
    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even(self):
        data = [4, 1, 3, 2]
        ordered = sorted(data)
        size = len(ordered)
        self.assertEqual(size, 4)
        self.assertTrue(os.sep)
        self.assertEqual(median(data), 2.5)
        self.assertEqual(median([1, 2]), 1.5)

    def test_median_one(self):
        self.assertEqual(median([7]), 7)


class TestMode(unittest.TestCase):
    def test_mode(self):
        self.assertEqual(mode([1, 1, 2]), 1)

    def test_mode_ties_are_any(self):
        self.assertIn(mode([1, 2]), (1, 2))

    def test_mode_strings(self):
        self.assertEqual(mode(["a", "b", "a"]), "a")


if __name__ == "__main__":
    unittest.main()
'''
FLAKY_TEST = '''\
import os
import unittest

from calc import mean

COUNT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "n.txt")


class T(unittest.TestCase):
    def test_sometimes(self):
        n = int(open(COUNT).read()) if os.path.exists(COUNT) else 0
        with open(COUNT, "w") as fh:
            fh.write(str(n + 1))
        self.assertEqual(mean([n % 2, n % 2]), 1)
'''


def _project(tmp_path: Path, test: str = LONG_TEST) -> LocalFileSystem:
    (tmp_path / "calc.py").write_text(CALC)
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_calc.py").write_text(test)
    return LocalFileSystem(str(tmp_path))


def _project_files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file()
            and ".cc_state" not in p.parts and "__pycache__" not in p.parts}


# --------------------------------------------------------------------------
# the pure pieces
# --------------------------------------------------------------------------

def test_failing_names_from_unittest_and_pytest():
    out = ("FAIL: test_a (m.T.test_a)\n...\nERROR: test_b (m.T.test_b)\n"
           "FAILED tests/test_m.py::T::test_c - assert 1 == 2\n")
    assert shrink.failing_names(out) == ["test_a", "test_b", "test_c"]


def test_the_file_is_cut_to_the_failing_test_and_what_it_reaches():
    out = shrink.reduce_test_file(LONG_TEST, ["test_median_even"])
    assert "def test_median_even" in out
    assert "class TestMedian" in out
    for gone in ("test_mean_small", "test_median_odd", "class TestMode",
                 "def total", "TABLE", '"""Tests for calc."""',
                 "__main__", "# the odd case"):
        assert gone not in out, gone
    assert "import os" in out                 # it is used by the body
    kept = shrink.reduce_test_file(
        "import unittest\n\n\nclass T(unittest.TestCase):\n"
        "    # why this one matters\n    def test_a(self):\n        pass\n\n"
        "    # and this one does not\n    def test_b(self):\n        pass\n",
        ["test_a"])
    assert "# why this one matters" in kept and "does not" not in kept
    compile(out, "t.py", "exec")


def test_helpers_and_fixtures_the_failing_test_reaches_are_kept():
    src = ('import unittest\n\nLIMIT = 3\nUNUSED = 9\n\n\n'
           'def build():\n    return list(range(LIMIT))\n\n\n'
           'class T(unittest.TestCase):\n'
           '    def setUp(self):\n        self.xs = build()\n\n'
           '    def _check(self, n):\n        self.assertEqual(n, 4)\n\n'
           '    def test_other(self):\n        pass\n\n'
           '    def test_it(self):\n        self._check(len(self.xs))\n')
    out = shrink.reduce_test_file(src, ["test_it"])
    for kept in ("LIMIT = 3", "def build", "def setUp", "def _check",
                 "def test_it"):
        assert kept in out, kept
    assert "UNUSED" not in out and "test_other" not in out


def test_ddmin_finds_the_one_needed_item():
    calls = []

    def fails(keep):
        calls.append(list(keep))
        return 5 in keep
    assert shrink.ddmin(list(range(10)), fails) == [5]
    assert len(calls) < 20


def test_module_slice_keeps_what_the_test_reaches_whole():
    module = ("def _half(n):\n    return n // 2\n\n\n"
              "def median(xs):\n    s = sorted(xs)\n"
              "    return s[_half(len(s) - 1)]\n\n\n"
              "def mean(xs):\n    total = 0\n    for x in xs:\n"
              "        total += x\n    return total / len(xs)\n")
    view, kept = shrink.module_slice(
        module, "from calc import mean, median\nmedian([1, 2])\n")
    assert kept == ["_half", "median"]       # what median reaches, too
    assert "return s[_half(len(s) - 1)]" in view
    assert "total += x" not in view          # mean, imported, never called
    assert "def mean(xs):" in view


# --------------------------------------------------------------------------
# real runs
# --------------------------------------------------------------------------

def test_a_long_test_shrinks_to_under_ten_lines_with_the_same_failure(
        tmp_path):
    fs = _project(tmp_path)
    before = _project_files(tmp_path)
    got = shrink.shrink(fs, SubprocessExec(), test_path="tests/test_calc.py",
                        module_path="calc.py")
    assert got.ok and got.smaller(), got.why
    assert got.lines_before >= 60
    assert got.lines_after < 10, got.text
    assert got.failing == ("test_median_even",)
    assert "self.assertEqual(median(data), 2.5)" in got.text
    assert "data = [4, 1, 3, 2]" in got.text       # needed: kept
    assert "ordered" not in got.text               # not needed: cut
    assert "median([1, 2])" not in got.text        # after the failure
    assert got.runs <= shrink.DEFAULT_MAX_RUNS and not got.cut
    # the same failure, by the engine's own keys: the shrunk file run in a
    # fresh copy fails exactly as the original did
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "calc.py").write_text(CALC)
    copy = LocalFileSystem(str(tmp_path / "copy"))
    run = shrink._Runner(copy, SubprocessExec(), "tests/test_calc.py",
                         budget_s=30, max_runs=5)
    shrink._copy_project(copy)
    shrink.faultloc.ensure_script(copy)
    assert run.keys(got.text, ["test_median_even"]) == frozenset(
        tuple(k.split(": ", 1)) for k in got.keys)
    assert any("AssertionError: 2 != 2.5" in k for k in got.keys)
    # the project is exactly as it was; the scratch copy is gone; the
    # shrunk test is kept beside it for the record
    assert {k: v for k, v in _project_files(tmp_path).items()
            if not k.startswith("copy/")} == before
    assert not [p for p in (tmp_path / shrink.SCRATCH).rglob("*")
                if p.is_file()]
    assert (tmp_path / got.kept_at).read_text() == got.text
    assert got.module_kept == ("median",)


def test_a_flaky_test_is_detected_and_left_whole(tmp_path):
    fs = _project(tmp_path, FLAKY_TEST)
    got = shrink.shrink(fs, SubprocessExec(), test_path="tests/test_calc.py")
    assert not got.ok and got.flaky
    assert "flaky" in got.why and "left whole" in got.why
    assert got.runs == 2
    assert not got.smaller()
    assert "shrink tests/test_calc.py: the failure did not repeat" \
        in got.sentence()


def test_a_passing_test_file_has_nothing_to_shrink(tmp_path):
    fs = _project(tmp_path, "import unittest\n\n\nclass T(unittest.TestCase):"
                            "\n    def test_ok(self):\n        pass\n")
    got = shrink.shrink(fs, SubprocessExec(), test_path="tests/test_calc.py")
    assert not got.ok and "no failure to shrink" in got.why


def test_a_cut_that_changes_the_failure_is_refused(tmp_path):
    """Dropping `limit = 3` would turn the AssertionError into a NameError:
    the engine's keys differ, so ddmin can never keep that cut."""
    test = ("import unittest\nfrom calc import mean\n\n\n"
            "class T(unittest.TestCase):\n    def test_it(self):\n"
            "        limit = 3\n        extra = 1\n"
            "        self.assertEqual(mean([limit, limit]), 4)\n")
    fs = _project(tmp_path, test)
    got = shrink.shrink(fs, SubprocessExec(), test_path="tests/test_calc.py")
    assert got.ok, got.why
    assert "limit = 3" in got.text and "extra" not in got.text
    assert any("AssertionError" in k for k in got.keys)


def test_out_of_runs_is_the_best_so_far_and_said(tmp_path):
    fs = _project(tmp_path)
    got = shrink.shrink(fs, SubprocessExec(), test_path="tests/test_calc.py",
                        max_runs=4)
    assert got.ok and got.cut
    assert got.runs <= 4
    assert "out of time, the best so far" in got.sentence()


# --------------------------------------------------------------------------
# the repair prompt
# --------------------------------------------------------------------------

FIX = CALC.replace("    return s[(len(s) - 1) // 2]\n",
                   "    n = len(s)\n    mid = n // 2\n"
                   "    if n % 2:\n        return s[mid]\n"
                   "    return (s[mid - 1] + s[mid]) / 2\n")


def _task():
    return Task(id="t1", path="calc.py", purpose="statistics",
                test_path="tests/test_calc.py", lang="python")


def _seed(root: Path) -> tuple:
    proc = SubprocessExec().run(
        [sys.executable, "-m", "unittest", "tests.test_calc"],
        cwd=str(root), timeout=30)
    found, loose = dr.locate(proc.output, str(root),
                             LocalFileSystem(str(root)))
    return tuple(d for ds in found.values() for d in ds) + tuple(loose)


def _user(host, call):
    return [m.content for m in host.llm.prompts[call] if m.role == "user"][0]


def test_the_repair_is_shown_the_shrunk_test_not_the_whole_file(tmp_path):
    _project(tmp_path)
    host = _host(tmp_path, [f"```python\n{FIX}```"])
    loop = _loop(host, attempts=1, shrink=True, capture_values=False)
    loop.journal = Journal(host.fs, "t")
    out = loop.run_task(_task(), request="median is wrong",
                        seed=_seed(tmp_path))
    tail = _user(host, 0)
    assert "THE TEST THIS FILE MUST PASS — tests/test_calc.py, SHRUNK" in tail
    assert "def test_median_even" in tail
    assert "test_mode_strings" not in tail          # the rest is not shown
    assert "The rest of the file is unchanged on disk" in tail
    assert out.ok, out.stopped_because
    ev = [e for e in loop.journal.events() if e.get("event") == "shrink"]
    assert ev and ev[0]["data"]["shown"] is True
    assert ev[0]["data"]["lines_after"] < ev[0]["data"]["lines_before"]
    assert ev[0]["data"]["runs"] >= 2 and "seconds" in ev[0]["data"]


def test_switched_off_the_whole_test_file_is_shown_as_before(tmp_path):
    _project(tmp_path)
    host = _host(tmp_path, [f"```python\n{FIX}```"])
    loop = _loop(host, attempts=1, capture_values=False)
    loop.run_task(_task(), request="median is wrong", seed=_seed(tmp_path))
    tail = _user(host, 0)
    assert "SHRUNK" not in tail
    assert "test_mode_strings" in tail
    assert not (tmp_path / shrink.KEEP_DIR).exists()


def test_a_short_test_file_is_not_shrunk(tmp_path):
    short = ("import unittest\nfrom calc import median\n\n\n"
             "class T(unittest.TestCase):\n    def test_even(self):\n"
             "        self.assertEqual(median([1, 2]), 1.5)\n")
    _project(tmp_path, short)
    host = _host(tmp_path, [f"```python\n{FIX}```"])
    loop = _loop(host, attempts=1, shrink=True, capture_values=False)
    loop.journal = Journal(host.fs, "t")
    seed = (Diagnostic(file="tests/test_calc.py", line=7, severity="error",
                       message="AssertionError: 1 != 1.5"),)
    loop.run_task(_task(), request="median", seed=seed)
    assert "SHRUNK" not in _user(host, 0)
    assert not [e for e in loop.journal.events()
                if e.get("event") == "shrink"]
