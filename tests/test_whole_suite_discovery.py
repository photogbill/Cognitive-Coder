# SPDX-License-Identifier: Apache-2.0
"""The whole-suite test run finds tests in a folder with no __init__.py.

Found 2026-11-29: `unittest discover -s <root>` enters a folder only when
it has an `__init__.py` on Python 3.11+, so a project laid out as
`calc.py` + `tests/test_calc.py` ran ZERO tests on the whole-suite command
— the baseline, and the "anything failing elsewhere?" pass — and a failing
project came back ok with a caveat. The files are now named instead.
"""

from __future__ import annotations

from pathlib import Path

from cognitive_coder import runner
from cognitive_coder.ports import LocalFileSystem, SubprocessExec

CALC = "def add(a, b):\n    return a + b\n"
FAILING = ("import unittest\nfrom calc import add\n\n\n"
           "class T(unittest.TestCase):\n    def test_add(self):\n"
           "        self.assertEqual(add(1, 2), 4)\n")
PASSING = FAILING.replace("4)", "3)")


def _run(root: Path) -> runner.RunResult:
    return runner.run_tests("python", fs=LocalFileSystem(str(root)),
                            ex=SubprocessExec(), whole_suite=True,
                            values=False)


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def test_a_tests_folder_without_init_is_run_and_its_failure_seen(tmp_path):
    _write(tmp_path, {"calc.py": CALC, "tests/test_calc.py": FAILING})
    r = _run(tmp_path)
    assert not r.ok
    assert any("AssertionError: 3 != 4" in d.message for d in r.diagnostics)
    assert any("run by name" in c for c in r.caveats)
    argv = r.phases[0].argv
    assert "discover" not in argv and "tests/test_calc.py" in argv


def test_and_a_passing_one_passes_with_tests_counted(tmp_path):
    _write(tmp_path, {"calc.py": CALC, "tests/test_calc.py": PASSING,
                      "test_root.py": PASSING})
    r = _run(tmp_path)
    assert r.ok
    assert not any("ZERO tests" in c for c in r.caveats)
    assert "Ran 2 tests" in r.phases[0].proc.output


def test_a_package_layout_still_uses_discover(tmp_path):
    _write(tmp_path, {"calc.py": CALC, "tests/__init__.py": "",
                      "tests/test_calc.py": FAILING})
    r = _run(tmp_path)
    assert not r.ok
    assert "discover" in r.phases[0].argv
    assert not any("run by name" in c for c in r.caveats)


def test_the_engines_own_folders_are_never_run(tmp_path):
    _write(tmp_path, {"calc.py": CALC, "tests/test_calc.py": PASSING,
                      ".cc_state/shrink/work/tests/test_calc.py": FAILING,
                      ".venv/lib/test_x.py": FAILING})
    named, hidden = runner._unittest_files(LocalFileSystem(str(tmp_path)))
    assert named == ["tests/test_calc.py"] and hidden == named
    assert _run(tmp_path).ok
