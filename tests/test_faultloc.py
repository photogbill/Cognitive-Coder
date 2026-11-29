# SPDX-License-Identifier: Apache-2.0
"""Measured fault location (faultloc.py, docs/NEXT_PLAN_20261129.md §2).

The tests are run for real, each on its own, under the tracer the script
picks (and, where the interpreter has it, under each tracer by name). What
is proved: a planted bug in one branch ranks first; every honest limit is
a stated absence and never an innocent line; the tracer never follows a
frame outside the project; the loop's narrowed edit works on the measured
definition rather than the traceback's last frame; Debug & Repair repairs
the callee a traceback never reached, and is never sent to unrelated code
by a failing test elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_loop import _host, _loop  # noqa: E402

from cognitive_coder import debugrepair as dr  # noqa: E402
from cognitive_coder import faultloc  # noqa: E402
from cognitive_coder.journal import Journal  # noqa: E402
from cognitive_coder.ports import (  # noqa: E402
    AutoApprove,
    Host,
    LocalFileSystem,
    MemoryStorage,
    RecordingEvents,
    ScriptedLLM,
    SubprocessExec,
)
from cognitive_coder.session import Session, SessionConfig  # noqa: E402
from cognitive_coder.types import Diagnostic, Task  # noqa: E402

#: Four functions; the bug is in ONE branch of `classify`.
SHAPES = '''\
def area(w, h):
    return w * h


def perimeter(w, h):
    return 2 * (w + h)


def classify(w, h):
    if w == h:
        kind = "square"
    elif w > h:
        kind = "wide"
    else:
        kind = "wide"
    return kind


def describe(w, h):
    return f"{classify(w, h)} {area(w, h)}"
'''
SHAPES_TEST = '''\
import unittest

from shapes import area, classify, describe, perimeter


class Shapes(unittest.TestCase):
    def test_area(self):
        self.assertEqual(area(2, 3), 6)

    def test_perimeter(self):
        self.assertEqual(perimeter(2, 3), 10)

    def test_square(self):
        self.assertEqual(classify(2, 2), "square")

    def test_wide(self):
        self.assertEqual(classify(3, 2), "wide")

    def test_tall(self):
        self.assertEqual(classify(2, 3), "tall")

    def test_describe(self):
        self.assertEqual(describe(2, 2), "square 4")
'''


def _fs(tmp_path: Path, files: dict) -> LocalFileSystem:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return LocalFileSystem(str(tmp_path))


def _tracers() -> list[str]:
    out = ["settrace"]
    if hasattr(sys, "monitoring"):
        out.append("sys.monitoring")
    try:
        import coverage  # noqa: F401
        out.append("coverage")
    except ImportError:
        pass
    return out


# --------------------------------------------------------------------------
# the score — pure
# --------------------------------------------------------------------------

def test_ochiai_and_its_baseline():
    assert faultloc.ochiai(1, 0, 1) == 1.0
    assert faultloc.ochiai(0, 3, 1) == 0.0
    assert faultloc.ochiai(1, 3, 1) == pytest.approx(0.5)
    # a line every test runs scores exactly the baseline: it says nothing
    assert faultloc.ochiai(2, 3, 2) == pytest.approx(faultloc.baseline(2, 3))


def test_a_line_every_test_runs_is_never_named():
    """The fault of omission: nothing above the baseline, said so."""
    tests = [{"id": "a", "outcome": "fail", "lines": {"m.py": [1, 2]}},
             {"id": "b", "outcome": "pass", "lines": {"m.py": [1, 2]}}]
    m = faultloc.from_result({"tests": tests}, lambda _p: "x = 1\ny = 2\n")
    assert not m.ok
    assert "MISSING" in m.why
    assert m.block() == ""
    assert faultloc.target_in(m, "m.py") is None


def test_only_the_file_with_the_best_lines_is_steered():
    tests = [{"id": "a", "outcome": "fail",
              "lines": {"geo.py": [3], "route.py": [7, 8]}},
             {"id": "b", "outcome": "pass", "lines": {"route.py": [7, 8]}},
             {"id": "c", "outcome": "pass", "lines": {"route.py": [7]}}]
    m = faultloc.from_result({"tests": tests}, lambda _p: "")
    assert m.ok and m.decisive and m.top.file == "geo.py"
    assert m.top_for("route.py") is not None      # shown in the block …
    assert faultloc.target_in(m, "geo.py").line == 3
    assert faultloc.target_in(m, "route.py") is None   # … never steered


def test_test_files_never_score():
    tests = [{"id": "a", "outcome": "fail",
              "lines": {"tests/test_m.py": [5], "m.py": [3]}},
             {"id": "b", "outcome": "pass", "lines": {"m.py": [1]}}]
    m = faultloc.from_result({"tests": tests}, lambda _p: "")
    assert m.ok and {r.file for r in m.regions} == {"m.py"}


TWO = ("class Inventory:\n    def remove(self, n):\n        x = n\n"
       "        return x\n\n    def low_stock(self, n):\n"
       "        return [n]\n")


def _tie(failing_id: str) -> faultloc.Measured:
    """remove and low_stock are each run by the failing test and by one
    passing test: Ochiai cannot tell them apart."""
    tests = [{"id": failing_id, "outcome": "fail",
              "lines": {"inv.py": [3, 4, 7]}},
             {"id": "t.T.test_remove", "outcome": "pass",
              "lines": {"inv.py": [3, 4]}},
             {"id": "t.T.test_low", "outcome": "pass",
              "lines": {"inv.py": [7]}},
             {"id": "t.T.test_none", "outcome": "pass", "lines": {}}]
    return faultloc.from_result({"tests": tests}, lambda _p: TWO)


def test_a_tie_at_the_top_is_shown_but_never_steers():
    m = _tie("t.T.test_report")
    assert m.ok and not m.decisive
    assert faultloc.target_in(m, "inv.py") is None
    assert "score the same" in m.block()
    assert "a tie" in m.sentence()


def test_a_tie_is_broken_by_the_failing_tests_own_name():
    m = _tie("t.T.test_low_stock_report")
    assert m.ok and m.decisive
    assert m.top.definition == "Inventory.low_stock"
    assert faultloc.target_in(m, "inv.py").line == 7
    assert "broken by the failing test's name" in m.sentence()


# --------------------------------------------------------------------------
# the measurement — real runs
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tracer", _tracers())
def test_a_planted_bug_in_one_branch_ranks_first(tmp_path, tracer):
    fs = _fs(tmp_path, {"shapes.py": SHAPES,
                        "tests/test_shapes.py": SHAPES_TEST})
    m = faultloc.measure(fs, SubprocessExec(), tracer=tracer)
    assert m.ok, m.why
    assert m.tracer == tracer
    assert (m.failed, m.passed) == (1, 5)
    top = m.top
    assert (top.file, top.definition) == ("shapes.py", "classify")
    assert top.lines == (15,)                  # `kind = "wide"` in else
    assert top.score == pytest.approx(1.0)
    assert "`shapes.py` 15 in `classify`" in m.block()
    assert "only the failing tests reach `shapes.py` 15" in m.sentence()
    # nothing in the project but the engine's own state was written
    assert sorted(p.relative_to(tmp_path).as_posix()
                  for p in tmp_path.rglob("*") if p.is_file()
                  and "__pycache__" not in p.parts) == [
        ".cc_state/cc_faultloc.py", ".cc_state/faultloc/result.json",
        "shapes.py", "tests/test_shapes.py"]


def test_every_test_failing_is_no_contrast(tmp_path):
    test = SHAPES_TEST.replace('"square")', '"round")') \
        .replace("area(2, 3), 6", "area(2, 3), 7") \
        .replace("perimeter(2, 3), 10", "perimeter(2, 3), 11") \
        .replace('classify(3, 2), "wide"', 'classify(3, 2), "flat"') \
        .replace('"square 4"', '"round 4"')
    fs = _fs(tmp_path, {"shapes.py": SHAPES, "tests/test_shapes.py": test})
    m = faultloc.measure(fs, SubprocessExec())
    assert not m.ok and m.why.startswith("no contrast: every test failed")
    assert m.failed == 6 and m.passed == 0


def test_no_tests_is_a_stated_absence(tmp_path):
    fs = _fs(tmp_path, {"shapes.py": SHAPES})
    m = faultloc.measure(fs, SubprocessExec())
    assert not m.ok
    assert m.why == "the project has no test files to measure with"
    assert "fault location: the project has no test files" in m.sentence()


def test_other_languages_are_a_stated_absence(tmp_path):
    m = faultloc.measure(_fs(tmp_path, {"a.rs": "fn main(){}"}),
                         SubprocessExec(), lang="rust")
    assert not m.ok and "for Python" in m.why


@pytest.mark.parametrize("tracer", _tracers())
def test_the_tracer_never_follows_frames_outside_the_project(tmp_path,
                                                              tracer):
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "extlib.py").write_text(
        "def double(x):\n    y = x * 2\n    return y\n")
    test = (f"import sys\nsys.path.insert(0, {str(outside)!r})\n"
            "import unittest\nfrom calc import twice\n\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_one(self):\n        self.assertEqual(twice(1), 2)\n"
            "    def test_two(self):\n        self.assertEqual(twice(2), 5)\n")
    fs = _fs(project, {
        "calc.py": "from extlib import double\n\n\ndef twice(x):\n"
                   "    if x > 1:\n        return double(x) + 0\n"
                   "    return double(x)\n",
        "tests/test_calc.py": test})
    m = faultloc.measure(fs, SubprocessExec(), tracer=tracer)
    assert m.ok, m.why
    data = json.loads((project / faultloc.OUT_REL).read_text())
    seen = {f for t in data["tests"] for f in t["lines"]}
    assert seen == {"calc.py"}                 # never extlib, never a test
    assert m.top.file == "calc.py" and m.top.lines == (6,)


def test_a_test_file_that_cannot_import_is_said(tmp_path):
    fs = _fs(tmp_path, {"shapes.py": SHAPES,
                        "tests/test_shapes.py": "import nosuchmodule_x\n"})
    m = faultloc.measure(fs, SubprocessExec())
    assert not m.ok and "could not be imported" in m.why


# --------------------------------------------------------------------------
# the loop: the measured definition, not the traceback's last frame
# --------------------------------------------------------------------------

FILLER = "".join(f"\n\ndef helper_{i}(x):\n    return x + {i}\n"
                 for i in range(20))
GEOMETRY = ('"""Shapes."""\n\n\ndef centroid(points):\n'
            '    sx = sum(p[0] for p in points)\n'
            '    sy = sum(p[1] for p in points)\n'
            '    if len(points) > 3:\n'
            '        return (sx / 3, sy / 3)\n'
            '    return (sx / len(points), sy / len(points))\n\n\n'
            'def describe(points):\n'
            '    cx, cy = centroid(points)\n'
            '    if cx > 10 or cy > 10:\n'
            '        raise ValueError(f"centroid {cx},{cy} is off the map")\n'
            '    return f"{cx:.1f},{cy:.1f}"\n' + FILLER)
GEOMETRY_TEST = '''\
import unittest

from geometry import centroid, describe


class T(unittest.TestCase):
    def test_triangle(self):
        self.assertEqual(centroid([(0, 0), (3, 0), (0, 3)]), (1, 1))

    def test_square(self):
        self.assertEqual(centroid([(0, 0), (4, 0), (4, 4), (0, 4)]), (2, 2))

    def test_describe(self):
        self.assertEqual(describe([(0, 0), (3, 0), (0, 3)]), "1.0,1.0")
'''
CENTROID_FIX = ("```python\ndef centroid(points):\n"
                "    sx = sum(p[0] for p in points)\n"
                "    sy = sum(p[1] for p in points)\n"
                "    return (sx / len(points), sy / len(points))\n```")
#: the error as the caller noticed it: in `describe`, line 15
NOTICED = (Diagnostic(file="geometry.py", line=15, severity="error",
                      message="ValueError: centroid 2.6666666666666665,"
                              "2.6666666666666665 is off the map"),)


def _geometry(tmp_path: Path) -> None:
    (tmp_path / "geometry.py").write_text(GEOMETRY)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_geometry.py").write_text(GEOMETRY_TEST)


def _user(host, call):
    return [m.content for m in host.llm.prompts[call] if m.role == "user"][0]


def _geo_task():
    return Task(id="t1", path="geometry.py", purpose="shapes",
                test_path="tests/test_geometry.py", lang="python")


def test_the_narrowed_edit_works_on_the_measured_definition(tmp_path):
    _geometry(tmp_path)
    host = _host(tmp_path, [CENTROID_FIX])
    loop = _loop(host, attempts=1, fault_locate=True, capture_values=False)
    loop.journal = Journal(host.fs, "t")
    out = loop.run_task(_geo_task(), request="the map crashes",
                        seed=NOTICED)
    tail = _user(host, 0)
    assert "The error is in `centroid`, `describe`" in tail
    assert "[WHERE ONLY THE FAILING TESTS GO — measured]" in tail
    assert "`geometry.py` 8 in `centroid`" in tail
    assert out.ok, out.stopped_because
    ev = [e for e in loop.journal.events() if e.get("event") == "faultloc"]
    assert ev and ev[0]["data"]["steers"] == {"definition": "centroid",
                                              "line": 8}
    assert ev[0]["data"]["failed"] == 1 and ev[0]["data"]["passed"] == 2
    assert "seconds" in ev[0]["data"] and ev[0]["data"]["runs"] == 1
    log = (tmp_path / "BUILD_LOG.txt")
    assert not log.exists() or "fault location" in log.read_text()


def test_switched_off_the_traceback_decides_as_before(tmp_path):
    _geometry(tmp_path)
    host = _host(tmp_path, [CENTROID_FIX])
    loop = _loop(host, attempts=1, capture_values=False)
    loop.journal = Journal(host.fs, "t")
    loop.run_task(_geo_task(), request="the map crashes", seed=NOTICED)
    tail = _user(host, 0)
    assert "The error is in `describe`." in tail
    assert "measured" not in tail
    assert not [e for e in loop.journal.events()
                if e.get("event") == "faultloc"]
    assert not (tmp_path / faultloc.SCRIPT_REL).exists()


def test_a_measurement_of_changed_code_does_not_steer(tmp_path):
    _geometry(tmp_path)
    host = _host(tmp_path, [])
    loop = _loop(host, fault_locate=True)
    task = _geo_task()
    loop._repair_evidence(task, against_test=True)
    assert loop._steered(task, NOTICED)[0].tool == "faultloc"
    (tmp_path / "geometry.py").write_text(GEOMETRY.replace("sx / 3", "sx/3"))
    assert loop._steered(task, NOTICED) == NOTICED
    assert loop._measured_block(task) == ""


# --------------------------------------------------------------------------
# Debug & Repair: the callee a traceback never reached
# --------------------------------------------------------------------------

GEO = '''\
import math


def bearing_between(a, b):
    """Compass bearing from a to b in degrees, always in [0, 360)."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    angle = math.degrees(math.atan2(dx, dy))
    if angle < 0:
        angle + 360
    return angle
'''
GEO_FIXED = GEO.replace("        angle + 360", "        angle += 360")
ROUTE = '''\
from geo import bearing_between

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def heading_name(bearing):
    if not 0 <= bearing < 360:
        raise ValueError(f"bearing {bearing} is outside [0, 360)")
    return COMPASS[int((bearing + 22.5) // 45) % 8]


def leg(a, b):
    return heading_name(bearing_between(a, b))
'''
MAIN = "from route import leg\n\nprint(leg((4, 5), (0, 5)))\n"
GEO_TEST = '''\
import unittest

from geo import bearing_between


class Bearing(unittest.TestCase):
    def test_north(self):
        self.assertAlmostEqual(bearing_between((0, 0), (0, 1)), 0.0)

    def test_east(self):
        self.assertAlmostEqual(bearing_between((0, 0), (1, 0)), 90.0)

    def test_west(self):
        self.assertAlmostEqual(bearing_between((0, 0), (-1, 0)), 270.0)
'''


def _route_project(root: Path, extra: dict | None = None) -> None:
    files = {"geo.py": GEO, "route.py": ROUTE, "main.py": MAIN,
             "tests/test_geo.py": GEO_TEST, **(extra or {})}
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _debug_session(root: Path, replies: list[str], **cfg):
    host = Host(llm=ScriptedLLM(replies, supports_tools=False),
                fs=LocalFileSystem(str(root)), exec=SubprocessExec(),
                storage=MemoryStorage(str(root / ".state")),
                events=RecordingEvents(), approval=AutoApprove())
    return Session(host, config=SessionConfig(
        attempts=1, review_after_build=False, capture_values=False,
        **cfg)), host


def _route_traceback(root: Path) -> str:
    return (f'Traceback (most recent call last):\n'
            f'  File "{root / "main.py"}", line 3, in <module>\n'
            f'    print(leg((4, 5), (0, 5)))\n'
            f'  File "{root / "route.py"}", line 13, in leg\n'
            f'    return heading_name(bearing_between(a, b))\n'
            f'  File "{root / "route.py"}", line 8, in heading_name\n'
            f'    raise ValueError(f"bearing {{bearing}} is outside '
            f'[0, 360)")\n'
            f'ValueError: bearing -90.0 is outside [0, 360)\n')


def test_debug_repairs_the_measured_callee_first(tmp_path):
    _route_project(tmp_path)
    session, host = _debug_session(tmp_path, [f"```python\n{GEO_FIXED}```"],
                                   fault_locate=True)
    result = session.debug(dr.DebugReport(
        error_text=_route_traceback(tmp_path),
        command=f'"{sys.executable}" main.py', run_timeout=30))
    assert result.state == "fixed", (result.verdict, result.last_output)
    rnd = result.rounds[0]
    assert rnd.targets[0] == "geo.py"
    assert rnd.how.startswith("measured: only the failing tests reach "
                              "`geo.py` 10 in `bearing_between`")
    assert "which route.py uses" in rnd.how
    assert (tmp_path / "geo.py").read_text() == GEO_FIXED
    # the command ran clean after the callee alone: the caller untouched
    assert list(result.diffs) == ["geo.py"]
    assert (tmp_path / "route.py").read_text() == ROUTE
    assert len(host.llm.prompts) == 1
    log = (tmp_path / "BUILD_LOG.txt").read_text()
    assert "fault location: only the failing tests reach" in log
    assert "route.py: not repaired — the command already runs" in log


def test_debug_switched_off_targets_the_traceback_as_before(tmp_path):
    _route_project(tmp_path)
    session, _host_ = _debug_session(tmp_path, ["```python\nx = 1\n```"] * 3,
                                     fault_locate=False)
    result = session.debug(dr.DebugReport(
        error_text=_route_traceback(tmp_path)))
    assert "geo.py" not in result.rounds[0].targets
    assert result.rounds[0].how.startswith("the error names")


def test_an_unrelated_failing_test_never_redirects_the_repair(tmp_path):
    """A stale failure in a module the error's files never use stays out."""
    _route_project(tmp_path, {
        "tests/test_geo.py": GEO_TEST.replace("270.0", "-90.0"),
        "stats.py": "def mean(xs):\n    if not xs:\n        return 1\n"
                    "    return sum(xs) / len(xs)\n",
        "tests/test_stats.py": "import unittest\nfrom stats import mean\n\n\n"
                               "class S(unittest.TestCase):\n"
                               "    def test_mean(self):\n"
                               "        self.assertEqual(mean([2, 4]), 3)\n"
                               "    def test_empty(self):\n"
                               "        self.assertEqual(mean([]), 0)\n"})
    session, _host_ = _debug_session(tmp_path, ["```python\nx = 1\n```"] * 3,
                                     fault_locate=True)
    m = faultloc.measure(session.host.fs, session.host.exec)
    assert m.ok and m.top.file == "stats.py"
    path, _why = dr._measured_file(session, m, ["main.py", "route.py"],
                                   ["route.py", "main.py"])
    assert path == ""
