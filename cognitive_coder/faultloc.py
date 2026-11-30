# SPDX-License-Identifier: Apache-2.0
"""Measured fault location: which lines only the FAILING tests reach.

WHY THIS EXISTS, 2026-11-29 (docs/NEXT_PLAN_20261129.md §2)
-----------------------------------------------------------
A repair is told the error, the values at the failure (testrun.py), the
real signatures (enrich.py) and the file. It was never told *which lines
only the failing tests run* — and that is measured, not guessed. A
traceback ends where the fault was NOTICED: `heading_name` raising
"bearing -90.0 is outside [0, 360)" names the caller, while the bug is the
callee that returned -90. The tests that fail run a line the passing tests
never do; that line is where to look first.

HOW
---
The project's tests are run ONCE, by a small stdlib-only script this module
writes beside the engine's other state (`.cc_state/cc_faultloc.py`), which
runs every test on its own under a line tracer restricted to the project's
own source files and writes what each test ran to
`.cc_state/faultloc/result.json`. Each line is then scored with Ochiai:

    failed(line) / sqrt(total_failed × (failed(line) + passed(line)))

A line every test runs scores sqrt(F / (F + P)) — the BASELINE. Only a line
above the baseline says something the error did not: the failing tests
reach it more than the passing ones do. Lines are grouped by the definition
that holds them, and the best groups become a prompt block and — in the
loop — the definition a narrowed edit, a FIM hole or a canvas works on.

THE TRACER, in order: `coverage.py` when the project's interpreter has it
(fastest); `sys.monitoring` on Python 3.12+ (each line reported once per
test, then switched off until the next); `sys.settrace` otherwise (slowest).
A frame outside the project is never followed — the tracer returns at the
call. Which one ran, and how long it took, is in the result and the log.

HONEST LIMITS, said in the result's sentence rather than guessed around:

* it needs at least one failing AND one passing test — "no contrast"
  otherwise;
* a failing test that never reached the project's code (it failed in the
  test itself, or at import) has nothing to rank;
* a fault of OMISSION (code that was never written) has no line: when no
  line scores above the baseline the result says so instead of naming an
  innocent line;
* Python only. Another language is a stated absence.

Deterministic, no model, nothing in the project changed but the engine's
own state folder. The core stays stdlib-only: `coverage` is imported by
the SCRIPT, in the project's interpreter, only when it is there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import Any

from . import langs, runner, symedit

#: Where the script and its result live: beside the engine's other state,
#: through the FileSystemPort, never under a user profile.
SCRIPT_REL = ".cc_state/cc_faultloc.py"
OUT_REL = ".cc_state/faultloc/result.json"
#: The groups a prompt block names, at most.
TOP_REGIONS = 3
#: The block's length cap, in characters (it is one band among several;
#: the loop's context fitting may still drop it whole).
BLOCK_CHARS = 1200
#: Test files measured at most, and the script's own time budget.
MAX_TEST_FILES = 30
DEFAULT_TIMEOUT_S = 60.0
#: Folders whose files are never the project's own code.
_SKIP_DIRS = (".cc_", ".git", "__pycache__", ".venv", "venv", "env",
              "node_modules", "site-packages", ".mypy_cache",
              ".pytest_cache", "build", "dist", ".idea", ".vscode")


# --------------------------------------------------------------------------
# the script — runs in the PROJECT's interpreter
# --------------------------------------------------------------------------

#: Python 3.8+ stdlib only (coverage is optional and imported inside a
#: try). Keep it that way: an import it cannot satisfy would fail every
#: measurement in every project.
SCRIPT = r'''# written by Cognitive Coder (cognitive_coder/faultloc.py) — not yours
# to edit; it is rewritten whenever the engine's copy changes.
#
#   trace OUT FILE...        run every test of the files on its own under a
#                            line tracer; write what each ran to OUT (JSON)
#   run FILE [NAME...]       run the tests of FILE (only NAME... if given)
#                            and print unittest's usual report
import importlib
import io
import json
import os
import sys
import time
import types
import unittest

ROOT_REAL = os.path.abspath(os.getcwd())
CASEFOLD = os.name == "nt"


def _norm(path):
    try:
        out = os.path.abspath(path).replace("\\", "/")
    except Exception:
        out = str(path).replace("\\", "/")
    return out.lower() if CASEFOLD else out


ROOT = _norm(ROOT_REAL)
HERE = _norm(__file__)
SKIP = ("/site-packages/", "/dist-packages/", "/.venv/", "/venv/",
        "/.cc_state/", "/.cc_snapshots/", "/__pycache__/", "/node_modules/")
_KEEP = {}


def _rel(filename):
    """The project-relative path, in the file's own letter case (Windows
    compares without case; the engine reads the name back as written)."""
    try:
        raw = os.path.abspath(filename).replace("\\", "/")
    except Exception:
        raw = str(filename).replace("\\", "/")
    f = raw.lower() if CASEFOLD else raw
    if not f.startswith(ROOT + "/"):
        return ""
    return raw[len(ROOT) + 1:]


def _is_test(rel):
    parts = rel.split("/")
    name = parts[-1]
    stem = name[:-3] if name.endswith(".py") else name
    return (stem.startswith("test_") or stem.endswith("_test")
            or stem == "conftest"
            or any(p in ("test", "tests") for p in parts[:-1]))


def _keep(filename):
    """A source file of THIS project: not a test, not a library, not ours."""
    got = _KEEP.get(filename)
    if got is None:
        got = False
        if filename and not filename.startswith("<"):
            rel = _rel(filename)
            low = rel.lower() if CASEFOLD else rel
            got = bool(rel) and _norm(filename) != HERE and not any(
                s in "/" + low for s in SKIP) and not _is_test(low)
        _KEEP[filename] = got
    return got


class _Settrace(object):
    name = "settrace"

    def start(self):
        self.hits = hits = set()
        keep = _keep

        def local(frame, event, arg):
            if event == "line":
                hits.add((frame.f_code.co_filename, frame.f_lineno))
            return local

        def glob(frame, event, arg):
            # a frame outside the project is never followed
            if keep(frame.f_code.co_filename):
                return local
            return None
        self.glob = glob
        sys.settrace(glob)

    def stop(self):
        sys.settrace(None)
        return self.hits


class _Monitoring(object):
    name = "sys.monitoring"

    def __init__(self):
        m = sys.monitoring
        self.m = m
        self.tid = None
        for tid in (m.COVERAGE_ID, 4, 5):
            if m.get_tool(tid) is None:
                m.use_tool_id(tid, "cc_faultloc")
                self.tid = tid
                break
        if self.tid is None:
            raise RuntimeError("no free sys.monitoring tool id")
        self.hits = set()
        m.register_callback(self.tid, m.events.LINE, self._line)

    def _line(self, code, line):
        if _keep(code.co_filename):
            self.hits.add((code.co_filename, line))
        # once per line per test: switched off until restart_events()
        return self.m.DISABLE

    def start(self):
        self.hits = set()
        self.m.restart_events()
        self.m.set_events(self.tid, self.m.events.LINE)

    def stop(self):
        self.m.set_events(self.tid, 0)
        return self.hits


class _Coverage(object):
    name = "coverage"

    def __init__(self):
        import coverage
        self.cov = coverage.Coverage(
            data_file=None, config_file=False,
            include=[os.path.join(ROOT_REAL, "*")])

    def start(self):
        self.cov.erase()
        self.cov.start()

    def stop(self):
        self.cov.stop()
        data = self.cov.get_data()
        hits = set()
        for f in data.measured_files():
            if _keep(f):
                for line in data.lines(f) or ():
                    hits.add((f, line))
        return hits


def _tracer(wanted):
    notes = []
    order = [wanted] if wanted else ["coverage", "sys.monitoring",
                                     "settrace"]
    for name in order:
        try:
            if name == "coverage":
                return _Coverage(), notes
            if name == "sys.monitoring":
                if not hasattr(sys, "monitoring"):
                    notes.append("sys.monitoring needs Python 3.12+")
                    continue
                return _Monitoring(), notes
            if name == "settrace":
                return _Settrace(), notes
        except Exception as exc:
            notes.append("%s: %s" % (name, exc))
    return _Settrace(), notes


def _load(rel):
    """The test module at project-relative REL, imported."""
    dotted = rel[:-3].replace("/", ".") if rel.endswith(".py") else rel
    try:
        return importlib.import_module(dotted)
    except Exception as first:
        folder = os.path.dirname(os.path.join(ROOT_REAL, rel))
        stem = os.path.basename(rel)[:-3]
        if stem == dotted:
            raise
        if folder not in sys.path:
            sys.path.insert(1, folder)
        try:
            return importlib.import_module(stem)
        except Exception:
            raise first


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            for inner in _flatten(item):
                yield inner
        else:
            yield item


def _collect(mod, notes):
    """[(id, test)]: unittest's own, then bare `test_*` functions that take
    no arguments (a pytest-style test without fixtures)."""
    out = []
    for t in _flatten(unittest.defaultTestLoader.loadTestsFromModule(mod)):
        if type(t).__name__ == "_FailedTest":
            notes.append("%s: %s" % (mod.__name__, t.id()))
            continue
        out.append((t.id(), t))
    for name in sorted(vars(mod)):
        obj = getattr(mod, name)
        if not (name.startswith("test") and isinstance(obj, types.FunctionType)
                and getattr(obj, "__module__", "") == mod.__name__):
            continue
        code = obj.__code__
        required = code.co_argcount - len(obj.__defaults__ or ())
        if required:
            notes.append("%s.%s needs fixtures, not run" % (mod.__name__, name))
            continue
        tid = "%s.%s" % (mod.__name__, name)
        out.append((tid, unittest.FunctionTestCase(obj, description=tid)))
    return out


def _outcome(result):
    if result.errors:
        return "error", result.errors[0][1]
    if result.failures:
        return "fail", result.failures[0][1]
    if getattr(result, "unexpectedSuccesses", None):
        return "fail", "unexpected success"
    if result.skipped:
        return "skip", ""
    return "pass", ""


def _last_line(text):
    """The exception line (the last that names an error), else the last
    line: hypothesis and subTest print more AFTER the error."""
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    for l in reversed(lines):
        head = l.split(":", 1)[0].strip()
        if head and not l.startswith(" ") and head.replace(".", "").replace(
                "_", "").isalnum() and head.endswith(("Error", "Exception",
                                                      "Failure", "Exit")):
            return l[:300]
    return lines[-1][:200] if lines else ""


def trace(out, files):
    budget = float(os.environ.get("CC_FAULTLOC_BUDGET") or 50)
    wanted = os.environ.get("CC_FAULTLOC_TRACER") or ""
    t0 = time.time()
    tracer, notes = _tracer(wanted)
    rows, load_errors, skipped = [], [], []
    cut = False
    for rel in files:
        try:
            mod = _load(rel)
        except BaseException as exc:
            load_errors.append({"file": rel, "error": "%s: %s" % (
                type(exc).__name__, str(exc)[:200])})
            continue
        for tid, test in _collect(mod, skipped):
            if time.time() - t0 > budget:
                cut = True
                break
            result = unittest.TestResult()
            sink = io.StringIO()
            saved = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = sink
            started = time.time()
            tracer.start()
            try:
                unittest.TestSuite([test]).run(result)
            except BaseException as exc:
                result.errors.append((test, "%s: %s" % (type(exc).__name__,
                                                        exc)))
            finally:
                hits = tracer.stop()
                sys.stdout, sys.stderr = saved
            kind, text = _outcome(result)
            lines = {}
            for filename, line in hits:
                lines.setdefault(_rel(filename), set()).add(line)
            rows.append({"id": tid, "file": rel, "outcome": kind,
                         "message": _last_line(text),
                         "seconds": round(time.time() - started, 4),
                         "lines": dict((k, sorted(v))
                                       for k, v in sorted(lines.items()))})
        if cut:
            break
    data = {"tracer": tracer.name, "notes": notes + skipped,
            "python": "%d.%d.%d" % sys.version_info[:3],
            "load_errors": load_errors, "tests": rows, "cut": cut,
            "seconds": round(time.time() - t0, 3)}
    target = os.path.join(ROOT_REAL, out)
    folder = os.path.dirname(target)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return 0


def run(rel, names):
    try:
        mod = _load(rel)
    except BaseException as exc:
        sys.stdout.write("ERROR: cannot import %s\n%s: %s\n" % (
            rel, type(exc).__name__, exc))
        return 2
    notes = []
    tests = _collect(mod, notes)
    if names:
        tests = [(tid, t) for tid, t in tests
                 if tid.rsplit(".", 1)[-1] in names or tid in names]
    if not tests:
        sys.stdout.write("NO TESTS RAN\n")
        return 5
    suite = unittest.TestSuite([t for _tid, t in tests])
    res = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path
                   if os.path.abspath(p or ".") != here]
    sys.path.insert(0, ROOT_REAL)
    if len(sys.argv) >= 3 and sys.argv[1] == "trace":
        sys.exit(trace(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(run(sys.argv[2], sys.argv[3:]))
    sys.stderr.write("usage: cc_faultloc.py trace OUT FILE... | "
                     "run FILE [NAME...]\n")
    sys.exit(2)
'''

_SCRIPT_SHA = hashlib.sha256(SCRIPT.encode("utf-8")).hexdigest()[:12]


def ensure_script(fs: Any) -> str:
    """Write the script into the project's state folder when it is missing
    or stale; its project-relative path, or "" when it cannot be written."""
    try:
        if fs.exists(SCRIPT_REL):
            text = (fs.read(SCRIPT_REL) or "").replace("\r\n", "\n")
            if hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] \
                    == _SCRIPT_SHA:
                return SCRIPT_REL
        fs.write(SCRIPT_REL, SCRIPT)
        return SCRIPT_REL
    except Exception:                                    # noqa: BLE001
        return ""


def join(root: str, rel: str) -> str:
    """String-level join, like runner's: `root` came from a port."""
    if not root:
        return rel
    sep = "\\" if ("\\" in root and "/" not in root) else "/"
    return root.rstrip("/\\") + sep + rel.replace("/", sep)


def interpreter(ex: Any) -> str:
    """The project's Python, as the runner would choose it; "" if none."""
    lang = langs.get("python")
    if lang is None:
        return ""
    try:
        return lang.which_run(ex) or ""
    except Exception:                                    # noqa: BLE001
        return ""


# --------------------------------------------------------------------------
# what the engine reads back — pure
# --------------------------------------------------------------------------

def ochiai(failed: int, passed: int, total_failed: int) -> float:
    """Ochiai's suspiciousness of one line. 0 when it means nothing."""
    if failed <= 0 or total_failed <= 0:
        return 0.0
    return failed / math.sqrt(total_failed * (failed + passed))


def baseline(total_failed: int, total_passed: int) -> float:
    """The score of a line EVERY test runs: what tells nothing."""
    if total_failed <= 0:
        return 0.0
    return math.sqrt(total_failed / (total_failed + total_passed))


@dataclass(frozen=True)
class LineScore:
    file: str
    line: int
    score: float
    failed: int
    passed: int


@dataclass(frozen=True)
class Region:
    """The suspicious lines of one definition."""
    file: str
    definition: str          # "" at module level
    lines: tuple[int, ...]   # the lines at this region's best score
    score: float
    failed: int
    passed: int

    @property
    def first(self) -> int:
        return self.lines[0] if self.lines else 0

    def where(self) -> str:
        """`geo.py` 14–15 in `bearing_between`."""
        spans = _spans(self.lines)
        inside = (f" in `{symedit.shown_name(self.definition)}`"
                  if self.definition else " at module level")
        return f"`{self.file}` {spans}{inside}"

    def as_dict(self) -> dict:
        return {"file": self.file, "definition": self.definition,
                "lines": list(self.lines), "score": round(self.score, 3),
                "failed": self.failed, "passed": self.passed}


def _spans(lines: Sequence[int]) -> str:
    """1, 2, 3, 7 → "1–3, 7"."""
    out: list[str] = []
    run: list[int] = []
    for n in sorted(set(lines)):
        if run and n == run[-1] + 1:
            run.append(n)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1
                       else f"{run[0]}–{run[-1]}")
        run = [n]
    if run:
        out.append(str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}")
    return ", ".join(out)


@dataclass
class Measured:
    """One measurement. `ok` False carries the sentence saying why not."""
    ok: bool
    why: str = ""
    regions: tuple[Region, ...] = ()
    failed: int = 0
    passed: int = 0
    tracer: str = ""
    seconds: float = 0.0
    runs: int = 0
    baseline: float = 0.0
    tests_failing: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    load_errors: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    cut: bool = False
    #: The best region stands alone: its score beats the next one's, or
    #: the failing test's own name picks it out of a tie. Only a decisive
    #: measurement chooses an edit target; a tie is shown, never steered.
    decisive: bool = False
    #: How a tie at the top was broken ("" when there was none).
    tie_break: str = ""
    #: Every test the run reached, as (file, id, outcome, message) —
    #: outcome pass | fail | error | skip. The acceptance ledger reads a
    #: requirement's own test from here instead of running it again.
    outcomes: tuple[tuple[str, str, str, str], ...] = ()

    def top_for(self, path: str) -> Region | None:
        """The best region in ``path``, or None."""
        want = _key(path)
        for r in self.regions:
            if _key(r.file) == want:
                return r
        return None

    @property
    def top(self) -> Region | None:
        return self.regions[0] if self.regions else None

    def sentence(self) -> str:
        """One line for BUILD_LOG.txt and the journal."""
        cost = (f"{self.runs} run, {self.seconds:.1f} s"
                + (f", {self.tracer}" if self.tracer else ""))
        if not self.ok:
            return f"fault location: {self.why} ({cost})"
        top = self.regions[0]
        if not self.decisive:
            tied = ", ".join(r.where() for r in self.regions[:TOP_REGIONS])
            return (f"fault location: a tie — the failing tests reach {tied} "
                    f"equally; shown to the repair, not used to choose its "
                    f"target ({cost})")
        return (f"fault location: only the failing tests reach "
                f"{top.where()} — {self.failed} failing, {self.passed} "
                f"passing test(s)"
                + (f"; {self.tie_break}" if self.tie_break else "")
                + f" ({cost})")

    def block(self, limit: int = BLOCK_CHARS) -> str:
        """The prompt band, or "" when there is nothing measured to say."""
        if not self.ok or not self.regions:
            return ""
        head = (f"Each test was run on its own and the lines it ran were "
                f"recorded ({self.failed} failing, {self.passed} passing). "
                f"These lines are run by the failing tests and by few or "
                f"none of the passing ones — "
                + ("the fault is most likely in the first, which may not be "
                   "where the error was reported:" if self.decisive else
                   "they score the same, so the fault is in one of them, or "
                   "near them:"))
        rows = []
        for r in self.regions[:TOP_REGIONS]:
            rows.append(f"- {r.where()} (run by {r.failed} failing and "
                        f"{r.passed} passing test(s))")
        text = head + "\n" + "\n".join(rows)
        if self.tests_failing:
            text += ("\nFailing: " + ", ".join(self.tests_failing[:4])
                     + (" …" if len(self.tests_failing) > 4 else ""))
        return text[:limit]

    def summary(self) -> dict:
        return {"ok": self.ok, "why": self.why, "tracer": self.tracer,
                "seconds": round(self.seconds, 3), "runs": self.runs,
                "failed": self.failed, "passed": self.passed,
                "baseline": round(self.baseline, 3),
                "regions": [r.as_dict() for r in self.regions[:5]],
                "decisive": self.decisive, "tie_break": self.tie_break,
                "failing": list(self.tests_failing[:8]),
                "files": list(self.files), "cut": self.cut,
                "notes": list(self.notes[:6]),
                "load_errors": list(self.load_errors[:4])}


def _key(path: str) -> str:
    return str(path or "").replace("\\", "/").lstrip("./").lower()


def score_lines(tests: Sequence[Mapping[str, Any]],
                is_source: Callable[[str], bool] | None = None
                ) -> tuple[list[LineScore], int, int]:
    """(every line's score, failing tests, passing tests). Skipped tests
    count for neither side; test files never score."""
    is_source = is_source or (lambda p: not runner.is_test_path(p))
    hits_f: dict[tuple[str, int], int] = {}
    hits_p: dict[tuple[str, int], int] = {}
    nf = npass = 0
    for t in tests:
        kind = str(t.get("outcome", ""))
        if kind not in ("pass", "fail", "error"):
            continue
        failing = kind != "pass"
        if failing:
            nf += 1
        else:
            npass += 1
        bucket = hits_f if failing else hits_p
        for path, lines in (t.get("lines") or {}).items():
            if not path or not is_source(path):
                continue
            for n in lines or ():
                k = (str(path), int(n))
                bucket[k] = bucket.get(k, 0) + 1
    out = []
    for k in set(hits_f) | set(hits_p):
        f, p = hits_f.get(k, 0), hits_p.get(k, 0)
        out.append(LineScore(k[0], k[1], ochiai(f, p, nf), f, p))
    out.sort(key=lambda s: (-s.score, s.passed, s.file, s.line))
    return out, nf, npass


def regions(scores: Sequence[LineScore], above: float,
            read: Callable[[str], str]) -> list[Region]:
    """Lines scoring above ``above`` grouped by the definition holding
    them, best first."""
    indexes: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[LineScore]] = {}
    for s in scores:
        if s.score <= above + 1e-9:
            continue
        if s.file not in indexes:
            try:
                indexes[s.file] = symedit.index(read(s.file) or "")
            except Exception:                            # noqa: BLE001
                indexes[s.file] = None
        idx = indexes[s.file]
        name = symedit.enclosing(idx, s.line) if idx is not None else ""
        groups.setdefault((s.file, name), []).append(s)
    out = []
    for (path, name), rows in groups.items():
        best = max(r.score for r in rows)
        at_best = [r for r in rows if r.score >= best - 1e-9]
        out.append(Region(path, name, tuple(sorted(r.line for r in at_best)),
                          best, max(r.failed for r in at_best),
                          min(r.passed for r in at_best)))
    out.sort(key=lambda r: (-r.score, r.passed, -r.failed, r.file, r.first))
    return out


def from_result(data: Mapping[str, Any], read: Callable[[str], str], *,
                seconds: float = 0.0, files: Sequence[str] = ()
                ) -> Measured:
    """The script's JSON as a Measured, with every honest limit applied."""
    tests = list(data.get("tests") or ())
    tracer = str(data.get("tracer", ""))
    notes = tuple(str(n) for n in data.get("notes") or ())
    loads = tuple(f"{e.get('file')}: {e.get('error')}"
                  for e in data.get("load_errors") or ()
                  if isinstance(e, Mapping))
    outcomes = tuple((str(t.get("file", "")), str(t.get("id", "")),
                      str(t.get("outcome", "")), str(t.get("message", "")))
                     for t in tests if isinstance(t, Mapping))
    common = {"tracer": tracer, "seconds": seconds, "runs": 1,
              "notes": notes, "load_errors": loads, "files": tuple(files),
              "cut": bool(data.get("cut")), "outcomes": outcomes}
    scores, nf, npass = score_lines(tests)
    failing = tuple(str(t.get("id", "")) for t in tests
                    if t.get("outcome") in ("fail", "error"))
    common.update(failed=nf, passed=npass, tests_failing=failing)
    if nf + npass == 0:
        why = "no test ran"
        if loads:
            why += f" — a test file could not be imported ({loads[0]})"
        return Measured(False, why, **common)
    if nf == 0:
        return Measured(False, "no contrast: every test passed, so there is "
                               "nothing failing to locate", **common)
    if npass == 0:
        return Measured(False, "no contrast: every test failed, so no line "
                               "is reached by failing tests more than by "
                               "passing ones", **common)
    if not any(s.failed for s in scores):
        return Measured(False, "the failing tests never reached the "
                               "project's own code (they failed in the "
                               "test itself, or before it ran)", **common)
    base = baseline(nf, npass)
    found = regions(scores, base, read)
    if not found:
        return Measured(False, "the failing tests run no line that the "
                               "passing tests do not run as often — the "
                               "fault may be code that is MISSING, which "
                               "has no line to rank", baseline=base,
                        **common)
    found, decisive, how = _decide(found, failing)
    return Measured(True, "", tuple(found), baseline=base, decisive=decisive,
                    tie_break=how, **common)


def _decide(found: list[Region], failing: Sequence[str]
            ) -> tuple[list[Region], bool, str]:
    """(the regions, best first; is the best one decisive; how a tie was
    broken). A tie at the top is broken only by the failing tests' own
    names: `test_low_stock_report` names `low_stock` and not `remove`."""
    if len(found) < 2 or found[0].score > found[1].score + 1e-9:
        return found, True, ""
    top = [r for r in found if r.score >= found[0].score - 1e-9]
    words = " ".join(t.rsplit(".", 1)[-1].lower() for t in failing)

    def named(r: Region) -> bool:
        leaf = r.definition.split(".")[-1].split("@")[0].lower().strip("_")
        return bool(leaf) and len(leaf) >= 3 and leaf in words
    hits = [r for r in top if named(r)]
    if len(hits) == 1:
        rest = [r for r in found if r is not hits[0]]
        return ([hits[0], *rest], True,
                f"a tie, broken by the failing test's name, which names "
                f"`{hits[0].definition}`")
    return found, False, ""


# --------------------------------------------------------------------------
# the measurement — one run of the script
# --------------------------------------------------------------------------

def test_files(fs: Any, prefer: Sequence[str] = ()) -> list[str]:
    """The project's Python test files: ``prefer`` (when they exist) first,
    then every other, capped at `MAX_TEST_FILES`."""
    out: list[str] = []
    for p in prefer:
        rel = str(p or "").replace("\\", "/")
        try:
            if rel and rel.endswith(".py") and fs.exists(rel) \
                    and rel not in out:
                out.append(rel)
        except Exception:                                # noqa: BLE001
            continue
    try:
        every = fs.list("*")
    except Exception:                                    # noqa: BLE001
        every = []
    for raw in sorted(every):
        rel = str(raw).replace("\\", "/")
        parts = rel.split("/")
        if any(p.startswith(_SKIP_DIRS) for p in parts[:-1]):
            continue
        if rel.endswith(".py") and runner.is_test_path(rel) \
                and parts[-1] not in ("__init__.py", "conftest.py") \
                and rel not in out:
            out.append(rel)
    return out[:MAX_TEST_FILES]


def measure(fs: Any, ex: Any, *, files: Sequence[str] | None = None,
            prefer: Sequence[str] = (), timeout: float = DEFAULT_TIMEOUT_S,
            tracer: str = "", lang: str = "python") -> Measured:
    """Run the project's tests once, each on its own, under the tracer;
    score the lines. Never raises: every failure is a Measured that says
    what it was."""
    t0 = time.monotonic()
    if lang != "python":
        return Measured(False, f"measured fault location is for Python; "
                               f"{lang} is not measured")
    chosen = list(files) if files is not None else test_files(fs, prefer)
    if not chosen:
        return Measured(False, "the project has no test files to measure "
                               "with")
    py = interpreter(ex)
    if not py:
        return Measured(False, "no Python interpreter was found to run the "
                               "tests with")
    script = ensure_script(fs)
    if not script:
        return Measured(False, "the measuring script could not be written "
                               "to the project's .cc_state folder")
    root = fs.root()
    budget = max(5.0, float(timeout or DEFAULT_TIMEOUT_S))
    try:
        env_add = {"CC_FAULTLOC_BUDGET": str(max(1.0, budget - 5.0))}
        if tracer:
            env_add["CC_FAULTLOC_TRACER"] = tracer
        try:
            if fs.exists(OUT_REL):
                fs.delete(OUT_REL)
        except Exception:                                # noqa: BLE001
            pass
        proc = ex.run([py, join(root, script), "trace", OUT_REL, *chosen],
                      cwd=root, timeout=budget,
                      env=child_env(root, env_add))
    except Exception as exc:                             # noqa: BLE001
        return Measured(False, f"the measuring run could not start: {exc}",
                        seconds=time.monotonic() - t0, files=tuple(chosen))
    seconds = time.monotonic() - t0
    try:
        data = json.loads(fs.read(OUT_REL))
    except Exception:                                    # noqa: BLE001
        tail = (getattr(proc, "output", "") or "").strip()[-300:]
        why = ("the measuring run timed out" if getattr(proc, "timed_out",
                                                         False)
               else "the measuring run wrote no result")
        return Measured(False, why + (f": {tail}" if tail else ""),
                        seconds=seconds, runs=1, files=tuple(chosen))
    if not isinstance(data, Mapping):
        return Measured(False, "the measuring run's result is not readable",
                        seconds=seconds, runs=1, files=tuple(chosen))

    def read(path: str) -> str:
        try:
            return fs.read(path)
        except Exception:                                # noqa: BLE001
            return ""
    return from_result(data, read, seconds=seconds, files=chosen)


def child_env(cwd: str, add: Mapping[str, str] | None = None) -> dict:
    """The child's environment: the runner's scrubbed one (no inherited
    tokens or proxies; TEMP inside the project; the project root on
    PYTHONPATH), plus ``add``."""
    out = runner.scrubbed_env(cwd, cwd)
    out.update(add or {})
    return out


@dataclass
class Target:
    """What the measurement says a repair of ONE file should work on."""
    path: str
    definition: str
    line: int
    region: Region | None = None
    why: str = ""
    extras: dict = field(default_factory=dict)


def target_in(measured: Measured | None, path: str) -> Target | None:
    """The measured definition when ``path`` holds the measurement's best
    region, or None — always None for a measurement that is not decisive,
    and for a file whose lines are not the best measured."""
    if measured is None or not measured.ok or not measured.decisive:
        return None
    region = measured.top
    # only the file holding the BEST lines is steered: a weaker region of
    # this file, while the measurement points at another, is not a target
    if region is None or not region.lines or _key(region.file) != _key(path):
        return None
    return Target(path, region.definition, region.first, region,
                  why=f"only the failing tests reach {region.where()}")
