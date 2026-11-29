# SPDX-License-Identifier: Apache-2.0
"""Shrink the failure: hand a small model 30 lines instead of 300.

WHY THIS EXISTS, 2026-11-29 (docs/NEXT_PLAN_20261129.md §3)
-----------------------------------------------------------
A repair against a test is shown the whole test file. A sixty-line file
with one failing assertion buried in setup the failure does not need is
sixty lines a small model reads before it reaches the line that matters.
Delta debugging (Zeller's `ddmin`) cuts it down with no model at all: drop
a part, run it, keep the cut if it still fails THE SAME WAY.

Three reductions, each keeping the SAME failure — the same error keys
(`debugrepair._error_keys`: the file and the message, never the line), so
a cut that turns an `AssertionError` into a `NameError` is refused:

1. **The test file** — the failing test(s), the fixtures and helpers they
   reach, and the imports; every other test goes. By AST, then one run.
   The imports nothing kept uses are tried out separately, one more run.
2. **The test body** — what runs after the statement the failure was
   raised in never ran, so it goes in one cut; then `ddmin` over the
   statements before it (halves, then quarters) when there are many, and
   one statement at a time at the end — keeping any cut that still fails
   the same way.
3. **The module** — a static slice: the definitions the shrunk test
   reaches stay whole, everything else is a header. A VIEW for the Triage
   item and the hard-case packet; the file on disk is never cut, and the
   repair prompt is not shown it (a whole-file repair shown a condensed
   file would be asked to return code it was never shown).

Every run happens in a scratch copy under `.cc_state/shrink/work/`, never
in the project. The copy is removed afterwards; the shrunk test is kept
beside it (`.cc_state/shrink/<test>.shrunk.txt`) so the journal's numbers
can be checked against it. Time-boxed — `DEFAULT_BUDGET_S` or
`DEFAULT_MAX_RUNS`, whichever comes first; out of time is the best so far,
said so.

A FLAKY test is not shrunk: the failure is run a second time with only the
failing test(s), and a different result (it passed, or failed differently)
leaves the file whole with the sentence saying why — a cut decided on a
coin toss would be a cut of nothing.

The tests are run by faultloc's script (`run` mode), the same loader as
the measurement: unittest's tests, and bare `test_*` functions that take
no fixtures. Python only.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import re
import time
from typing import Any

from . import debugrepair, faultloc, symedit

SCRATCH = ".cc_state/shrink/work"
KEEP_DIR = ".cc_state/shrink"
DEFAULT_BUDGET_S = 60.0
DEFAULT_MAX_RUNS = 40
#: A single run of the test file, at most.
RUN_TIMEOUT_S = 30.0
#: What the scratch copy takes from the project, at most.
MAX_COPY_FILES = 2000
MAX_COPY_BYTES = 50 * 1024 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
_SKIP_DIRS = faultloc._SKIP_DIRS

_FIXTURES = frozenset({
    "setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp",
    "asyncTearDown", "setUpModule", "tearDownModule", "setup_module",
    "teardown_module", "setup_function", "teardown_function",
    "setup_method", "teardown_method", "setup_class", "teardown_class"})

#: `FAIL: test_x (pkg.mod.Class.test_x)` / `ERROR: test_x (...)`.
_UNITTEST_HEAD = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.M)
#: pytest's `FAILED path::Class::test_x - reason`.
_PYTEST_HEAD = re.compile(r"^FAILED [^\s:]+(?:::\w+)*::(\w+)", re.M)


# --------------------------------------------------------------------------
# pure pieces
# --------------------------------------------------------------------------

def failing_names(output: str) -> list[str]:
    """The failing tests' function names, in the order a report names them."""
    out: list[str] = []
    for rx in (_UNITTEST_HEAD, _PYTEST_HEAD):
        for m in rx.finditer(output or ""):
            if m.group(1) not in out:
                out.append(m.group(1))
    return out


def _lines(text: str) -> list[str]:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n") \
        .splitlines(keepends=True)


def _span(node: ast.AST) -> tuple[int, int]:
    """1-based first and last line, decorators included."""
    first = min([node.lineno, *[d.lineno for d in
                                getattr(node, "decorator_list", ())]])
    return first, node.end_lineno or node.lineno


def _with_comments(lines: Sequence[str], start: int) -> int:
    """``start`` moved up over the comment lines directly above it."""
    while start > 1 and lines[start - 2].strip().startswith("#"):
        start -= 1
    return start


def _referenced(nodes: Sequence[ast.AST]) -> set[str]:
    """Every name and attribute name the nodes use."""
    out: set[str] = set()
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                out.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                out.add(sub.attr)
    return out


def _binds(node: ast.AST) -> set[str]:
    """The module-level names a statement binds."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                         ast.ClassDef)):
        return {node.name}
    out: set[str] = set()
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for a in node.names:
            out.add((a.asname or a.name).split(".")[0])
        return out
    for t in targets:
        for sub in ast.walk(t):
            if isinstance(sub, ast.Name):
                out.add(sub.id)
    return out


def _render(lines: Sequence[str], drop: Sequence[tuple[int, int]]) -> str:
    """``lines`` without the 1-based inclusive spans in ``drop``; runs of
    blank lines left by a cut squeezed to two."""
    gone: set[int] = set()
    for a, b in drop:
        gone.update(range(a, b + 1))
    kept = [line for i, line in enumerate(lines, 1) if i not in gone]
    out: list[str] = []
    blanks = 0
    for line in kept:
        if not line.strip():
            blanks += 1
            # no blank line straight under a `class X:` / `def f():` header
            # whose first member was cut, and never more than two in a row
            if blanks > 2 or (out and out[-1].rstrip().endswith(":")):
                continue
        else:
            blanks = 0
        out.append(line)
    text = "".join(out).rstrip() + "\n"
    return text


def _is_main_guard(node: ast.AST) -> bool:
    """`if __name__ == "__main__":` — it never runs when the tests are run
    by a runner, so it is not part of what makes a test fail."""
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
            and t.left.id == "__name__")


def _is_test_name(name: str) -> bool:
    return name.startswith("test")


def reduce_test_file(source: str, failing: Sequence[str], *,
                     drop_imports: bool = False) -> str | None:
    """The test file with only the failing test(s) and what they reach —
    or None when it does not parse or names none of ``failing``.

    Kept: the failing tests; every fixture (`setUp`, `setUpClass`,
    `setUpModule`, pytest's `setup_*`); the helpers, constants and classes
    the kept code names, followed until nothing new is reached; statements
    that bind nothing (they run for their side effects); the main guard;
    the imports, unless ``drop_imports`` and nothing kept names them.
    The main guard goes: a runner never runs it.
    """
    try:
        tree = ast.parse("".join(_lines(source)))
    except (SyntaxError, ValueError):
        return None
    lines = _lines(source)
    wanted = set(failing)
    body = list(tree.body)

    def holds_failing(cls: ast.ClassDef) -> bool:
        return any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and m.name in wanted for m in cls.body)

    roots: list[ast.AST] = []
    found = False
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in wanted:
                roots.append(node)
                found = True
            elif node.name in _FIXTURES:
                roots.append(node)
        elif isinstance(node, ast.ClassDef):
            if holds_failing(node):
                found = True
        elif isinstance(node, (ast.Import, ast.ImportFrom)) \
                or _is_main_guard(node):
            continue
        elif not _binds(node):
            roots.append(node)            # run for their side effects
    if not found:
        return None

    # class members kept: failing tests, fixtures, non-function members,
    # and helpers reached through self./cls. — to a fixpoint below
    members: dict[int, set[str]] = {}
    for node in body:
        if isinstance(node, ast.ClassDef) and holds_failing(node):
            keep: set[str] = set()
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if m.name in wanted or m.name in _FIXTURES:
                        keep.add(m.name)
            members[id(node)] = keep

    kept_top: set[int] = {id(n) for n in roots}
    for node in body:
        if id(node) in members:
            kept_top.add(id(node))

    def kept_code() -> list[ast.AST]:
        out: list[ast.AST] = []
        for node in body:
            if id(node) not in kept_top:
                continue
            if id(node) in members:
                keep = members[id(node)]
                out.extend(node.bases)
                out.extend(node.decorator_list)
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef,
                                      ast.AsyncFunctionDef)):
                        if m.name in keep:
                            out.append(m)
                    else:
                        out.append(m)
            else:
                out.append(node)
        return out

    changed = True
    while changed:
        changed = False
        refs = _referenced(kept_code())
        for node in body:
            if id(node) in members:
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and m.name not in members[id(node)] \
                            and m.name in refs \
                            and not (_is_test_name(m.name)
                                     and m.name not in wanted):
                        members[id(node)].add(m.name)
                        changed = True
            if id(node) in kept_top \
                    or isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if _binds(node) & refs and not (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and _is_test_name(node.name) and node.name not in wanted):
                kept_top.add(id(node))
                changed = True

    refs = _referenced(kept_code())
    drop: list[tuple[int, int]] = []
    for i, node in enumerate(body):
        a, b = _span(node)
        if isinstance(node, ast.Expr) and i == 0 \
                and isinstance(getattr(node, "value", None), ast.Constant) \
                and isinstance(node.value.value, str):
            drop.append((a, b))           # the module docstring
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if drop_imports and not (_binds(node) & refs):
                drop.append((a, b))
            continue
        if id(node) not in kept_top:
            drop.append((_with_comments(lines, a), b))
            continue
        if id(node) in members:
            keep = members[id(node)]
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and m.name not in keep:
                    ma, mb = _span(m)
                    drop.append((_with_comments(lines, ma), mb))
    return _render(lines, drop)


def _find_test(tree: ast.Module, name: str) -> ast.AST | None:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            return node
        if isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and m.name == name:
                    return m
    return None


def body_statements(source: str, test: str) -> list[tuple[int, int]]:
    """The 1-based line spans of the test's top-level statements, its
    docstring left out — the units `ddmin` works on."""
    try:
        tree = ast.parse("".join(_lines(source)))
    except (SyntaxError, ValueError):
        return []
    fn = _find_test(tree, test)
    if fn is None:
        return []
    out = []
    for i, stmt in enumerate(fn.body):
        if i == 0 and isinstance(stmt, ast.Expr) \
                and isinstance(getattr(stmt, "value", None), ast.Constant) \
                and isinstance(stmt.value.value, str):
            continue
        out.append((stmt.lineno, stmt.end_lineno or stmt.lineno))
    return out


def with_statements(source: str, spans: Sequence[tuple[int, int]],
                    keep: Sequence[int]) -> str:
    """``source`` with only the statements ``keep`` (indexes into
    ``spans``) left in the test body; `pass` when none is."""
    lines = _lines(source)
    keep_set = set(keep)
    drop = [s for i, s in enumerate(spans) if i not in keep_set]
    if not drop:
        return "".join(lines)
    if not keep_set and spans:
        first = lines[spans[0][0] - 1]
        indent = first[:len(first) - len(first.lstrip())]
        lines = list(lines)
        lines.insert(spans[0][0] - 1, f"{indent}pass\n")
        drop = [(a + 1, b + 1) for a, b in drop]
    return _render(lines, drop)


def ddmin(items: Sequence[int], fails: Callable[[list[int]], bool]
          ) -> list[int]:
    """Zeller's ddmin: the smallest subset of ``items`` found for which
    ``fails`` still holds. ``fails`` is never asked about ``items`` whole
    (that is known); it may return False to mean "out of budget"."""
    items = list(items)
    n = 2
    while len(items) >= 2:
        size = max(1, -(-len(items) // n))
        chunks = [items[i:i + size] for i in range(0, len(items), size)]
        reduced = False
        for chunk in chunks:
            if len(chunk) < len(items) and fails(chunk):
                items, n, reduced = chunk, 2, True
                break
        if not reduced:
            for chunk in chunks:
                rest = [x for x in items if x not in chunk]
                if rest and fails(rest):
                    items, n, reduced = rest, max(n - 1, 2), True
                    break
        if not reduced:
            if n >= len(items):
                break
            n = min(len(items), 2 * n)
    if len(items) == 1 and fails([]):
        return []
    return items


#: A body this short is reduced one statement at a time (n runs, and the
#: result is 1-minimal); a longer one by ddmin first, then the same pass.
GREEDY_MAX = 12


def reduce_statements(items: Sequence[int],
                      fails: Callable[[list[int]], bool]) -> list[int]:
    """The statements of a test body that the failure needs.

    ddmin's coarse rounds pay off on a long body; on a short one they cost
    more runs than trying each statement once. Either way the last pass
    tries each remaining statement on its own, last first — the statements
    after a dependency are tried before the dependency itself."""
    items = list(items)
    if len(items) > GREEDY_MAX:
        items = ddmin(items, fails)
    for i in reversed(list(items)):
        if len(items) <= 1:
            break
        trial = [x for x in items if x != i]
        if fails(trial):
            items = trial
    return items


def module_slice(code: str, test_source: str) -> tuple[str, list[str]]:
    """(the module as the shrunk test sees it, the definitions kept whole).

    A definition the test names stays whole, and so does every top-level
    definition those reach, to a fixpoint; everything else is its header
    (`symedit.condensed_view`). The whole module when it does not parse.
    """
    try:
        tree = ast.parse("".join(_lines(code)))
        test_tree = ast.parse("".join(_lines(test_source)))
    except (SyntaxError, ValueError):
        return code, []
    tops: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            tops.setdefault(node.name, node)
    # what the test USES — a name it imports and never calls is not reached
    refs = _referenced([test_tree])
    wanted = [n for n in tops if n in refs]
    seen = set(wanted)
    queue = list(wanted)
    while queue:
        name = queue.pop()
        for ref in _referenced([tops[name]]):
            if ref in tops and ref not in seen:
                seen.add(ref)
                queue.append(ref)
                wanted.append(ref)
    order = [n for n in tops if n in seen]
    if not order:
        return code, []
    return symedit.condensed_view(code, order), order


# --------------------------------------------------------------------------
# the result
# --------------------------------------------------------------------------

@dataclass
class Shrunk:
    """One shrink. ``ok`` with ``text`` smaller than ``original`` is the
    view a repair is shown; otherwise ``why`` says what stopped it."""
    ok: bool
    why: str = ""
    test_path: str = ""
    original: str = ""
    text: str = ""
    failing: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    runs: int = 0
    seconds: float = 0.0
    cut: bool = False
    flaky: bool = False
    steps: list = field(default_factory=list)
    module_path: str = ""
    module_view: str = ""
    module_kept: tuple[str, ...] = ()
    kept_at: str = ""

    @property
    def lines_before(self) -> int:
        return len(_lines(self.original))

    @property
    def lines_after(self) -> int:
        return len(_lines(self.text)) if self.text else self.lines_before

    def smaller(self) -> bool:
        return bool(self.ok and self.text
                    and self.lines_after < self.lines_before)

    def sentence(self) -> str:
        cost = f"{self.runs} run(s), {self.seconds:.1f} s"
        if not self.ok:
            return f"shrink {self.test_path or 'the test'}: {self.why} " \
                   f"({cost})"
        tail = " — out of time, the best so far" if self.cut else ""
        return (f"shrink {self.test_path}: {self.lines_before} → "
                f"{self.lines_after} lines, the same failure "
                f"({', '.join(self.failing[:3])}){tail} ({cost})")

    def label(self) -> str:
        return (f"THE TEST THIS FILE MUST PASS — {self.test_path}, SHRUNK "
                f"to the failing test ({self.lines_after} of "
                f"{self.lines_before} lines)")

    def rule(self) -> str:
        return ("This is the failing part of the test file, cut down by "
                "running it: every statement left is needed for it to fail "
                "the way it does. The rest of the file is unchanged on "
                "disk and its tests must keep passing.")

    def summary(self) -> dict:
        return {"ok": self.ok, "why": self.why, "test": self.test_path,
                "lines_before": self.lines_before,
                "lines_after": self.lines_after, "failing":
                list(self.failing), "keys": list(self.keys)[:6],
                "runs": self.runs, "seconds": round(self.seconds, 3),
                "cut": self.cut, "flaky": self.flaky,
                "steps": list(self.steps), "module": self.module_path,
                "module_kept": list(self.module_kept),
                "module_view_lines": len(_lines(self.module_view)),
                "kept_at": self.kept_at}


# --------------------------------------------------------------------------
# the runs
# --------------------------------------------------------------------------

class _Under:
    """The project FS as seen from inside the scratch copy, for `locate`."""

    def __init__(self, fs: Any, prefix: str) -> None:
        self.fs = fs
        self.prefix = prefix.rstrip("/")

    def exists(self, path: str) -> bool:
        try:
            return self.fs.exists(f"{self.prefix}/{path}")
        except Exception:                                # noqa: BLE001
            return False


class _Runner:
    """Runs the test file in the scratch copy; counts and times it."""

    def __init__(self, fs: Any, ex: Any, test_path: str, *, budget_s: float,
                 max_runs: int) -> None:
        self.fs = fs
        self.ex = ex
        self.test_path = test_path
        self.budget_s = budget_s
        self.max_runs = max_runs
        self.t0 = time.monotonic()
        self.runs = 0
        self.cut = False
        self.root = faultloc.join(fs.root(), SCRATCH)
        self.py = faultloc.interpreter(ex)
        self.script = faultloc.join(fs.root(), faultloc.SCRIPT_REL)
        self.under = _Under(fs, SCRATCH)
        self.last_output = ""

    def left(self) -> bool:
        if self.runs >= self.max_runs or \
                time.monotonic() - self.t0 >= self.budget_s:
            self.cut = True
            return False
        return True

    def keys(self, text: str, names: Sequence[str]) -> frozenset | None:
        """The failure's keys when ``text`` is the test file, or None when
        it passed (or did not run)."""
        self.fs.write(f"{SCRATCH}/{self.test_path}", text)
        self.runs += 1
        remaining = self.budget_s - (time.monotonic() - self.t0)
        try:
            proc = self.ex.run(
                [self.py, self.script, "run", self.test_path, *names],
                cwd=self.root,
                timeout=max(2.0, min(RUN_TIMEOUT_S, remaining)),
                env=faultloc.child_env(self.root))
        except Exception:                                # noqa: BLE001
            return None
        self.last_output = getattr(proc, "output", "") or ""
        if getattr(proc, "timed_out", False) or proc.exit_code in (0, 5):
            return None
        found, loose = debugrepair.locate(self.last_output, self.root,
                                          self.under)
        keys = debugrepair._error_keys(found, loose)
        return frozenset(keys) if keys else None

    def seconds(self) -> float:
        return time.monotonic() - self.t0


def _copy_project(fs: Any) -> int:
    """The project's files into the scratch folder; how many."""
    try:
        every = fs.list("*")
    except Exception:                                    # noqa: BLE001
        return 0
    copied = total = 0
    for raw in sorted(every):
        rel = str(raw).replace("\\", "/")
        parts = rel.split("/")
        if any(p.startswith(_SKIP_DIRS) for p in parts[:-1]) \
                or parts[-1].startswith(".cc_"):
            continue
        try:
            data = fs.read_bytes(rel)
        except Exception:                                # noqa: BLE001
            continue
        if len(data) > MAX_FILE_BYTES:
            continue
        total += len(data)
        if total > MAX_COPY_BYTES or copied >= MAX_COPY_FILES:
            break
        try:
            fs.write_bytes(f"{SCRATCH}/{rel}", data)
            copied += 1
        except Exception:                                # noqa: BLE001
            continue
    return copied


def _clear_scratch(fs: Any) -> None:
    try:
        for p in fs.list(f"{SCRATCH}/*"):
            rel = str(p).replace("\\", "/")
            if rel.startswith(SCRATCH + "/"):
                try:
                    fs.delete(rel)
                except Exception:                        # noqa: BLE001
                    pass
    except Exception:                                    # noqa: BLE001
        pass


def shrink(fs: Any, ex: Any, *, test_path: str, module_path: str = "",
           budget_s: float = DEFAULT_BUDGET_S,
           max_runs: int = DEFAULT_MAX_RUNS) -> Shrunk:
    """Shrink ``test_path``'s failure. Never raises and never touches a
    file of the project outside `.cc_state/shrink/`."""
    t0 = time.monotonic()
    test_path = str(test_path or "").replace("\\", "/")
    try:
        original = fs.read(test_path)
    except Exception:                                    # noqa: BLE001
        return Shrunk(False, "the test file could not be read",
                      test_path=test_path)
    out = Shrunk(False, "", test_path=test_path, original=original)
    if not test_path.endswith(".py"):
        out.why = "shrinking is for Python test files"
        return out
    if not faultloc.interpreter(ex):
        out.why = "no Python interpreter was found to run the tests with"
        return out
    if not faultloc.ensure_script(fs):
        out.why = "the test-running script could not be written"
        return out
    run = _Runner(fs, ex, test_path, budget_s=max(1.0, float(budget_s)),
                  max_runs=max(3, int(max_runs)))
    try:
        _clear_scratch(fs)
        if not _copy_project(fs):
            out.why = "the project could not be copied to the scratch folder"
            return out
        _shrink_in_scratch(run, out, original)
        if out.smaller() and module_path:
            try:
                code = fs.read(module_path)
                view, kept = module_slice(code, out.text)
                out.module_path, out.module_view = module_path, view
                out.module_kept = tuple(kept)
            except Exception:                            # noqa: BLE001
                pass
    finally:
        _clear_scratch(fs)
        out.runs = run.runs
        out.seconds = time.monotonic() - t0
        if run.cut and out.ok:
            out.cut = True
    if out.smaller():
        flat = test_path.replace("/", "__")
        out.kept_at = f"{KEEP_DIR}/{flat}.shrunk.txt"
        try:
            fs.write(out.kept_at, out.text)
        except Exception:                                # noqa: BLE001
            out.kept_at = ""
    return out


def _failing_line(run: _Runner, output: str) -> list[int]:
    """The lines of the test file the matched run's traceback names."""
    found, _loose = debugrepair.locate(output, run.root, run.under)
    return [d.line for d in found.get(run.test_path, ()) if d.line]


def _anchor(spans: Sequence[tuple[int, int]], lines: Sequence[int]) -> int:
    """The index of the statement the failure was raised in, or -1."""
    for line in reversed(list(lines)):
        for i, (a, b) in enumerate(spans):
            if a <= line <= b:
                return i
    return -1


def _shrink_in_scratch(run: _Runner, out: Shrunk, original: str) -> None:
    whole = run.keys(original, ())
    if whole is None:
        out.why = ("the test file passes when it is run on its own here, so "
                   "there is no failure to shrink")
        return
    names = failing_names(run.last_output)
    if not names:
        out.why = "the failing test could not be named from the run's output"
        return
    out.failing = tuple(names)
    again = run.keys(original, names)
    if again != whole:
        out.flaky = True
        out.why = ("the failure did not repeat the same way when the failing "
                   "test was run again on its own — it is flaky, or depends "
                   "on another test — so it is left whole")
        return
    target = whole
    out.keys = tuple(sorted(f"{f}: {m}" for f, m in target))
    best, best_output = original, run.last_output

    def accept(text: str) -> bool:
        nonlocal best, best_output
        if not run.left():
            return False
        if run.keys(text, names) == target:
            best, best_output = text, run.last_output
            return True
        return False

    # 1. the file, to the failing tests and what they reach
    reduced = reduce_test_file(best, names)
    if reduced is not None and reduced != best:
        before = len(_lines(best))
        if accept(reduced):
            out.steps.append(f"file: {before} → {len(_lines(best))} lines")
        elif not run.cut:
            out.steps.append("file: cutting it to the failing tests changed "
                             "the failure, so it was kept whole")
    lean = reduce_test_file(best, names, drop_imports=True)
    if lean is not None and lean != best and accept(lean):
        out.steps.append("imports nothing kept uses: dropped")
    # 2. each failing test's body: what runs after the failing statement
    # never ran, so it goes in one cut; then ddmin over what came before
    for name in names:
        spans = body_statements(best, name)
        if len(spans) < 2 or not run.left():
            continue
        start = len(spans)
        at = _anchor(spans, _failing_line(run, best_output))
        if 0 <= at < len(spans) - 1:
            keep = list(range(at + 1))
            if accept(with_statements(best, spans, keep)):
                spans = body_statements(best, name)
        at = _anchor(spans, _failing_line(run, best_output))
        items = [i for i in range(len(spans)) if i != at]
        if items and run.left():
            current, sp = best, spans
            fixed = [at] if at >= 0 else []

            def fails(keep: list[int], current: str = current,
                      sp: list = sp, fixed: list = fixed) -> bool:
                if not run.left():
                    return False
                return run.keys(with_statements(
                    current, sp, sorted(set(keep) | set(fixed))),
                    names) == target
            kept = reduce_statements(items, fails)
            if len(kept) < len(items):
                candidate = with_statements(current, sp,
                                            sorted(set(kept) | set(fixed)))
                if accept(candidate):
                    spans = body_statements(best, name)
        if len(spans) < start:
            out.steps.append(f"body: `{name}` {start} → {len(spans)} "
                             f"statement(s)")
    # the statements cut may have been the only users of an import
    lean = reduce_test_file(best, names, drop_imports=True)
    if lean is not None and lean != best and accept(lean):
        out.steps.append("imports the cut statements used: dropped")
    out.ok = True
    out.text = best
    if best == original:
        out.why = "nothing could be cut without changing the failure"
