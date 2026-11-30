# SPDX-License-Identifier: Apache-2.0
"""A test written from words: the reproducer for a fault described in
words, and the check for a requirement nothing checks.

Red Team's rule — *a finding without a reproducer is a guess* — applies
equally to "the ball goes through the paddle" (NEXT_PLAN_20261129 §6). A
fault the operator describes in words prints no traceback, so the repair
had nothing to aim at and nothing to prove it worked: "repaired and its
own checks pass — run it yourself to confirm".

So, FIRST, one model call writes a unittest module that asserts the
behaviour the operator described as correct, and it is run against the
code as it stands:

* **it fails** — the fault is demonstrated. That test is the repair's
  acceptance (Debug & Repair runs it before and after, like a command the
  operator typed) and it STAYS in the project as a regression test,
  under `tests/repro/`, with the operator's words in its header;
* **it passes** — the engine could not demonstrate the fault. A test that
  passes against the faulty code proves nothing, so it is removed and the
  operator is asked one question;
* **it cannot be written** (the model declined, the reply was not a test,
  the guard refused it, it does not import the code, it cannot even be
  imported) — said in a sentence;
* **the fault is about how something looks** ("the colours are ugly") —
  not testable, said in a sentence instead of writing a meaningless test.

The same machinery writes the CHECK for a requirement the acceptance
ledger (acceptance.py) found nothing checking: a test that passes when
the code does what the sentence says and fails when it does not, under
`tests/acceptance/`. A passing check proves the row; a failing one
contradicts it — and the code, not the check, is then what to repair.

Deterministic where it can be: the visual test, the validation, the run
and its reading are all rules; the test itself is the one model call.
Every attempt is a `reproducer` journal event: what was asked, what came
back, how it ran, what it cost.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
import time
from typing import Any

from . import faultloc, guard, langs, runner

REPRO_DIR = "tests/repro"
CHECK_DIR = "tests/acceptance"
#: The first line of every file this module writes, so the acceptance
#: ledger, Triage and the planner know whose it is.
SENTINEL = {
    "repro": ("cc-reproducer: written by Cognitive Coder from the operator's "
              "own words; it is the regression test for that fault — keep "
              "it"),
    "check": ("cc-check: written by Cognitive Coder for one thing the "
              "request asked for; it passes when the code does it"),
}
#: The second line: the words the test was written from, on one line.
SAID = "# said: "
#: How much of the code the model is shown, per target.
CODE_CHARS = 9000
#: Error types that mean the TEST is broken, not the code it tests.
_SETUP_ERRORS = ("NameError", "ImportError", "ModuleNotFoundError",
                 "SyntaxError", "IndentationError")
#: Words that make a description about appearance …
_LOOKS = re.compile(
    r"\b(ugly|pretty|colou?rs?|font|fonts|looks?\s+(bad|wrong|off|odd|"
    r"weird|ugly|cheap)|style|styling|theme|layout|aligned|alignment|"
    r"spacing|padding|margins?|blurry|pixelated|too\s+(big|small|dark|"
    r"bright)|brighter|darker|nicer|prettier)\b", re.I)
#: … unless it also says something the program DOES.
_DOES = re.compile(
    r"\b(crash\w*|error|exception|traceback|wrong|returns?|prints?|"
    r"total|count|sum|value|number|result|through|stops?|freez\w*|hangs?|"
    r"never|always|instead|when|after|before|missing|duplicate\w*|"
    r"negative|zero|empty|fails?|broken|does\s*n['o]?t|won['’]?t|can['’]?t|"
    r"cannot)\b", re.I)

_SCHEMA = ('{"testable": true, "why": "one sentence", "test": "the whole '
           'Python unittest module, as a string"}')


@dataclass
class Written:
    """One attempt at a test from words."""
    #: failing (it fails now: a reproducer demonstrated, a check
    #: contradicted) | passes (it passes now: a reproducer that could not
    #: demonstrate, a check that proves) | not-written | visual | not-python
    state: str
    sentence: str
    kind: str = "repro"
    path: str = ""
    command: str = ""
    target: str = ""
    output: str = ""
    tests: list = field(default_factory=list)
    kept: bool = False
    model_calls: int = 0
    seconds: float = 0.0

    @property
    def demonstrated(self) -> bool:
        return self.state == "failing"

    def as_dict(self) -> dict:
        return {"state": self.state, "sentence": self.sentence,
                "kind": self.kind, "path": self.path,
                "command": self.command, "target": self.target,
                "tests": list(self.tests), "kept": self.kept,
                "model_calls": self.model_calls,
                "seconds": round(self.seconds, 2)}


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------

def purely_visual(words: str) -> bool:
    """A description about appearance only: no test can check taste."""
    text = words or ""
    return bool(_LOOKS.search(text)) and not _DOES.search(text)


def dotted(path: str) -> str:
    """`src/calc.py` → `src.calc` (the name a test imports it by)."""
    p = path.replace("\\", "/")
    p = p[:-3] if p.endswith(".py") else p
    if p.endswith("/__init__"):
        p = p[: -len("/__init__")]
    return p.replace("/", ".")


def command_for(path: str, interpreter: str = "") -> str:
    """How the test is run, as a command Debug & Repair can run — with
    the interpreter the engine found, quoted (a Windows path has spaces)."""
    py = interpreter or "python"
    if " " in py and not py.startswith('"'):
        py = f'"{py}"'
    return f"{py} -m unittest {dotted(path)}"


def said_in(text: str) -> tuple[str, str]:
    """(kind, the words) of a file this module wrote; ("", "") otherwise."""
    lines = (text or "").splitlines()[:3]
    kind = ""
    for k, sentinel in SENTINEL.items():
        if lines and sentinel in lines[0]:
            kind = k
    if not kind:
        return "", ""
    words = next((ln[len(SAID):] for ln in lines if ln.startswith(SAID)), "")
    return kind, words.strip()


def written_files(fs: Any) -> list[tuple[str, str, str]]:
    """[(path, kind, words)] — every reproducer and check on disk."""
    out: list[tuple[str, str, str]] = []
    for folder in (REPRO_DIR, CHECK_DIR):
        try:
            paths = sorted(fs.list(f"{folder}/*.py"))
        except Exception:                                # noqa: BLE001
            continue
        for p in paths:
            p = p.replace("\\", "/")
            if p.endswith("__init__.py"):
                continue
            try:
                kind, words = said_in(fs.read(p))
            except Exception:                            # noqa: BLE001
                continue
            if kind:
                out.append((p, kind, words))
    return out


def test_names(code: str) -> list[str]:
    """`Class.test_x` and bare `test_x` functions, in file order."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and item.name.startswith("test"):
                    out.append(f"{node.name}.{item.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test"):
            out.append(node.name)
    return out


def _problem(code: str, targets: Sequence[str]) -> str:
    """Why this reply is not a test we can use; "" when it is."""
    if not code.strip():
        return "the reply held no test"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"the test does not parse (line {exc.lineno}: {exc.msg})"
    if not test_names(code):
        return "the reply has no test in it"
    if "assert" not in code:
        return "the test asserts nothing"
    names = {dotted(t) for t in targets}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module \
                and not node.level:
            imported.add(node.module)
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    if not names & imported:
        return (f"the test does not import the code it is about "
                f"({', '.join(sorted(names))})")
    why = guard.blocked(guard.scan(code, "python", project_mode=True))
    if why:
        return f"the guard refused the test: {why}"
    return ""


def _path(fs: Any, kind: str, target: str) -> str:
    folder = REPRO_DIR if kind == "repro" else CHECK_DIR
    stem = re.sub(r"\W+", "_", target.replace("\\", "/").rsplit("/", 1)[-1]
                  .rsplit(".", 1)[0]).strip("_") or "code"
    word = "repro" if kind == "repro" else "check"
    n = 1
    while True:
        cand = f"{folder}/test_{word}_{stem}_{n}.py"
        try:
            if not fs.exists(cand):
                return cand
        except Exception:                                # noqa: BLE001
            return cand
        n += 1


def _one_line(text: str, n: int = 400) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n - 1] + "…"


def _listing(session: Any, targets: Sequence[str]) -> str:
    parts, budget = [], CODE_CHARS
    for path in targets:
        try:
            code = session.host.fs.read(path)
        except Exception:                                # noqa: BLE001
            continue
        if len(code) > budget:
            code = code[:budget] + "\n# … (cut here)"
        budget -= len(code)
        parts.append(f"### {path}  (import it as `{dotted(path)}`)\n{code}")
        if budget <= 0:
            break
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# running it
# --------------------------------------------------------------------------

def run(session: Any, path: str, *, timeout: float = 120.0
        ) -> tuple[str, str, list[str]]:
    """(failing | passes | broken, what it said, the test ids that ran).

    Each test on its own (faultloc's runner), so a failure the test makes
    itself — a NameError in the test — is told apart from one the code
    makes. Without an interpreter for that, the project's own runner, on
    this file only."""
    fs, ex = session.host.fs, session.host.exec
    m = faultloc.measure(fs, ex, files=[path], timeout=timeout)
    rows = [o for o in m.outcomes if o[0] == path] or list(m.outcomes)
    if rows:
        fails = [o for o in rows if o[2] == "fail" or (
            o[2] == "error" and not any(e in o[3] for e in _SETUP_ERRORS))]
        broken = [o for o in rows if o[2] == "error" and o not in fails]
        ids = [o[1] for o in rows]
        if fails:
            return "failing", "\n".join(f"{o[1]}: {o[3]}"
                                        for o in fails[:6]), ids
        if broken:
            return "broken", "\n".join(f"{o[1]}: {o[3]}"
                                       for o in broken[:4]), ids
        if all(o[2] == "skip" for o in rows):
            return "broken", "every test in it was skipped", ids
        return "passes", f"{len(rows)} test(s) pass", ids
    if m.load_errors:
        return "broken", f"it cannot be imported: {m.load_errors[0]}", []
    # no per-test run was possible: the whole file, once
    try:
        r = runner.run_tests("python", fs=fs, ex=ex, test_path=path,
                             path=path, timeout=timeout,
                             check_elsewhere=False)
    except Exception as exc:                             # noqa: BLE001
        return "broken", f"it could not be run: {exc}", []
    out = "\n".join((p.proc.stdout + "\n" + p.proc.stderr)
                    if getattr(p, "proc", None) is not None else ""
                    for p in r.phases).strip()
    if runner.zero_tests(out):
        return "broken", "it ran no tests", []
    if r.ok:
        return "passes", "it passes", []
    if any(e in out for e in _SETUP_ERRORS[:3]):
        return "broken", out[-600:], []
    return "failing", out[-2500:], []


# --------------------------------------------------------------------------
# the one model call, and the whole attempt
# --------------------------------------------------------------------------

def _task(kind: str, words: str, targets: Sequence[str], answer: str) -> str:
    first = dotted(targets[0])
    if kind == "repro":
        lines = [
            "A person ran this program and reports a fault, in their own "
            "words:",
            f"    {words.strip()}",
        ]
        if answer.strip():
            lines += ["Asked what they did just before and what they saw, "
                      "they said:", f"    {answer.strip()}"]
        lines += [
            "",
            "Write ONE reproducer: a complete Python unittest module that "
            f"imports the code from the project root (`import {first}` or "
            f"`from {first} import …`), does what leads to what they "
            "describe, and asserts the CORRECT behaviour they expected — so "
            "it FAILS against the code as it is, and passes once the fault "
            "is fixed. Test that one fault and nothing else. No network, no "
            "files outside tempfile.TemporaryDirectory, no input(), no "
            "window opened. If what they describe is about how something "
            "LOOKS and no test can check it, set testable to false, say why "
            "in `why`, and leave `test` empty.",
        ]
    else:
        lines = [
            "The request this program was built from says:",
            f"    {words.strip()}",
            "",
            "Write ONE check: a complete Python unittest module that imports "
            f"the code from the project root (`import {first}` or "
            f"`from {first} import …`) and asserts that the code does what "
            "that sentence requires — it PASSES when the code does it and "
            "FAILS when it does not. Check that one requirement and nothing "
            "else, with the smallest real example the sentence implies. No "
            "network, no files outside tempfile.TemporaryDirectory, no "
            "input(), no window opened. If no test can check the sentence, "
            "set testable to false, say why in `why`, and leave `test` "
            "empty.",
        ]
    return "\n".join(lines)


def write(session: Any, words: str, targets: Sequence[str], *,
          kind: str = "repro", answer: str = "", timeout: float = 120.0
          ) -> Written:
    """Write the test, run it, keep it or remove it, and say which."""
    from . import personas, structured
    t0 = time.monotonic()
    fs = session.host.fs
    targets = [t.replace("\\", "/") for t in targets if t]
    w = Written(state="not-written", sentence="", kind=kind)

    def done(state: str, sentence: str) -> Written:
        w.state, w.sentence = state, sentence
        w.seconds = time.monotonic() - t0
        _journal(session, w, words)
        return w

    if kind == "repro" and purely_visual(words):
        return done("visual", "this is about how it looks, which no test "
                              "can check — repaired without a test behind "
                              "it")
    py = [t for t in targets if langs.id_for_path(t) == "python"]
    if not py:
        return done("not-python",
                    "a test from words is written for Python code only" +
                    (f"; {targets[0]} is not" if targets else
                     "; no file was named or located"))
    w.target = py[0]
    try:
        got = structured.ask(session, personas.TESTER,
                             _task(kind, words, py, answer),
                             keys=("testable", "test"), example=_SCHEMA,
                             temperature=0.3, max_tokens=2000,
                             extra=("[THE CODE]\n" + _listing(session, py),),
                             cancel=getattr(session, "cancel_token", None))
    except Exception as exc:                             # noqa: BLE001
        from .errors import BudgetExceeded, Cancelled
        if isinstance(exc, (Cancelled, BudgetExceeded)):
            raise
        return done("not-written", f"the model could not be asked: {exc}")
    w.model_calls = got.attempts
    data = got.data or {}
    if not got.ok:
        return done("not-written", f"the reply could not be read "
                                   f"({got.problem})")
    testable = data.get("testable", True)
    if testable is False or str(testable).strip().lower() == "false":
        why = str(data.get("why", "")).strip()
        state = "visual" if kind == "repro" else "not-written"
        return done(state, "the model says no test can check this"
                           + (f": {why}" if why else ""))
    code = str(data.get("test", "") or "").strip()
    problem = _problem(code, py)
    if problem:
        return done("not-written", problem)
    w.path = _path(fs, kind, w.target)
    header = (f"# {SENTINEL[kind]}\n{SAID}{_one_line(words)}\n")
    try:
        folder = w.path.rsplit("/", 1)[0]
        if fs.exists("tests/__init__.py") and \
                not fs.exists(f"{folder}/__init__.py"):
            # a package layout: discover enters only package folders
            fs.write(f"{folder}/__init__.py", "")
        fs.write(w.path, header + code + "\n")
    except Exception as exc:                             # noqa: BLE001
        return done("not-written", f"the test could not be written: {exc}")
    w.command = command_for(w.path, faultloc.interpreter(session.host.exec))
    w.tests = test_names(code)
    state, said, _ids = run(session, w.path, timeout=timeout)
    w.output = said
    if state == "broken":
        _remove(fs, w.path)
        w.path = w.command = ""
        return done("not-written", f"the test it wrote is itself broken — "
                                   f"{_one_line(said, 240)}")
    if kind == "repro":
        if state == "failing":
            w.kept = True
            return done("failing", f"the fault is demonstrated: {w.path} "
                                   f"fails against the code as it is, and "
                                   f"stays as the regression test")
        _remove(fs, w.path)
        w.path = w.command = ""
        return done("passes", "the test written from your words passes "
                              "against the code as it is, so it does not "
                              "show the fault — it was removed")
    w.kept = True
    if state == "passes":
        return done("passes", f"{w.path} passes — the code does what the "
                              f"request said")
    return done("failing", f"{w.path} fails — the code does not do what "
                           f"the request said")


def existing(session: Any, words: str, *, timeout: float = 120.0
             ) -> Written | None:
    """The reproducer already kept for these same words, when it still
    fails — a second run on the same fault (Guided's confirm, a retry)
    reuses it instead of writing another. None otherwise."""
    want = " ".join((words or "").split()).lower()
    if not want:
        return None
    fs = session.host.fs
    for path, kind, said in written_files(fs):
        if kind != "repro" or " ".join(said.split()).lower() != \
                _one_line(words).lower():
            continue
        state, out, _ids = run(session, path, timeout=timeout)
        if state != "failing":
            continue
        try:
            names = test_names(fs.read(path))
        except Exception:                                # noqa: BLE001
            names = []
        w = Written(state="failing", kind="repro", path=path,
                    command=command_for(path, faultloc.interpreter(
                        session.host.exec)),
                    output=out, tests=names, kept=True,
                    sentence=f"the reproducer {path}, written earlier for "
                             f"the same words, still fails — it is used "
                             f"again")
        w.target = _target_of(fs, path)
        _journal(session, w, words)
        return w
    return None


def _target_of(fs: Any, path: str) -> str:
    """The project module a reproducer imports (its first import that is
    a file of the project)."""
    try:
        tree = ast.parse(fs.read(path))
    except Exception:                                    # noqa: BLE001
        return ""
    for node in ast.walk(tree):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module] if isinstance(node, ast.ImportFrom)
                 and node.module and not node.level else [])
        for name in names:
            cand = name.replace(".", "/") + ".py"
            try:
                if fs.exists(cand):
                    return cand
            except Exception:                            # noqa: BLE001
                continue
    return ""


def _remove(fs: Any, path: str) -> None:
    try:
        fs.delete(path)
    except Exception:                                    # noqa: BLE001
        pass


def _journal(session: Any, w: Written, words: str) -> None:
    try:
        session.journal.log("reproducer", words=_one_line(words, 300),
                            **w.as_dict())
    except Exception:                                    # noqa: BLE001
        pass
