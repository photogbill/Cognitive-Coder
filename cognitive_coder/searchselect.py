# SPDX-License-Identifier: Apache-2.0
"""Search and select: several candidates for one definition, chosen by
running them (NEXT_PLAN_20261129 §4, which named it `select.py`; that name
would shadow the standard library's `select` for anything run from inside
this folder, so it is `searchselect.py`).

The ladder retries one attempt at a higher temperature and takes the first
reply that passes. For a repair the size a small model is good at — ONE
definition, under the sizing cap — several candidates cost little more
than one on a server with parallel slots, and choosing among them by
RUNNING them is far stronger than asking a model which is best:

    candidates   n narrowed replies of the same prompt, at spread
                 temperatures and seeds (the persona's own first, then up)
    filter       each spliced into a SCRATCH COPY of the project
                 (`.cc_state/select/work/`, never the project itself) and
                 verified there exactly as the loop would — the module's
                 own tests and its spec vectors; what fails is dropped
    agree        the survivors are run on SHARED INPUTS and grouped by
                 identical outputs; the largest group wins
    tie-break    the smallest diff against the file as it stands

Shared inputs come, in order, from the request's own examples for that
function (spec vectors), the literal arguments the tests already call it
with, and values made from its signature (properties.py: boundaries, then
seeded random). No model is asked to invent them. This is the "dual
execution agreement" idea (CodeT, MBR-exec) at the size of one function:
wrong candidates tend to be wrong in different ways; right ones agree.

WHEN NOTHING PASSES the candidate that failed least is kept as EVIDENCE,
not written: "4 of 5 candidates fail the same assertion" says the test or
the request may be the problem. It is journaled, saved for Triage
(`.cc_state/select/evidence.json`), shown to the ordinary attempt that
follows, and — when the shared failure is a model's test — put to the
judge. The ladder then takes the attempt as it always has.

Provenance (C8): every candidate is a `generate` event (its prompt hash,
temperature, seed) and one `select` event holds them all — passed or not,
why skipped, what it gave on the shared inputs, its diff — and why the
chosen one was chosen.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import difflib
import json
import os
import re
import time
from typing import Any

from . import properties, specvectors

STATE_DIR = ".cc_state/select"
WORK = f"{STATE_DIR}/work"
SCRIPT_REL = f"{STATE_DIR}/cc_select_run.py"
OUT_REL = f"{STATE_DIR}/outputs.json"
EVIDENCE_REL = f"{STATE_DIR}/evidence.json"
#: Shared inputs at most, and how long one candidate may run on them.
MAX_INPUTS = 40
RUN_TIMEOUT_S = 30.0
#: A definition longer than this is not searched (sizing.py's function cap).
MAX_DEF_LINES = 40
#: A repr longer than this is cut before outputs are compared.
REPR_CHARS = 300
_SKIP_DIRS = (".cc_", ".git", "__pycache__", ".venv", "venv", "env",
              "node_modules", "site-packages", ".mypy_cache", ".pytest_cache",
              "build", "dist")
MAX_COPY_BYTES = 20_000_000

#: The child that runs one candidate on the shared inputs: stdlib only,
#: run with the scratch copy as its working folder.
SCRIPT = r'''
import ast, importlib, json, os, sys
root = os.getcwd()
sys.path.insert(0, root)
spec = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
try:
    mod = importlib.import_module(spec["module"])
    fn = getattr(mod, spec["func"])
except BaseException as exc:
    out = ["!import " + type(exc).__name__] * len(spec["inputs"])
    fn = None
if fn is not None:
    for text in spec["inputs"]:
        try:
            args = ast.literal_eval(text)
            got = fn(*args)
            r = repr(got)
        except BaseException as exc:
            r = "!" + type(exc).__name__
        out.append(r[:%d])
with open(sys.argv[2], "w", encoding="utf-8") as fh:
    json.dump(out, fh)
''' % REPR_CHARS


@dataclass
class Candidate:
    k: int
    temperature: float
    seed: int
    code: str = ""
    ok: bool = False
    errors: int = 0
    summary: str = ""
    first_error: str = ""
    error_file: str = ""
    outputs: tuple | None = None
    diff: int = 0
    skipped: str = ""
    completion: Any = None
    diagnostics: tuple = ()

    def as_dict(self) -> dict:
        return {"k": self.k, "temperature": self.temperature,
                "seed": self.seed, "ok": self.ok, "errors": self.errors,
                "summary": self.summary[:200],
                "first_error": self.first_error[:200],
                "skipped": self.skipped, "diff": self.diff,
                "outputs": (None if self.outputs is None
                            else _digest(self.outputs))}


@dataclass
class Selection:
    chosen: Candidate | None = None
    candidates: list = field(default_factory=list)
    why: str = ""
    evidence: str = ""
    inputs: int = 0
    input_sources: list = field(default_factory=list)
    seconds: float = 0.0
    runs: int = 0
    model_calls: int = 0
    skipped: str = ""            # why no search was made at all

    def sentence(self) -> str:
        if self.skipped:
            return f"search and select: not run — {self.skipped}"
        passed = sum(1 for c in self.candidates if c.ok)
        made = sum(1 for c in self.candidates if not c.skipped)
        head = (f"search and select: {made} candidate(s), {passed} passed "
                f"the tests")
        if self.chosen is not None:
            return f"{head}; chose #{self.chosen.k} — {self.why}"
        return f"{head}; none chosen — {self.evidence or self.why}"


def _digest(outputs: Sequence[str]) -> str:
    import hashlib
    return hashlib.sha256("\x00".join(outputs).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# pure pieces
# --------------------------------------------------------------------------

def settings_for(n: int, base: float, seed_base: int) -> list[tuple[float,
                                                                    int]]:
    """n (temperature, seed) pairs: the persona's own temperature first,
    then spread upward — different settings, so wrong replies tend to be
    wrong differently."""
    out = []
    for k in range(n):
        t = round(min(1.0, base + 0.15 * k), 2)
        out.append((t, seed_base + 104729 * (k + 1)))
    return out


def diff_size(before: str, after: str) -> int:
    """Lines added or removed going from ``before`` to ``after``."""
    return sum(1 for ln in difflib.unified_diff(
        before.splitlines(), after.splitlines(), lineterm="", n=0)
        if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def agree(survivors: Sequence[Candidate]) -> tuple[Candidate | None, str]:
    """(the chosen candidate, why). The largest group of survivors that
    gave identical outputs on the shared inputs; within it, the smallest
    diff. Without outputs to compare, the smallest diff."""
    if not survivors:
        return None, "no candidate passed the tests"
    with_out = [c for c in survivors if c.outputs is not None]
    if len(with_out) >= 2:
        groups: dict[tuple, list[Candidate]] = {}
        for c in with_out:
            groups.setdefault(c.outputs, []).append(c)
        ranked = sorted(groups.values(),
                        key=lambda g: (-len(g), min(c.diff for c in g)))
        best = ranked[0]
        pick = min(best, key=lambda c: (c.diff, c.k))
        if len(groups) == 1:
            why = (f"all {len(best)} that passed gave the same outputs on "
                   f"the shared inputs; the smallest change "
                   f"({pick.diff} line(s))")
        elif len(best) > len(ranked[1]):
            why = (f"{len(best)} of {len(with_out)} that passed AGREE on "
                   f"the shared inputs (the others gave "
                   f"{len(groups) - 1} other answer(s)); the smallest "
                   f"change among them ({pick.diff} line(s))")
        else:
            why = (f"no majority — {len(groups)} different answers among "
                   f"{len(with_out)} that passed; the smallest change "
                   f"({pick.diff} line(s))")
        return pick, why
    pick = min(survivors, key=lambda c: (c.diff, c.k))
    return pick, (f"{len(survivors)} passed and nothing could compare their "
                  f"outputs; the smallest change ({pick.diff} line(s))")


def evidence(failed: Sequence[Candidate]) -> tuple[str, Candidate | None]:
    """(the sentence, the candidate that failed least) when nothing passed."""
    tried = [c for c in failed if not c.skipped]
    if not tried:
        return "no candidate could be tried", None
    best = min(tried, key=lambda c: (c.errors, c.diff, c.k))
    groups: dict[str, int] = {}
    for c in tried:
        key = _norm_error(c.first_error)
        if key:
            groups[key] = groups.get(key, 0) + 1
    if groups:
        key, count = max(groups.items(), key=lambda kv: kv[1])
        if count >= 2:
            shown = next(c.first_error for c in tried
                         if _norm_error(c.first_error) == key)
            return (f"{count} of {len(tried)} candidates fail the same way "
                    f"— {shown[:200]} — which hints that the test or the "
                    f"request, not the code, may be the problem", best)
    return (f"all {len(tried)} candidates fail, in "
            f"{len(groups) or len(tried)} different ways", best)


_NUMS = re.compile(r"0x[0-9a-f]+|\d+(\.\d+)?", re.I)


def _norm_error(message: str) -> str:
    """The failure without its values: the same assertion failing with
    other numbers is the same failure."""
    return _NUMS.sub("#", " ".join((message or "").split()))[:160]


def shared_inputs(*, module_code: str, func: str, module_path: str,
                  request: str, test_sources: Sequence[str]
                  ) -> tuple[list[tuple], list[str]]:
    """(argument tuples, where they came from) — spec vectors first, the
    literal calls in the tests, then values from the signature."""
    out: list[tuple] = []
    seen: set[str] = set()
    sources: list[str] = []

    def add(args: tuple, source: str) -> None:
        r = repr(args)
        if r in seen or len(out) >= MAX_INPUTS:
            return
        try:
            ast.literal_eval(r)
        except (ValueError, SyntaxError):
            return                       # only literals cross to the child
        seen.add(r)
        out.append(args)
        if source not in sources:
            sources.append(source)

    try:
        vectors = specvectors.extract(request or "", [module_path])
    except Exception:                                    # noqa: BLE001
        vectors = []
    for v in vectors:
        if v.kind == "call" and v.name == func:
            try:
                args = ast.literal_eval(f"({v.args},)")
            except (ValueError, SyntaxError):
                continue
            add(tuple(args), "the request's own examples")
    for text in test_sources:
        for args in literal_calls(text, func):
            add(args, "the literal arguments the tests call it with")
    sig = properties.signature(module_code, func)
    if sig is not None:
        for args in properties.cases(sig[1], n=20):
            add(args, "values made from its signature")
    return out, sources


def literal_calls(code: str, func: str) -> list[tuple]:
    """The argument tuples of every call to ``func`` in ``code`` whose
    arguments are all literals and that passes no keyword."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.keywords:
            continue
        f = node.func
        name = (f.id if isinstance(f, ast.Name) else
                f.attr if isinstance(f, ast.Attribute) else "")
        if name != func:
            continue
        try:
            out.append(tuple(ast.literal_eval(a) for a in node.args))
        except (ValueError, SyntaxError, TypeError):
            continue
    return out


def searchable(code: str, target: str) -> str:
    """"" when ``target`` in ``code`` may be searched, else why not."""
    from . import symedit
    idx = symedit.index(code)
    if idx is None:
        return "the file does not parse"
    span = idx.get(target)
    if span is None:
        return f"{target} is not a definition of the file"
    if span.kind not in ("function", "method"):
        return f"{target} is a {span.kind}, not a function"
    if span.end - span.start > MAX_DEF_LINES:
        return (f"{target} is {span.end - span.start} lines, over the "
                f"{MAX_DEF_LINES}-line cap for one unit")
    return ""


# --------------------------------------------------------------------------
# the scratch copy
# --------------------------------------------------------------------------

def _copy_project(fs: Any) -> int:
    try:
        every = fs.list("*")
    except Exception:                                    # noqa: BLE001
        return 0
    copied = total = 0
    for raw in sorted(every):
        rel = str(raw).replace("\\", "/")
        parts = rel.split("/")
        if any(p.startswith(_SKIP_DIRS) or p in _SKIP_DIRS
               for p in parts[:-1]) or parts[-1].startswith(".cc_"):
            continue
        try:
            data = fs.read_bytes(rel)
        except Exception:                                # noqa: BLE001
            continue
        total += len(data)
        if total > MAX_COPY_BYTES:
            return 0
        fs.write_bytes(f"{WORK}/{rel}", data)
        copied += 1
    return copied


def _clear(fs: Any) -> None:
    try:
        for p in fs.list(f"{WORK}/*"):
            rel = str(p).replace("\\", "/")
            if rel.startswith(WORK + "/"):
                try:
                    fs.delete(rel)
                except Exception:                        # noqa: BLE001
                    pass
    except Exception:                                    # noqa: BLE001
        pass


def _outputs(fs: Any, ex: Any, py: str, module: str, func: str,
             inputs: Sequence[tuple]) -> tuple | None:
    """What the candidate in the scratch copy gives on ``inputs``."""
    from . import faultloc
    root = faultloc.join(fs.root(), WORK)
    spec_rel = f"{STATE_DIR}/inputs.json"
    try:
        if not fs.exists(SCRIPT_REL) or fs.read(SCRIPT_REL) != SCRIPT:
            fs.write(SCRIPT_REL, SCRIPT)
        fs.write(spec_rel, json.dumps({"module": module, "func": func,
                                       "inputs": [repr(a) for a in inputs]}))
        if fs.exists(OUT_REL):
            fs.delete(OUT_REL)
        ex.run([py, faultloc.join(fs.root(), SCRIPT_REL),
                faultloc.join(fs.root(), spec_rel),
                faultloc.join(fs.root(), OUT_REL)],
               cwd=root, timeout=RUN_TIMEOUT_S,
               env=faultloc.child_env(root))
        got = json.loads(fs.read(OUT_REL))
    except Exception:                                    # noqa: BLE001
        return None
    return tuple(str(x) for x in got) if isinstance(got, list) else None


# --------------------------------------------------------------------------
# the search, for the loop
# --------------------------------------------------------------------------

def search(*, loop: Any, task: Any, code: str, target: str,
           messages: Sequence[Any], n: int, base_temperature: float,
           apply: Callable[[str], str | None], request: str,
           attempt: int = 0) -> Selection:
    """Ask, filter, agree. ``apply(reply_text)`` puts one reply into the
    file and returns the whole file, or None when it cannot be placed.
    Never writes the project: the chosen candidate is returned for the
    loop to write and verify through its own transaction."""
    from . import faultloc, runner
    from .ports import LocalFileSystem
    t0 = time.monotonic()
    sel = Selection()
    fs, ex = loop.host.fs, loop.host.exec
    root = str(fs.root() or "")
    if not root or not os.path.isdir(root):
        sel.skipped = "the project is not a folder on disk to copy"
        return sel
    py = faultloc.interpreter(ex)
    caps = loop._capabilities()
    slots = int(getattr(caps, "parallel_slots", 1) or 1)
    if slots <= 1:
        n = min(n, 3)
    seed_base = loop.config.seed if loop.config.seed is not None else 0
    plan = settings_for(max(2, n), base_temperature, seed_base)
    # -- ask ---------------------------------------------------------------
    replies: dict[int, Any] = {}
    if slots > 1:
        import concurrent.futures as _fut
        with _fut.ThreadPoolExecutor(max_workers=min(slots,
                                                     len(plan))) as pool:
            jobs = {pool.submit(loop._complete, list(messages),
                                temperature=t, seed=s): k
                    for k, (t, s) in enumerate(plan, 1)}
            for job in _fut.as_completed(jobs):
                try:
                    replies[jobs[job]] = job.result()
                except Exception as exc:                 # noqa: BLE001
                    from .errors import Cancelled
                    if isinstance(exc, Cancelled):
                        raise
    for k, (t, s) in enumerate(plan, 1):
        if k not in replies:
            loop._check_cancel(f"search and select, {task.path}")
            replies[k] = loop._complete(list(messages), temperature=t,
                                        seed=s)
    sel.model_calls = len(replies)
    # -- the candidates ------------------------------------------------------
    from .personas import strip_think
    seen_codes: set[str] = set()
    for k, (t, s) in enumerate(plan, 1):
        c = Candidate(k=k, temperature=t, seed=s, completion=replies.get(k))
        sel.candidates.append(c)
        comp = c.completion
        loop._journal_call(task, attempt, comp, messages, f"search and select, candidate "
                                           f"{k}", temperature=t, seed=s)
        if comp is None or getattr(comp, "finish_reason", "") in (
                "error", "cut", "cancelled"):
            c.skipped = "no usable reply"
            continue
        whole = apply(strip_think(comp.text or ""))
        if not whole:
            c.skipped = "the reply could not be placed"
            continue
        key = " ".join(whole.split())
        if key in seen_codes:
            c.skipped = "the same code as an earlier candidate"
            continue
        if key == " ".join(code.split()):
            c.skipped = "the file unchanged"
            continue
        seen_codes.add(key)
        from . import guard
        if guard.blocked(guard.scan(whole, "python", True)):
            c.skipped = "refused by the static screen"
            continue
        c.code = whole
        c.diff = diff_size(code, whole)
    # -- filter, in a scratch copy -----------------------------------------
    tried = [c for c in sel.candidates if c.code]
    if not tried:
        sel.why = "no candidate could be placed in the file"
        sel.seconds = round(time.monotonic() - t0, 2)
        return sel
    _clear(fs)
    try:
        if not _copy_project(fs):
            sel.skipped = "the project could not be copied to the scratch " \
                          "folder"
            return sel
        work = faultloc.join(root, WORK)
        cfs = LocalFileSystem(work)
        spec_test = loop.spec_tests.get(task.path, "")
        for c in tried:
            loop._check_cancel(f"search and select, {task.path}")
            cfs.write(task.path, c.code)
            try:
                res = runner.verify(
                    c.code, "python", fs=cfs, ex=ex,
                    stem=task.path.rsplit("/", 1)[-1].rsplit(".", 1)[0],
                    path=task.path, workdir=work,
                    project_mode=loop.config.project_mode,
                    test_source=(cfs.read(task.test_path)
                                 if task.test_path and cfs.exists(
                                     task.test_path) else ""),
                    timeouts=loop.config.timeouts, test_path=task.test_path,
                    known_failing=loop.config.known_failing,
                    spec_test_path=spec_test, values=False,
                    skip_guard=True)
            except Exception as exc:                     # noqa: BLE001
                c.skipped = f"it could not be verified: {exc}"
                continue
            sel.runs += 1
            c.ok = bool(res.ok)
            errs = [d for d in res.diagnostics if d.is_error]
            c.errors = len(errs)
            c.summary = res.summary()
            c.diagnostics = tuple(res.diagnostics)
            if errs:
                c.first_error = errs[0].message
                c.error_file = (errs[0].file or "").replace("\\", "/")
        survivors = [c for c in tried if c.ok]
        # -- agree ---------------------------------------------------------
        if len(survivors) >= 2 and "." not in target:
            tests = []
            for p in (task.test_path, spec_test):
                if p and cfs.exists(p):
                    tests.append(cfs.read(p))
            inputs, sources = shared_inputs(
                module_code=code, func=target, module_path=task.path,
                request=request, test_sources=tests)
            sel.inputs, sel.input_sources = len(inputs), sources
            if inputs and py:
                module = task.path[:-3].replace("/", ".")
                for c in survivors:
                    cfs.write(task.path, c.code)
                    c.outputs = _outputs(fs, ex, py, module, target, inputs)
                    sel.runs += 1
        sel.chosen, sel.why = agree(survivors)
        if sel.chosen is None:
            sel.evidence, _best = evidence(tried)
    finally:
        _clear(fs)
    if sel.chosen is not None and sel.inputs:
        sel.why += (f" — on {sel.inputs} shared input(s) from "
                    f"{', '.join(sel.input_sources)}")
    sel.seconds = round(time.monotonic() - t0, 2)
    return sel


def save_evidence(fs: Any, path: str, sentence: str) -> None:
    """For Triage: the module's last all-fail sentence."""
    try:
        data = json.loads(fs.read(EVIDENCE_REL)) if fs.exists(
            EVIDENCE_REL) else {}
    except Exception:                                    # noqa: BLE001
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[path] = {"sentence": sentence, "at": time.strftime("%Y-%m-%d %H:%M")}
    try:
        fs.write(EVIDENCE_REL, json.dumps(data, indent=1))
    except Exception:                                    # noqa: BLE001
        pass


def load_evidence(fs: Any) -> dict:
    try:
        data = json.loads(fs.read(EVIDENCE_REL))
    except Exception:                                    # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}
