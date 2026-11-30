# SPDX-License-Identifier: Apache-2.0
"""The acceptance ledger — did the operator get what they asked for?

Passing tests answer "does the code agree with its tests". The operator's
question is "did I get what I asked for", and nothing at the close of a
build answered it (NEXT_PLAN_20261129 §7): `constraints.py` pins the hard
requirements into every prompt, and no step reported, per requirement,
whether anything checked it.

`build` makes one row per thing the request asked for, in the request's
own words:

* every **hard requirement** (`constraints.py`: the MUST / NEVER / DO NOT
  sentences, word for word);
* every **decision** the operator confirmed in the interview;
* every **example** the request states outright (`specvectors.py`);
* every **reproducer** of a fault the operator described in words
  (`repro.py`), and every **check** written for a requirement.

and gives each one status, with its evidence:

* **proven** — a named test that checks it passed (or a rule's scan of
  the code found nothing against it);
* **contradicted** — that test fails (or the scan found the code breaking
  it);
* **not checked** — nothing checks it. A first-class answer, never hidden
  and never counted as passed; Triage offers each one as an item: *write
  a check for this*.

MAPPING A ROW TO ITS EVIDENCE is deterministic where it can be: an example
is its own test (the vector file the harness wrote); a reproducer or a
check is its own test; "no network" and "standard library only" are scans
of the imports. Otherwise ONE structured model call is asked which test
checks which requirement and must QUOTE THE TEST'S ASSERTION — and the
quote is checked against that test's own source, as `adjudicate.py`
checks its quotes against the request. No quote, no credit.

THE TESTS ARE RUN ONCE, each on its own (faultloc's runner), so a row is
proven by ITS test passing, not by its file being green. The mutation
check's result for the test's file is shown beside it: a test that let
deliberate bugs through is weak evidence, and the row says so.

Written to `ACCEPTANCE.md` (the operator's page) and
`.cc_state/acceptance.json` (the rows, read back by Triage and by the next
refresh), with an `acceptance` journal event that holds every row, what
the mapping cost and how long it took.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import re
import sys
import time
from typing import Any

from . import constraints as constraints_mod
from . import faultloc, langs, repro, runner, specvectors

VIEW_PATH = "ACCEPTANCE.md"
STATE_PATH = ".cc_state/acceptance.json"
STATUSES = ("proven", "contradicted", "not checked")
#: A quote shorter than this proves nothing.
MIN_QUOTE_CHARS = 8
#: The tests shown to the mapping call, at most, and their listing's size.
MAX_TESTS_SHOWN = 60
LISTING_CHARS = 9000
TEST_TIMEOUT_S = 120.0

_NETWORK_RULE = re.compile(
    r"\b(offline|no\s+network|no\s+internet|without\s+(the\s+)?(internet|"
    r"network)|never\s+connect|no\s+online|no\s+web\s+(calls?|requests?)|"
    r"must\s+not\s+(use\s+the\s+)?(network|internet))\b", re.I)
_NETWORK_MODULES = frozenset((
    "socket", "ssl", "urllib", "urllib2", "urllib3", "http", "httplib",
    "requests", "httpx", "aiohttp", "ftplib", "smtplib", "poplib", "imaplib",
    "telnetlib", "websocket", "websockets", "paramiko", "xmlrpc",
    "socketserver", "asyncssh", "grpc", "pycurl"))
_STDLIB_RULE = re.compile(
    r"\b(standard\s+library\s+only|only\s+the\s+standard\s+library|stdlib\s+"
    r"only|no\s+third[-\s]party|no\s+(external\s+)?(dependencies|packages|"
    r"libraries)|(do\s+not|don['’]t|never|must\s+not)\s+(add|use|install)\s+"
    r"(any\s+)?(new\s+)?(external\s+|third[-\s]party\s+)?(dependencies|"
    r"packages|libraries|modules))\b", re.I)
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
_SKIP = (".cc_", ".git", "__pycache__", ".venv", "venv", "env",
         "node_modules", "site-packages", "build", "dist")

_MAP_SCHEMA = ('{"map": [{"n": 1, "test": "tests/test_x.py::TestX.test_y", '
               '"quote": "self.assertEqual(f(2), 4)"}]}')


# --------------------------------------------------------------------------
# the data
# --------------------------------------------------------------------------

@dataclass
class Row:
    """One thing the request asked for, and what shows it was done."""
    said: str
    kind: str                     # requirement | decision | example | reproducer
    status: str = "not checked"
    evidence: str = ""
    how: str = ""                 # how the evidence was found
    tests: list = field(default_factory=list)   # "file::Class.test"
    quote: str = ""               # the assertion the mapping quoted
    file: str = ""                # the module it is about, when known
    note: str = ""                # the mutation check, beside the test
    key: str = ""
    #: how independently of the code its test was written (§5)
    independent: str = ""

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Row:
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(d).items() if k in names})


@dataclass
class Ledger:
    rows: list = field(default_factory=list)
    made: str = ""
    source: str = ""              # the session that made it
    seconds: float = 0.0
    runs: int = 0                 # test runs
    model_calls: int = 0
    notes: list = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in STATUSES}
        for r in self.rows:
            out[r.status] = out.get(r.status, 0) + 1
        return out

    def headline(self) -> str:
        """The sentence a non-coder can act on."""
        n = len(self.rows)
        if not n:
            return ("the request states no requirement, decision or example "
                    "this ledger could list")
        c = self.counts()
        thing = "thing" if n == 1 else "things"
        verb = "is" if c["proven"] == 1 else "are"
        bits = [f"{c['proven']} of {n} {thing} you asked for {verb} proven"]
        if c["contradicted"]:
            bits.append(f"{c['contradicted']} "
                        f"{'is' if c['contradicted'] == 1 else 'are'} "
                        f"contradicted by the code")
        if c["not checked"]:
            bits.append(f"{c['not checked']} "
                        f"{'was' if c['not checked'] == 1 else 'were'} not "
                        f"checked")
        return "; ".join(bits)

    def as_dict(self) -> dict:
        return {"rows": [r.as_dict() for r in self.rows], "made": self.made,
                "source": self.source, "seconds": self.seconds,
                "runs": self.runs, "model_calls": self.model_calls,
                "notes": list(self.notes)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Ledger:
        return cls(rows=[Row.from_dict(r) for r in d.get("rows") or ()
                         if isinstance(r, Mapping)],
                   made=str(d.get("made", "")),
                   source=str(d.get("source", "")),
                   seconds=float(d.get("seconds") or 0),
                   runs=int(d.get("runs") or 0),
                   model_calls=int(d.get("model_calls") or 0),
                   notes=list(d.get("notes") or ()))


def key_of(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def load(fs: Any) -> Ledger | None:
    try:
        if not fs.exists(STATE_PATH):
            return None
        return Ledger.from_dict(json.loads(fs.read(STATE_PATH)))
    except Exception:                                    # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# the rows
# --------------------------------------------------------------------------

def _rows_from_request(request: str, planned: Sequence[str],
                       fs: Any) -> tuple[list[Row], list[str]]:
    notes: list[str] = []
    rows: list[Row] = []
    seen: dict[str, Row] = {}
    _rest, decisions = constraints_mod.split_decisions(request)
    decided = {key_of(d)[:120] for d in decisions}
    found = constraints_mod.extract(request)
    for item in found.items:
        k = key_of(item)
        kind = "decision" if k[:120] in decided or any(
            k.startswith(d[:60]) for d in decided if d) else "requirement"
        r = Row(said=item, kind=kind, key=k)
        rows.append(r)
        seen[k] = r
    if found.more:
        notes.append(f"{found.more} more requirement sentence(s) in the "
                     f"request were past the first "
                     f"{constraints_mod.MAX_CONSTRAINTS} and are not listed")
    # the request's own examples: their test is the vector file
    try:
        vectors = specvectors.extract(request, planned)
    except Exception:                                    # noqa: BLE001
        vectors = []
    for module, items in specvectors.by_module(vectors).items():
        test = specvectors.test_path_for(module, "tests")
        here = _exists(fs, test)
        for i, v in enumerate(items, 1):
            k = key_of(v.quote)
            r = seen.get(k)
            if r is None:
                r = Row(said=" ".join(v.quote.split()), kind="example",
                        key=k, file=module)
                rows.append(r)
                seen[k] = r
            r.file = r.file or module
            if here:
                r.tests.append(f"{test}::SpecVectors."
                               f"{specvectors.test_name(i, v)}")
                r.how = "the request's own example, as a test"
            elif not r.evidence:
                r.evidence = (f"its example ({v.describe()}) has no test: "
                              f"{test} was not written")
    return rows, notes


def _rows_from_written(fs: Any, rows: list[Row]) -> None:
    """Reproducers and checks on disk: each is its own evidence."""
    by_key = {r.key: r for r in rows}
    for path, kind, words in repro.written_files(fs):
        if not words:
            continue
        try:
            names = repro.test_names(fs.read(path))
        except Exception:                                # noqa: BLE001
            names = []
        tests = [f"{path}::{n}" for n in names]
        k = key_of(words)
        r = by_key.get(k)
        if r is None:
            r = Row(said=words, kind="reproducer" if kind == "repro"
                    else "requirement", key=k)
            rows.append(r)
            by_key[k] = r
        r.tests = tests
        r.quote = ""
        r.how = ("the reproducer of a fault you described" if kind == "repro"
                 else "a check written for it")


def _rows_from_properties(fs: Any, rows: list[Row]) -> None:
    """The property files (properties.py): each test is its rule's
    evidence; a rule already listed (a "never negative" is a requirement
    too) gets the test, any other becomes a row of its own."""
    from . import properties
    by_key = {r.key: r for r in rows}
    for path in faultloc.test_files(fs):
        try:
            text = fs.read(path)
        except Exception:                                # noqa: BLE001
            continue
        if not properties.is_property_file(text[:400]):
            continue
        module = _module_imported(fs, text)
        for name, quote in properties.quotes_in(text):
            k = key_of(quote)
            r = by_key.get(k)
            if r is None:
                r = Row(said=quote, kind="rule", key=k, file=module)
                rows.append(r)
                by_key[k] = r
            r.file = r.file or module
            tid = f"{path}::{name}"
            if tid not in r.tests:
                r.tests.append(tid)
            r.how = ("a rule the request states, checked over many inputs"
                     if not r.how else r.how)


def _module_imported(fs: Any, text: str) -> str:
    m = re.search(r"^import\s+([\w.]+)\s+as\s+_m\s*$", text or "", re.M)
    if not m:
        return ""
    cand = m.group(1).replace(".", "/") + ".py"
    return cand if _exists(fs, cand) else ""


def _judge_rule(session: Any, row: Row, request: str) -> bool:
    """A failing PROPERTY is put to the judge with its quote before the
    code is blamed (§8): the rule may be loose, or misread."""
    loop = getattr(session, "loop", None)
    judge = getattr(loop, "_adjudicate", None)
    if not callable(judge) or not row.file:
        return False
    from .types import Diagnostic, Task
    test = row.tests[0].partition("::")[0]
    diag = Diagnostic(file=test, line=0, severity="failure", code="test",
                      tool="property", message=row.evidence[:600])
    try:
        verdict, asked = judge(Task(id=f"prop-{key_of(test)[:20]}",
                                     path=test, purpose="property tests"),
                                row.file, (diag,), request, 0)
    except Exception as exc:                             # noqa: BLE001
        from .errors import BudgetExceeded, Cancelled
        if isinstance(exc, (Cancelled, BudgetExceeded)):
            raise
        return False
    if verdict is None:
        return False
    if verdict.test_is_wrong:
        row.status = "not checked"
        row.evidence = (f"its property test failed, and the judge ruled the "
                        f"TEST wrong — {verdict.describe()}")
    elif getattr(verdict, "verdict", "") == "code" \
            and getattr(verdict, "checked", False):
        row.evidence += f" — the judge agrees the code is wrong: " \
                        f"{verdict.describe()}"
    else:
        row.evidence += f" — the judge could not decide: {verdict.describe()}"
    return bool(asked)


# --------------------------------------------------------------------------
# rules: what a scan of the imports can say
# --------------------------------------------------------------------------

def _exists(fs: Any, path: str) -> bool:
    try:
        return bool(path) and fs.exists(path)
    except Exception:                                    # noqa: BLE001
        return False


def _sources(fs: Any) -> list[str]:
    try:
        every = fs.list("**/*.py") + fs.list("*.py")
    except Exception:                                    # noqa: BLE001
        return []
    out = []
    for p in sorted({p.replace("\\", "/") for p in every}):
        if any(part.startswith(_SKIP) or part in _SKIP
               for part in p.split("/")[:-1]):
            continue
        if runner.is_test_path(p) or p.startswith(("tests/", "test/")):
            continue
        out.append(p)
    return out


def _imports(code: str) -> list[tuple[str, int]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name.split(".")[0], node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module \
                and not node.level:
            out.append((node.module.split(".")[0], node.lineno))
    return out


def _scan(fs: Any, row: Row, sources: Sequence[str]) -> bool:
    """Apply a rule to the row; True when one applied."""
    if _NETWORK_RULE.search(row.said):
        wanted, what = _NETWORK_MODULES, "a network library"
    elif _STDLIB_RULE.search(row.said):
        wanted, what = None, "a package outside the standard library"
    else:
        return False
    if not sources:
        return False
    local = {p.split("/")[0].removesuffix(".py") for p in sources}
    local |= {p.rsplit("/", 1)[-1].removesuffix(".py") for p in sources}
    hits = []
    for path in sources:
        try:
            code = fs.read(path)
        except Exception:                                # noqa: BLE001
            continue
        for name, line in _imports(code):
            bad = (name in wanted if wanted is not None
                   else name not in _STDLIB and name not in local)
            if bad:
                hits.append(f"{path}:{line} imports `{name}`")
    row.how = "a scan of every source file's imports"
    if hits:
        row.status = "contradicted"
        row.evidence = (f"{what} is imported: {'; '.join(hits[:4])}"
                        + (" …" if len(hits) > 4 else ""))
        row.file = hits[0].split(":", 1)[0]
    else:
        row.status = "proven"
        row.evidence = (f"no source file imports {what} "
                        f"({len(sources)} file(s) read) — a scan of the "
                        f"imports, not a run")
    return True


# --------------------------------------------------------------------------
# the tests: listed for the mapping, quotes checked, run once
# --------------------------------------------------------------------------

@dataclass
class _Test:
    file: str
    name: str                     # Class.test or test
    source: str
    asserts: list

    @property
    def id(self) -> str:
        return f"{self.file}::{self.name}"


def _norm(text: str) -> str:
    t = (text or "").replace("“", '"').replace("”", '"')
    t = t.replace("‘", "'").replace("’", "'").replace('"', "'")
    return " ".join(t.split()).strip(" .;")


def tests_in(fs: Any, path: str) -> list[_Test]:
    try:
        code = fs.read(path)
        tree = ast.parse(code)
    except Exception:                                    # noqa: BLE001
        return []
    out: list[_Test] = []

    def add(node: Any, name: str) -> None:
        src = ast.get_source_segment(code, node) or ""
        asserts = [" ".join(ln.split()) for ln in src.splitlines()
                   if "assert" in ln or "raises" in ln][:4]
        out.append(_Test(path, name, src, asserts))
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and item.name.startswith("test"):
                    add(item, f"{node.name}.{item.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name.startswith("test"):
            add(node, node.name)
    return out


def quote_checks(quote: str, test: _Test) -> bool:
    """The quote is an assertion, and it is in that test's own source."""
    q = _norm(quote)
    if len(q) < MIN_QUOTE_CHARS or not ("assert" in q or "raises" in q):
        return False
    return q in _norm(test.source)


def _candidate_tests(fs: Any) -> list[_Test]:
    """The project's own tests — not the ones whose rows are already
    deterministic (vectors, reproducers, checks)."""
    out: list[_Test] = []
    for path in faultloc.test_files(fs):
        try:
            head = fs.read(path)[:400]
        except Exception:                                # noqa: BLE001
            continue
        if specvectors.is_vector_file(head) or repro.said_in(head)[0]:
            continue
        out += tests_in(fs, path)
    return out


def _map_with_model(session: Any, ledger: Ledger, rows: list[Row],
                    tests: list[_Test]) -> None:
    """ONE structured call: which listed test checks which requirement,
    with the assertion quoted. Every quote is checked."""
    from . import personas, structured
    shown = tests[:MAX_TESTS_SHOWN]
    listing, budget = [], LISTING_CHARS
    for t in shown:
        line = f"- {t.id}\n" + "".join(f"      {a}\n" for a in t.asserts)
        if len(line) > budget:
            break
        budget -= len(line)
        listing.append(line)
    if not listing:
        return
    wanted = "\n".join(f"{i}. {r.said}" for i, r in enumerate(rows, 1))
    task = ("Below are things the request requires (numbered) and the "
            "project's tests, each with its assertions. For each requirement "
            "that one of these tests CHECKS, give the test's id exactly as "
            "listed and copy, word for word, the assertion line in it that "
            "checks the requirement. Leave out every requirement no test "
            "checks — do not guess, and do not credit a test that only runs "
            "the code without asserting the requirement.")
    try:
        got = structured.ask(
            session, personas.JUDGE, task, keys=("map",),
            example=_MAP_SCHEMA, temperature=0.1, max_tokens=1200,
            extra=(f"[THE REQUIREMENTS]\n{wanted}",
                   "[THE TESTS]\n" + "".join(listing)),
            cancel=getattr(session, "cancel_token", None))
    except Exception as exc:                             # noqa: BLE001
        from .errors import BudgetExceeded, Cancelled
        if isinstance(exc, (Cancelled, BudgetExceeded)):
            raise
        ledger.notes.append(f"the mapping call failed: {exc}")
        return
    ledger.model_calls += got.attempts
    if not got.ok:
        ledger.notes.append(f"the mapping call's reply could not be read "
                            f"({got.problem}); those rows are not checked")
        return
    by_id = {t.id: t for t in tests}
    refused = 0
    for entry in got.data.get("map") or ():
        if not isinstance(entry, Mapping):
            continue
        try:
            n = int(entry.get("n"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(rows):
            continue
        t = by_id.get(str(entry.get("test", "")).replace("\\", "/").strip())
        quote = str(entry.get("quote", "") or "")
        if t is None or not quote_checks(quote, t):
            refused += 1
            continue
        r = rows[n - 1]
        if t.id not in r.tests:
            r.tests.append(t.id)
        r.quote = " ".join(quote.split())
        r.how = "the model named the test, and its quote of the assertion " \
                "was found in it"
    if refused:
        ledger.notes.append(f"{refused} mapping(s) were refused: the test "
                            f"was not one listed, or the quoted assertion "
                            f"was not in it — no quote, no credit")


def _outcomes(session: Any, files: Sequence[str], ledger: Ledger
              ) -> tuple[dict[tuple[str, str], tuple[str, str]], dict[str, bool]]:
    """({(file, Class.test): (outcome, message)}, {file: passed}) — each
    test run on its own; a file that cannot be is run whole."""
    fs, ex = session.host.fs, session.host.exec
    per: dict[tuple[str, str], tuple[str, str]] = {}
    whole: dict[str, bool] = {}
    py = [f for f in files if langs.id_for_path(f) == "python"]
    if py:
        m = faultloc.measure(fs, ex, files=py, timeout=TEST_TIMEOUT_S)
        ledger.runs += 1
        for file, tid, outcome, message in m.outcomes:
            parts = tid.split(".")
            for n in (2, 1):
                if len(parts) >= n:
                    per[(file, ".".join(parts[-n:]))] = (outcome, message)
        if m.load_errors:
            ledger.notes.append("a test file could not be imported: "
                                + m.load_errors[0])
    ran = {f for f, _n in per}
    for f in files:
        if f in ran:
            continue
        try:
            r = runner.run_tests(langs.id_for_path(f) or "python", fs=fs,
                                 ex=ex, test_path=f, path="",
                                 timeout=TEST_TIMEOUT_S,
                                 check_elsewhere=False)
            ledger.runs += 1
            whole[f] = bool(r.ok)
        except Exception as exc:                         # noqa: BLE001
            ledger.notes.append(f"{f} could not be run: {exc}")
    return per, whole


def _judge(row: Row, per: Mapping, whole: Mapping) -> None:
    passed, failed, missing = [], [], []
    for tid in row.tests:
        file, _, name = tid.partition("::")
        got = per.get((file, name))
        if got is not None:
            (passed if got[0] == "pass" else failed).append((tid, got))
        elif file in whole:
            (passed if whole[file] else missing).append((tid, None))
        else:
            missing.append((tid, None))
    if failed:
        row.status = "contradicted"
        tid, (outcome, msg) = failed[0]
        row.evidence = (f"{tid} {'fails' if outcome == 'fail' else outcome}"
                        + (f": {msg[:160]}" if msg else "")
                        + (f" (and {len(failed) - 1} more)" if len(failed) > 1
                           else ""))
    elif passed and not missing:
        row.status = "proven"
        names = ", ".join(t for t, _g in passed[:3])
        row.evidence = (f"{names} pass{'es' if len(passed) == 1 else ''}"
                        + (f" (and {len(passed) - 3} more)"
                           if len(passed) > 3 else "")
                        + (" — run as a whole file; the test could not be "
                           "run on its own" if all(g is None
                                                   for _t, g in passed)
                           else ""))
    else:
        row.status = "not checked"
        row.evidence = (f"its test {missing[0][0]} did not run here"
                        if missing else row.evidence
                        or "nothing checks it")


def _mutation_note(session: Any, row: Row) -> None:
    files = {t.partition("::")[0] for t in row.tests}
    bits = []
    for rep in getattr(session, "mutation", None) or ():
        if getattr(rep, "test_path", "") not in files:
            continue
        tried = len(getattr(rep, "tried", ()) or ())
        if not tried:
            continue
        survived = len(getattr(rep, "survivors", ()) or ())
        if survived:
            bits.append(f"{rep.test_path} let {survived} of {tried} "
                        f"deliberate bugs in {rep.path} through — weak "
                        f"evidence")
        else:
            bits.append(f"{rep.test_path} caught all {tried} deliberate "
                        f"bugs in {rep.path}")
    row.note = "; ".join(bits)


# --------------------------------------------------------------------------
# the ledger
# --------------------------------------------------------------------------

def _request_of(session: Any) -> str:
    plan = getattr(session, "plan", None)
    text = getattr(plan, "request", "") if plan is not None else ""
    if text:
        return text
    fs = session.host.fs
    try:
        return fs.read("BUILD_SPEC.md") if fs.exists("BUILD_SPEC.md") else ""
    except Exception:                                    # noqa: BLE001
        return ""


def build(session: Any, *, request: str | None = None,
          use_model: bool = False) -> Ledger:
    """Every row, its evidence found and its test run. Never raises for a
    missing piece: each absence is a note or a "not checked" row."""
    t0 = time.monotonic()
    fs = session.host.fs
    ledger = Ledger(made=time.strftime("%Y-%m-%d %H:%M"),
                    source=getattr(session, "id", ""))
    text = request if request is not None else _request_of(session)
    plan = getattr(session, "plan", None)
    planned = [t.path for t in plan.tasks] if plan is not None else []
    previous = load(fs)
    rows: list[Row] = []
    if text.strip():
        rows, notes = _rows_from_request(text, planned, fs)
        ledger.notes += notes
    elif previous is not None:
        # no request to read: the rows the last ledger listed
        for old in previous.rows:
            if old.kind != "reproducer":
                rows.append(Row(said=old.said, kind=old.kind, key=old.key,
                                file=old.file))
        ledger.notes.append("the request was not available; the rows are "
                            "the last ledger's")
    _rows_from_written(fs, rows)
    _rows_from_properties(fs, rows)
    sources = _sources(fs)
    # a mapping the last ledger found is kept while its quote still checks
    old = {r.key: r for r in previous.rows} if previous is not None else {}
    tests: list[_Test] | None = None
    unmapped: list[Row] = []
    for r in rows:
        if r.tests or r.kind in ("example", "reproducer", "rule"):
            continue
        if _scan(fs, r, sources):
            continue
        prev = old.get(r.key)
        if prev is not None and prev.tests and prev.quote:
            if tests is None:
                tests = _candidate_tests(fs)
            by_id = {t.id: t for t in tests}
            t = by_id.get(prev.tests[0])
            if t is not None and quote_checks(prev.quote, t):
                r.tests, r.quote, r.how = [t.id], prev.quote, prev.how
                continue
        unmapped.append(r)
    if unmapped:
        if tests is None:
            tests = _candidate_tests(fs)
        if not tests:
            ledger.notes.append("the project has no tests of its own to map "
                                "the requirements to")
        elif use_model:
            _map_with_model(session, ledger, unmapped, tests)
        else:
            ledger.notes.append(f"{len(unmapped)} requirement(s) were not "
                                f"mapped to a test: the mapping is a model "
                                f"call, and it is off for this host")
    files = sorted({t.partition("::")[0] for r in rows for t in r.tests})
    per, whole = _outcomes(session, files, ledger) if files else ({}, {})
    known = dict(getattr(session, "test_independence", None) or {})
    was = {r.key: r.independent for r in previous.rows} \
        if previous is not None else {}
    for r in rows:
        if r.tests:
            _judge(r, per, whole)
            _mutation_note(session, r)
            files = [t.partition("::")[0] for t in r.tests]
            labels = sorted({known[f] for f in files if f in known})
            r.independent = "; ".join(labels) or was.get(r.key, "")
            if r.how.startswith("the request's own example") or \
                    r.how.startswith("a rule the request states"):
                r.independent = r.independent or \
                    "independent (written by rule from the request)"
            if r.status == "contradicted" and use_model and any(
                    "::Properties." in t for t in r.tests):
                if _judge_rule(session, r, text):
                    ledger.model_calls += 1
        elif r.status == "not checked" and not r.evidence:
            r.evidence = "nothing checks it"
    ledger.rows = rows
    ledger.seconds = round(time.monotonic() - t0, 2)
    return ledger


def markdown(ledger: Ledger) -> str:
    lines = ["# Acceptance — did you get what you asked for?", "",
             f"**{ledger.headline()[:1].upper()}{ledger.headline()[1:]}.**",
             "",
             f"Made {ledger.made}" + (f" by build `{ledger.source}`"
                                      if ledger.source else "")
             + ". This page is regenerated; edit the request, not this "
               "file.", ""]
    if ledger.rows:
        lines += ["| The request said | Status | Evidence |",
                  "|---|---|---|"]
        for r in ledger.rows:
            status = {"proven": "**proven**",
                      "contradicted": "**contradicted**"}.get(r.status,
                                                              "not checked")
            ev = r.evidence
            if r.quote:
                ev += f" — it asserts `{r.quote}`"
            if r.note:
                ev += f" — {r.note}"
            if r.how:
                ev += f" ({r.how})"
            if r.independent:
                ev += f" — test {r.independent}"
            kind = {"decision": " *(your decision)*",
                    "example": " *(an example)*",
                    "rule": " *(a rule, over many inputs)*",
                    "reproducer": " *(a fault you described)*"}.get(r.kind,
                                                                    "")
            lines.append(f"| {_cell(r.said)}{kind} | {status} | "
                         f"{_cell(ev)} |")
        lines.append("")
    lines += ["**Not checked** is not passed: nothing ran that shows it. "
              "Triage lists each one, and can write a check for it.", ""]
    if not any(r.independent for r in ledger.rows if r.tests):
        lines.append("Whether each test was written independently of the "
                     "code it tests was not recorded for these tests.")
    if ledger.notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in ledger.notes]
    cost = (f"{ledger.runs} test run(s), {ledger.model_calls} model "
            f"call(s), {ledger.seconds:g} s")
    lines += ["", f"_{cost}._", ""]
    return "\n".join(lines)


def _cell(text: str) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def save(session: Any, ledger: Ledger) -> None:
    """The page, the rows, the journal event, the status event, the log."""
    fs = session.host.fs
    try:
        fs.write(VIEW_PATH, markdown(ledger))
        fs.write(STATE_PATH, json.dumps(ledger.as_dict(), indent=1))
    except Exception as exc:                             # noqa: BLE001
        ledger.notes.append(f"the ledger could not be written: {exc}")
    counts = ledger.counts()
    try:
        session.journal.log(
            "acceptance", headline=ledger.headline(), counts=counts,
            seconds=ledger.seconds, runs=ledger.runs,
            model_calls=ledger.model_calls, notes=ledger.notes,
            rows=[{"said": r.said[:200], "kind": r.kind, "status": r.status,
                   "how": r.how, "tests": r.tests[:4], "evidence":
                   r.evidence[:200]} for r in ledger.rows])
    except Exception:                                    # noqa: BLE001
        pass
    try:
        session.host.emit("status", f"acceptance: {ledger.headline()}",
                          {"phase": "acceptance", "counts": counts,
                           "path": VIEW_PATH})
    except Exception:                                    # noqa: BLE001
        pass
    log = getattr(session, "log", None)
    try:
        log.rule("ACCEPTANCE — did you get what you asked for?")
        log.line(f"  {ledger.headline()}")
        for r in ledger.rows:
            log.line(f"  [{r.status}] {r.said[:110]}")
            log.line(f"      {r.evidence[:200]}")
        for n in ledger.notes:
            log.line(f"  note: {n}")
        log.line(f"  ({ledger.runs} test run(s), {ledger.model_calls} model "
                 f"call(s), {ledger.seconds:g} s) — {VIEW_PATH}")
    except Exception:                                    # noqa: BLE001
        pass


def run(session: Any, *, request: str | None = None,
        use_model: bool = False) -> Ledger:
    ledger = build(session, request=request, use_model=use_model)
    save(session, ledger)
    return ledger


def refresh(session: Any, *, use_model: bool = False) -> Ledger | None:
    """After a repair: the ledger again, if the project has one."""
    if load(session.host.fs) is None and not _request_of(session).strip():
        return None
    return run(session, use_model=use_model)
