# SPDX-License-Identifier: Apache-2.0
"""Triage: the layer after a build fails or stalls — a list, then one item
at a time, discussed before any code is written.

Bill, 2026-11-29 (docs/NEXT_PLAN_20261129.md §1): *"When a design fails or
stalls, the code is still in the folder. It should have a tool to analyze
the code and identify what's wrong, make a list for the user to review.
Then, it can via a chat interface work through fixing each, one by one.
Much like I would with you."* And: *"multiple solutions can be discussed
before actually writing new code."*

THE LIST (`diagnose`) — every stage the engine already has, merged:

  1. postmortem    why the BUILD went wrong (the harness's own patterns)
  2. tests         every test file run on its own; each failure an item,
                   and its output read by `nonerror` first (a wrong
                   command or a missing package is not a code error)
  3. speclint      what the REQUEST misspells or states two ways
     interview     what it leaves open (a model call: `deep` only)
  4. bughunt       the tools (lint, format, the index, keep, the type
                   checker); its model pass only when `deep`
  5. audit         its deterministic stages; its model pass when `deep`
  6. the journal   the last build's files that never verified, or were
                   never written

merged (the same file, lines within two of each other and a shared name or
the same message are ONE item, `found_by` all of them), each with a CAUSE
TAG that sends it somewhere different:

  request      a question to the operator, then a pinned decision — never a
               repair
  command      a command to run (or a package to install); no model call
  environment  a tool, interpreter or dependency problem, in a sentence
  harness      the engine wasted the time — reported, and said not to be
               the project's fault
  code         the module is wrong — a repair
  test         the test is wrong (the judge said so) — the TEST is repaired
  unchecked    something the request asked for that nothing checks (the
               acceptance ledger, acceptance.py) — a check is written
               (repro.py): passing proves it, failing makes it a repair
  unfinished   a file never written or never verified — Continue builds it

and ranked with `request` and `command` first: they are the cheapest to
clear, and clearing them dissolves others.

ONE ITEM (`discuss`, `options`, `choose`, `fix`, `recheck`):

* `discuss` is a conversation about the item. Nothing is written.
* `options` asks for two or three approaches, each from a DIFFERENT
  persona (an engineer, a domain expert, a mad scientist), each with how it
  will be verified — an approach nobody can check is refused and asked for
  again. Two that name the same files and the same definitions are merged,
  and the operator is told there was really one. With one model, the list
  says so (the honesty rule of review.py, M41).
* `choose` takes an option, or the operator's own approach — which then
  needs one answer: how will we know it worked?
* `fix` repairs through `Session.debug` (narrowed edits, keep.py, the
  confirming run). Nothing is marked fixed by a conversation: an item is
  FIXED only when its check passes AND `recheck` no longer finds it.
* `recheck` runs the deterministic stages again after every fix: fixing
  item 2 can dissolve item 5 or create item 9. The delta is the answer —
  resolved, changed, new.
* The one-repair-per-file limit of an unattended build does not apply
  here — a person judges each round — but the per-item round cap does
  (`MAX_ROUNDS`).

Every item ends in one of: fixed · skipped (with the reason) · parked
(blocked by another item) · retry (with another model) · escalated (set
aside for help) · not a fault (the operator rules it intended; pinned, so
no later pass "fixes" it) · answered (a request item) · reported (a harness
item).

PERSISTED as `.cc_state/triage/list.json` (the source of truth) and
`TRIAGE.md` (the operator's view, regenerated, never hand-edited — the
planfile rule). Every state change is a `triage` journal event: a Triage
session can be reconstructed from the journal alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
import re
import time
from typing import Any

from . import (
    debugrepair,
    faultloc,
    langs,
    nonerror,
    personas,
    postmortem,
    runner,
    shrink,
    speclint,
    structured,
)
from .errors import BudgetExceeded, Cancelled

STATE_DIR = ".cc_state/triage"
LIST_PATH = f"{STATE_DIR}/list.json"
VIEW_PATH = "TRIAGE.md"
#: Repair rounds per item, at most — the wall clock still holds.
MAX_ROUNDS = 3
#: Test files run per diagnosis, and how long each may take.
MAX_TEST_FILES = 30
TEST_TIMEOUT_S = 120.0
#: The causes, in the order the list shows them.
CAUSES = ("request", "command", "environment", "code", "test", "unchecked",
          "unfinished", "harness")
#: States an item can end in; everything else is still open.
CLOSED = ("fixed", "skipped", "parked", "retry", "escalated", "not-a-fault",
          "answered", "reported", "resolved", "checked")
#: What fixing an item of each cause is, in words the screen can show.
HOW = {
    "request": "a question for you — your answer is pinned for every repair",
    "command": "a command to run; no code changes",
    "environment": "a tool or package to install; no code changes",
    "harness": "the engine's own time lost — reported, not the project's "
               "fault",
    "code": "a repair of the module",
    "test": "a repair of the test (the judge ruled the test wrong)",
    "unchecked": "a check to write — a test for one thing you asked for, "
                 "which nothing checks yet",
    "unfinished": "a normal build step — Continue writes it",
}
_SEV_RANK = {"high": 0, "medium": 1, "low": 2, "note": 3}


# --------------------------------------------------------------------------
# the data
# --------------------------------------------------------------------------

@dataclass
class Option:
    """One way to fix an item."""
    id: str
    approach: str
    files: list = field(default_factory=list)
    risk: str = ""
    how_verified: str = ""
    size: int = 0
    persona: str = ""
    model: str = ""
    merged: list = field(default_factory=list)   # personas merged into it

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TriageItem:
    id: str
    title: str
    cause: str
    files: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    evidence: str = ""
    found_by: list = field(default_factory=list)
    severity: str = "medium"
    depends_on: list = field(default_factory=list)
    status: str = "open"
    history: list = field(default_factory=list)
    key: str = ""
    #: request: {"question", "options", "default"}; the answer when given
    question: dict = field(default_factory=dict)
    answer: str = ""
    #: command / environment: what to run or install
    command: str = ""
    package: str = ""
    #: the test that checks this item (a file, or file::name), when known
    test: str = ""
    #: the failure as printed — what a repair is handed
    error_text: str = ""
    measured: str = ""
    shrunk: str = ""
    options: list = field(default_factory=list)
    options_note: str = ""
    chosen: dict = field(default_factory=dict)
    chat: list = field(default_factory=list)
    rounds: int = 0
    reason: str = ""
    session: str = ""            # the build this item came from
    #: unchecked: the request's own sentence, word for word
    said: str = ""

    @property
    def closed(self) -> bool:
        return self.status in CLOSED

    @property
    def how(self) -> str:
        return HOW.get(self.cause, "")

    def where(self) -> str:
        f = self.files[0] if self.files else ""
        line = self.lines[0] if self.lines else 0
        return f"{f}:{line}" if f and line else f

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TriageItem:
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(d).items() if k in names})


@dataclass
class TriageList:
    items: list = field(default_factory=list)
    made: str = ""
    source: str = ""             # the build session it was made from
    root: str = ""
    stages: list = field(default_factory=list)
    seconds: float = 0.0
    deep: bool = False
    #: keys the operator ruled "not a fault": never reopened
    pinned: list = field(default_factory=list)
    #: request items answered: what every repair is told
    decisions: list = field(default_factory=list)
    next_id: int = 1

    def get(self, item_id: str) -> TriageItem:
        for it in self.items:
            if it.id == item_id:
                return it
        raise KeyError(f"no Triage item {item_id!r}")

    @property
    def open_items(self) -> list[TriageItem]:
        return [i for i in self.items if not i.closed]

    def counts(self) -> dict[str, int]:
        """Open items by cause."""
        out = dict.fromkeys(CAUSES, 0)
        for it in self.open_items:
            out[it.cause] = out.get(it.cause, 0) + 1
        return {k: v for k, v in out.items() if v}

    def sentence(self) -> str:
        """The banner a host shows when a build ends not-ok."""
        open_ = self.open_items
        if not open_:
            return "Triage found nothing left to look at."
        c = self.counts()
        ask = c.get("request", 0)
        repair = c.get("code", 0) + c.get("test", 0)
        run = c.get("command", 0) + c.get("environment", 0)
        bits = []
        if ask:
            bits.append(f"{ask} need{'s' if ask == 1 else ''} your answer")
        if run:
            bits.append(f"{run} {'is a command' if run == 1 else 'are commands'}"
                        f" to run")
        if repair:
            bits.append(f"{repair} can be repaired")
        if c.get("unfinished"):
            bits.append(f"{c['unfinished']} not built yet")
        if c.get("harness"):
            bits.append(f"{c['harness']} the engine's own time lost")
        n = len(open_)
        return (f"{n} thing{'s' if n != 1 else ''} found — "
                + ", ".join(bits) + ". Open Triage.")

    def as_dict(self) -> dict:
        return {"made": self.made, "source": self.source, "root": self.root,
                "stages": self.stages, "seconds": self.seconds,
                "deep": self.deep, "pinned": self.pinned,
                "decisions": self.decisions, "next_id": self.next_id,
                "items": [i.as_dict() for i in self.items]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TriageList:
        return cls(items=[TriageItem.from_dict(x) for x in d.get("items") or ()
                          if isinstance(x, Mapping)],
                   made=str(d.get("made", "")), source=str(d.get("source", "")),
                   root=str(d.get("root", "")),
                   stages=list(d.get("stages") or ()),
                   seconds=float(d.get("seconds") or 0.0),
                   deep=bool(d.get("deep")),
                   pinned=list(d.get("pinned") or ()),
                   decisions=list(d.get("decisions") or ()),
                   next_id=int(d.get("next_id") or 1))


@dataclass
class TriageDelta:
    """What a recheck changed: item ids."""
    resolved: list = field(default_factory=list)
    changed: list = field(default_factory=list)
    new: list = field(default_factory=list)
    still: list = field(default_factory=list)

    def sentence(self) -> str:
        parts = []
        if self.resolved:
            parts.append(f"resolved: {', '.join(self.resolved)}")
        if self.changed:
            parts.append(f"changed: {', '.join(self.changed)}")
        if self.new:
            parts.append(f"new: {', '.join(self.new)}")
        return "; ".join(parts) or "nothing changed"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class FixResult:
    """What `fix` did to one item."""
    state: str                   # fixed | repaired | still-failing | answered
    #                              | needs-answer | needs-continue | ran
    #                              | refused | error | stopped
    sentence: str
    item: str = ""
    delta: TriageDelta | None = None
    debug: Any = None
    verified: str = ""           # what the check said


# --------------------------------------------------------------------------
# persistence and the journal
# --------------------------------------------------------------------------

def load(fs: Any) -> TriageList | None:
    try:
        data = json.loads(fs.read(LIST_PATH))
    except Exception:                                    # noqa: BLE001
        return None
    return TriageList.from_dict(data) if isinstance(data, Mapping) else None


def save(fs: Any, tl: TriageList) -> None:
    """list.json, then TRIAGE.md from it. A write failure never raises."""
    try:
        fs.write(LIST_PATH, json.dumps(tl.as_dict(), indent=1,
                                       ensure_ascii=False))
    except Exception:                                    # noqa: BLE001
        pass
    try:
        fs.write(VIEW_PATH, render(tl))
    except Exception:                                    # noqa: BLE001
        pass


def render(tl: TriageList) -> str:
    """TRIAGE.md — regenerated from list.json, never edited by hand."""
    lines = ["# Triage", "",
             "<!-- written by Cognitive Coder from .cc_state/triage/list.json;"
             " edits here are overwritten -->", "",
             f"Made {tl.made}" + (f" from build `{tl.source}`" if tl.source
                                  else "") + f". {tl.sentence()}", ""]
    for cause in CAUSES:
        group = [i for i in tl.items if i.cause == cause]
        if not group:
            continue
        lines += [f"## {cause} — {HOW.get(cause, '')}", ""]
        for it in group:
            box = "[x]" if it.closed else "[ ]"
            where = f" — `{it.where()}`" if it.where() else ""
            lines.append(f"- {box} **{it.id}** {it.title}{where} "
                         f"*({it.status}; found by {', '.join(it.found_by)})*")
            if it.chosen:
                lines.append(f"  - chosen: {it.chosen.get('approach', '')}")
            if it.answer:
                lines.append(f"  - answer: {it.answer}")
            if it.reason:
                lines.append(f"  - why: {it.reason}")
        lines.append("")
    lines += ["## Ledger", "", "| item | cause | chosen | outcome |",
              "|---|---|---|---|"]
    for it in tl.items:
        if it.closed or it.chosen:
            lines.append(f"| {it.id} | {it.cause} | "
                         f"{_cell(it.chosen.get('approach', '') or it.answer)}"
                         f" | {it.status} |")
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return (text or "").replace("|", "/").replace("\n", " ")[:120]


def _journal(session: Any, action: str, **data: Any) -> None:
    try:
        session.journal.log("triage", action=action, **data)
    except Exception:                                    # noqa: BLE001
        pass


def _log(session: Any, text: str) -> None:
    log = getattr(session, "log", None)
    if log is None:
        return
    try:
        if getattr(log, "_opened", False):
            log.line(text)
    except Exception:                                    # noqa: BLE001
        pass


def _emit(session: Any, message: str, **data: Any) -> None:
    try:
        session.host.emit("status", message, {"phase": "triage", **data})
    except Exception:                                    # noqa: BLE001
        pass


def _note(item: TriageItem, what: str, **data: Any) -> None:
    item.history.append({"t": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "what": what, **data})


# --------------------------------------------------------------------------
# keys, merging, ranking — pure
# --------------------------------------------------------------------------

_QUOTED = re.compile(r"[`'\"]([A-Za-z_][\w.]*)[`'\"]")


def _norm(message: str) -> str:
    text = re.sub(r"0x[0-9a-fA-F]+", "#", (message or "").lower())
    text = re.sub(r"\d+(\.\d+)?", "#", text)
    return re.sub(r"\s+", " ", text).strip()[:80]


def _names(message: str) -> set[str]:
    return {m.split(".")[-1] for m in _QUOTED.findall(message or "")}


def item_key(cause: str, path: str, message: str, test: str = "") -> str:
    """Stable across runs: never the line (an edit above moves it), and for
    a failing test the test and the exception TYPE, not its values — the
    same assertion failing with new numbers is the same item, changed."""
    if test:
        kind = (message or "").split(":", 1)[0].strip()
        return f"{cause}|{test}|{kind}"
    return f"{cause}|{path}|{_norm(message)}"


def _same_fault(a: TriageItem, b: TriageItem) -> bool:
    """The same file, lines within two of each other, and a name in common
    or the same message — reported by different stages, still one fault."""
    if a.key == b.key:
        return True
    if not a.files or not b.files or a.files[0] != b.files[0]:
        return False
    if a.cause in ("request", "harness") or b.cause in ("request", "harness"):
        return False
    la, lb = (a.lines or [0])[0], (b.lines or [0])[0]
    if not la or not lb or abs(la - lb) > 2:
        return False
    shared = _names(a.title + " " + a.evidence) & _names(b.title + " "
                                                         + b.evidence)
    return bool(shared) or _norm(a.title) == _norm(b.title)


def merge(items: Sequence[TriageItem]) -> list[TriageItem]:
    """One item per fault; `found_by` of every stage that reported it."""
    out: list[TriageItem] = []
    for it in items:
        twin = next((o for o in out if _same_fault(o, it)), None)
        if twin is None:
            out.append(it)
            continue
        for who in it.found_by:
            if who not in twin.found_by:
                twin.found_by.append(who)
        if _SEV_RANK.get(it.severity, 2) < _SEV_RANK.get(twin.severity, 2):
            twin.severity = it.severity
        if it.evidence and it.evidence not in twin.evidence:
            twin.evidence = (twin.evidence + "\n\n" + it.evidence).strip()
        for f in it.files:
            if f not in twin.files:
                twin.files.append(f)
        # a test failure decides the cause over a tool's opinion
        if it.cause in ("test",) and twin.cause == "code":
            twin.cause = it.cause
        if it.test and not twin.test:
            twin.test, twin.error_text = it.test, it.error_text
    return out


def rank(items: Sequence[TriageItem]) -> list[TriageItem]:
    order = {c: i for i, c in enumerate(CAUSES)}
    return sorted(items, key=lambda i: (order.get(i.cause, 9),
                                        _SEV_RANK.get(i.severity, 2),
                                        (i.files or [""])[0],
                                        (i.lines or [0])[0]))


# --------------------------------------------------------------------------
# the stages
# --------------------------------------------------------------------------

def _item(cause: str, title: str, *, found_by: str, files: Sequence[str] = (),
          lines: Sequence[int] = (), evidence: str = "",
          severity: str = "medium", test: str = "", key_text: str = "",
          **extra: Any) -> TriageItem:
    it = TriageItem(id="", title=title.strip(), cause=cause,
                    files=[f for f in files if f],
                    lines=[int(x) for x in lines if x],
                    evidence=evidence.strip(), found_by=[found_by],
                    severity=severity, test=test, **extra)
    it.key = item_key(cause, it.files[0] if it.files else "",
                      key_text or title, test)
    return it


def _last_build(session: Any, prefer: str = "") -> Any:
    """The build a list is made from: ``prefer`` when it is still in the
    journal, else the newest BUILD (not a Debug & Repair session, not
    this session's own), or None."""
    from . import resumable
    try:
        states = resumable.states(session.host.fs,
                                  getattr(session.config, "journal_dir",
                                          resumable.JOURNAL_DIR))
    except Exception:                                    # noqa: BLE001
        return None
    own = getattr(session, "id", "")
    if prefer:
        for s in states:
            if s.session_id == prefer:
                return s
    for s in states:
        if s.session_id == own or not s.request \
                or s.request.startswith("DEBUG:"):
            continue
        if s.ended in ("preview", "abandoned"):
            continue
        return s
    return None


def _stage_postmortem(session: Any, build: Any) -> list[TriageItem]:
    if build is None:
        return []
    try:
        report = postmortem.analyse(session.host.fs,
                                    getattr(session.config, "journal_dir",
                                            ".cc_journal"))
    except Exception:                                    # noqa: BLE001
        return []
    out = []
    for f in report.findings:
        if not str(f.evidence).startswith(f"{build.session_id}:"):
            continue
        out.append(_item(
            "harness", f"{f.kind}: {f.minutes} min lost",
            found_by="postmortem", severity="low",
            evidence=f"{f.evidence}\nWhat the engine should have done: "
                     f"{f.fix}\nThis is the engine's time, not a fault in "
                     f"your project."))
    return out


def _source_for(session: Any, test: str) -> list[str]:
    try:
        return debugrepair._modules_under_test(session, test)
    except Exception:                                    # noqa: BLE001
        return []


def _judged_wrong(session: Any, build: Any) -> dict[str, str]:
    """{test file: the judge's quote} for tests the last build's judge
    ruled WRONG (adjudicate, verdict "test", its quote checked)."""
    if build is None:
        return {}
    from . import journal as journal_mod
    out: dict[str, str] = {}
    path = (f"{getattr(session.config, 'journal_dir', '.cc_journal')}/"
            f"{build.session_id}.jsonl")
    for row in journal_mod.read_jsonl(session.host.fs, path):
        if row.get("event") != "adjudicate":
            continue
        d = row.get("data") or row
        if d.get("verdict") == "test" and d.get("checked", True):
            out[str(row.get("task") or d.get("task") or "")] = str(
                d.get("quote") or d.get("why") or "")
    return out


def _stage_tests(session: Any, build: Any
                 ) -> tuple[list[TriageItem], str]:
    """Each test file run on its own; (items, what ran). A file with
    failures is MEASURED on its own too (faultloc.py): two different faults
    failing in two files dilute one project-wide measurement until neither
    stands out."""
    fs, ex = session.host.fs, session.host.exec
    files = faultloc.test_files(fs)[:MAX_TEST_FILES]
    if not files:
        return [], "no test files"
    wrong = _judged_wrong(session, build)
    out: list[TriageItem] = []
    for test in files:
        lang = langs.id_for_path(test) or "python"
        modules = _source_for(session, test)
        try:
            result = runner.run_tests(lang, fs=fs, ex=ex, test_path=test,
                                      path=modules[0] if modules else "",
                                      timeout=TEST_TIMEOUT_S,
                                      check_elsewhere=False)
        except Exception as exc:                         # noqa: BLE001
            out.append(_item("environment", f"{test} could not be run: {exc}",
                             found_by="tests", files=[test]))
            continue
        if result.blocked:
            out.append(_item("environment", f"{test} could not be run: "
                                            f"{result.blocked}",
                             found_by="tests", files=[test], severity="high"))
            continue
        if result.ok:
            continue
        text = "".join((p.proc.output if p.proc is not None else "")
                       for p in result.phases)
        verdict = nonerror.classify(text, fs)
        if verdict is not None:
            cause = ("command" if verdict.kind in ("relative-import",
                                                    "not-on-path")
                     else "environment")
            out.append(_item(
                cause, verdict.sentence.split(". ")[0] + ".",
                found_by="tests+nonerror", files=[test], severity="high",
                evidence=verdict.sentence, command=verdict.command,
                package=verdict.package, error_text=debugrepair.clip(text)))
            continue
        fl = None
        if lang == "python":
            fl = faultloc.measure(fs, ex, files=[test])
            _log(session, f"  triage {test}: {fl.sentence()}")
        out.extend(_failures(session, test, modules, result, text, wrong, fl))
    # SEARCH AND SELECT's evidence (searchselect.py, §4): when every
    # candidate for a module failed the same way, the item says so — a
    # strong hint the test or the request is the problem
    from . import searchselect
    seen = searchselect.load_evidence(fs)
    for it in out:
        for f in it.files:
            said = (seen.get(f) or {}).get("sentence", "")
            if said and said not in it.evidence:
                it.evidence = (f"{it.evidence}\nSearch and select, "
                               f"{seen[f].get('at', '')}: {said}").strip()
                break
    return out, f"{len(files)} test file(s)"


def _failures(session: Any, test: str, modules: list[str], result: Any,
              text: str, wrong: dict[str, str],
              fl: faultloc.Measured | None) -> list[TriageItem]:
    root = session.host.fs.root()
    diags = list(result.diagnostics)
    named = [d for d in diags if d.code == "test"]
    raised = [d for d in diags if d.code != "test" and d.is_error]
    out: list[TriageItem] = []
    for i, head in enumerate(named or [None]):
        name = (head.message.split(" (")[0] if head is not None else "")
        exc = next((d for d in raised if name and d.code == f"in {name}"),
                   raised[i] if i < len(raised) else None)
        message = exc.message if exc is not None else (
            head.message if head is not None else "the tests fail")
        where = debugrepair.relative(exc.file, root, session.host.fs) \
            if exc is not None else ""
        line = exc.line if exc is not None and where else 0
        judged = wrong.get(test, "")
        cause = "test" if judged else "code"
        files = ([test] if judged else
                 ([where] if where and not runner.is_test_path(where) else [])
                 + [m for m in modules if m != where] + [test])
        lines = [line] if line and files and files[0] == where else []
        measured = ""
        region = fl.top_for(files[0]) if fl is not None and fl.ok and files \
            else None
        if region is not None and cause == "code":
            measured = fl.sentence()
            if not lines:
                lines = [region.first]
        evidence = (f"{name or test}: {message}"
                    + (f"\nThe judge ruled the TEST wrong: {judged}"
                       if judged else "")
                    + (f"\n{measured}" if measured else ""))
        title = (f"`{name}` fails: {message}" if name else
                 f"{test} fails: {message}")
        out.append(_item(cause, title[:200], found_by="tests", files=files,
                         lines=lines, evidence=evidence, severity="high",
                         test=f"{test}::{name}" if name else test,
                         key_text=message,
                         error_text=debugrepair.clip(text),
                         measured=measured))
    return out


def _stage_request(session: Any, build: Any, deep: bool
                   ) -> tuple[list[TriageItem], str]:
    request = (build.request if build is not None else "") or ""
    if not request.strip():
        try:
            request = session.host.fs.read("BUILD_SPEC.md")
        except Exception:                                # noqa: BLE001
            request = ""
    if not request.strip():
        return [], "no request recorded"
    out = []
    for f in speclint.lint(request):
        q = {"question": f.sentence, "options": [s for s in
                                                (f.suggestion, f.text) if s],
             "default": f.suggestion or f.text}
        out.append(_item("request", f.sentence, found_by="speclint",
                         lines=[f.line], evidence=f"request line {f.line}: "
                                                  f"{f.text}",
                         severity="medium", question=q))
    said = f"speclint: {len(out)}"
    if deep:
        try:
            from . import interview as interview_mod
            asked = interview_mod.ask(session, request, max_questions=4,
                                      cancel=getattr(session, "cancel_token",
                                                     None))
            for q in asked.questions:
                out.append(_item(
                    "request", q.question, found_by="interview",
                    evidence="the request does not say", severity="medium",
                    question={"question": q.question,
                              "options": list(q.options),
                              "default": q.default}))
            said += f", interview: {len(asked.questions)}"
        except (Cancelled, BudgetExceeded):
            raise
        except Exception as exc:                         # noqa: BLE001
            said += f", interview failed ({exc})"
    return out, said


def _stage_bughunt(session: Any, deep: bool) -> tuple[list[TriageItem], str]:
    from . import bughunt
    try:
        h = bughunt.hunt(session, "", model_pass=deep, typecheck=True)
    except (Cancelled, BudgetExceeded):
        raise
    except Exception as exc:                             # noqa: BLE001
        return [], f"failed ({exc})"
    out = []
    left = 0
    for b in h.items:
        if b.severity != "error":
            left += 1                 # warnings are for Improve, not Triage
            continue
        out.append(_item("code", b.message, found_by=f"bughunt:{b.source}",
                         files=[b.path], lines=[b.line],
                         evidence=b.one_line(), severity="high"))
    note = ", ".join(h.tools_ran) or "no tools"
    if left:
        note += f"; {left} warning(s) left for Improve"
    if h.notes:
        note += "; " + "; ".join(h.notes[:2])
    return out, note


def _stage_audit(session: Any, deep: bool) -> tuple[list[TriageItem], str]:
    from . import audit
    try:
        report = audit.audit_project(
            session.host, config=audit.AuditConfig(model_pass=deep,
                                                   run_tests=False),
            cancel=getattr(session, "cancel_token", None))
    except (Cancelled, BudgetExceeded):
        raise
    except Exception as exc:                             # noqa: BLE001
        return [], f"failed ({exc})"
    out = []
    left = 0
    sev = {"high": "high", "medium": "medium"}
    for f in report.findings:
        if f.severity not in sev:
            left += 1                 # low and notes are for Improve
            continue
        cause = "test" if f.kind == "test" and "wrong" in f.title.lower() \
            else "code"
        if f.kind == "test" and cause == "code" and "untested" in \
                f.title.lower():
            continue                      # no tests is not a fault to repair
        out.append(_item(cause, f.title, found_by=f"audit:{f.source}",
                         files=[f.path], lines=[f.line] if f.line else [],
                         evidence=(f.detail + ("\nSuggested: " + f.change
                                               if f.change else "")).strip(),
                         severity=sev.get(f.severity, "medium")))
    for gone in report.not_checked:
        out.append(_item("environment", gone, found_by="audit",
                         severity="low"))
    return out, (f"{len(report.findings)} finding(s)"
                 + (f"; {left} low or note left for Improve" if left else ""))


def _stage_journal(session: Any, build: Any) -> list[TriageItem]:
    if build is None:
        return []
    fs = session.host.fs
    out = []
    failed = set(build.failed)
    for path in build.files:
        if path in build.done and path not in failed:
            continue
        try:
            exists = fs.exists(path)
        except Exception:                                # noqa: BLE001
            exists = False
        if exists and (path in failed or runner.is_test_path(path)):
            continue          # it exists: the tests stage ran or tested it
        why = ("it was never written" if not exists
               else "it was written but never verified")
        out.append(_item("unfinished", f"{path}: {why}",
                         found_by="journal", files=[path], severity="medium",
                         evidence=f"build `{build.session_id}` "
                                  f"({build.ended}): {why}"))
    return out


def _stage_acceptance(session: Any, build: Any, deep: bool
                      ) -> tuple[list[TriageItem], str]:
    """The acceptance ledger's rows (acceptance.py, §7): each "not
    checked" is an item — a check to write — and a row a scan of the code
    contradicts is a code item. A row a failing TEST contradicts is the
    tests stage's already. The ledger is made here only when the project
    has none and the build's request is known."""
    from . import acceptance
    fs = session.host.fs
    ledger = acceptance.load(fs)
    made = ""
    if ledger is None:
        request = (build.request if build is not None else "") or ""
        if not request.strip() or request.startswith("DEBUG:"):
            return [], "no acceptance ledger, and no request to make one from"
        resolve = getattr(session, "_resolve_switch", None)
        on = getattr(session.config, "acceptance_ledger", None)
        if callable(resolve) and not resolve(session.host, on):
            return [], "no acceptance ledger (switched off)"
        ledger = acceptance.run(session, request=request, use_model=deep)
        made = " (made now)"
    out: list[TriageItem] = []
    for r in ledger.rows:
        if r.kind == "reproducer":
            continue
        if r.status == "not checked":
            out.append(_item(
                "unchecked", f'Nothing checks: "{r.said[:160]}"',
                found_by="acceptance", files=[r.file] if r.file else [],
                severity="medium", key_text=r.said, said=r.said,
                evidence=f"{r.evidence}. The request said, word for word: "
                         f"\"{r.said}\""))
        elif r.status == "contradicted" and not r.tests:
            out.append(_item(
                "code", f'The request said "{r.said[:120]}", but '
                        f'{r.evidence[:160]}',
                found_by="acceptance", files=[r.file] if r.file else [],
                severity="high", key_text=r.said, said=r.said,
                evidence=r.evidence))
    return out, f"{ledger.headline()}{made}"


# --------------------------------------------------------------------------
# diagnose
# --------------------------------------------------------------------------

def diagnose(session: Any, *, deep: bool = False, focus: str = "",
             previous: TriageList | None = None) -> TriageList:
    """The list. Deterministic unless ``deep`` (the interview, bughunt's
    and the audit's model passes). ``previous`` keeps ids, status and
    history for the items found again, and keeps every pinned key out."""
    t0 = time.monotonic()
    fs = session.host.fs
    build = _last_build(session, previous.source if previous is not None
                        else "")
    stages: list[dict] = []

    def stage(name: str, fn: Callable[[], Any]) -> list[TriageItem]:
        s0 = time.monotonic()
        try:
            got = fn()
        except (Cancelled, BudgetExceeded):
            raise
        except Exception as exc:                         # noqa: BLE001
            stages.append({"stage": name, "ran": False,
                           "note": f"{type(exc).__name__}: {exc}"[:200],
                           "seconds": round(time.monotonic() - s0, 2)})
            return []
        items, note = got if isinstance(got, tuple) else (got, "")
        stages.append({"stage": name, "ran": True, "found": len(items),
                       "note": note,
                       "seconds": round(time.monotonic() - s0, 2)})
        _emit(session, f"triage: {name} — {len(items)} found", stage=name)
        return items

    _emit(session, "triage: looking at what is left in the folder")
    found: list[TriageItem] = []
    # the code index first: without it every imported name "is used here
    # and defined nowhere"
    try:
        session.codemap.index_project()
    except Exception:                                    # noqa: BLE001
        pass
    found += stage("postmortem", lambda: _stage_postmortem(session, build))
    found += stage("tests", lambda: _stage_tests(session, build))
    found += stage("request", lambda: _stage_request(session, build, deep))
    found += stage("bughunt", lambda: _stage_bughunt(session, deep))
    found += stage("audit", lambda: _stage_audit(session, deep))
    found += stage("journal", lambda: _stage_journal(session, build))
    found += stage("acceptance",
                   lambda: _stage_acceptance(session, build, deep))
    if focus:
        found = [i for i in found if _mentions(i, focus)] or found

    items = merge(found)
    # "written but never verified" says nothing another item does not
    named = {f for i in items if i.cause != "unfinished" for f in i.files}
    items = rank([i for i in items if not (
        i.cause == "unfinished" and "never verified" in i.title
        and i.files and i.files[0] in named)])
    tl = TriageList(made=time.strftime("%Y-%m-%d %H:%M"),
                    source=build.session_id if build is not None else "",
                    root=fs.root(), stages=stages, deep=deep)
    if previous is not None:
        tl.pinned = list(previous.pinned)
        tl.decisions = list(previous.decisions)
        tl.next_id = previous.next_id
    items = [i for i in items if i.key not in tl.pinned]
    for it in items:
        it.session = tl.source
        old = _match(previous, it) if previous is not None else None
        if old is not None:
            it.id, it.status, it.history = old.id, old.status, old.history
            it.chat, it.options, it.chosen = old.chat, old.options, old.chosen
            it.rounds, it.answer, it.reason = old.rounds, old.answer, \
                old.reason
            it.options_note = old.options_note
            if it.status in ("resolved", "fixed"):
                it.status = "open"            # found again: not fixed
                _note(it, "found again")
        else:
            it.id = f"T{tl.next_id}"
            tl.next_id += 1
    tl.items = items
    if previous is not None:
        # what the operator closed stays on the list, closed
        here = {i.id for i in items}
        for old in previous.items:
            if old.id not in here and old.closed:
                tl.items.append(old)
    _dependencies(tl)
    tl.seconds = round(time.monotonic() - t0, 2)
    _journal(session, "diagnose", deep=deep, seconds=tl.seconds,
             source=tl.source, counts=tl.counts(), stages=stages,
             items=[{"id": i.id, "cause": i.cause, "key": i.key,
                     "found_by": i.found_by, "status": i.status}
                    for i in tl.items])
    _log(session, f"  TRIAGE: {tl.sentence()} ({tl.seconds} s)")
    return tl


def _mentions(item: TriageItem, focus: str) -> bool:
    words = re.findall(r"\w{3,}", focus.lower())
    text = f"{item.title} {item.evidence} {' '.join(item.files)}".lower()
    return any(w in text for w in words)


def _match(previous: TriageList, item: TriageItem) -> TriageItem | None:
    for old in previous.items:
        if old.key == item.key:
            return old
    for old in previous.items:
        if old.cause == item.cause and _same_fault(old, item):
            return old
    return None


def _dependencies(tl: TriageList) -> None:
    """A code or test item in a file whose request or command item is open
    waits on it: answering or running that may dissolve this one."""
    first = [i for i in tl.items if i.cause in ("request", "command",
                                                "environment")
             and not i.closed]
    for it in tl.items:
        if it.cause not in ("code", "test") or it.closed:
            continue
        for gate in first:
            if gate.cause == "request" or (gate.files and it.files
                                           and gate.files[0] in it.files):
                if gate.id not in it.depends_on:
                    it.depends_on.append(gate.id)


# --------------------------------------------------------------------------
# one item: discuss, options, choose
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# another model — one at a time, through the host (ports.ModelRoster)
# --------------------------------------------------------------------------

def models(session: Any) -> list[dict]:
    """What the host could load for "Try another model": [{name, kind,
    loaded}]; [] when the host cannot load models on request."""
    roster = getattr(session.host.llm, "roster", None)
    if not callable(roster) or not callable(getattr(session.host.llm,
                                                    "load_model", None)):
        return []
    try:
        slots = list(roster() or ())
    except Exception:                                    # noqa: BLE001
        return []
    return [{"name": str(getattr(s, "name", "")), "kind": str(getattr(
        s, "kind", "")), "loaded": bool(getattr(s, "loaded", False))}
            for s in slots if getattr(s, "name", "")]


def _loaded(session: Any) -> str:
    for m in models(session):
        if m["loaded"]:
            return m["name"]
    try:
        return session.host.llm.capabilities().name or ""
    except Exception:                                    # noqa: BLE001
        return ""


class _OtherModel:
    """`with _OtherModel(session, name, why):` — load ``name`` for the
    block and the model before it back afterwards, whatever happened in
    between. ``problem`` is the sentence when ``name`` could not be loaded
    (the block should then do nothing)."""

    def __init__(self, session: Any, name: str, why: str, *,
                 restore: bool = True) -> None:
        self.session, self.name, self.why = session, name, why
        self.restore = restore
        self.before = ""
        self.problem = ""
        self.swapped = False

    def __enter__(self) -> _OtherModel:
        if not self.name:
            return self
        if not models(self.session):
            self.problem = ("this host cannot load another model on request "
                            "— load it yourself, then Fix this way")
            return self
        known = [m["name"] for m in models(self.session)]
        if self.name not in known:
            self.problem = (f"{self.name} is not one of the models the host "
                            f"can load ({', '.join(known) or 'none'})")
            return self
        self.before = _loaded(self.session)
        if self.before == self.name:
            return self
        if not self.session._swap_to(self.name, why=self.why):
            self.problem = (f"{self.name} could not be loaded — nothing was "
                            f"done; the log says why")
            return self
        self.swapped = True
        return self

    def __exit__(self, *exc: Any) -> bool:
        if self.swapped and self.restore and self.before:
            try:
                self.session._swap_to(self.before,
                                      why="back to the model Triage started "
                                          "with")
            except Exception:                            # noqa: BLE001
                pass
        return False


def _excerpt(session: Any, item: TriageItem, around: int = 14) -> str:
    out = []
    for path in item.files[:2]:
        try:
            text = session.host.fs.read(path)
        except Exception:                                # noqa: BLE001
            continue
        lines = text.splitlines()
        if item.lines and path == item.files[0]:
            mid = item.lines[0]
            lo, hi = max(1, mid - around), min(len(lines), mid + around)
        else:
            lo, hi = 1, min(len(lines), 2 * around)
        body = "\n".join(f"{n:5} | {lines[n - 1]}" for n in range(lo, hi + 1))
        out.append(f"[{path}, lines {lo}–{hi}]\n{body}")
    return "\n\n".join(out)


def _ledger(tl: TriageList, but: str = "") -> str:
    rows = [f"- {i.id} ({i.cause}) {i.title[:80]} → "
            f"{i.chosen.get('approach', '')[:80] or i.answer[:80]} → "
            f"{i.status}" for i in tl.items
            if i.id != but and (i.closed or i.chosen)]
    return "\n".join(rows)


def _decisions(tl: TriageList) -> str:
    return "\n".join(f"- {d.get('question', '')} → {d.get('answer', '')}"
                     for d in tl.decisions)


def _context(session: Any, tl: TriageList, item: TriageItem) -> list[str]:
    blocks = [f"[THE ITEM — {item.id}, cause: {item.cause}]\n{item.title}\n"
              f"\n{item.evidence}"]
    if item.shrunk:
        blocks.append(f"[THE FAILING TEST, SHRUNK]\n{item.shrunk}")
    code = _excerpt(session, item)
    if code:
        blocks.append(f"[THE CODE]\n{code}")
    led = _ledger(tl, item.id)
    if led:
        blocks.append(f"[EARLIER ITEMS AND WHAT WAS DONE]\n{led}")
    dec = _decisions(tl)
    if dec:
        blocks.append(f"[DECISIONS THE OPERATOR HAS MADE — follow them]\n{dec}")
    return blocks


def _complete(session: Any, persona: Any, task: str, extra: list[str], *,
              contract: str, max_tokens: int = 700,
              temperature: float = 0.3) -> str:
    from . import profiles
    llm = session.host.llm
    prompt = session.prompts.build(persona, task, architecture="", epoch=0,
                                   contract=contract, extra=extra)
    messages = list(prompt.messages())
    kw: dict[str, Any] = {"temperature": temperature,
                          "max_tokens": max_tokens}
    prof = getattr(session, "model_profile", None)
    kw.update(profiles.call_kwargs(llm, prof, thinking=False))
    messages = profiles.soft_switch(messages, prof, thinking=False)
    cancel = getattr(session, "cancel_token", None)
    if cancel is not None:
        kw["cancel"] = cancel
    completion = llm.complete(messages, **kw)
    if completion.finish_reason == "cancelled":
        raise Cancelled("triage")
    from .personas import strip_think
    return strip_think(completion.text or "").strip()


def evidence(session: Any, tl: TriageList, item_id: str) -> TriageItem:
    """Fill the item's shrunk test (§3) when it has a failing test and none
    yet — deterministic, but a minute at most, so done when an item is
    opened rather than for every item of every diagnosis."""
    item = tl.get(item_id)
    if item.shrunk or not item.test or item.cause not in ("code", "test"):
        return item
    test = item.test.split("::", 1)[0]
    try:
        lines = len(session.host.fs.read(test).splitlines())
    except Exception:                                    # noqa: BLE001
        return item
    if lines <= 30:
        return item
    got = shrink.shrink(session.host.fs, session.host.exec, test_path=test,
                        module_path=next((f for f in item.files
                                          if f != test), ""))
    if got.smaller():
        item.shrunk = got.text
    _note(item, "shrunk", sentence=got.sentence())
    _journal(session, "evidence", item=item.id, shrink=got.summary())
    save(session.host.fs, tl)
    return item


def discuss(session: Any, tl: TriageList, item_id: str, text: str) -> str:
    """One turn of the item's conversation. Nothing is written to disk but
    the conversation itself."""
    item = tl.get(item_id)
    item.chat.append({"role": "operator", "text": text})
    if item.status == "open":
        item.status = "discussing"
    talk = "\n".join(f"{'Operator' if m['role'] == 'operator' else 'You'}: "
                     f"{m['text']}" for m in item.chat[-10:])
    task = ("You are helping the operator understand ONE problem in their "
            "project before any code is changed. Answer their last message "
            "plainly. Do not write the fix as code; say what is wrong, why, "
            "and what could be done. If you are not sure, say so.\n\n"
            f"The conversation so far:\n{talk}")
    reply = _complete(session, personas.ENGINEER, task,
                      _context(session, tl, item),
                      contract="Reply in plain prose, at most a few short "
                               "paragraphs. No code blocks.")
    item.chat.append({"role": "engine", "text": reply})
    _note(item, "discussed")
    _journal(session, "discuss", item=item.id, said=text[:300],
             replied=reply[:300])
    save(session.host.fs, tl)
    return reply


_OPTION_EXAMPLE = ('{"approach": "one sentence: what to change", '
                   '"files": ["path.py"], "risk": "one sentence", '
                   '"how_verified": "the named test, a reproducer to write, '
                   'or a spec vector", "size": 5}')
_OPTION_KEYS = ("approach", "files", "risk", "how_verified")


def _definitions(text: str) -> set[str]:
    return set(re.findall(r"`([A-Za-z_][\w.]*)`", text or ""))


def options(session: Any, tl: TriageList, item_id: str, *,
            n: int = 3, model: str = "") -> list[Option]:
    """Two or three approaches, each from a different persona; refused
    without a way to verify it; merged when they are really one.

    With ``model`` ("Try another model"), that model is loaded for the
    asks and the one before it loaded back after; its options are ADDED
    to the ones already there — two models, genuinely different opinions,
    and the note says so."""
    item = evidence(session, tl, item_id)
    if item.cause not in ("code", "test"):
        raise ValueError(f"{item.id} is a {item.cause} item: "
                         f"{HOW.get(item.cause, '')}")
    if model:
        with _OtherModel(session, model, f"Triage {item.id}: options from "
                                         f"another model") as other:
            if other.problem:
                raise ValueError(other.problem)
            earlier = [Option(**{k: v for k, v in o.items()
                                 if k in Option.__dataclass_fields__})
                       for o in item.options]
            return _options(session, tl, item, n, earlier=earlier)
    return _options(session, tl, item, n)


def _options(session: Any, tl: TriageList, item: TriageItem, n: int, *,
             earlier: Sequence[Option] = ()) -> list[Option]:
    who = (personas.ENGINEER, personas.EXPERT, personas.MAD_SCIENTIST)[:max(1, n)]
    model = ""
    try:
        model = session.host.llm.capabilities().name
    except Exception:                                    # noqa: BLE001
        model = ""
    got: list[Option] = []
    refused = 0
    for persona in who:
        task = ("Propose ONE way to fix the item below — the way you, in "
                "your role, would do it. Name the files it changes, the "
                "risk, roughly how many lines, and HOW WE WILL KNOW IT "
                "WORKED: a named test that will pass, a reproducer to "
                "write, or a stated example from the request. An approach "
                "nobody can check is not an answer.")
        s = structured.ask(session, persona, task, keys=_OPTION_KEYS,
                           example=_OPTION_EXAMPLE, temperature=0.4,
                           max_tokens=600,
                           extra=tuple(_context(session, tl, item)),
                           cancel=getattr(session, "cancel_token", None))
        data = s.data if s.ok and isinstance(s.data, Mapping) else None
        if data is None or not str(data.get("how_verified", "")).strip():
            refused += 1
            continue
        try:
            size = int(data.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        files = [str(f) for f in data.get("files") or () if str(f).strip()]
        got.append(Option(id=f"{item.id}.{len(earlier) + len(got) + 1}",
                          approach=str(data.get("approach", "")).strip(),
                          files=files, risk=str(data.get("risk", "")).strip(),
                          how_verified=str(data.get("how_verified")).strip(),
                          size=size, persona=getattr(persona, "id", ""),
                          model=model))
    merged = _merge_options([*earlier, *got])
    every = [*earlier, *got]
    notes = []
    if len(merged) < len(every):
        really = ("was really one" if len(merged) == 1
                  else f"were really {len(merged)}")
        notes.append(f"{len(every)} approaches came back, and some named the "
                     f"same files and definitions as another — there "
                     f"{really}")
    if refused:
        notes.append(f"{refused} answer(s) named no way to verify the fix "
                     f"and were refused")
    named = sorted({o.model for o in every if o.model})
    if len(named) > 1:
        notes.append(f"from {len(named)} models ({', '.join(named)}) — "
                     f"independent opinions")
    else:
        notes.append(f"all from one model ({model or 'the loaded model'}) "
                     f"in different roles — not independent opinions")
    item.options = [o.as_dict() for o in merged]
    item.options_note = "; ".join(notes)
    _note(item, "options", count=len(merged), refused=refused)
    _journal(session, "options", item=item.id, count=len(merged),
             asked=len(who), refused=refused, answered_by=model,
             options=[{"id": o.id, "persona": o.persona,
                       "files": o.files, "how_verified": o.how_verified,
                       "merged": o.merged} for o in merged])
    save(session.host.fs, tl)
    return merged


def _merge_options(got: Sequence[Option]) -> list[Option]:
    out: list[Option] = []
    for o in got:
        twin = next((x for x in out if sorted(x.files) == sorted(o.files)
                     and _definitions(x.approach) == _definitions(o.approach)),
                    None)
        if twin is None:
            out.append(o)
        else:
            twin.merged.append(o.persona)
    return out


def choose(session: Any, tl: TriageList, item_id: str, *,
           option_id: str = "", text: str = "",
           how_verified: str = "") -> str:
    """Take an option, or the operator's own approach. "" when chosen; the
    one follow-up question otherwise (an approach of their own needs to
    say how we will know it worked)."""
    item = tl.get(item_id)
    if option_id:
        chosen = next((o for o in item.options if o.get("id") == option_id),
                      None)
        if chosen is None:
            return f"{item.id} has no option {option_id}"
        item.chosen = dict(chosen)
    else:
        if not text.strip():
            return "say which option, or describe your own approach"
        item.chosen = {"id": f"{item.id}.own", "approach": text.strip(),
                       "files": list(item.files), "risk": "",
                       "how_verified": how_verified.strip(),
                       "persona": "operator", "model": ""}
    item.status = "chosen"
    _note(item, "chosen", option=item.chosen.get("id"))
    _journal(session, "choose", item=item.id, option=item.chosen.get("id"),
             approach=item.chosen.get("approach", "")[:300],
             how_verified=item.chosen.get("how_verified", ""))
    save(session.host.fs, tl)
    if not item.chosen.get("how_verified"):
        return ("How will we know it worked? Name the test that should "
                "pass, or what you will see when you run it.")
    return ""


# --------------------------------------------------------------------------
# fix and recheck
# --------------------------------------------------------------------------

def answer(session: Any, tl: TriageList, item_id: str, text: str) -> FixResult:
    """A request item's answer: pinned for every later repair."""
    item = tl.get(item_id)
    if item.cause != "request":
        return FixResult("refused", f"{item.id} is not a question",
                         item=item.id)
    item.answer = text.strip()
    item.status = "answered"
    tl.decisions.append({"item": item.id,
                         "question": item.question.get("question",
                                                       item.title),
                         "answer": item.answer})
    _note(item, "answered", answer=item.answer)
    _journal(session, "answer", item=item.id, answer=item.answer[:300])
    for other in tl.items:
        if item.id in other.depends_on:
            other.depends_on.remove(item.id)
    save(session.host.fs, tl)
    return FixResult("answered", f"pinned: {item.answer}", item=item.id)


def _check(session: Any, item: TriageItem, debug: Any) -> tuple[bool, str]:
    """The item's own check: the named test, run; else the command the
    repair confirmed with. (ok, what it said)."""
    test = item.test.split("::", 1)[0] if item.test else ""
    named = item.chosen.get("how_verified", "")
    if not test:
        for word in re.findall(r"[\w/\\.-]+\.py", named):
            w = word.replace("\\", "/")
            try:
                if session.host.fs.exists(w) and runner.is_test_path(w):
                    test = w
                    break
            except Exception:                            # noqa: BLE001
                continue
    if test:
        modules = [f for f in item.files if f != test]
        try:
            r = runner.run_tests(langs.id_for_path(test) or "python",
                                 fs=session.host.fs, ex=session.host.exec,
                                 test_path=test,
                                 path=modules[0] if modules else "",
                                 timeout=TEST_TIMEOUT_S,
                                 check_elsewhere=False)
        except Exception as exc:                         # noqa: BLE001
            return False, f"{test} could not be run: {exc}"
        if r.ok:
            return True, f"{test} passes"
        return False, f"{test} still fails"
    state = getattr(debug, "state", "")
    if state == "fixed":
        return True, "the command now runs without the error"
    return False, ("no test or command checks this item — it was repaired "
                   "but cannot be proven here")


def fix(session: Any, tl: TriageList, item_id: str, *, model: str = "",
        restore: bool = True) -> FixResult:
    """Work one item to an end. A request is answered, not repaired; a
    command is installed or handed back; an unfinished file is Continue's;
    a code or test item is repaired through Session.debug, CHECKED, and
    re-diagnosed — fixed only when both say so.

    ``model`` is "Try another model": the host loads it for this item
    (one model at a time, `Session._swap_to`, as hybrid mode swaps), the
    item is worked with it, and — ``restore`` — the model before it is
    loaded back afterwards, whatever happened. A model that cannot be
    loaded is the answer: nothing is repaired with the wrong one."""
    item = tl.get(item_id)
    if model and item.cause in ("code", "test"):
        with _OtherModel(session, model, f"Triage {item.id}: try another "
                                         f"model", restore=restore) as other:
            if other.problem:
                _note(item, "other model refused", model=model,
                      problem=other.problem)
                _journal(session, "model", item=item.id, other_model=model,
                         ok=False, problem=other.problem)
                save(session.host.fs, tl)
                return FixResult("refused", other.problem, item=item.id)
            _note(item, "other model", model=model, before=other.before)
            _journal(session, "model", item=item.id, other_model=model,
                     ok=True, before=other.before, restore=restore)
            got = _fix(session, tl, item_id)
            got.sentence += f" (with {model})"
            return got
    return _fix(session, tl, item_id)


def _fix(session: Any, tl: TriageList, item_id: str) -> FixResult:
    fs = session.host.fs
    item = tl.get(item_id)
    if item.cause == "request":
        return FixResult("needs-answer", item.question.get(
            "question", item.title), item=item.id)
    if item.cause == "harness":
        item.status = "reported"
        _note(item, "reported")
        save(fs, tl)
        return FixResult("refused", "this is the engine's own time lost, not "
                                    "a fault in the project — reported",
                         item=item.id)
    if item.cause == "unfinished":
        return FixResult("needs-continue", f"{', '.join(item.files)} — use "
                                           f"Continue on build "
                                           f"`{item.session}` to write it",
                         item=item.id)
    if item.cause in ("command", "environment"):
        return _run_command(session, tl, item)
    if item.cause == "unchecked":
        return _write_check(session, tl, item)
    if item.rounds >= MAX_ROUNDS:
        return FixResult("refused", f"{item.id} has had its {MAX_ROUNDS} "
                                    f"rounds — skip it, park it, try another "
                                    f"model, or send it for help",
                         item=item.id)
    item.rounds += 1
    item.status = "fixing"
    _note(item, "fixing", round=item.rounds)
    _journal(session, "fix", item=item.id, round=item.rounds,
             option=item.chosen.get("id", ""))
    save(fs, tl)
    report = _report_for(tl, item)
    try:
        result = session.debug(report)
    except (Cancelled, BudgetExceeded) as exc:
        item.status = "open"
        save(fs, tl)
        return FixResult("stopped", f"stopped ({exc})", item=item.id)
    ok, said = _check(session, item, result)
    delta = recheck(session, tl, fixing=item.id)
    # recheck rebuilt the list: the item is the one in it now
    item = _current(tl, item)
    still = item.id in delta.still or item.id in delta.changed
    if ok and not still:
        item.status = "fixed"
        state, sentence = "fixed", f"fixed — {said}, and Triage no longer " \
                                   f"finds it"
    elif not ok and not still and getattr(result, "diffs", None):
        item.status = "open"
        state = "repaired"
        sentence = (f"repaired and Triage no longer finds it, but {said} — "
                    f"not marked fixed")
    else:
        item.status = "open"
        state = "still-failing"
        sentence = (f"not fixed — {said}"
                    + ("; Triage still finds it" if still else "")
                    + f" ({result.verdict})")
    _note(item, state, check=said, debug=getattr(result, "state", ""),
          delta=delta.as_dict())
    _journal(session, "fixed" if state == "fixed" else "fix_result",
             item=item.id, state=state, check=said,
             debug=getattr(result, "state", ""),
             changed=sorted(getattr(result, "diffs", {}) or {}),
             delta=delta.as_dict())
    save(fs, tl)
    _log(session, f"  TRIAGE {item.id}: {sentence}; {delta.sentence()}")
    return FixResult(state, sentence, item=item.id, delta=delta,
                     debug=result, verified=said)


def _write_check(session: Any, tl: TriageList, item: TriageItem
                 ) -> FixResult:
    """A requirement nothing checks: write the check (repro.py), run it.
    It passes → proven, fixed. It fails → the code does not do what was
    asked; this item is closed as "checked" and the failing check is the
    repair item the recheck lists in its place."""
    from . import repro
    fs = session.host.fs
    said = item.said or item.title
    if item.rounds >= MAX_ROUNDS:
        return FixResult("refused", f"{item.id} has had its {MAX_ROUNDS} "
                                    f"tries at a check — skip it, or write "
                                    f"the check yourself", item=item.id)
    targets = [f for f in item.files if not runner.is_test_path(f)]
    how = "named by the ledger"
    if not targets:
        targets, why = debugrepair.model_locate(
            session, debugrepair.DebugReport(description=said), "")
        how = "the model, from the file list" + (f": {why}" if why else "")
    if not targets:
        return FixResult("refused", f"no file could be named for this "
                                    f"requirement ({how}) — say which in "
                                    f"Discuss, then Fix", item=item.id)
    item.rounds += 1
    _journal(session, "check", item=item.id, round=item.rounds,
             targets=targets, how=how)
    w = repro.write(session, said, targets, kind="check",
                    timeout=TEST_TIMEOUT_S)
    _note(item, "check", state=w.state, path=w.path, sentence=w.sentence)
    if w.state not in ("passes", "failing"):
        save(fs, tl)
        return FixResult("refused", f"no check was written — {w.sentence}",
                         item=item.id)
    acc = getattr(session, "_acceptance", None)
    if callable(acc):
        acc(where="a check written by Triage", refresh=True)
    if w.state == "passes":
        delta = recheck(session, tl, fixing=item.id)
        item = _current(tl, item)
        item.status = "fixed"
        _note(item, "fixed", check=w.path)
        _journal(session, "fixed", item=item.id, state="fixed",
                 check=w.path, delta=delta.as_dict())
        save(fs, tl)
        sentence = (f"a check now proves it — {w.path} passes; it stays in "
                    f"the project")
        _log(session, f"  TRIAGE {item.id}: {sentence}")
        return FixResult("fixed", sentence, item=item.id, delta=delta,
                         verified=f"{w.path} passes")
    item.status = "checked"
    _note(item, "checked", check=w.path, contradicted=True)
    delta = recheck(session, tl, fixing=item.id)
    item = _current(tl, item)
    item.status = "checked"
    new = next((i for i in tl.items if not i.closed and w.path in i.files),
               None)
    if new is not None:
        new.said = said
    _journal(session, "fix_result", item=item.id, state="contradicted",
             check=w.path, now=new.id if new is not None else "",
             delta=delta.as_dict())
    save(fs, tl)
    sentence = (f"a check was written and it FAILS — the code does not do "
                f"this yet ({w.path})"
                + (f"; repairing it is now {new.id}" if new is not None
                   else "; Recheck lists the failing check"))
    _log(session, f"  TRIAGE {item.id}: {sentence}")
    return FixResult("contradicted", sentence, item=item.id, delta=delta,
                     verified=f"{w.path} fails")


def _current(tl: TriageList, item: TriageItem) -> TriageItem:
    """The list's own copy of ``item`` (a recheck replaces the objects);
    ``item`` itself, put back, when the recheck did not keep it."""
    try:
        return tl.get(item.id)
    except KeyError:
        tl.items.append(item)
        return item


def _report_for(tl: TriageList, item: TriageItem) -> Any:
    approach = item.chosen.get("approach", "")
    how = item.chosen.get("how_verified", "")
    words = [f"Triage item {item.id}: {item.title}"]
    if item.cause == "test":
        words.append("The judge ruled the TEST wrong: repair the test file, "
                     "not the module it tests.")
    if approach:
        words.append(f"The approach chosen: {approach}")
    if how:
        words.append(f"It will be checked by: {how}")
    dec = _decisions(tl)
    if dec:
        words.append("Decisions the operator made (follow them):\n" + dec)
    led = _ledger(tl, item.id)
    if led:
        words.append("Earlier items:\n" + led)
    files = item.chosen.get("files") or item.files
    if item.cause == "test":
        files = [f for f in item.files if runner.is_test_path(f)] or files
    else:
        files = [f for f in files if not runner.is_test_path(f)] or files
    return debugrepair.DebugReport(
        error_text=item.error_text or item.evidence,
        description="\n\n".join(words), files=tuple(files[:3]), rounds=2)


def _run_command(session: Any, tl: TriageList, item: TriageItem
                 ) -> FixResult:
    """A missing package is installed when the host can install (the
    operator asked, by choosing Fix); any other command is the
    operator's to run — the engine never runs a command they did not
    type."""
    fs = session.host.fs
    ensure = getattr(session.host.exec, "ensure_packages", None)
    if item.package and callable(ensure):
        try:
            outcome = ensure([(item.package, item.package)])
        except Exception as exc:                         # noqa: BLE001
            return FixResult("error", f"could not install {item.package}: "
                                      f"{exc}", item=item.id)
        _note(item, "installed", package=item.package, outcome=str(outcome))
        _journal(session, "install", item=item.id, package=item.package)
        delta = recheck(session, tl, fixing=item.id)
        item = _current(tl, item)
        if item.id not in delta.still and item.id not in delta.changed:
            item.status = "fixed"
            save(fs, tl)
            return FixResult("fixed", f"installed {item.package}; Triage no "
                                      f"longer finds it", item=item.id,
                             delta=delta)
        save(fs, tl)
        return FixResult("still-failing", f"installed {item.package}, but it "
                                          f"is still found", item=item.id,
                         delta=delta)
    if item.command:
        return FixResult("ran", f"run this from the project folder, then "
                                f"Recheck: `{item.command}`", item=item.id)
    return FixResult("refused", item.evidence or item.title, item=item.id)


def recheck(session: Any, tl: TriageList, *, fixing: str = "") -> TriageDelta:
    """The deterministic stages again, against the list: what is gone, what
    changed, what is new. Updates ``tl`` in place and saves it."""
    previous = TriageList.from_dict(tl.as_dict())
    fresh = diagnose(session, deep=False, previous=previous)
    delta = TriageDelta()
    now = {i.id: i for i in fresh.items}
    for old in previous.items:
        if old.closed:
            continue
        cur = now.get(old.id)
        if cur is None:
            delta.resolved.append(old.id)
            if old.id != fixing:
                old.status = "resolved"
                _note(old, "resolved", by=fixing or "recheck")
            fresh.items.append(old)
            continue
        if cur.evidence != old.evidence:
            delta.changed.append(old.id)
        else:
            delta.still.append(old.id)
    seen = {i.id for i in previous.items}
    delta.new = [i.id for i in fresh.items if i.id not in seen]
    if fixing:
        # the item being fixed keeps its own state for `fix` to decide
        for i in fresh.items:
            if i.id == fixing:
                i.status = "fixing"
    tl.items, tl.stages, tl.next_id = fresh.items, fresh.stages, fresh.next_id
    tl.made, tl.seconds = fresh.made, fresh.seconds
    _journal(session, "recheck", fixing=fixing, **delta.as_dict())
    save(session.host.fs, tl)
    _emit(session, f"triage recheck: {delta.sentence()}",
          delta=delta.as_dict())
    return delta


# --------------------------------------------------------------------------
# the exits
# --------------------------------------------------------------------------

def close(session: Any, tl: TriageList, item_id: str, status: str, *,
          reason: str = "", blocked_by: str = "", model: str = "") -> str:
    """skipped · parked · retry · escalated · not-a-fault. "" when done,
    else why not."""
    if status not in ("skipped", "parked", "retry", "escalated",
                      "not-a-fault", "open"):
        return f"{status!r} is not a way to close an item"
    item = tl.get(item_id)
    if status == "parked":
        if not blocked_by:
            return "park needs the item it waits for"
        tl.get(blocked_by)
        if blocked_by not in item.depends_on:
            item.depends_on.append(blocked_by)
    if status == "not-a-fault":
        if not reason:
            return "say why it is intended"
        if item.key not in tl.pinned:
            tl.pinned.append(item.key)
    item.status = status
    item.reason = reason or (f"waits for {blocked_by}" if blocked_by else
                             f"retry with {model}" if model else "")
    if status not in ("parked", "open"):
        for other in tl.items:
            if item.id in other.depends_on:
                other.depends_on.remove(item.id)
    _note(item, status, reason=item.reason, model=model)
    _journal(session, "close", item=item.id, status=status,
             reason=item.reason, blocked_by=blocked_by, other_model=model)
    save(session.host.fs, tl)
    return ""


# --------------------------------------------------------------------------
# headless: the bench, and a host with nobody there
# --------------------------------------------------------------------------

def autopilot(session: Any, tl: TriageList, *,
              answers: Mapping[str, str] | None = None,
              max_items: int = 12) -> list[FixResult]:
    """Work the list with no person: request items answered from
    ``answers`` (a substring of the question → the answer) or their
    default; code and test items repaired with the first option; commands
    installed when the host can. What a person would do in the tab, in
    order, for the bench and for a host's "do it all"."""
    out: list[FixResult] = []
    answers = dict(answers or {})
    done = 0
    while done < max_items:
        todo = [i for i in tl.items if not i.closed and not i.depends_on
                and i.status != "fixing" and i.rounds < MAX_ROUNDS
                and i.cause not in ("harness", "unfinished")]
        if not todo:
            break
        item = todo[0]
        done += 1
        if item.cause == "request":
            q = item.question.get("question", item.title)
            text = next((a for k, a in answers.items() if k.lower() in
                         q.lower()), item.question.get("default", ""))
            out.append(answer(session, tl, item.id, text or "as the request "
                                                            "says"))
            continue
        if item.cause in ("command", "environment"):
            got = _run_command(session, tl, item)
            if got.state != "fixed":
                close(session, tl, item.id, "skipped",
                      reason=f"needs a person: {got.sentence}")
            out.append(got)
            continue
        if item.cause == "unchecked":
            got = fix(session, tl, item.id)
            if got.state == "refused":
                close(session, tl, item.id, "skipped",
                      reason=f"no check: {got.sentence}")
            out.append(got)
            continue
        if not item.chosen:
            opts = options(session, tl, item.id)
            if opts:
                choose(session, tl, item.id, option_id=opts[0].id)
            else:
                choose(session, tl, item.id,
                       text=f"repair {item.title}",
                       how_verified=item.test or "the tests")
        got = fix(session, tl, item.id)
        out.append(got)
        if got.state not in ("fixed",) and tl.get(item.id).rounds >= \
                MAX_ROUNDS:
            close(session, tl, item.id, "skipped",
                  reason=f"{MAX_ROUNDS} rounds: {got.sentence}")
    return out


def run_automatic(session: Any) -> TriageList | None:
    """What `Session.finish` calls when a build ends not-ok: the
    deterministic stages, saved, and the `triage_ready` status. Never
    raises — a failure here must not cost the build its report."""
    try:
        tl = diagnose(session, deep=False, previous=load(session.host.fs))
        save(session.host.fs, tl)
    except (Cancelled, BudgetExceeded):
        return None
    except Exception as exc:                             # noqa: BLE001
        _emit(session, f"triage could not run: {exc}")
        return None
    _emit(session, tl.sentence(), triage_ready=tl.counts(),
          path=LIST_PATH, items=len(tl.open_items))
    return tl
