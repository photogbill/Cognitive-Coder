# SPDX-License-Identifier: Apache-2.0
"""Triage (triage.py, docs/NEXT_PLAN_20261129.md §1).

A stalled three-file build, left in the folder with its journal: one module
wrong, one test wrong (the judge said so), one question the request left
open, one file never written. Triage must list each with the right cause,
merge one fault reported three times into one item, never send a question
to a repair, refuse to call an item fixed while it is still found, let one
fix dissolve another, survive a resume, and leave no "fix it by hand"
sentence that does not point at Triage.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cognitive_coder import debugrepair as dr  # noqa: E402
from cognitive_coder import improve, resumable, triage  # noqa: E402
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

SID = "build-20261129-1200"
REQUEST = """Build a small statistics helper.

* `mean(xs)` and `median(xs)` in calc.py
* `summary(xs)` in report.py prints the mean with one decimal
* a list holds at most `MAX_ITEMS = 10` values
* `export(xs)` in export.py writes them out
* reject a list longer than `MAX_ITEMS = 12`
"""
CALC = '''\
def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    return s[(len(s) - 1) // 2]
'''
CALC_FIXED = CALC.replace("    return s[(len(s) - 1) // 2]\n",
                          "    n = len(s)\n    mid = n // 2\n"
                          "    if n % 2:\n        return s[mid]\n"
                          "    return (s[mid - 1] + s[mid]) / 2\n")
REPORT = '''\
from calc import mean, median


def summary(xs):
    return f"mean {mean(xs):.1f}"


def middle(xs):
    return f"median {median(xs):.1f}"
'''
TEST_CALC = '''\
import unittest

from calc import mean, median


class TestCalc(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
'''
#: test_summary is WRONG (the mean of 1..4 is 2.5); the judge said so
TEST_REPORT = '''\
import unittest

from report import summary


class TestReport(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summary([1, 2, 3, 4]), "mean 2.0")

    def test_summary_one(self):
        self.assertEqual(summary([5]), "mean 5.0")
'''


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _stalled(root: Path, extra: dict | None = None) -> None:
    """The folder a stalled build left: files, and its journal."""
    _write(root, {"calc.py": CALC, "report.py": REPORT,
                  "tests/test_calc.py": TEST_CALC,
                  "tests/test_report.py": TEST_REPORT, **(extra or {})})
    fs = LocalFileSystem(str(root))
    j = Journal(fs, SID)
    j.log("session_start", request=REQUEST, model="m", session=SID,
          profile={}, config={"lang": "python"})
    j.log("plan", files=["calc.py", "report.py", "export.py",
                         "tests/test_calc.py", "tests/test_report.py"])
    j.log("verify", task="calc.py", verify={"ok": False},
          stopped_because="the model produced identical code twice")
    j.log("verify", task="report.py", verify={"ok": True, "verified": True})
    j.log("adjudicate", task="tests/test_report.py", module="report.py",
          verdict="test", checked=True,
          quote="`summary(xs)` in report.py prints the mean with one decimal")
    j.log("verify", task="tests/test_report.py", verify={"ok": False})
    j.log("session_end", ok=False, files=["report.py"],
          failed=["calc.py", "tests/test_report.py"])


def _session(root: Path, replies=(), **cfg) -> Session:
    host = Host(llm=ScriptedLLM(list(replies), supports_tools=False),
                fs=LocalFileSystem(str(root)), exec=SubprocessExec(),
                storage=MemoryStorage(str(root / ".state")),
                events=RecordingEvents(), approval=AutoApprove())
    cfg.setdefault("attempts", 1)
    cfg.setdefault("review_after_build", False)
    cfg.setdefault("capture_values", False)
    return Session(host, config=SessionConfig(**cfg))


def _by(tl, cause):
    return [i for i in tl.items if i.cause == cause]


class _FakeDebug:
    """Session.debug, scripted: writes ``files``, records each report."""

    def __init__(self, root: Path, files: dict, state: str = "repaired"):
        self.root, self.files, self.state = root, files, state
        self.reports: list = []

    def __call__(self, report):
        self.reports.append(report)
        _write(self.root, self.files)
        return dr.DebugResult(self.state, "scripted",
                              diffs=dict.fromkeys(self.files, "+"))


# --------------------------------------------------------------------------
# diagnose
# --------------------------------------------------------------------------

def test_a_stalled_build_is_listed_with_the_right_causes(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    assert s.host.llm.prompts == []                 # no model when not deep
    assert tl.source == SID
    request = _by(tl, "request")
    assert len(request) == 1 and "MAX_ITEMS" in request[0].title
    assert request[0].question["question"] == request[0].title
    code = _by(tl, "code")
    median = [i for i in code if "test_median_even" in i.title]
    assert len(median) == 1
    assert median[0].files[0] == "calc.py"
    assert "tests/test_calc.py" in median[0].files
    assert median[0].test == "tests/test_calc.py::test_median_even"
    assert "only the failing tests reach `calc.py`" in median[0].evidence
    test = _by(tl, "test")
    assert len(test) == 1 and "test_summary" in test[0].title
    assert test[0].files == ["tests/test_report.py"]
    assert "The judge ruled the TEST wrong" in test[0].evidence
    unfinished = _by(tl, "unfinished")
    assert [i.files for i in unfinished] == [["export.py"]]
    # ranked: the question first, the unfinished file after the repairs
    causes = [i.cause for i in tl.items if i.cause != "harness"]
    assert causes.index("request") < causes.index("code") \
        < causes.index("unfinished")
    # every stage said what it did, and how long it took
    names = [st["stage"] for st in tl.stages]
    for stage in ("postmortem", "tests", "request", "bughunt", "audit",
                  "journal"):
        assert stage in names
    assert all("seconds" in st for st in tl.stages)
    # a code item waits on the open question
    assert request[0].id in median[0].depends_on
    assert "need" in tl.sentence() and "Open Triage" in tl.sentence()


def test_one_fault_reported_by_three_stages_is_one_item():
    raised = triage._item("code", "`test_total` fails: NameError: name "
                          "'totl' is not defined", found_by="tests",
                          files=["calc.py", "tests/test_calc.py"],
                          lines=[12], test="tests/test_calc.py::test_total",
                          key_text="NameError: name 'totl' is not defined")
    lint = triage._item("code", "Undefined name `totl`",
                        found_by="bughunt:ruff", files=["calc.py"],
                        lines=[12], severity="high")
    model = triage._item("code", "`totl` is used but never assigned",
                         found_by="audit:model", files=["calc.py"],
                         lines=[11], severity="medium")
    other = triage._item("code", "Undefined name `count`",
                         found_by="bughunt:ruff", files=["calc.py"],
                         lines=[30])
    out = triage.merge([raised, lint, model, other])
    assert len(out) == 2
    one = out[0]
    assert one.found_by == ["tests", "bughunt:ruff", "audit:model"]
    assert one.test == "tests/test_calc.py::test_total"
    assert one.severity in ("high", "medium")


def test_the_list_and_its_view_are_saved_and_read_back(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    triage.save(s.host.fs, tl)
    back = triage.load(s.host.fs)
    assert [i.as_dict() for i in back.items] == [i.as_dict()
                                                 for i in tl.items]
    view = (tmp_path / "TRIAGE.md").read_text()
    assert view.startswith("# Triage")
    assert "edits here are overwritten" in view
    for it in tl.items:
        assert f"**{it.id}**" in view
    ev = [e for e in s.journal.events() if e.get("event") == "triage"]
    assert ev and ev[-1]["data"]["action"] == "diagnose"


# --------------------------------------------------------------------------
# working one item
# --------------------------------------------------------------------------

def test_a_request_item_never_reaches_a_repair(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    q = _by(tl, "request")[0]

    def no_debug(report):
        raise AssertionError("a question was sent to Session.debug")
    s.debug = no_debug
    got = triage.fix(s, tl, q.id)
    assert got.state == "needs-answer" and "MAX_ITEMS" in got.sentence
    with pytest.raises(ValueError):
        triage.options(s, tl, q.id)
    pinned = triage.answer(s, tl, q.id, "MAX_ITEMS is 12")
    assert pinned.state == "answered"
    assert tl.get(q.id).status == "answered"
    assert tl.decisions[-1]["answer"] == "MAX_ITEMS is 12"
    # no longer gating the repairs
    assert all(q.id not in i.depends_on for i in tl.items)


def test_the_pinned_answer_reaches_every_later_repair(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    triage.answer(s, tl, _by(tl, "request")[0].id, "MAX_ITEMS is 12")
    median = next(i for i in _by(tl, "code")
                  if "test_median_even" in i.title)
    triage.choose(s, tl, median.id, text="fix the even case of median",
                  how_verified="tests/test_calc.py passes")
    fake = _FakeDebug(tmp_path, {"calc.py": CALC_FIXED}, state="repaired")
    s.debug = fake
    got = triage.fix(s, tl, median.id)
    report = fake.reports[0]
    assert "MAX_ITEMS is 12" in report.description
    assert "fix the even case of median" in report.description
    assert report.files == ("calc.py",)
    assert got.state == "fixed", got.sentence
    assert "tests/test_calc.py passes" in got.sentence


def test_a_fix_whose_test_passes_but_is_still_found_is_not_fixed(tmp_path):
    placeholder = CALC + "\n\ndef spread(xs):\n    # ... rest unchanged\n" \
                         "    return max(xs) - min(xs)\n"
    _write(tmp_path, {"calc.py": placeholder,
                      "tests/test_calc.py": TEST_CALC.replace(
                          "    def test_median_even(self):\n"
                          "        self.assertEqual(median([4, 1, 3, 2]), "
                          "2.5)\n", "")})
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    item = next(i for i in tl.items if "placeholder" in i.title)
    assert item.found_by == ["bughunt:keep"]
    triage.choose(s, tl, item.id, text="remove the placeholder comment",
                  how_verified="tests/test_calc.py")
    s.debug = _FakeDebug(tmp_path, {"calc.py": placeholder})   # no change
    got = triage.fix(s, tl, item.id)
    assert got.verified == "tests/test_calc.py passes"     # its check passed
    assert got.state == "still-failing"                    # … still found
    assert "Triage still finds it" in got.sentence
    assert tl.get(item.id).status == "open"


def test_one_fix_dissolves_the_item_that_depended_on_it(tmp_path):
    test_middle = ('import unittest\n\nfrom report import middle\n\n\n'
                   'class TestMiddle(unittest.TestCase):\n'
                   '    def test_middle(self):\n'
                   '        self.assertEqual(middle([4, 1, 3, 2]), '
                   '"median 2.5")\n')
    _stalled(tmp_path, {"tests/test_middle.py": test_middle})
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    middle = next(i for i in tl.items if "test_middle" in i.title)
    triage.choose(s, tl, median.id, text="fix median",
                  how_verified="tests/test_calc.py")
    s.debug = _FakeDebug(tmp_path, {"calc.py": CALC_FIXED})
    got = triage.fix(s, tl, median.id)
    assert got.state == "fixed"
    assert middle.id in got.delta.resolved
    assert tl.get(middle.id).status == "resolved"
    assert any(h["what"] == "resolved" and h["by"] == median.id
               for h in tl.get(middle.id).history)


def test_options_from_different_personas_refused_and_merged(tmp_path):
    _stalled(tmp_path)
    same = ('{"approach": "average the two middle values in `median`", '
            '"files": ["calc.py"], "risk": "low", '
            '"how_verified": "tests/test_calc.py::test_median_even", '
            '"size": 4}')
    unverifiable = ('{"approach": "rewrite `median`", "files": ["calc.py"], '
                    '"risk": "low", "how_verified": "", "size": 3}')
    s = _session(tmp_path, [same, same, unverifiable, unverifiable])
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    opts = triage.options(s, tl, median.id)
    assert len(opts) == 1                         # two were really one
    assert opts[0].merged == [opts[0].merged[0]] and opts[0].persona
    item = tl.get(median.id)
    assert "were really" in item.options_note or "really one" in \
        item.options_note
    assert "named no way to verify" in item.options_note
    assert "all from one model" in item.options_note
    assert triage.choose(s, tl, median.id, option_id=opts[0].id) == ""
    assert tl.get(median.id).chosen["how_verified"].startswith(
        "tests/test_calc.py")


def test_the_operators_own_approach_needs_a_check(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    item = _by(tl, "code")[0]
    ask = triage.choose(s, tl, item.id, text="use statistics.median")
    assert ask.startswith("How will we know it worked?")


def test_discussing_writes_nothing_but_the_conversation(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path, ["The even case takes the lower middle value."])
    tl = triage.diagnose(s)
    before = {p: p.read_text() for p in tmp_path.glob("*.py")}
    item = next(i for i in tl.items if "test_median_even" in i.title)
    reply = triage.discuss(s, tl, item.id, "why does median fail?")
    assert reply == "The even case takes the lower middle value."
    assert {p: p.read_text() for p in tmp_path.glob("*.py")} == before
    assert [m["role"] for m in tl.get(item.id).chat] == ["operator",
                                                         "engine"]
    prompt = "\n".join(m.content for m in s.host.llm.prompts[0])
    assert "test_median_even" in prompt and "[THE CODE]" in prompt


def test_not_a_fault_is_pinned_and_never_reopened(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    test = _by(tl, "test")[0]
    assert triage.close(s, tl, test.id, "not-a-fault") == \
        "say why it is intended"
    assert triage.close(s, tl, test.id, "not-a-fault",
                        reason="2.0 is what I want") == ""
    again = triage.diagnose(s, previous=tl)
    found = [i for i in again.items if i.key == test.key]
    assert [i.status for i in found] == ["not-a-fault"]


def test_harness_and_unfinished_items_are_never_repaired(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.diagnose(s)
    s.debug = lambda r: (_ for _ in ()).throw(AssertionError("repaired"))
    item = _by(tl, "unfinished")[0]
    got = triage.fix(s, tl, item.id)
    assert got.state == "needs-continue" and SID in got.sentence


# --------------------------------------------------------------------------
# the build, resume, and the sentences
# --------------------------------------------------------------------------

def test_a_build_left_with_an_open_list_says_so_on_resume(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    triage.save(s.host.fs, triage.diagnose(s))
    state = resumable.state_of(s.host.fs, SID)
    assert state.triage_open >= 4
    assert f"{state.triage_open} things in Triage" in state.sentence()
    assert f"triage: {state.triage_open} open" in state.sentence("engineer")
    assert state.as_dict()["triage_open"] == state.triage_open


def test_run_automatic_saves_the_list_and_says_it_is_ready(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    tl = triage.run_automatic(s)
    assert (tmp_path / triage.LIST_PATH).exists()
    ready = [d for k, m, d in s.host.events.of("status")
             if (d or {}).get("triage_ready")]
    assert ready and ready[-1]["triage_ready"] == tl.counts()
    assert ready[-1]["items"] == len(tl.open_items)


def test_a_failing_build_runs_triage_when_switched_on(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_suspects as ts
    host, session = ts._session(tmp_path, [ts.PLAN, ts.NAV_BUGGY,
                                           ts.TEST_MIXED, ts.REPAIR],
                                adjudicate=False, triage_on_failure=True)
    session.run(ts.REQUEST)
    assert (tmp_path / triage.LIST_PATH).exists()
    assert (tmp_path / "TRIAGE.md").exists()
    assert any((d or {}).get("triage_ready") is not None
               for _k, _m, d in host.events.of("status"))
    # and off — the scripted doubles' default — nothing is written
    other = tmp_path / "off"
    other.mkdir()
    host2, s2 = ts._session(other, [ts.PLAN, ts.NAV_BUGGY, ts.TEST_MIXED,
                                    ts.REPAIR], adjudicate=False)
    s2.run(ts.REQUEST)
    assert not (other / triage.LIST_PATH).exists()


def test_improve_apply_can_pause_stop_and_recheck(tmp_path):
    _write(tmp_path, {"calc.py": CALC})
    s = _session(tmp_path)
    calls = []

    def fake(report):
        calls.append(report)
        return dr.DebugResult("still-failing", "no")
    s.debug = fake
    items = [improve.ChangeItem(id=f"c{i}", title=f"change {i}",
                                files=["calc.py"]) for i in range(3)]
    assert len(improve.apply(s, items)) == 3            # as it always was
    calls.clear()
    assert len(improve.apply(s, items, pause_between=True)) == 1
    assert len(improve.apply(s, items, stop_on_failure=True)) == 1
    seen = []
    improve.apply(s, items, recheck=lambda it, r: seen.append(it.id) or
                  it.id != "c1")
    assert seen == ["c0", "c1"]


def _instructions_by_hand(path: Path) -> list[str]:
    """String constants (not docstrings) telling the operator to fix,
    write or repair something by hand, whose statement never says Triage."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    source = path.read_text(encoding="utf-8").splitlines()
    docs = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant):
            docs.add(id(body[0].value))
    bad = []
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.stmt):
            continue
        text = "\n".join(source[stmt.lineno - 1:(stmt.end_lineno or
                                                 stmt.lineno)])
        consts = [c for c in ast.walk(stmt) if isinstance(c, ast.Constant)
                  and isinstance(c.value, str) and id(c) not in docs]
        words = " ".join(c.value for c in consts)
        import re
        if re.search(r"\b(fix|write|repair|correct)\w*\b[^.;]{0,60}\bby hand",
                     words, re.I) and "Triage" not in text:
            bad.append(f"{path.name}:{stmt.lineno}")
    return bad


def test_no_by_hand_instruction_without_triage():
    root = Path(__file__).resolve().parent.parent / "cognitive_coder"
    bad = []
    for path in sorted(root.glob("*.py")):
        bad += _instructions_by_hand(path)
    # one statement can hold another, so report each place once
    assert sorted(set(bad)) == []


# --------------------------------------------------------------------------
# try another model
# --------------------------------------------------------------------------

class _Roster(ScriptedLLM):
    """A model port with a roster: each model answers from its own script;
    `load_model` swaps; "broken" will not load."""

    def __init__(self, scripts: dict, current: str = "small") -> None:
        super().__init__([], supports_tools=False, name=current)
        self.scripts = scripts
        self.current = current
        self.loads: list[str] = []

    def roster(self):
        from cognitive_coder.types import ModelSlot
        return [ModelSlot(name=n, kind="chat", loaded=n == self.current)
                for n in self.scripts]

    def load_model(self, name, *, cancel=None):
        self.loads.append(name)
        if name == "broken":
            return "it ran out of memory"
        self.current = self._name = name
        return ""

    def complete(self, messages, **kw):
        self._replies = self.scripts[self.current]
        return super().complete(messages, **kw)


def _roster_session(root: Path, scripts: dict) -> Session:
    s = _session(root)
    s.host.llm = _Roster(scripts)
    return s


def test_another_model_works_the_item_and_the_first_comes_back(tmp_path):
    _stalled(tmp_path)
    s = _roster_session(tmp_path, {"small": [], "big": [], "broken": []})
    assert [m["name"] for m in triage.models(s)] == ["small", "big",
                                                    "broken"]
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    triage.choose(s, tl, median.id, text="fix median",
                  how_verified="tests/test_calc.py")
    seen = []

    def debug(report):
        seen.append(s.host.llm.current)          # which model did the work
        _write(tmp_path, {"calc.py": CALC_FIXED})
        return dr.DebugResult("repaired", "scripted",
                              diffs={"calc.py": "+"})
    s.debug = debug
    got = triage.fix(s, tl, median.id, model="big")
    assert seen == ["big"]
    assert s.host.llm.loads == ["big", "small"]     # and loaded back
    assert s.host.llm.current == "small"
    assert got.state == "fixed" and got.sentence.endswith("(with big)")
    hist = [h["what"] for h in tl.get(median.id).history]
    assert "other model" in hist
    ev = [e["data"] for e in s.journal.events()
          if e.get("event") == "triage" and e["data"]["action"] == "model"]
    assert ev and ev[-1]["other_model"] == "big"
    assert ev[-1]["before"] == "small"


def test_a_model_that_cannot_be_loaded_repairs_nothing(tmp_path):
    _stalled(tmp_path)
    s = _roster_session(tmp_path, {"small": [], "broken": []})
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    triage.choose(s, tl, median.id, text="fix median",
                  how_verified="tests/test_calc.py")
    s.debug = lambda r: (_ for _ in ()).throw(AssertionError("repaired"))
    for name, why in (("broken", "could not be loaded"),
                      ("nowhere", "is not one of the models")):
        got = triage.fix(s, tl, median.id, model=name)
        assert got.state == "refused" and why in got.sentence
    assert s.host.llm.current == "small"
    assert tl.get(median.id).rounds == 0


def test_without_a_roster_another_model_is_said_not_faked(tmp_path):
    _stalled(tmp_path)
    s = _session(tmp_path)
    assert triage.models(s) == []
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    triage.choose(s, tl, median.id, text="fix median",
                  how_verified="tests/test_calc.py")
    got = triage.fix(s, tl, median.id, model="big")
    assert got.state == "refused"
    assert "cannot load another model" in got.sentence


def test_options_from_a_second_model_are_added_and_said_independent(
        tmp_path):
    _stalled(tmp_path)
    small = ('{"approach": "average the two middle values in `median`", '
             '"files": ["calc.py"], "risk": "low", '
             '"how_verified": "tests/test_calc.py", "size": 4}')
    big = ('{"approach": "use `statistics.median` in `median`", '
           '"files": ["calc.py"], "risk": "low", '
           '"how_verified": "tests/test_calc.py", "size": 2}')
    s = _roster_session(tmp_path, {"small": [small] * 3, "big": [big] * 3})
    tl = triage.diagnose(s)
    median = next(i for i in tl.items if "test_median_even" in i.title)
    first = triage.options(s, tl, median.id)
    assert len(first) == 1 and "all from one model" in \
        tl.get(median.id).options_note
    both = triage.options(s, tl, median.id, model="big")
    assert [o.model for o in both] == ["small", "big"]
    assert len({o.id for o in both}) == 2
    assert "from 2 models (big, small) — independent opinions" in \
        tl.get(median.id).options_note
    assert s.host.llm.current == "small"
