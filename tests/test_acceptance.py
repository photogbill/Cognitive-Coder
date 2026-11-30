# SPDX-License-Identifier: Apache-2.0
"""The acceptance ledger (acceptance.py) and tests from words (repro.py) —
docs/NEXT_PLAN_20261129.md §7 and §6.

Held here, against a real project folder and a scripted model:

* every requirement, decision and example of the request is a row, word
  for word; an example is proven by ITS test, not by its file being green;
* "no network" and "standard library only" are scans of the imports —
  proven when nothing imports one, contradicted (with the line) when
  something does;
* the model's mapping counts only when its quote of the assertion is in
  the named test; a made-up quote is refused and the row stays not
  checked; with the model off, the rows say so;
* the headline says how many are proven, contradicted, not checked;
* a build writes ACCEPTANCE.md and the `acceptance` event when switched on,
  and nothing when switched off;
* Triage lists each "not checked" row as a check to write; a passing check
  proves it, a failing one hands the item to a repair;
* Debug & Repair, given only words: the reproducer is written FIRST, fails,
  becomes the repair's check, and stays; a test that does not fail asks one
  question (when the host can ask) and is removed; a description about
  looks is said to be untestable; a reproducer that cannot even import the
  code is not kept.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cognitive_coder import acceptance, repro, triage  # noqa: E402
from cognitive_coder import debugrepair as dr  # noqa: E402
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

REQUEST = """Build a tiny calculator, src/calc.py.

* It MUST work offline.
* `add(a, b)` in src/calc.py: `(2, 3)` -> `5`.
* `mul(a, b)` in src/calc.py: `(2, 3)` -> `6`.
* Division by zero must return None, never raise.
* Results must never be rounded.

## Decisions confirmed by the operator
- Negative numbers are allowed: yes
"""
CALC = '''\
def add(a, b):
    return a + b


def mul(a, b):
    return a * b + 1


def div(a, b):
    if b == 0:
        return None
    return a / b
'''
CALC_FIXED = CALC.replace("a * b + 1", "a * b")
TEST_CALC = '''\
import unittest

from src.calc import add, div


class TestCalc(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_div_zero(self):
        self.assertIsNone(div(1, 0))
'''


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _project(root: Path, calc: str = CALC, vectors: bool = True) -> None:
    from cognitive_coder import specvectors
    _write(root, {"src/calc.py": calc, "tests/test_calc.py": TEST_CALC})
    if vectors:
        vs = specvectors.extract(REQUEST, ["src/calc.py"])
        assert len(vs) == 2
        _write(root, {"tests/test_spec_vectors_calc.py":
                      specvectors.test_file("src/calc.py", vs)})


def _session(root: Path, replies=(), **cfg) -> Session:
    host = Host(llm=ScriptedLLM(list(replies), supports_tools=False),
                fs=LocalFileSystem(str(root)), exec=SubprocessExec(),
                storage=MemoryStorage(str(root / ".state")),
                events=RecordingEvents(), approval=AutoApprove())
    cfg.setdefault("attempts", 1)
    cfg.setdefault("review_after_build", False)
    cfg.setdefault("capture_values", False)
    return Session(host, config=SessionConfig(**cfg))


def _row(ledger, words):
    return next(r for r in ledger.rows if words in r.said)


# --------------------------------------------------------------------------
# the ledger
# --------------------------------------------------------------------------

def test_every_requirement_decision_and_example_is_a_row(tmp_path):
    _project(tmp_path)
    s = _session(tmp_path)
    led = acceptance.build(s, request=REQUEST)
    said = [r.said for r in led.rows]
    assert "It MUST work offline." in said
    assert "Division by zero must return None, never raise." in said
    assert _row(led, "Negative numbers").kind == "decision"
    assert _row(led, "`add(a, b)`").kind == "example"
    # word for word: the request's own sentence, never a paraphrase
    assert any(r.said == "Results must never be rounded." for r in led.rows)


def test_an_example_is_proven_by_its_own_test_not_its_file(tmp_path):
    _project(tmp_path)              # mul is wrong: (2, 3) gives 7
    s = _session(tmp_path)
    led = acceptance.build(s, request=REQUEST)
    add, mul = _row(led, "`add(a, b)`"), _row(led, "`mul(a, b)`")
    # one file holds both vectors: one passes, one fails
    assert add.tests[0].split("::")[0] == mul.tests[0].split("::")[0]
    assert add.status == "proven", add.evidence
    assert mul.status == "contradicted", mul.evidence
    assert "fails" in mul.evidence


def test_offline_is_a_scan_of_the_imports(tmp_path):
    _project(tmp_path)
    led = acceptance.build(_session(tmp_path), request=REQUEST)
    row = _row(led, "offline")
    assert row.status == "proven" and "scan" in row.how
    (tmp_path / "net.py").write_text("import requests\n")
    led = acceptance.build(_session(tmp_path), request=REQUEST)
    row = _row(led, "offline")
    assert row.status == "contradicted"
    assert "net.py:1 imports `requests`" in row.evidence


def test_with_the_model_off_the_unmapped_rows_say_so(tmp_path):
    _project(tmp_path)
    led = acceptance.build(_session(tmp_path), request=REQUEST)
    row = _row(led, "Division by zero")
    assert row.status == "not checked"
    assert any("mapping is a model call" in n for n in led.notes)


def test_a_mapping_counts_only_with_its_quote_in_the_test(tmp_path):
    _project(tmp_path)
    reply = json.dumps({"map": [
        # numbered as the call lists them: the decision, then these two
        {"n": 2, "test": "tests/test_calc.py::TestCalc.test_div_zero",
         "quote": "self.assertIsNone(div(1, 0))"},
        {"n": 3, "test": "tests/test_calc.py::TestCalc.test_add",
         "quote": "self.assertEqual(round(add(0.1, 0.2), 9), 0.3)"},
    ]})
    s = _session(tmp_path, [reply])
    led = acceptance.build(s, request=REQUEST, use_model=True)
    div = _row(led, "Division by zero")
    rounded = _row(led, "never be rounded")
    assert div.status == "proven", div.evidence
    assert div.quote == "self.assertIsNone(div(1, 0))"
    # the quoted assertion is not in test_add: no quote, no credit
    assert rounded.status == "not checked"
    assert rounded.tests == []
    assert any("refused" in n for n in led.notes)
    assert led.model_calls == 1


def test_the_headline_counts_each_status(tmp_path):
    _project(tmp_path)
    led = acceptance.build(_session(tmp_path), request=REQUEST)
    c = led.counts()
    n = len(led.rows)
    assert led.headline().startswith(f"{c['proven']} of {n} things you "
                                     f"asked for")
    assert c["contradicted"] == 1 and c["not checked"] >= 2
    assert "; 1 is contradicted by the code" in led.headline()
    assert f"; {c['not checked']} were not checked" in led.headline()


def test_the_page_the_rows_and_the_event_are_written(tmp_path):
    _project(tmp_path)
    s = _session(tmp_path)
    led = acceptance.run(s, request=REQUEST)
    page = (tmp_path / "ACCEPTANCE.md").read_text()
    assert led.headline()[1:] in page
    assert "| It MUST work offline. | **proven** |" in page
    back = acceptance.load(s.host.fs)
    assert [r.said for r in back.rows] == [r.said for r in led.rows]
    rows = [r for r in s.journal.events() if r.get("event") == "acceptance"]
    assert rows and rows[-1]["data"]["counts"] == led.counts()


# --------------------------------------------------------------------------
# a build, end to end
# --------------------------------------------------------------------------

def test_a_build_writes_the_ledger_only_when_switched_on(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_suspects as ts
    on, off = tmp_path / "on", tmp_path / "off"
    on.mkdir()
    off.mkdir()
    host, session = ts._session(on, [ts.PLAN, ts.NAV_BUGGY, ts.TEST_MIXED,
                                     ts.REPAIR], adjudicate=False,
                                acceptance_ledger=True)
    session.run(ts.REQUEST + "\nThe program must never use the network.\n")
    assert (on / "ACCEPTANCE.md").exists()
    assert session.acceptance is not None
    assert session.report().splitlines()[0].startswith("[accepted]")
    assert any((d or {}).get("phase") == "acceptance"
               for _k, _m, d in host.events.of("status"))
    host2, s2 = ts._session(off, [ts.PLAN, ts.NAV_BUGGY, ts.TEST_MIXED,
                                  ts.REPAIR], adjudicate=False)
    s2.run(ts.REQUEST)
    assert not (off / "ACCEPTANCE.md").exists()


# --------------------------------------------------------------------------
# Triage: "not checked" is a check to write
# --------------------------------------------------------------------------

def _with_build(root: Path) -> None:
    j = Journal(LocalFileSystem(str(root)), "build-1")
    j.log("session_start", request=REQUEST, model="m", session="build-1",
          profile={}, config={"lang": "python"})
    j.log("plan", files=["src/calc.py", "tests/test_calc.py"])
    j.log("session_end", ok=True, files=["src/calc.py"], failed=[])


CHECK_PASSES = json.dumps({"testable": True, "why": "", "test": (
    "import unittest\nfrom src.calc import add\n\n\n"
    "class TestRounding(unittest.TestCase):\n"
    "    def test_not_rounded(self):\n"
    "        self.assertEqual(add(0.25, 0.5), 0.75)\n")})
CHECK_FAILS = json.dumps({"testable": True, "why": "", "test": (
    "import unittest\nfrom src.calc import mul\n\n\n"
    "class TestRounding(unittest.TestCase):\n"
    "    def test_not_rounded(self):\n"
    "        self.assertEqual(mul(0.5, 0.5), 0.25)\n")})


def test_triage_lists_not_checked_rows_as_checks_to_write(tmp_path):
    _project(tmp_path, calc=CALC_FIXED)
    _with_build(tmp_path)
    s = _session(tmp_path, acceptance_ledger=True)
    tl = triage.diagnose(s)
    items = [i for i in tl.items if i.cause == "unchecked"]
    said = {i.said for i in items}
    assert "Results must never be rounded." in said
    assert "It MUST work offline." not in said        # the scan proved it
    assert (tmp_path / "ACCEPTANCE.md").exists()      # made by the stage


def test_a_passing_check_proves_the_row(tmp_path):
    _project(tmp_path, calc=CALC_FIXED)
    _with_build(tmp_path)
    s = _session(tmp_path, [CHECK_PASSES], acceptance_ledger=True)
    tl = triage.diagnose(s)
    item = next(i for i in tl.items if i.said ==
                "Results must never be rounded.")
    item.files = ["src/calc.py"]
    got = triage.fix(s, tl, item.id)
    assert got.state == "fixed", got.sentence
    assert "tests/acceptance/" in got.sentence
    led = acceptance.load(s.host.fs)
    row = _row(led, "never be rounded")
    assert row.status == "proven" and row.how == "a check written for it"


def test_a_failing_check_hands_the_item_to_a_repair(tmp_path):
    _project(tmp_path, calc=CALC)          # mul(0.5, 0.5) gives 1.25
    _with_build(tmp_path)
    s = _session(tmp_path, [CHECK_FAILS], acceptance_ledger=True)
    tl = triage.diagnose(s)
    item = next(i for i in tl.items if i.said ==
                "Results must never be rounded.")
    item.files = ["src/calc.py"]
    got = triage.fix(s, tl, item.id)
    assert got.state == "contradicted", got.sentence
    assert tl.get(item.id).status == "checked"
    now = [i for i in tl.items if not i.closed and i.cause == "code"
           and any("tests/acceptance/" in f for f in i.files)]
    assert now, [(i.id, i.cause, i.files) for i in tl.items]
    assert f"repairing it is now {now[0].id}" in got.sentence


# --------------------------------------------------------------------------
# §6 reproducer first
# --------------------------------------------------------------------------

REPRO_FAILS = json.dumps({"testable": True, "why": "", "test": (
    "import unittest\nfrom src.calc import mul\n\n\n"
    "class TestReported(unittest.TestCase):\n"
    "    def test_two_times_three(self):\n"
    "        self.assertEqual(mul(2, 3), 6)\n")})
REPRO_PASSES = json.dumps({"testable": True, "why": "", "test": (
    "import unittest\nfrom src.calc import add\n\n\n"
    "class TestReported(unittest.TestCase):\n"
    "    def test_add(self):\n"
    "        self.assertEqual(add(2, 3), 5)\n")})
REPRO_BROKEN = json.dumps({"testable": True, "why": "", "test": (
    "import unittest\nimport src.calc as calc\n\n\n"
    "class TestReported(unittest.TestCase):\n"
    "    def test_x(self):\n"
    "        self.assertEqual(calc.mul(2, 3), sixx)\n")})


def test_a_described_fault_gets_a_failing_reproducer_then_a_fix(tmp_path):
    _project(tmp_path, vectors=False)
    s = _session(tmp_path, [REPRO_FAILS, f"```python\n{CALC_FIXED}```"],
                 reproducer_first=True)
    result = s.debug(dr.DebugReport(
        description="two times three shows 7, not 6", files=("src/calc.py",)))
    assert result.reproducer.startswith("tests/repro/test_repro_calc_")
    assert result.state == "fixed", (result.verdict, result.reproducer_note)
    assert "now passes, and stays" in result.verdict
    kept = (tmp_path / result.reproducer).read_text()
    assert kept.startswith("# " + repro.SENTINEL["repro"])
    assert "# said: two times three shows 7, not 6" in kept
    assert (tmp_path / "src" / "calc.py").read_text() == CALC_FIXED
    rows = [r for r in s.journal.events() if r.get("event") == "reproducer"]
    assert rows and rows[0]["data"]["state"] == "failing"


def test_a_reproducer_that_passes_asks_one_question_and_is_removed(
        tmp_path):
    _project(tmp_path, vectors=False)
    s = _session(tmp_path, [REPRO_PASSES], reproducer_first=True)
    result = s.debug(dr.DebugReport(description="adding gives odd totals",
                                    files=("src/calc.py",), may_ask=True))
    assert result.state == "question"
    assert result.question == dr.QUESTION
    assert not list((tmp_path / "tests" / "repro").glob("test_*.py"))
    assert (tmp_path / "src" / "calc.py").read_text() == CALC  # nothing repaired


def test_without_a_way_to_ask_the_repair_says_it_has_no_test(tmp_path):
    _project(tmp_path, vectors=False)
    s = _session(tmp_path, [REPRO_PASSES, f"```python\n{CALC_FIXED}```"],
                 reproducer_first=True)
    result = s.debug(dr.DebugReport(description="multiplying is off",
                                    files=("src/calc.py",)))
    assert result.state == "repaired", result.verdict
    assert "this repair has no test behind it" in result.verdict
    assert result.reproducer == ""


def test_a_fault_about_looks_is_not_tested(tmp_path):
    assert repro.purely_visual("the colours are ugly")
    assert not repro.purely_visual("the total is wrong when the list is empty")
    assert not repro.purely_visual("the ball goes through the paddle")
    _project(tmp_path, vectors=False)
    s = _session(tmp_path, [f"```python\n{CALC}```"], reproducer_first=True)
    result = s.debug(dr.DebugReport(description="the colours are ugly",
                                    files=("src/calc.py",)))
    assert "no test can check" in result.reproducer_note
    assert not (tmp_path / "tests" / "repro").exists()


def test_a_reproducer_that_is_itself_broken_is_not_kept(tmp_path):
    _project(tmp_path, vectors=False)
    s = _session(tmp_path)
    s.host.llm = ScriptedLLM([REPRO_BROKEN], supports_tools=False)
    w = repro.write(s, "two times three is wrong", ["src/calc.py"])
    assert w.state == "not-written", w.sentence
    assert "itself broken" in w.sentence and "NameError" in w.sentence
    assert not list((tmp_path / "tests" / "repro").glob("test_*.py"))


def test_the_reproducer_switch_off_is_todays_path(tmp_path):
    _project(tmp_path, vectors=False)
    s = _session(tmp_path, [f"```python\n{CALC_FIXED}```"])
    result = s.debug(dr.DebugReport(description="two times three is 7",
                                    files=("src/calc.py",)))
    assert result.reproducer == "" and result.reproducer_note == ""
    assert result.state == "repaired", result.verdict


def test_guided_still_asks_before_repairing_a_guessed_file(tmp_path):
    """The reproducer step locates the file itself; Guided mode still asks
    before that guess is repaired — and the confirmed run uses the same
    reproducer instead of writing a second one."""
    _project(tmp_path, vectors=False)
    locate = json.dumps({"files": ["src/calc.py"], "why": "mul is there"})
    s = _session(tmp_path, [locate, REPRO_FAILS], reproducer_first=True)
    first = s.debug(dr.DebugReport(description="two times three shows 7",
                                   confirm_targets=True))
    assert first.state == "located", first.verdict
    assert first.targets[0] == "src/calc.py"
    assert first.reproducer
    assert (tmp_path / "src" / "calc.py").read_text() == CALC
    s2 = _session(tmp_path, [f"```python\n{CALC_FIXED}```"],
                  reproducer_first=True)
    second = s2.debug(dr.DebugReport(description="two times three shows 7",
                                     files=tuple(first.targets)))
    assert second.reproducer == first.reproducer
    assert "written earlier for the same words" in second.reproducer_note
    assert second.state == "fixed", second.verdict
    assert len(list((tmp_path / "tests" / "repro").glob("test_*.py"))) == 1


def test_an_example_for_a_top_level_module_is_lifted():
    """Found on the way (specvectors' path rule needed a folder): an
    example for a root-level `calc.py` was never made a test."""
    from cognitive_coder import specvectors
    got = specvectors.extract("* `add(a, b)` in calc.py: `(2, 3)` -> `5`.",
                              ["calc.py"])
    assert [(v.path, v.call, v.expected) for v in got] == [
        ("calc.py", "add(2, 3)", "5")]
