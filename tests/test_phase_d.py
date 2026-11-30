# SPDX-License-Identifier: Apache-2.0
"""Phase D of docs/NEXT_PLAN_20261129.md — §4 search and select
(searchselect.py), §5 tests that do not share the code's blind spot, §8
property tests (properties.py).

Held here:

* §8: the four rules are lifted by rule, word for word, attributed to a
  file; an argument's range is not mistaken for the result's; inputs come
  from the signature (or the request's own); a parameter with no type is
  said, not guessed; the file runs on the stdlib cases (and finds a real
  fault); a model's proposal counts only with its quote in the request;
  the acceptance ledger lists a rule with its test and puts a failing one
  to the judge;
* §5: with `independent_tests` the tester is shown the module's interface
  only, never its bodies, and the ledger repeats how each test was
  written; off, it is shown the source and recorded as not independent;
  a test writer is loaded for a test file and the coder loaded back;
* §4: scripted candidates — two right and identical in behaviour, two
  wrong in different ways that still pass the tests, one failing them —
  a right one is chosen, by agreement; all failing the same assertion is
  evidence, nothing is written; the scratch copy never touches the
  project; and through the loop, a repair after a failed first attempt
  searches, and the switch off is the ladder alone.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cognitive_coder import acceptance, properties  # noqa: E402
from cognitive_coder import searchselect as ss  # noqa: E402
from cognitive_coder import symedit  # noqa: E402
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
from cognitive_coder.types import Completion, Task, Timeouts  # noqa: E402

GEO_REQUEST = """# Geometry — src/geo.py

* `bearing(dx: float, dy: float) -> float` is always in [0, 360).
* `order(xs: list[int])` returns a sorted list.
* `decode(encode(x)) == x` for any text, in src/geo.py.
* `clamp(x)` for x in [0, 10) gives x itself.
* `spread(a, b)` is never negative.
"""
GEO = '''\
import math


def bearing(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy))


def order(xs: list[int]) -> list[int]:
    return sorted(xs)


def encode(x: str) -> str:
    return x[::-1]


def decode(x: str) -> str:
    return x[::-1]


def clamp(x: int) -> int:
    return x


def spread(a, b):
    return abs(a - b)
'''


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _host(root: Path, replies=()) -> Host:
    return Host(llm=ScriptedLLM(list(replies), supports_tools=False),
                fs=LocalFileSystem(str(root)), exec=SubprocessExec(),
                storage=MemoryStorage(str(root / ".state")),
                events=RecordingEvents(), approval=AutoApprove())


def _session(root: Path, replies=(), **cfg) -> Session:
    cfg.setdefault("attempts", 1)
    cfg.setdefault("review_after_build", False)
    cfg.setdefault("capture_values", False)
    return Session(_host(root, replies), config=SessionConfig(**cfg))


# --------------------------------------------------------------------------
# §8 property tests
# --------------------------------------------------------------------------

def test_the_four_rules_are_lifted_word_for_word():
    props = properties.extract(GEO_REQUEST, ["src/geo.py"])
    got = {p.describe(): p for p in props}
    assert "bearing(…) is in [0, 360)" in got
    assert "order(…) is sorted" in got
    assert "decode(encode(x)) == x" in got
    assert "spread(…) is never negative" in got
    # "for x in [0, 10)" describes the ARGUMENT, not the result
    assert not any(p.name == "clamp" for p in props)
    b = got["bearing(…) is in [0, 360)"]
    assert b.quote == ("`bearing(dx: float, dy: float) -> float` is always "
                       "in [0, 360).")
    assert (b.low, b.high, b.low_open, b.high_open) == (0, 360, False, True)
    assert all(p.path == "src/geo.py" and p.source == "rule" for p in props)


def test_inputs_come_from_the_signature_and_an_untyped_one_is_said():
    props = properties.extract(GEO_REQUEST, ["src/geo.py"])
    planned, notes = properties.plan(props, GEO)
    names = {p.name for p, *_rest in planned}
    assert names == {"bearing", "order", "encode"}
    assert any("spread" in n and "no type" in n for n in notes)
    # deterministic: the same cases every time, boundaries first
    a = properties.cases(["float", "float"])
    assert a == properties.cases(["float", "float"])
    assert a[0] == (0.0, properties._FLOATS[7])
    assert properties.cases(["int", None]) == []
    # the request's own signature serves when the module has none yet
    planned2, _ = properties.plan(props, "")
    assert "bearing" in {p.name for p, *_r in planned2}


def test_the_property_file_runs_and_finds_a_real_fault(tmp_path):
    props = properties.extract(GEO_REQUEST, ["src/geo.py"])
    planned, _ = properties.plan(props, GEO)
    _write(tmp_path, {"src/geo.py": GEO,
                      "tests/test_properties_geo.py":
                      properties.test_file("src/geo.py", planned)})
    env_no_hyp = {"PYTHONPATH": str(tmp_path), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-I", "-c",
                        "import sys; sys.modules['hypothesis'] = None\n"
                        "import unittest; sys.path.insert(0, '.')\n"
                        "unittest.main(module='tests.test_properties_geo', "
                        "argv=['x'])"],
                       cwd=tmp_path, capture_output=True, text=True,
                       env=env_no_hyp)
    # atan2 gives negative bearings: the range rule catches it on the
    # stdlib cases alone; sorted and the round trip pass
    assert "test_01_bearing_range" in r.stderr
    assert "FAILED (failures=1)" in r.stderr, r.stderr[-1500:]
    text = (tmp_path / "tests/test_properties_geo.py").read_text()
    assert properties.is_property_file(text)
    assert dict(properties.quotes_in(text))[
        "Properties.test_01_bearing_range"].startswith("`bearing(dx")


def test_a_model_proposal_counts_only_with_its_quote(tmp_path):
    request = ("# Scores — src/score.py\n\n"
               "The `total(xs: list[int])` result can't go below zero.\n")
    reply = json.dumps({"properties": [
        {"file": "src/score.py", "function": "total", "kind": "nonneg",
         "quote": "result can't go below zero"},
        {"file": "src/score.py", "function": "total", "kind": "sorted",
         "quote": "the totals are always sorted"},
        {"file": "src/other.py", "function": "x", "kind": "nonneg",
         "quote": "result can't go below zero"}]})
    s = _session(tmp_path, [reply])
    got, note, calls = properties.propose(s, request, ["src/score.py"], [])
    assert [(p.name, p.kind, p.source) for p in got] == [
        ("total", "nonneg", "model")]
    assert "2 refused" in note and calls == 1


def test_the_ledger_lists_a_rule_and_judges_a_failing_one(tmp_path):
    props = properties.extract(GEO_REQUEST, ["src/geo.py"])
    planned, _ = properties.plan(props, GEO)
    _write(tmp_path, {"src/geo.py": GEO,
                      "tests/test_properties_geo.py":
                      properties.test_file("src/geo.py", planned)})
    verdict = json.dumps({"verdict": "code",
                          "quote": "is always in [0, 360)",
                          "why": "atan2 returns negative angles"})
    # the mapping call first (for the rows no rule covers), then the judge
    s = _session(tmp_path, [json.dumps({"map": []}), verdict])
    led = acceptance.build(s, request=GEO_REQUEST, use_model=True)
    row = next(r for r in led.rows if r.said.startswith("`bearing"))
    assert row.status == "contradicted", row.evidence
    assert "the judge agrees the code is wrong" in row.evidence
    assert row.independent.startswith("independent (written by rule")
    srt = next(r for r in led.rows if r.said.startswith("`order"))
    assert srt.status == "proven" and srt.kind == "rule"


def test_a_build_writes_the_property_file_when_switched_on(tmp_path):
    import test_suspects as ts
    request = ts.REQUEST + ("\n* `heading(x: float) -> float` in "
                            "src/nav.py is always in [0, 360).\n")
    host, session = ts._session(tmp_path, [ts.PLAN, ts.NAV_BUGGY,
                                           ts.TEST_MIXED, ts.REPAIR],
                                adjudicate=False, property_tests=True,
                                property_model=False)
    session.run(request)
    files = list((tmp_path / "tests").glob("test_properties_*.py"))
    assert [f.name for f in files] == ["test_properties_nav.py"], \
        sorted(p.name for p in (tmp_path / "tests").iterdir())
    assert session.property_files == {"src/nav.py":
                                      "tests/test_properties_nav.py"}


# --------------------------------------------------------------------------
# §5 independent tests
# --------------------------------------------------------------------------

def test_an_independent_tester_sees_the_interface_not_the_bodies(tmp_path):
    from cognitive_coder.loop import _interface_view
    view = _interface_view(GEO)
    assert "def bearing(dx: float, dy: float) -> float:" in view
    assert "atan2" not in view and "x[::-1]" not in view


def _tester_prompt(tmp_path, independent: bool):
    import test_loop as tl
    _write(tmp_path, {"calc.py": "def double(x: int) -> int:\n"
                                 "    \"\"\"Twice x.\"\"\"\n"
                                 "    return x + x + 1\n"})
    test_code = ("import unittest\nfrom calc import double\n\n\n"
                 "class T(unittest.TestCase):\n"
                 "    def test_double(self):\n"
                 "        self.assertEqual(double(2), 4)\n")
    host = tl._host(tmp_path, [f"```python\n{test_code}```"])
    loop = tl._loop(host, attempts=1, independent_tests=independent,
                    type_gate=())
    task = Task(id="t2", path="tests/test_calc.py", purpose="tests for calc",
                lang="python", persona="tester")
    loop.run_task(task, request="double(x) returns twice x",
                  covers="calc.py")
    sent = "\n".join(m.content for m in host.llm.prompts[0])
    return loop, sent


def test_with_the_switch_the_tester_is_shown_no_body(tmp_path):
    loop, sent = _tester_prompt(tmp_path, True)
    assert "interface only" in sent and "x + x + 1" not in sent
    assert loop.independence["tests/test_calc.py"] == \
        "independent (request only)"


def test_without_it_the_source_is_shown_and_said_so(tmp_path):
    loop, sent = _tester_prompt(tmp_path, False)
    assert "x + x + 1" in sent
    assert loop.independence["tests/test_calc.py"].startswith(
        "not independent")


class _Roster(ScriptedLLM):
    def __init__(self, replies):
        super().__init__(replies, supports_tools=False)
        self.loaded = "coder"
        self.loads: list[str] = []

    def roster(self):
        from cognitive_coder.types import ModelSlot
        return [ModelSlot(name="coder", loaded=self.loaded == "coder"),
                ModelSlot(name="tester", loaded=self.loaded == "tester")]

    def load_model(self, name, cancel=None):
        self.loaded = name
        self.loads.append(name)
        return ""


def test_a_test_writer_is_loaded_for_tests_and_the_coder_back(tmp_path):
    s = _session(tmp_path, test_writer="tester")
    s.host.llm = _Roster([])
    module = Task(id="t1", path="src/a.py", purpose="a", lang="python")
    test = Task(id="t2", path="tests/test_a.py", purpose="tests",
                lang="python", persona="tester")
    assert s._role_swap(test) == "tester"
    s._record_independence(test, "tester")
    assert s._role_swap(module) == ""
    assert s.host.llm.loads == ["tester", "coder"]
    assert s.test_independence["tests/test_a.py"] == \
        "independent (second model: tester)"


# --------------------------------------------------------------------------
# §4 search and select
# --------------------------------------------------------------------------

SIGN = '''\
def sign(x: int) -> int:
    """-1, 0 or 1, as x is negative, zero or positive."""
    return x
'''
SIGN_TEST = '''\
import unittest

from src.calc import sign


class TestSign(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(sign(5), 1)

    def test_negative(self):
        self.assertEqual(sign(-3), -1)
'''
RIGHT_A = "```python\ndef sign(x: int) -> int:\n    return (x > 0) - (x < 0)\n```"
RIGHT_B = ("```python\ndef sign(x: int) -> int:\n    if x > 0:\n        return 1"
           "\n    if x < 0:\n        return -1\n    return 0\n```")
WRONG_C = "```python\ndef sign(x: int) -> int:\n    return 1 if x > 0 else -1\n```"
WRONG_D = ("```python\ndef sign(x: int) -> int:\n    return 1 if x >= 0 else "
           "-1 if x > -1000 else -2\n```")
FAILS_E = "```python\ndef sign(x: int) -> int:\n    return x * 2\n```"


def _sign_project(root: Path) -> None:
    _write(root, {"src/calc.py": SIGN, "tests/test_calc.py": SIGN_TEST})


class _FakeLoop:
    """What searchselect.search needs of the Loop, scripted by seed."""

    def __init__(self, root: Path, replies: list[str], slots: int = 5):
        self.host = _host(root)
        self.config = SimpleNamespace(seed=None, project_mode=True,
                                      timeouts=Timeouts(), known_failing=())
        self.spec_tests: dict = {}
        self._slots = slots
        plan = ss.settings_for(len(replies), 0.2, 0)
        self._by_seed = {s: r for (_t, s), r in zip(plan, replies)}

    def _capabilities(self):
        return SimpleNamespace(parallel_slots=self._slots)

    def _complete(self, messages, temperature=0.2, seed=None):
        return Completion(text=self._by_seed[seed], finish_reason="stop")

    def _journal_call(self, *a, **k):
        pass

    def _check_cancel(self, *a):
        pass


def _search(root: Path, replies: list[str], slots: int = 5):
    loop = _FakeLoop(root, replies, slots)
    task = Task(id="t1", path="src/calc.py", purpose="sign", lang="python",
                test_path="tests/test_calc.py")

    def place(text):
        a = symedit.apply(SIGN, text, targets=["sign"])
        return a.code if a.ok else None
    return ss.search(loop=loop, task=task, code=SIGN, target="sign",
                     messages=[], n=len(replies), base_temperature=0.2,
                     apply=place, request="sign(x) is -1, 0 or 1")


def test_agreement_picks_a_right_candidate(tmp_path):
    _sign_project(tmp_path)
    sel = _search(tmp_path, [WRONG_C, RIGHT_B, FAILS_E, WRONG_D, RIGHT_A])
    passed = [c.k for c in sel.candidates if c.ok]
    assert passed == [1, 2, 4, 5], [(c.k, c.summary) for c in sel.candidates]
    assert sel.chosen is not None and sel.chosen.k in (2, 5), sel.why
    # the two right ones agree; each wrong one stands alone
    assert "2 of 4 that passed AGREE" in sel.why, sel.why
    assert "values made from its signature" in sel.input_sources
    # the smallest change of the agreeing pair
    assert sel.chosen.k == 5 and sel.chosen.diff <= \
        next(c for c in sel.candidates if c.k == 2).diff
    # the project was never written, and the scratch copy is gone
    assert (tmp_path / "src/calc.py").read_text() == SIGN
    assert not list((tmp_path / ss.WORK).rglob("*.py"))


def test_all_failing_the_same_way_is_evidence_and_nothing_is_chosen(
        tmp_path):
    _sign_project(tmp_path)
    same = ["```python\ndef sign(x: int) -> int:\n    return x * %d\n```" % k
            for k in (2, 3, 4)]
    sel = _search(tmp_path, same, slots=1)
    assert sel.chosen is None
    assert sel.evidence.startswith("3 of 3 candidates fail the same way"), \
        sel.evidence
    assert (tmp_path / "src/calc.py").read_text() == SIGN


def test_the_pure_pieces():
    a = ss.Candidate(1, 0.2, 1, ok=True, outputs=("1",), diff=3)
    b = ss.Candidate(2, 0.3, 2, ok=True, outputs=("1",), diff=5)
    c = ss.Candidate(3, 0.4, 3, ok=True, outputs=("0",), diff=1)
    chosen, why = ss.agree([a, b, c])
    assert chosen is a and "2 of 3 that passed AGREE" in why
    chosen, why = ss.agree([ss.Candidate(1, 0, 1, ok=True, diff=4),
                            ss.Candidate(2, 0, 2, ok=True, diff=2)])
    assert chosen.k == 2 and "nothing could compare" in why
    assert ss.literal_calls("f(1, 'a')\nf(x)\ng(2)\nf(3, k=1)", "f") == [
        (1, "a")]
    assert ss.settings_for(3, 0.2, 0)[0][0] == 0.2
    assert ss.searchable(SIGN, "sign") == ""
    assert "not a definition" in ss.searchable(SIGN, "nope")


def test_through_the_loop_a_repair_searches_and_the_switch_off_does_not(
        tmp_path):
    import test_loop as tl
    _sign_project(tmp_path)
    first = FAILS_E          # attempt 1, narrowed: fails the tests
    host = tl._host(tmp_path, [first, WRONG_C, RIGHT_A, RIGHT_B])
    loop = tl._loop(host, attempts=2, narrow="always", keep_existing=False,
                    type_gate=(), select_n=3)
    loop.journal = Journal(host.fs, "t")
    task = Task(id="t1", path="src/calc.py", purpose="sign", lang="python",
                test_path="tests/test_calc.py")
    out = loop.run_task(task, request="fix sign")
    assert out.ok, out.stopped_because
    ev = [e for e in loop.journal.events() if e.get("event") == "select"]
    assert ev and ev[0]["data"]["chosen"] in (2, 3), ev[0]["data"]
    assert len(ev[0]["data"]["candidates"]) == 3     # one slot: n drops to 3
    assert "(x > 0) - (x < 0)" in (tmp_path / "src/calc.py").read_text() \
        or "return 0" in (tmp_path / "src/calc.py").read_text()
    # and off: no search, one reply per attempt
    other = tmp_path / "off"
    other.mkdir()
    _sign_project(other)
    host2 = tl._host(other, [first, RIGHT_A])
    loop2 = tl._loop(host2, attempts=2, narrow="always", keep_existing=False,
                     type_gate=())
    loop2.journal = Journal(host2.fs, "t")
    out2 = loop2.run_task(task, request="fix sign")
    assert out2.ok
    assert not [e for e in loop2.journal.events()
                if e.get("event") == "select"]
