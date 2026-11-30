# SPDX-License-Identifier: Apache-2.0
"""Property tests: a rule the request states, checked over many inputs.

A rule such as *"`bearing(x, y)` is always in [0, 360)"* is one line as a
property, and it catches what three examples miss (NEXT_PLAN_20261129 §8).
Spec vectors (specvectors.py) lift the examples a request states; this
module lifts the RULES — by rule first (C5), never a model's reading:

* a range — `` `f(…)` `` … *in [a, b)*, *within (a, b]*, *between a and b*
  (inclusive): every result lies in it;
* never negative — *never negative*, *non-negative*, *>= 0*, *at least
  zero*: every result is ≥ 0;
* sorted — *always sorted*, *returns a sorted*, *in sorted order*: every
  result equals `sorted(result)`;
* a round trip, written as code — `` `decode(encode(x)) == x` ``: holds
  for every x.

Then, optionally, ONE structured model call proposes more of the same four
kinds; each must quote the sentence it came from, and the quote is checked
against the request, as `adjudicate.py` checks its quotes.

THE INPUTS come from the function's own signature — the pinned stub's
annotations — never from a model: boundary values and seeded random
values for `int`, `float`, `str`, `bool`, `list[…]` and `tuple[…, ...]`.
A parameter with no type, or a type outside those, means no inputs: the
property is not written, and that is said. When `hypothesis` is installed
where the tests run, the test file uses its strategies instead (and
shrinks a failure for us); otherwise the stdlib values — weaker, and the
file says so.

A FAILING PROPERTY IS NOT AUTOMATICALLY THE CODE'S FAULT: the rule may be
the model's misreading (when the model proposed it) or the request's own
looseness. So property files are NOT part of a module's verification the
way spec vectors are. They run in the acceptance ledger (acceptance.py),
where a failing one is put to the judge with its quote; and their inputs
are reused by search-and-select (select.py) as shared inputs.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import random
import re
from typing import Any

from . import specslice, specvectors

SENTINEL = ("cc-properties: written by Cognitive Coder from the rules the "
            "request states; a failing one is put to the judge before the "
            "code is blamed")
FILE_STEM = "test_properties_"
KINDS = ("range", "nonneg", "sorted", "roundtrip")
#: Inputs per property, at most (the stdlib path); hypothesis's own count.
MAX_CASES = 60
HYPOTHESIS_EXAMPLES = 100
#: A quote shorter than this proves nothing.
MIN_QUOTE_CHARS = 12

_NUM = r"-?\d+(?:\.\d+)?"
_RANGE = re.compile(
    rf"\b(?:in|within)\s+(?:the\s+(?:range|interval)\s+)?(?P<lo_b>[\[\(])\s*"
    rf"(?P<lo>{_NUM})\s*,\s*(?P<hi>{_NUM})\s*(?P<hi_b>[\]\)])")
_BETWEEN = re.compile(
    rf"\bbetween\s+(?P<lo>{_NUM})\s+and\s+(?P<hi>{_NUM})\b", re.I)
_NONNEG = re.compile(
    r"\b(never\s+negative|non-?negative|at\s+least\s+(zero|0)\b)|>=\s*0\b|"
    r"≥\s*0\b", re.I)
_SORTED = re.compile(
    r"\b(always\s+sorted|in\s+sorted\s+order|returns?\s+(a\s+|the\s+)?"
    r"sorted|sorted\s+ascending|in\s+ascending\s+order)\b", re.I)
#: A range that describes an ARGUMENT ("for x in [0, 10)", "when n is in
#: …", "with y in …"), not the result — not a rule about what it returns.
_ABOUT_ARG = re.compile(r"\b(for|when|where|if|with|given)\s+(\w+\s+)?"
                        r"(\w+\s+)?$", re.I)
_ROUNDTRIP = re.compile(
    r"`\s*(?P<outer>[A-Za-z_]\w*)\(\s*(?P<inner>[A-Za-z_]\w*)\(\s*"
    r"(?P<x>[A-Za-z_]\w*)\s*\)\s*\)\s*==\s*(?P=x)\s*`")


@dataclass(frozen=True)
class Prop:
    """One rule the request states about one function."""
    path: str              # the module
    name: str              # the function the rule is about
    kind: str              # range | nonneg | sorted | roundtrip
    quote: str             # the request's sentence, word for word
    low: float = 0.0
    high: float = 0.0
    low_open: bool = False
    high_open: bool = False
    inverse: str = ""      # roundtrip: the outer function
    source: str = "rule"   # rule | model

    def describe(self) -> str:
        if self.kind == "range":
            return (f"{self.name}(…) is in {'(' if self.low_open else '['}"
                    f"{_num(self.low)}, {_num(self.high)}"
                    f"{')' if self.high_open else ']'}")
        if self.kind == "nonneg":
            return f"{self.name}(…) is never negative"
        if self.kind == "sorted":
            return f"{self.name}(…) is sorted"
        return f"{self.inverse}({self.name}(x)) == x"


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


# --------------------------------------------------------------------------
# extraction, by rule
# --------------------------------------------------------------------------

def extract(request: str, paths: Sequence[str] = ()) -> list[Prop]:
    """Every rule the request states about a named function, attributed to
    a file the way spec vectors are (the section's heading, else a path in
    the same sentence); a rule for a file not planned is dropped."""
    planned = {p.replace("\\", "/").lower(): p for p in paths}
    out: list[Prop] = []
    seen: set[tuple[str, str, str]] = set()
    for section in specslice.sections(request or ""):
        heading_path = specvectors._path_in(section.heading)
        for sentence in specvectors._sentences(section.text):
            path = specvectors._path_in(sentence) or heading_path
            if not path:
                continue
            if planned and path.lower() not in planned:
                continue
            path = planned.get(path.lower(), path)
            for p in _rules_in(sentence, path):
                key = (p.path, p.name, p.describe())
                if key not in seen:
                    seen.add(key)
                    out.append(p)
    return out


def _rules_in(sentence: str, path: str) -> list[Prop]:
    quote = " ".join(sentence.split())
    out: list[Prop] = []
    for m in _ROUNDTRIP.finditer(sentence):
        out.append(Prop(path=path, name=m.group("inner"), kind="roundtrip",
                        inverse=m.group("outer"), quote=quote))
    sig = specvectors._SIGNATURE.search(sentence)
    if sig is None:
        return out
    name = sig.group("name")
    # the rule is read in the text AFTER the signature, so a range in an
    # argument's description ("`clamp(x)` for x in [0, 1)") is not mistaken
    # for one about the result — said plainly: only "… returns / is …"
    rest = sentence[sig.end():]
    m = next((r for r in _RANGE.finditer(rest)
              if not _ABOUT_ARG.search(rest[max(0, r.start() - 24):
                                            r.start()])), None)
    if m is not None:
        out.append(Prop(path=path, name=name, kind="range", quote=quote,
                        low=float(m.group("lo")), high=float(m.group("hi")),
                        low_open=m.group("lo_b") == "(",
                        high_open=m.group("hi_b") == ")"))
    else:
        b = _BETWEEN.search(rest)
        if b is not None:
            out.append(Prop(path=path, name=name, kind="range", quote=quote,
                            low=float(b.group("lo")),
                            high=float(b.group("hi"))))
    if _NONNEG.search(rest):
        out.append(Prop(path=path, name=name, kind="nonneg", quote=quote))
    if _SORTED.search(rest):
        out.append(Prop(path=path, name=name, kind="sorted", quote=quote))
    return out


# --------------------------------------------------------------------------
# the model's proposals, quote-checked
# --------------------------------------------------------------------------

_SCHEMA = ('{"properties": [{"file": "src/geo.py", "function": "bearing", '
           '"kind": "range", "low": 0, "high": 360, "low_open": false, '
           '"high_open": true, "inverse": "", "quote": "the request\'s own '
           'sentence, copied exactly"}]}')


def _norm(text: str) -> str:
    t = (text or "").replace("“", '"').replace("”", '"').replace("’", "'")
    return " ".join(t.replace("`", "").split()).lower()


def propose(session: Any, request: str, paths: Sequence[str],
            known: Sequence[Prop]) -> tuple[list[Prop], str, int]:
    """(more properties, a note, model calls) — ONE structured call; each
    proposal must name a planned file, one of the four kinds, and quote
    the request; the quote must be in it."""
    from . import personas, structured
    have = "\n".join(f"- {p.path}: {p.describe()}" for p in known) or "(none)"
    task = ("List the RULES the request states about what a function "
            "returns, of these four kinds only: range (the result always "
            "lies between two numbers), nonneg (never negative), sorted "
            "(the result is always sorted), roundtrip (one function undoes "
            "another). Each must quote, word for word, the request's "
            "sentence that states it. Do not invent a rule the request "
            "does not state; return an empty list if it states none beyond "
            "those already found.")
    try:
        got = structured.ask(
            session, personas.TESTER, task, keys=("properties",),
            example=_SCHEMA, temperature=0.1, max_tokens=900,
            extra=(f"[THE FILES]\n" + "\n".join(paths),
                   f"[ALREADY FOUND BY RULE]\n{have}",
                   f"[THE REQUEST]\n{request[:9000]}"),
            cancel=getattr(session, "cancel_token", None))
    except Exception as exc:                             # noqa: BLE001
        from .errors import BudgetExceeded, Cancelled
        if isinstance(exc, (Cancelled, BudgetExceeded)):
            raise
        return [], f"the model could not be asked: {exc}", 0
    if not got.ok:
        return [], f"the reply could not be read ({got.problem})", \
            got.attempts
    planned = {p.replace("\\", "/").lower(): p for p in paths}
    whole = _norm(request)
    out: list[Prop] = []
    refused = 0
    for d in got.data.get("properties") or ():
        if not isinstance(d, dict):
            continue
        path = planned.get(str(d.get("file", "")).replace("\\", "/")
                           .strip().lower(), "")
        kind = str(d.get("kind", "")).strip().lower()
        name = str(d.get("function", "")).strip()
        quote = " ".join(str(d.get("quote", "") or "").split())
        if not (path and kind in KINDS and re.fullmatch(r"[A-Za-z_]\w*", name)
                and len(quote) >= MIN_QUOTE_CHARS
                and _norm(quote) in whole):
            refused += 1
            continue
        try:
            lo, hi = float(d.get("low") or 0), float(d.get("high") or 0)
        except (TypeError, ValueError):
            refused += 1
            continue
        if kind == "range" and not lo < hi:
            refused += 1
            continue
        inverse = str(d.get("inverse", "") or "").strip()
        if kind == "roundtrip" and not re.fullmatch(r"[A-Za-z_]\w*", inverse):
            refused += 1
            continue
        out.append(Prop(path=path, name=name, kind=kind, quote=quote,
                        low=lo, high=hi,
                        low_open=bool(d.get("low_open")),
                        high_open=bool(d.get("high_open")),
                        inverse=inverse, source="model"))
    note = (f"{len(out)} more from the model, each quote found in the "
            f"request" + (f"; {refused} refused (no quote, a quote not in "
                          f"the request, or not one of the four kinds)"
                          if refused else ""))
    return out, note, got.attempts


# --------------------------------------------------------------------------
# inputs, from the signature — never from a model
# --------------------------------------------------------------------------

def spec_of(annotation: ast.AST | None) -> Any:
    """A parameter's annotation as a small spec: "int" | "float" | "str" |
    "bool" | ("list", spec) — or None when no inputs can be made for it."""
    if annotation is None:
        return None
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value,
                                                          str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(annotation, ast.Name):
        if annotation.id in ("int", "float", "str", "bool"):
            return annotation.id
        return None
    if isinstance(annotation, ast.Subscript):
        base = annotation.value
        bname = (base.id if isinstance(base, ast.Name) else
                 base.attr if isinstance(base, ast.Attribute) else "")
        inner = annotation.slice
        if bname in ("list", "List", "Sequence", "Iterable"):
            s = spec_of(inner)
            return ("list", s) if s is not None else None
        if bname in ("tuple", "Tuple") and isinstance(inner, ast.Tuple) \
                and len(inner.elts) == 2 \
                and isinstance(inner.elts[1], ast.Constant) \
                and inner.elts[1].value is Ellipsis:
            s = spec_of(inner.elts[0])
            return ("tuple", s) if s is not None else None
    return None


def signature(code: str, name: str) -> tuple[list[str], list[Any]] | None:
    """(parameter names, their specs) of the top-level function ``name``
    in ``code``; None when it is not there."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            args = node.args
            params = [*args.posonlyargs, *args.args]
            required = len(params) - len(args.defaults)
            params = params[:max(0, required)] or params
            return ([a.arg for a in params],
                    [spec_of(a.annotation) for a in params])
    return None


def _signature_in(sentence: str, name: str
                  ) -> tuple[list[str], list[Any]] | None:
    """The signature the request itself writes for ``name``, if any."""
    for m in specvectors._SIGNATURE.finditer(sentence or ""):
        if m.group("name") != name:
            continue
        return signature(f"def {name}({m.group('params')}): pass", name)
    return None


_INTS = [0, 1, -1, 2, -2, 3, 7, -7, 10, -10, 59, 60, 99, 100, -100, 179,
         180, 359, 360, 361, 999, 1000, -1000, 2 ** 31 - 1, -(2 ** 31)]
_FLOATS = [0.0, 1.0, -1.0, 0.5, -0.5, 1e-9, -1e-9, 0.1, 2.5, 89.999, 90.0,
           179.999, 180.0, 359.999, 360.0, 360.001, 720.5, -720.5, 1e6,
           -1e6]
_STRS = ["", "a", "abc", " ", "Hello, world", "a b c", "0", "-1", "ünï",
         "x" * 40]


def values(spec: Any, rng: random.Random, n: int) -> list[Any]:
    """``n`` values for a spec: its boundaries first, then seeded random."""
    if spec == "bool":
        base: list[Any] = [False, True]
        gen = (lambda: rng.random() < 0.5)
    elif spec == "int":
        base = list(_INTS)
        gen = (lambda: rng.randint(-10 ** 6, 10 ** 6))
    elif spec == "float":
        base = list(_FLOATS)
        gen = (lambda: round(rng.uniform(-1e4, 1e4), 6))
    elif spec == "str":
        base = list(_STRS)
        letters = "abcxyz XYZ019-_.,"
        gen = (lambda: "".join(rng.choice(letters)
                               for _ in range(rng.randint(0, 12))))
    elif isinstance(spec, tuple) and len(spec) == 2:
        kind, inner = spec
        small = values(inner, rng, 12)

        def gen() -> Any:
            k = rng.randint(0, 6)
            got = [rng.choice(small) for _ in range(k)] if small else []
            return tuple(got) if kind == "tuple" else got
        base = [[], small[:1], small[:3], list(reversed(small[:5]))]
        if kind == "tuple":
            base = [tuple(b) for b in base]
    else:
        return []
    out = base[:n]
    while len(out) < n:
        out.append(gen())
    return out


def cases(specs: Sequence[Any], *, n: int = MAX_CASES, seed: int = 1129
          ) -> list[tuple]:
    """Argument tuples for a function whose parameters have ``specs``;
    [] when any parameter has none. Each parameter's values are shifted
    against the others so the boundaries meet more than one partner."""
    if not specs or any(s is None for s in specs):
        return []
    rng = random.Random(seed)
    cols = [values(s, rng, n) for s in specs]
    if any(not c for c in cols):
        return []
    out = []
    for i in range(n):
        out.append(tuple(col[(i + 7 * j) % len(col)]
                         for j, col in enumerate(cols)))
    return out


# --------------------------------------------------------------------------
# the test file
# --------------------------------------------------------------------------

def test_path_for(module_path: str, test_dir: str = "tests") -> str:
    stem = module_path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = stem[:-3] if stem.endswith(".py") else stem
    return f"{test_dir}/{FILE_STEM}{stem}.py"


def is_property_file(text: str) -> bool:
    return SENTINEL in (text or "")


def plan(props: Sequence[Prop], code: str) -> tuple[list[tuple], list[str]]:
    """([(prop, params, specs, cases)], notes) — what can be written for
    the module's ``code`` as it stands (its pinned stub is enough)."""
    out, notes = [], []
    for p in props:
        # the module's own signature; else the one the request writes
        # (`bearing(dx: float, dy: float)` in the very sentence)
        sig = signature(code, p.name) or _signature_in(p.quote, p.name)
        if sig is None:
            notes.append(f"{p.describe()}: {p.name} is not a top-level "
                         f"function of {p.path}, so it is not checked")
            continue
        params, specs = sig
        if p.kind == "roundtrip" and signature(code, p.inverse) is None \
                and p.inverse not in p.quote:
            notes.append(f"{p.describe()}: {p.inverse} is not in {p.path}")
            continue
        if p.kind == "roundtrip" and len(params) != 1:
            notes.append(f"{p.describe()}: a round trip needs a function of "
                         f"one argument")
            continue
        got = cases(specs)
        if not got:
            missing = [n for n, s in zip(params, specs) if s is None]
            notes.append(f"{p.describe()}: no inputs can be made — "
                         + (f"{', '.join(missing)} has no type the engine "
                            f"generates (int, float, str, bool, list[…])"
                            if missing else "it takes no arguments"))
            continue
        out.append((p, params, specs, got))
    return out, notes


def test_file(module_path: str, planned: Sequence[tuple]) -> str:
    """A unittest file: each property over the stdlib cases, or over
    hypothesis's strategies when hypothesis is importable."""
    module = specvectors._module_of(module_path)
    lines = [
        f"# {SENTINEL}",
        f'"""Rules the request states for `{module_path}`, checked over many',
        "inputs. Each test quotes the sentence it comes from. Without",
        "hypothesis installed the inputs are boundary and seeded random",
        "values from the signature — weaker than hypothesis's search, which",
        'is used when it is installed."""',
        "import unittest",
        "",
        f"import {module} as _m",
        "",
        "try:",
        "    from hypothesis import given, settings, strategies as _st",
        "except ImportError:            # the stdlib cases below are used",
        "    given = None",
        "",
        "",
        "def _strategy(spec):",
        "    if spec == 'int':",
        "        return _st.integers(min_value=-10 ** 9, max_value=10 ** 9)",
        "    if spec == 'float':",
        "        return _st.floats(min_value=-1e9, max_value=1e9,",
        "                          allow_nan=False, allow_infinity=False)",
        "    if spec == 'str':",
        "        return _st.text(max_size=20)",
        "    if spec == 'bool':",
        "        return _st.booleans()",
        "    kind, inner = spec",
        "    got = _st.lists(_strategy(inner), max_size=8)",
        "    return got.map(tuple) if kind == 'tuple' else got",
        "",
        "",
        "class Properties(unittest.TestCase):",
        f'    """The request\'s stated rules for `{module_path}`."""',
    ]
    quotes: dict[str, str] = {}
    for i, (p, params, specs, got) in enumerate(planned, 1):
        safe = re.sub(r"\W+", "_", f"{p.name}_{p.kind}").strip("_")
        said = repr("the request says: " + p.quote)
        argnames = ", ".join(f"a{j}" for j in range(len(params)))
        lines += ["", f"    def test_{i:02d}_{safe}(self):",
                  f"        {repr(specvectors._short(p.quote))}"]
        if p.kind == "range":
            lo_op = "<" if p.low_open else "<="
            hi_op = "<" if p.high_open else "<="
            cond = f"{_num(p.low)} {lo_op} got {hi_op} {_num(p.high)}"
            lines += [f"        def check({argnames}):",
                      f"            got = _m.{p.name}({argnames})",
                      f"            self.assertTrue({cond}, {said} + "
                      f"' — {p.name}' + repr(({argnames},)) + ' gave ' + "
                      f"repr(got))"]
        elif p.kind == "nonneg":
            lines += [f"        def check({argnames}):",
                      f"            got = _m.{p.name}({argnames})",
                      f"            self.assertGreaterEqual(got, 0, {said})"]
        elif p.kind == "sorted":
            lines += [f"        def check({argnames}):",
                      f"            got = _m.{p.name}({argnames})",
                      f"            self.assertEqual(list(got), "
                      f"sorted(got), {said})"]
        else:
            lines += ["        def check(a0):",
                      f"            self.assertEqual(_m.{p.inverse}("
                      f"_m.{p.name}(a0)), a0, {said})"]
        lines += ["        if given is not None:",
                  f"            @settings(max_examples={HYPOTHESIS_EXAMPLES}, "
                  f"deadline=None, database=None)",
                  f"            @given(*[_strategy(s) for s in {specs!r}])",
                  f"            def search({argnames}):",
                  f"                check({argnames})",
                  "            search()",
                  "            return",
                  f"        for args in {got!r}:",
                  "            check(*args)          # the first failure "
                  "is the one shown"]
        quotes[f"test_{i:02d}_{safe}"] = p.quote
    lines += ["", "", "#: each test's sentence, whole (the acceptance ledger "
              "reads it)", f"QUOTES = {quotes!r}", "", "",
              'if __name__ == "__main__":', "    unittest.main()", ""]
    return "\n".join(lines)


def by_module(props: Sequence[Prop]) -> dict[str, list[Prop]]:
    out: dict[str, list[Prop]] = {}
    for p in props:
        out.setdefault(p.path, []).append(p)
    return out


def quotes_in(text: str) -> list[tuple[str, str]]:
    """[(Properties.test name, the whole quote)] of a property file — the
    acceptance ledger's rows."""
    try:
        tree = ast.parse(text or "")
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "QUOTES"
                for t in node.targets):
            try:
                got = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return []
            return [(f"Properties.{k}", str(v)) for k, v in got.items()]
    return []
