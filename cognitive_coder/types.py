# SPDX-License-Identifier: Apache-2.0
"""The shared dataclasses the Ports carry. Half of the public contract (C9).

`ports.py` holds the Protocols; this holds what flows through them. **Freezing
one without the other freezes half a contract** — a host that implements
`LLMPort` is depending on `Message` and `Completion` just as hard as on the
method signatures. So these follow the same semver rule as the Ports: a
breaking change here is a major version (M8).

Everything here is a frozen dataclass. Two reasons, both practical rather than
ideological:

  * A `Message` that a host can mutate after the core has hashed it for the
    journal makes provenance a lie (C8).
  * Frozen types are hashable and safely shareable across the thread boundary
    a GUI host will inevitably introduce.

Where a field is a sequence it is a `tuple`, not a `list`, for the same
reason. `dict` fields (JSON schemas, arbitrary data) are the exception — a
frozen dataclass with a dict field is shallowly immutable, which is the
honest limit of what this can enforce, and it is noted rather than pretended
away.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

# --------------------------------------------------------------------------
# closed vocabularies
# --------------------------------------------------------------------------
# These are tuples rather than enums on purpose: an enum member arriving from
# a host that vendored an older copy of this file compares unequal to ours,
# and the failure is baffling. Plain strings compare by value across copies,
# which is what a two-host contract needs. StrEnum would be prettier and would
# quietly break the vendoring story (§1.2).

#: Valid `Message.role` values.
ROLES = ("system", "user", "assistant", "tool")

#: Valid `Completion.finish_reason` values. "length" is how truncation is
#: DETECTED rather than inferred (D1, M32).
#: ``cut`` (2026-10-24): the host stopped THIS reply while it was being
#: written — because it was repeating itself word for word, or because the
#: operator pressed "Cut this reply" on the Live tab. Unlike ``cancelled``
#: the build goes on: the attempt is recorded and the next one samples
#: differently. ``text`` is what came before the cut (one copy of a loop,
#: never the copies); ``error`` says why. No provider of the engine's own
#: returns it; a host that streams may.
FINISH_REASONS = ("stop", "length", "tool_calls", "cancelled", "error",
                  "cut")

#: The closed set of `EventPort.event` kinds (§5.4, M19). New kinds are a
#: minor version; RENAMED kinds are a major one, because hosts render them.
EVENT_KINDS = ("phase", "token", "status", "diagnostic", "patch", "remote",
               "warning", "error", "budget", "plan")

#: Journal event names (§6.13). Also public API — a host renders history from
#: these — and under the same semver rule as EVENT_KINDS.
#:
#: `Journal.log` checks names against this and WARNS (never raises) on one
#: that is missing, because the list had drifted unnoticed: session.py
#: writes "blocked", which was absent. "audit" is written by a feature
#: being built alongside this change. "guard", "prefix" and "rollback" are
#: listed but not currently written; they stay, because removing a name a
#: host may render is a major version.
JOURNAL_EVENTS = ("session_start", "session_end", "plan", "skeleton",
                  "generate", "continuation", "guard", "prefix", "verify",
                  "autofix", "patch", "rollback", "codemap", "review",
                  "budget", "cancel", "epoch", "error", "skills",
                  "blocked", "audit", "model_check", "baseline",
                  "interfaces", "canvas", "debug", "constraints",
                  "mutation", "adjudicate", "phase", "swap", "narrow",
                  "keep", "recall",
                  # the tabs (docs/NEXT_TABS.md) and the structured ask
                  "structured", "bughunt", "improve", "improve_structure",
                  "improve_apply", "redteam_threats", "redteam_attack",
                  "blueprint", "blueprint_plan", "blueprint_module",
                  # Continue (resumable.py): a stopped build picked up again,
                  # the files re-checked first, or one set aside for good
                  "continue", "reverify", "abandoned",
                  # 2026-10-27: a verified file over the size rule
                  # (sizing.py); the type checker's gate in the build loop
                  # (typecheck.py); the model profile a session runs on
                  # (profiles.py); a FIM hole (fim.py); the extra samples
                  # of a failed first attempt (resample); the interview
                  # before the build (interview.py); a bench calibration
                  "size", "typecheck", "profile", "fim", "resample",
                  "interview", "calibrate",
                  # 2026-11-05 (docs/NEXT_PLAN_20261105.md): a finding
                  # about THIS codebase, mirrored into findings.md (§1);
                  # the reasoning the model wrote before an answer, kept
                  # only here (§2c); a hunk refused because it carried a
                  # thinking delimiter (§2c wall 2); the operator's retry
                  # of one file (§3); a skill proposed from a module that
                  # built and passed (§8 H3)
                  "note", "reasoning", "bleed", "retry", "skill_proposed",
                  # 2026-11-29 (docs/NEXT_PLAN_20261129.md §2-§3): the
                  # lines only the failing tests reach, measured
                  # (faultloc.py); the failing test cut down (shrink.py)
                  "faultloc", "shrink",
                  # §1: every Triage state change (diagnose, discuss,
                  # options, choose, answer, fix, recheck, close) — a Triage
                  # session reconstructs from the journal alone
                  "triage",
                  # §6-§7: a test written from words (repro.py) — the
                  # reproducer of a described fault, or the check of a
                  # requirement; the acceptance ledger (acceptance.py)
                  "reproducer", "acceptance",
                  # Phase D: what each test file's writer was shown (§5);
                  # every candidate of a search-and-select repair (§4)
                  "independence", "select")


# --------------------------------------------------------------------------
# the LLM contract
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSpec:
    """A tool the core offers the model. JSON-schema parameters."""
    name: str
    description: str
    parameters: dict            # JSON schema object

    def to_openai(self) -> dict:
        """The shape every OpenAI-compatible endpoint wants.

        Lives here rather than in the provider because four providers need the
        identical conversion and a shared bug is better than four different
        ones.
        """
        return {"type": "function",
                "function": {"name": self.name,
                             "description": self.description,
                             "parameters": self.parameters}}


@dataclass(frozen=True)
class ToolCall:
    """A call the model made. Arguments arrive PARSED.

    The provider owns repair of near-JSON and sets ``repaired`` so chronic
    malformation is VISIBLE rather than silently patched over (D9). A model
    that needs its JSON fixed on every call is telling you something — most
    likely that grammar-constrained decoding is available and not switched on
    — and a silent repair hides the message.
    """
    id: str
    name: str
    arguments: dict
    repaired: bool = False


@dataclass(frozen=True)
class Message:
    """One turn.

    ``images`` is optional vision input (raw bytes + media type); hosts
    without vision ignore it and ``capabilities()`` says so.
    ``tool_call_id`` links a role="tool" result to the call it answers.
    """
    role: str
    content: str
    images: tuple[tuple[bytes, str], ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(
                f"role must be one of {ROLES}, not {self.role!r}")


@dataclass(frozen=True)
class Completion:
    """What ``complete()`` returns.

    ``finish_reason == "length"`` is how truncation is DETECTED (D1). Do not
    infer truncation from unbalanced braces alone — that is the backstop, not
    the signal.
    """
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""              # journaled per call (C8, §0.1)
    prompt_ms: int = 0           # prompt-processing time ONLY; G.7.5, M55
    #: Generation time, separately. Added because a provider conflated the
    #: two and the conflation was invisible: `prompt_ms` carried the whole
    #: call, so it tracked `tokens_out` rather than prompt size, and G.7.5's
    #: prefix-cache check was reading a number that did not mean what its
    #: name said. Across one real session the figure ranged 36 s to 120 s
    #: while the prompt stayed near 1,500 tokens throughout, and `stats()`
    #: reported that as "prompt processing is steady".
    #:
    #: Keeping them apart is what makes both usable: prefill answers "did the
    #: prefix cache break?", decode answers "how fast is this model on this
    #: machine?". One field cannot answer either.
    #:
    #: Optional and defaulted, so a provider that cannot separate them
    #: reports 0 and nothing downstream changes.
    decode_ms: int = 0
    #: How many prompt tokens the server actually PROCESSED; the rest of
    #: `tokens_in` came from its prefix cache. llama-server reports it as
    #: `timings.prompt_n`, OpenAI as `usage.prompt_tokens_details.
    #: cached_tokens`. 0 means not reported. It is the exact answer to "did
    #: the cache hold?", where `prompt_ms` can only suggest one.
    prompt_processed: int = 0
    #: When ``finish_reason == "error"``: one operator-facing sentence
    #: saying what went wrong — the HTTP status and the server's own
    #: (redacted, shortened) message where there was one. Added because the
    #: status was discarded and llama.cpp rejecting `tools` (a 400 with a
    #: clear reason) reached the operator as "could not be reached, or
    #: returned an error". Deliberately NOT carried in ``text``: the loop
    #: reads any non-empty text as the generated file, and would verify and
    #: "repair" the sentence as code. Defaulted, so this is a minor version.
    #: When ``finish_reason == "cut"``: why the host cut the reply, in the
    #: same register ("it was repeating itself: the same 3 lines, 12 times
    #: over").
    error: str = ""
    #: THE MODEL'S REASONING, when the host separated it from the answer
    #: (NEXT_PLAN §2c wall 1, 2026-11-05). ``text`` then holds the answer
    #: ONLY. A host that does not split leaves this "" and the core splits
    #: `text` itself on the delimiters it knows; either way the reasoning
    #: reaches the journal (sized, hashed, one line summarised) and never
    #: anything downstream of it. Defaulted: a minor version.
    reasoning: str = ""

    def __post_init__(self) -> None:
        if self.finish_reason not in FINISH_REASONS:
            raise ValueError(
                f"finish_reason must be one of {FINISH_REASONS}, "
                f"not {self.finish_reason!r}")

    @property
    def truncated(self) -> bool:
        """True when the model ran out of room mid-answer (D1).

        The loop's response to this is CONTINUATION, not regeneration (M32) —
        the difference between paying for the tail and paying for the whole
        file again.
        """
        return self.finish_reason == "length"


@dataclass(frozen=True)
class ModelCapabilities:
    """What the CURRENTLY loaded model can do (M13).

    Re-read at every task boundary, because the host may have swapped models
    between calls and the core has no swap logic of its own (§0.1, M10).
    """
    name: str
    family: str                  # "mistral", "llama", … drives chat templating
    context_tokens: int
    supports_tools: bool = False
    supports_grammar: bool = False
    supports_vision: bool = False
    supports_fim: bool = False   # fill-in-the-middle (G.4)
    is_remote: bool = False      # drives the C3 network banner
    token_count_is_estimate: bool = True
    #: The model fills a CANVAS: a diffusion model (DiffusionGemma) that
    #: writes a block of the reply at once, around lines the core holds
    #: fixed. A host that says True also answers `canvas_fill` (see
    #: `ports.CanvasLLM`), and the loop repairs by HOLES instead of whole
    #: files (`canvas.py`, docs/DIFFUSION_MODE.md). Defaulted: a minor
    #: version, and every existing host keeps today's path.
    supports_canvas: bool = False
    #: THE MODEL CARD'S context length, when the host knows it — the
    #: GGUF header's trained length, NOT what the engine loaded. 0 when
    #: unknown. `context_tokens` above is always the engine's LOADED
    #: `n_ctx`; the budget (context.py) is the SMALLER of the two and the
    #: journal says which won. Added 2026-11-05 (NEXT_PLAN §8 H1): a
    #: harness that budgeted against a 1M-token model card while the
    #: engine was loaded at 256K never compacted and ran out of memory.
    #: Defaulted: a minor version.
    trained_context_tokens: int = 0
    #: HOW THIS MODEL THINKS, as the host reads it off the loaded model
    #: (NEXT_PLAN §2a, 2026-11-05): the levels it takes and the
    #: delimiters its reasoning arrives in. The core never imports a host's
    #: template reader (C1); it asks here. `ReasoningSupport()` — no
    #: levels, no delimiters — is the honest answer for a host that has
    #: not looked, and leaves every existing path exactly as it was.
    reasoning: ReasoningSupport = field(
        default_factory=lambda: ReasoningSupport())
    #: PARALLEL SLOTS (2026-11-05, Bill on Strata's batching): how many
    #: requests the SERVER behind this port decodes at once — llama-server's
    #: `--parallel N` (continuous batching: the weights read once per
    #: step, one KV slot per request). 1 for an in-process binding, which
    #: serves one request at a time whatever the model. A host that says
    #: more than 1 ALSO promises `complete()` may be called from several
    #: threads at once on this instance — the 1.0 "never concurrently"
    #: rule is relaxed exactly that far, and only for a host that says so.
    #: The core uses it for independent calls (extra samples, candidates)
    #: and a GUI for several builds at once; it never assumes it.
    parallel_slots: int = 1

    @property
    def loaded(self) -> bool:
        """False means no model is loaded — a normal state, not an error.

        A host reports it by returning capabilities with an empty name rather
        than by raising, so the core can say so plainly instead of catching.
        """
        return bool(self.name)

    @property
    def budget_context_tokens(self) -> int:
        """The context the core may budget against: the engine's loaded
        size, or the model card's when that is smaller and known. Never
        the larger of the two (H1)."""
        loaded = int(self.context_tokens or 0)
        trained = int(self.trained_context_tokens or 0)
        if loaded > 0 and trained > 0:
            return min(loaded, trained)
        return loaded or trained


@dataclass(frozen=True)
class ReasoningSupport:
    """What the loaded model offers for thinking, from the host (§2a).

    ``kind``: "none" (cannot think, or the host does not know), "switch"
    (on/off only), "levels" (takes a depth — ``levels`` lists them, lowest
    first, in the operator's vocabulary low/medium/high/xhigh), "always"
    (thinks and cannot be stopped; the reasoning still arrives delimited).
    ``delimiters``: (opener, closer) as the model writes them — ``<think>``
    and ``</think>``, ``[THINK]`` and ``[/THINK]`` … — so the bleed guard
    (patcher.py) can refuse a hunk carrying either, whatever the model.
    """
    kind: str = "none"
    levels: tuple[str, ...] = ()
    delimiters: tuple[str, ...] = ()
    #: What the host would do with a level it cannot honour: "" (it is
    #: dropped silently) or one operator-facing sentence.
    note: str = ""

    @property
    def can_think(self) -> bool:
        return self.kind in ("switch", "levels", "always")

    @property
    def takes_levels(self) -> bool:
        return self.kind == "levels" and bool(self.levels)


@dataclass(frozen=True)
class ModelSlot:
    """One model a host could load (`ports.ModelRoster`).

    ``kind`` is "canvas" for a model that fills a laid-out canvas
    (DiffusionGemma), "chat" for an ordinary one, "" when the host cannot
    tell before loading it. ``loaded`` marks the one in memory now. The
    core picks roles by ``kind`` (hybrid.py) and never by name.
    """
    name: str
    path: str = ""
    kind: str = ""
    loaded: bool = False
    note: str = ""


@dataclass(frozen=True)
class CanvasRequest:
    """One canvas, laid out by the core and filled by a diffusion model.

    The reply the model writes starts with ``head``, held fixed (whole lines,
    so the hole begins at a line boundary). After it comes the FREE region,
    the only part the model writes. Then, when ``tail`` is given, ``tail`` is
    held fixed right after the free region and the reply ends there: the
    model writes the hole SEEING the code on both sides of it. With no
    ``tail`` the free region runs on until the model ends its reply ("open"),
    and the code that follows the hole is shown only in the prompt.

    ``seed_text`` is what the free region STARTS as (a warm start: the lines
    being repaired); ``noise`` is the fraction of it scrambled before the
    first step, and also how far along the denoising path the model starts —
    1.0 is from noise, 0.5 keeps about half the draft and lets the model's
    own uncertainty decide what changes, 0.0 is a single reading of the
    draft. With a ``tail`` and no ``seed_text``, ``slack`` alone sets the
    free region's size; with both, the region is the seed's length plus
    ``slack`` (blank lines pad what is not needed — legal in every language
    the engine builds, and stripped before the code is used).

    The HOST turns text into canvas positions (tokens are its business, M14)
    and answers a request that does not fit one canvas with an error, never
    a truncated hole.
    """
    messages: tuple[Message, ...]
    head: str
    seed_text: str = ""
    tail: str = ""
    noise: float = 1.0
    slack: int = 16
    seed: int | None = None
    #: Canvases the reply may run to. Only an OPEN request (no tail) can use
    #: more than one; the confidence readout covers the first.
    max_canvases: int = 1


@dataclass(frozen=True)
class CanvasResult:
    """What ``canvas_fill`` returns. Like `Completion`, never an exception.

    ``text`` is the FREE region only — never the held head or tail.
    ``line_confidence`` has one value per line of ``text`` (``text.count
    ("\n") + 1`` of them; fewer when an open reply ran past the first
    canvas, which is the only one read out): the least certain token on
    that line, as exp(-entropy), so 1.0 is certain. ``line_flips`` is, per line, the most
    times any token on it changed its best guess while the canvas settled — a
    word that changed three times was contested. Both are empty when the host
    cannot read them.
    """
    text: str = ""
    finish_reason: str = "stop"      # stop | length | cancelled | error
    error: str = ""
    model: str = ""
    line_confidence: tuple[float, ...] = ()
    line_flips: tuple[int, ...] = ()
    steps: int = 0
    seed: int | None = None
    prompt_ms: int = 0
    decode_ms: int = 0
    #: prompt tokens the server reused from its prefix cache (0 = none/unknown)
    cached_tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.finish_reason == "stop" and not self.error

    @property
    def mean_confidence(self) -> float:
        c = [x for x in self.line_confidence if x == x]
        return sum(c) / len(c) if c else 0.0


@dataclass(frozen=True)
class FimRequest:
    """One fill-in-the-middle hole (fim.py, 2026-10-27).

    The model is given the code BEFORE the hole (``prefix``) and AFTER it
    (``suffix``) in its own FIM format and writes only what goes between:
    it structurally cannot touch code outside the hole. ``extra`` is
    repo-level context — (path, text) chunks a model trained for it reads
    before the file (Qwen's `<|repo_name|>` / `<|file_sep|>`); a host
    without that format shows nothing of it. ``order`` and ``tokens`` are
    the loaded model's profile (profiles.py): the token order ("psm":
    prefix, suffix, middle; "spm": suffix first) and the token texts, for
    a host that builds the raw prompt itself; a server that knows its
    model's tokens (llama-server's `/infill`) ignores both.
    """
    prefix: str
    suffix: str
    path: str = ""
    extra: tuple[tuple[str, str], ...] = ()
    max_tokens: int = 512
    temperature: float = 0.15
    seed: int | None = None
    stop: tuple[str, ...] = ()
    order: str = "psm"
    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class FimResult:
    """What ``fim_fill`` returns. Like `Completion`, never an exception.

    ``text`` is the middle only. ``finish_reason`` "error" with an
    ``error`` sentence for a model that has no FIM tokens, a server that
    refused, or anything else that was not an answer.
    """
    text: str = ""
    finish_reason: str = "stop"      # stop | length | cancelled | error
    error: str = ""
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    prompt_ms: int = 0
    decode_ms: int = 0
    cached_tokens: int = 0
    #: whether the host REPORTED a cache count at all: ``cached_tokens`` is
    #: 0 both for "nothing was cached" and for "the host does not say", and
    #: only the first may be journaled as a measured count (the
    #: 2026-10-27 review: a host that said nothing was journaled as having
    #: processed every prompt token from scratch, and the report then
    #: diagnosed a broken prefix cache)
    cached_known: bool = False
    #: per line of ``text``, how sure the model was (exp of the least
    #: token log-probability on the line), when the host reads it out
    line_confidence: tuple[float, ...] = ()

    @property
    def ok(self) -> bool:
        return self.finish_reason == "stop" and not self.error


# --------------------------------------------------------------------------
# execution and diagnosis
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcResult:
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    timed_out: bool = False      # True ⇒ the WHOLE process tree was killed
    truncated: bool = False      # output capped; the cap is stated in the text

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        """stdout and stderr together, which is what a parser wants."""
        joiner = "\n" if self.stdout and self.stderr else ""
        return (self.stdout + joiner + self.stderr).strip()


@dataclass(frozen=True)
class Diagnostic:
    """One located problem, with the offending source quoted.

    ``source_excerpt`` is what turns a diagnostic from a citation into
    something a small model can act on — it is why §6.2 is called the
    highest-value module in the spec.
    """
    file: str = ""
    line: int = 0
    col: int | None = None
    severity: str = "error"      # "error" | "warning" | "note" | …
    message: str = ""
    code: str | None = None      # e.g. "E0602", "CS1002"
    source_excerpt: str = ""     # the offending lines, quoted
    tool: str = ""               # which parser produced it: "rustc", "pytest"…
    #: THE VALUES AT THE FAILURE (testrun.py, 2026-10-27): what the
    #: variables were in the frame that failed, and in the test's frame,
    #: as the harness-owned test runner printed them. Shown under the
    #: excerpt by `diagnostics.feedback`. Defaulted: a minor version.
    values: str = ""

    # Ranking, not sorting order for humans: real errors first, style last.
    _RANK = {"error": 0, "fatal": 0, "exception": 0, "failure": 1,
             "warning": 2, "performance": 3, "portability": 3, "style": 3,
             "note": 4, "info": 4}

    @property
    def rank(self) -> int:
        return self._RANK.get((self.severity or "").lower(), 2)

    @property
    def is_error(self) -> bool:
        return self.rank <= 1

    def where(self) -> str:
        """`file:line:col`, with the file basename — paths are noise here."""
        if not self.file:
            return ""
        name = self.file.replace("\\", "/").rsplit("/", 1)[-1]
        if not self.line:
            return name
        loc = f"{name}:{self.line}"
        return f"{loc}:{self.col}" if self.col else loc

    def one_line(self) -> str:
        head = self.where()
        code = f" [{self.code}]" if self.code else ""
        body = f"{self.severity}: {self.message}{code}"
        return f"{head}: {body}" if head else body

    def key(self) -> tuple:
        """Identity for deduplication and for the stagnation hash (§6.9)."""
        return (self.file, self.line, (self.message or "")[:80])


@dataclass(frozen=True)
class GuardFinding:
    """One thing the static screen noticed (§6.3).

    Severity is "block" or "warn". Read `guard.py`'s docstring before drawing
    any conclusion about what a clean scan means — it is a screen against
    ACCIDENTS, and C10/M9 forbid describing it as anything more.
    """
    severity: str                # "block" | "warn"
    reason: str
    match: str
    line: int = 0

    def one_line(self) -> str:
        where = f" (line {self.line})" if self.line else ""
        return f"{self.severity}: {self.reason}{where} — `{self.match}`"


@dataclass(frozen=True)
class PhaseResult:
    """One attributable phase of a run (M22).

    ``name`` is one of guard/syntax/build/run/test/format/lint. "It didn't
    work" is not a fixable error; "the build failed" is.
    """
    name: str
    argv: tuple[str, ...] = ()
    proc: ProcResult | None = None
    ok: bool = False
    note: str = ""
    #: Diagnostics the phase produced as OBJECTS, when it has them — the
    #: in-process `ast.parse` check does. The runner uses these instead of
    #: re-parsing the phase's printed output, which lost the file: see
    #: `runner.syntax_check`.
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def output(self) -> str:
        return self.proc.output if self.proc else ""


@dataclass(frozen=True)
class RunResult:
    """The outcome of a build/run/test cycle, with the failed phase named.

    C4 lives here: ``succeeded`` is build-AND-test, never "it parsed". When a
    project genuinely has no build or no tests, that is stated in
    ``caveats`` rather than counted as success (M4).
    """
    ok: bool
    lang: str = ""
    phases: tuple[PhaseResult, ...] = ()
    blocked: str = ""            # guard refusal reason, if any
    warnings: str = ""
    diagnostics: tuple[Diagnostic, ...] = ()
    caveats: tuple[str, ...] = ()   # e.g. the headless-Godot caveat (M40)

    @property
    def failed_phase(self) -> str:
        if self.blocked:
            return "guard"
        for p in self.phases:
            if not p.ok:
                return p.name
        return ""

    @property
    def built(self) -> bool:
        return any(p.name == "build" and p.ok for p in self.phases)

    @property
    def tested(self) -> bool:
        return any(p.name == "test" and p.ok for p in self.phases)

    def phase(self, name: str) -> PhaseResult | None:
        for p in self.phases:
            if p.name == name:
                return p
        return None

    @property
    def output(self) -> str:
        return "\n".join(p.output for p in self.phases if p.output).strip()

    def summary(self) -> str:
        """One honest sentence. Never "done" when the evidence is weaker."""
        if self.blocked:
            return f"refused before running — {self.blocked}"
        base = ""
        if self.ok:
            secs = sum(p.proc.duration_s for p in self.phases if p.proc)
            base = f"ok in {secs:.1f}s"
        else:
            phase = self.failed_phase or "run"
            errs = sum(1 for d in self.diagnostics if d.is_error)
            base = (f"{phase} failed — {errs} error{'s' * (errs != 1)}"
                    if errs else f"{phase} failed")
        if self.caveats:
            base += " · " + " · ".join(self.caveats)
        return base


# --------------------------------------------------------------------------
# planning (§6.8)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    """One unit of work in a plan.

    ``path`` is assigned by the PLANNER, never chosen by the model for an
    existing file (D8, M38). ``test_path`` is not optional decoration: F2's
    test-first cycle is only mechanisable if the pairing exists at planning
    time (M39).
    """
    id: str
    path: str
    purpose: str
    test_path: str = ""
    persona: str = "engineer"
    depends_on: tuple[str, ...] = ()
    atomic: bool = False         # flows into the patcher transaction (M25)
    lang: str = ""
    status: str = "pending"      # pending | active | done | failed | skipped
    attempts: int = 0

    def with_status(self, status: str, attempts: int | None = None) -> Task:
        """Frozen types need an explicit way forward; this is it."""
        return Task(id=self.id, path=self.path, purpose=self.purpose,
                    test_path=self.test_path, persona=self.persona,
                    depends_on=self.depends_on, atomic=self.atomic,
                    lang=self.lang, status=status,
                    attempts=self.attempts if attempts is None else attempts)


@dataclass(frozen=True)
class Plan:
    """A file list with purposes, plus the dependency order.

    The order is DERIVED from the skeleton's imports (§4.2), not asserted by
    the model — a deterministic answer to a question tools can answer (C5).
    """
    request: str
    tasks: tuple[Task, ...] = ()
    layout_note: str = ""
    caveats: tuple[str, ...] = ()

    def task(self, task_id: str) -> Task | None:
        for t in self.tasks:
            if t.id == task_id:
                return t
        return None

    def next_ready(self) -> Task | None:
        """The first pending task whose dependencies are all done."""
        done = {t.id for t in self.tasks if t.status == "done"}
        for t in self.tasks:
            if t.status == "pending" and set(t.depends_on) <= done:
                return t
        return None

    def blocked(self) -> list[tuple[Task, list[str]]]:
        """Pending tasks that can never run, and what is blocking each.

        A dependency that FAILED never becomes done, so a task waiting on it
        waits forever — `next_ready` simply stops returning it and the run
        ends. On a real build that produced "[build 6/6]" against a plan of
        seven files, with `src/main.py` never mentioned again: it depended on
        `src/render.py`, which had failed three attempts earlier.

        Not running it is right — a program whose renderer does not build has
        nothing to run. Saying nothing about it is not. An absence is the
        hardest thing to notice in a wall of output, which is the same lesson
        the installer taught, and the fix is the same: name it.
        """
        settled = {t.id for t in self.tasks if t.status == "done"}
        by_id = {t.id: t for t in self.tasks}
        out: list[tuple[Task, list[str]]] = []
        for t in self.tasks:
            if t.status != "pending":
                continue
            missing = [by_id[d].path for d in t.depends_on
                       if d not in settled and d in by_id]
            if missing:
                out.append((t, missing))
        return out

    def replace(self, task: Task) -> Plan:
        return Plan(request=self.request,
                    tasks=tuple(task if t.id == task.id else t
                                for t in self.tasks),
                    layout_note=self.layout_note, caveats=self.caveats)


# --------------------------------------------------------------------------
# edits and transactions (§6.5)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Edit:
    """One proposed change. ``kind`` in {replace, whole, diff, create}."""
    path: str
    kind: str = "replace"
    old: str = ""
    new: str = ""
    note: str = ""


@dataclass(frozen=True)
class EditResult:
    path: str
    ok: bool
    reason: str = ""
    diff: str = ""


@dataclass(frozen=True)
class TransactionRecord:
    """One entry in the linear transaction log (§6.5 rule 5).

    Sequence numbers, not timestamps (M25): timestamps collide within a
    second, sort wrongly across a clock change, and are ambiguous over a DST
    boundary. The log is strictly linear and the numbering proves it.
    """
    seq: int
    task_id: str
    atomic: bool
    files: tuple[str, ...] = ()
    state: str = "open"          # open | committed | rolled_back | aborted
    verified: bool = False       # committed AND verified ⇒ sealed
    snapshot_dir: str = ""
    diff: str = ""
    note: str = ""

    @property
    def sealed(self) -> bool:
        """A sealed transaction can only be undone by explicit `undo_to`."""
        return self.state == "committed" and self.verified


# --------------------------------------------------------------------------
# codemap (§6.7)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str                    # function | class | method | struct | …
    line: int
    end_line: int = 0
    signature: str = ""
    docstring: str = ""
    path: str = ""
    parent: str = ""
    approximate: bool = False    # regex-extracted: say so wherever it surfaces

    def one_line(self) -> str:
        text = f"{self.line:>5}: {self.kind} {self.signature or self.name}"
        return text + ("  ~approx" if self.approximate else "")


@dataclass(frozen=True)
class CodemapStats:
    """Reported rather than assumed — see the `unresolved` table (§6.7).

    A call graph that silently drops what it could not bind looks complete and
    is not. The resolution rate is the honest version of that number.
    """
    files: int = 0
    symbols: int = 0
    edges: int = 0
    unresolved: int = 0
    epoch: int = 0

    @property
    def resolution_rate(self) -> float:
        total = self.edges + self.unresolved
        return 1.0 if not total else self.edges / total

    def one_line(self) -> str:
        return (f"{self.files} files · {self.symbols} symbols · "
                f"{self.edges} edges · {self.unresolved} unresolved "
                f"({self.resolution_rate:.0%} resolved) · epoch {self.epoch}")


# --------------------------------------------------------------------------
# journal (§6.13)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class JournalEvent:
    """One append-only provenance record (C8, M7).

    The required fields for a `generate` event are the whole point of C8:
    provider, model, prompt hash, attempt, verification outcome, timestamp.
    ``prompt_ms`` is required too (M55) — it is the only signal that the
    prefix cache broke (G.7.5), and a broken cache is otherwise silent.
    """
    t: str                       # ISO-8601 UTC
    event: str
    session: str = ""
    task: str = ""
    attempt: int = 0
    provider: str = ""
    model: str = ""
    prompt_sha256: str = ""
    temperature: float | None = None
    seed: int | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    prompt_ms: int = 0
    #: Generation time, recorded beside prefill rather than folded into it.
    #: Zero means the provider does not separate them — in which case
    #: `prompt_ms` may be a whole-call time and `cache_health()` says so
    #: instead of drawing a conclusion it has no basis for.
    decode_ms: int = 0
    verify: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)

    #: Counters whose 0 means "nothing to report" rather than a value.
    _ZERO_IS_EMPTY = frozenset({"attempt", "tokens_in", "tokens_out",
                                "prompt_ms", "decode_ms"})

    def to_json(self) -> str:
        """One line of JSONL. Empty fields are dropped — a journal that is
        90% zeros is harder to read, and readability is the point of it.

        "Empty" is decided per field, not by `v in ("", 0, None, …)`: that
        test is true for `0.0` and `False` too, because `0.0 == 0` and
        `False == 0`, so `temperature=0.0` (greedy decoding, the most
        reproducible setting there is) and `seed=0` vanished from the
        provenance record. Only the counters above treat 0 as empty;
        `temperature` and `seed` default to None, so any number there was
        set on purpose and is kept.
        """
        raw = asdict(self)
        keep = {k: v for k, v in raw.items()
                if not _empty(k, v, self._ZERO_IS_EMPTY)}
        keep["t"] = self.t
        keep["event"] = self.event
        return json.dumps(keep, ensure_ascii=False, sort_keys=True,
                          default=str)


def _empty(key: str, value: Any, zero_is_empty: frozenset) -> bool:
    if value is None or isinstance(value, bool):
        return value is None
    if isinstance(value, (str, dict, list, tuple)):
        return not value
    if key in zero_is_empty and isinstance(value, (int, float)):
        return value == 0
    return False


# --------------------------------------------------------------------------
# session-level results
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AttemptRecord:
    """What one pass of the loop did (§6.9). The give-up message is built
    from these, so "failed after 4 attempts" never has to be the answer."""
    n: int
    code_sha: str = ""
    diag_sha: str = ""
    diagnostics: tuple[Diagnostic, ...] = ()
    finish_reason: str = "stop"
    continued: bool = False
    autofixes: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class TaskOutcome:
    """The end state of one task, in words an operator can act on.

    ``ok`` means the file was written and nothing contradicted it: it
    parsed, it ran, no test it has failed. ``verified`` is the stronger
    claim — its own tests ran, at least one of them, and passed. The two
    used to be one word, "DONE", and that word was earned by four files
    whose tests had never been collected.
    """
    task_id: str
    path: str
    ok: bool
    attempts: tuple[AttemptRecord, ...] = ()
    result: RunResult | None = None
    stopped_because: str = ""    # the cycle report, when there is one (M34)
    caveats: tuple[str, ...] = ()
    verified: bool = False

    @property
    def label(self) -> str:
        """The one word a log line starts with: VERIFIED, BUILT or FAILED."""
        if not self.ok:
            return "FAILED"
        return "VERIFIED" if self.verified else "BUILT (not verified)"

    def summary(self) -> str:
        if self.ok:
            n = len(self.attempts)
            tail = " · " + " · ".join(self.caveats) if self.caveats else ""
            state = "verified" if self.verified else "built, not verified"
            return (f"{self.path}: {state} in {n} attempt{'s' * (n != 1)}"
                    f"{tail}")
        why = self.stopped_because or "gave up"
        last = ""
        if self.attempts and self.attempts[-1].diagnostics:
            first = self.attempts[-1].diagnostics[0]
            last = f" Last real error: {first.one_line()}"
        return f"{self.path}: {why}.{last}"


@dataclass(frozen=True)
class Timeouts:
    """How long to wait on the PROGRAM being verified. Never on the model.

    Bill: *"if there are any time limits on generation they should be
    removed… I don't want to lose final result quality for speed reasons."*

    Generation has no clock — see `providers.openai_compatible`. These three
    are what remains, and they are a different thing entirely: they bound the
    generated program while it builds, runs and tests. Without them a game
    with a main loop would hang the build forever.

    `None` means "use the language's default". `0` means **wait indefinitely**
    — the operator's explicit choice, honoured all the way down to
    `SubprocessExec.run`.
    """

    build: float | None = None
    run: float | None = None
    test: float | None = None

    @staticmethod
    def resolve(chosen: float | None, default: float) -> float:
        """The value to actually use. 0 survives; None falls back.

        Written out rather than left as `chosen or default`, because that
        idiom silently turns a deliberate 0 — "no limit" — back into the
        default. The bug it prevents is the one this whole change is about:
        an operator setting a limit and getting a different one.
        """
        return default if chosen is None else float(chosen)


def as_dict(obj: Any) -> dict:
    """A dataclass as a plain dict, for `EventPort.event(data=…)`.

    Hosts render events; a dataclass they may not have imported is not
    renderable, and StoragePort values must be JSON-serialisable anyway (M17).
    """
    return asdict(obj) if hasattr(obj, "__dataclass_fields__") else dict(obj)
