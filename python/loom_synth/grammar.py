"""λ_EVM skeleton parser, validator, JSON serializer, and token-level grammar mask.

Aligned byte-for-byte with `docs/neural-cegis.md` §4.1 & §7.2:
  - `call(c<i>, 0x<sel>, [args...], value=<expr>)`
  - `splice(c<i>.<sel>@<call_site> <= [steps...], args=[...], value=<expr>)`
  - `let <id> = ret(<step>) | log(<step>, <topic32>, <idx>)`
  - `warp(<expr>)` / `roll(<expr>)`
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .schema import ExportedGraph


class SkeletonParseError(ValueError):
    """Raised when a λ_EVM skeleton fails lexical, syntactic, or semantic validation."""


@dataclass(frozen=True)
class ArgExpr:
    kind: str  # "hole" | "ref" | "contract" | "role" | "hex" | "uint"
    value: str  # hole name, ref name, contract id as str, role name, hex str, or uint str

    def to_source(self) -> str:
        if self.kind == "hole":
            return f"?{self.value}"
        if self.kind == "contract":
            return f"c{self.value}"
        return self.value

    def to_json(self) -> dict[str, Any]:
        if self.kind == "hole":
            return {"kind": "hole", "name": self.value}
        if self.kind == "ref":
            return {"kind": "ref", "name": self.value}
        if self.kind == "contract":
            return {"kind": "contract", "id": int(self.value)}
        if self.kind == "role":
            return {"kind": "role", "role": self.value}
        if self.kind == "hex":
            return {"kind": "hex", "value": self.value}
        if self.kind == "uint":
            return {"kind": "uint", "value": self.value}
        raise SkeletonParseError(f"unknown ArgExpr kind: {self.kind!r}")

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ArgExpr:
        k = str(data["kind"])
        if k in ("hole", "ref"):
            return cls(kind=k, value=str(data["name"]))
        if k == "contract":
            return cls(kind="contract", value=str(int(data["id"])))
        if k == "role":
            return cls(kind="role", value=str(data["role"]))
        if k in ("hex", "uint"):
            return cls(kind=k, value=str(data["value"]))
        raise SkeletonParseError(f"unknown ArgExpr JSON kind: {k!r}")


@dataclass(frozen=True)
class LetRhs:
    kind: str  # "ret" | "log"
    step: int
    topic: str | None = None
    idx: int = 0

    def to_source(self) -> str:
        if self.kind == "ret":
            return f"ret({self.step})"
        if self.kind == "log":
            return f"log({self.step}, {self.topic}, {self.idx})"
        raise SkeletonParseError(f"unknown LetRhs kind: {self.kind!r}")

    def to_json(self) -> dict[str, Any]:
        if self.kind == "ret":
            return {"kind": "ret", "step": self.step}
        if self.kind == "log":
            return {"kind": "log", "step": self.step, "topic": self.topic, "idx": self.idx}
        raise SkeletonParseError(f"unknown LetRhs kind: {self.kind!r}")

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LetRhs:
        k = str(data["kind"])
        if k == "ret":
            return cls(kind="ret", step=int(data["step"]))
        if k == "log":
            return cls(kind="log", step=int(data["step"]), topic=str(data["topic"]), idx=int(data["idx"]))
        raise SkeletonParseError(f"unknown LetRhs JSON kind: {k!r}")


@dataclass(frozen=True)
class CallStep:
    contract: int
    selector: str
    args: tuple[ArgExpr, ...] = ()
    value: ArgExpr = field(default_factory=lambda: ArgExpr("uint", "0"))

    def to_source(self) -> str:
        args_s = ", ".join(a.to_source() for a in self.args)
        parts = [f"c{self.contract}", self.selector, f"[{args_s}]"]
        if not (self.value.kind == "uint" and self.value.value == "0"):
            parts.append(f"value={self.value.to_source()}")
        return f"call({', '.join(parts)})"

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": "call",
            "contract": self.contract,
            "selector": self.selector,
            "args": [a.to_json() for a in self.args],
            "value": self.value.to_json(),
        }


@dataclass(frozen=True)
class LetStep:
    name: str
    source: LetRhs

    def to_source(self) -> str:
        return f"let {self.name} = {self.source.to_source()}"

    def to_json(self) -> dict[str, Any]:
        return {"kind": "let", "name": self.name, "source": self.source.to_json()}


@dataclass(frozen=True)
class SpliceStep:
    contract: int
    selector: str
    call_site: int
    body: tuple[Step, ...] = ()
    args: tuple[ArgExpr, ...] = ()
    value: ArgExpr = field(default_factory=lambda: ArgExpr("uint", "0"))

    def to_source(self) -> str:
        body_s = "; ".join(s.to_source() for s in self.body)
        parts = [f"c{self.contract}.{self.selector}@{self.call_site} <= [{body_s}]"]
        if self.args:
            args_s = ", ".join(a.to_source() for a in self.args)
            parts.append(f"args=[{args_s}]")
        if not (self.value.kind == "uint" and self.value.value == "0"):
            parts.append(f"value={self.value.to_source()}")
        return f"splice({', '.join(parts)})"

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": "splice",
            "contract": self.contract,
            "selector": self.selector,
            "call_site": self.call_site,
            "args": [a.to_json() for a in self.args],
            "value": self.value.to_json(),
            "body": [s.to_json() for s in self.body],
        }


@dataclass(frozen=True)
class WarpStep:
    delta: ArgExpr

    def to_source(self) -> str:
        return f"warp({self.delta.to_source()})"

    def to_json(self) -> dict[str, Any]:
        return {"kind": "warp", "delta": self.delta.to_json()}


@dataclass(frozen=True)
class RollStep:
    delta: ArgExpr

    def to_source(self) -> str:
        return f"roll({self.delta.to_source()})"

    def to_json(self) -> dict[str, Any]:
        return {"kind": "roll", "delta": self.delta.to_json()}


Step = CallStep | LetStep | SpliceStep | WarpStep | RollStep


@dataclass(frozen=True)
class SkeletonProgram:
    steps: tuple[Step, ...]

    def to_source(self) -> str:
        return ";\n".join(s.to_source() for s in self.steps)

    def to_json_dict(self, goal: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "goal": goal if goal is not None else {"kind": "econ"},
            "steps": [s.to_json() for s in self.steps],
        }
        return out

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> SkeletonProgram:
        steps = tuple(_step_from_json(s) for s in data.get("steps", []))
        if not steps:
            raise SkeletonParseError("SkeletonProgram must contain at least one step")
        return cls(steps=steps)


def _step_from_json(data: dict[str, Any]) -> Step:
    k = data.get("kind")
    if k == "call":
        return CallStep(
            contract=int(data["contract"]),
            selector=str(data["selector"]),
            args=tuple(ArgExpr.from_json(a) for a in data.get("args", [])),
            value=ArgExpr.from_json(data["value"]) if "value" in data else ArgExpr("uint", "0"),
        )
    if k == "let":
        return LetStep(name=str(data["name"]), source=LetRhs.from_json(data["source"]))
    if k == "splice":
        return SpliceStep(
            contract=int(data["contract"]),
            selector=str(data["selector"]),
            call_site=int(data["call_site"]),
            body=tuple(_step_from_json(b) for b in data.get("body", [])),
            args=tuple(ArgExpr.from_json(a) for a in data.get("args", [])),
            value=ArgExpr.from_json(data["value"]) if "value" in data else ArgExpr("uint", "0"),
        )
    if k == "warp":
        return WarpStep(delta=ArgExpr.from_json(data["delta"]))
    if k == "roll":
        return RollStep(delta=ArgExpr.from_json(data["delta"]))
    raise SkeletonParseError(f"unknown step kind in JSON: {k!r}")


# =========================================================================
# Lexer & Recursive-Descent Parser
# =========================================================================

_TOKEN_SPEC = [
    ("LEQ", r"<="),
    ("HEX", r"0[xX][0-9a-fA-F]+"),
    ("HOLE", r"\?[a-zA-Z_][a-zA-Z0-9_]*"),
    ("IDENT", r"[a-zA-Z_][a-zA-Z0-9_]*"),
    ("INT", r"[0-9]+"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("COMMA", r","),
    ("SEMI", r";"),
    ("DOT", r"\."),
    ("AT", r"@"),
    ("EQ", r"="),
    ("NL", r"\n"),
    ("SKIP", r"[ \t\r]+"),
    ("COMMENT", r"//[^\n]*"),
]
_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))

_VALID_ROLES = {"attacker", "callback", "zero"}
_KEYWORDS = {"call", "splice", "let", "ret", "log", "warp", "roll", "value", "args"}
_CONTRACT_RE = re.compile(r"^c([0-9]+)$")
_SEL_RE = re.compile(r"^0x[0-9a-fA-F]{8}$")


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str
    pos: int


def _tokenize(src: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise SkeletonParseError(f"unexpected token at offset {pos}: {src[pos : pos + 20]!r}")
        kind = m.lastgroup
        assert kind is not None
        if kind not in ("SKIP", "COMMENT"):
            tokens.append(_Tok(kind, m.group(), pos))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Tok]) -> None:
        self.toks = tokens
        self.i = 0

    def _skip_nls(self) -> None:
        while self.i < len(self.toks) and self.toks[self.i].kind == "NL":
            self.i += 1

    def _peek(self) -> _Tok | None:
        self._skip_nls()
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _peek_raw(self) -> _Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _expect(self, kind: str, text: str | None = None) -> _Tok:
        tok = self._peek()
        if tok is None or tok.kind != kind or (text is not None and tok.text != text):
            want = f"{kind}({text})" if text else kind
            got = f"{tok.kind}({tok.text!r})" if tok else "EOF"
            raise SkeletonParseError(f"expected {want}, got {got}")
        self.i += 1
        return tok

    def parse_program(self) -> SkeletonProgram:
        steps: list[Step] = []
        while True:
            tok = self._peek()
            if tok is None:
                break
            if tok.kind == "SEMI":
                self.i += 1
                continue
            steps.append(self.parse_step())
            raw = self._peek_raw()
            if raw is not None and raw.kind in ("SEMI", "NL"):
                self.i += 1
        if not steps:
            raise SkeletonParseError("empty λ_EVM skeleton program")
        return SkeletonProgram(steps=tuple(steps))

    def parse_step(self) -> Step:
        tok = self._peek()
        if tok is None or tok.kind != "IDENT":
            raise SkeletonParseError(f"expected step keyword, got {tok}")
        if tok.text == "call":
            return self.parse_call()
        if tok.text == "let":
            return self.parse_let()
        if tok.text == "splice":
            return self.parse_splice()
        if tok.text == "warp":
            self.i += 1
            self._expect("LPAREN")
            delta = self.parse_expr()
            self._expect("RPAREN")
            return WarpStep(delta=delta)
        if tok.text == "roll":
            self.i += 1
            self._expect("LPAREN")
            delta = self.parse_expr()
            self._expect("RPAREN")
            return RollStep(delta=delta)
        raise SkeletonParseError(f"unknown λ_EVM step keyword: {tok.text!r}")

    def parse_contract_ref(self) -> int:
        tok = self._expect("IDENT")
        m = _CONTRACT_RE.match(tok.text)
        if not m:
            raise SkeletonParseError(f"expected contract ref c<idx>, got {tok.text!r}")
        return int(m.group(1))

    def parse_selector(self) -> str:
        tok = self._peek()
        if tok is None:
            raise SkeletonParseError("expected selector, got EOF")
        if tok.kind == "HEX":
            self.i += 1
            s = tok.text.lower()
            if not _SEL_RE.match(s):
                raise SkeletonParseError(f"selector must be 4-byte hex (0x12345678), got {s!r}")
            return s
        if tok.kind == "IDENT" and tok.text in ("fallback", "receive"):
            self.i += 1
            return tok.text
        raise SkeletonParseError(f"invalid selector token: {tok.text!r}")

    def parse_arg_list(self) -> tuple[ArgExpr, ...]:
        self._expect("LBRACK")
        args: list[ArgExpr] = []
        if self._peek() is not None and self._peek().kind != "RBRACK":  # type: ignore[union-attr]
            args.append(self.parse_expr())
            while self._peek() is not None and self._peek().kind == "COMMA":  # type: ignore[union-attr]
                self.i += 1
                args.append(self.parse_expr())
        self._expect("RBRACK")
        return tuple(args)

    def parse_call(self) -> CallStep:
        self._expect("IDENT", "call")
        self._expect("LPAREN")
        contract = self.parse_contract_ref()
        self._expect("COMMA")
        selector = self.parse_selector()
        self._expect("COMMA")
        args = self.parse_arg_list()

        value = ArgExpr("uint", "0")
        while self._peek() is not None and self._peek().kind == "COMMA":  # type: ignore[union-attr]
            self.i += 1
            kw = self._expect("IDENT")
            self._expect("EQ")
            if kw.text == "value":
                value = self.parse_expr()
            else:
                raise SkeletonParseError(f"unknown call() keyword arg: {kw.text!r}")
        self._expect("RPAREN")
        return CallStep(contract=contract, selector=selector, args=args, value=value)

    def parse_let(self) -> LetStep:
        self._expect("IDENT", "let")
        var_tok = self._expect("IDENT")
        if var_tok.text in _KEYWORDS or var_tok.text in _VALID_ROLES:
            raise SkeletonParseError(f"cannot bind reserved identifier {var_tok.text!r}")
        self._expect("EQ")
        fn_tok = self._expect("IDENT")
        self._expect("LPAREN")
        if fn_tok.text == "ret":
            step = int(self._expect("INT").text)
            self._expect("RPAREN")
            return LetStep(name=var_tok.text, source=LetRhs(kind="ret", step=step))
        if fn_tok.text == "log":
            step = int(self._expect("INT").text)
            self._expect("COMMA")
            topic = self._expect("HEX").text.lower()
            self._expect("COMMA")
            idx = int(self._expect("INT").text)
            self._expect("RPAREN")
            return LetStep(name=var_tok.text, source=LetRhs(kind="log", step=step, topic=topic, idx=idx))
        raise SkeletonParseError(f"unknown let source {fn_tok.text!r} (expected ret or log)")

    def parse_splice(self) -> SpliceStep:
        self._expect("IDENT", "splice")
        self._expect("LPAREN")
        contract = self.parse_contract_ref()
        self._expect("DOT")
        selector = self.parse_selector()
        self._expect("AT")
        call_site = int(self._expect("INT").text)
        self._expect("LEQ")
        self._expect("LBRACK")
        body: list[Step] = []
        while self._peek() is not None and self._peek().kind != "RBRACK":  # type: ignore[union-attr]
            if self._peek().kind == "SEMI":  # type: ignore[union-attr]
                self.i += 1
                continue
            body.append(self.parse_step())
            if self._peek() is not None and self._peek().kind == "SEMI":  # type: ignore[union-attr]
                self.i += 1
        self._expect("RBRACK")

        args: tuple[ArgExpr, ...] = ()
        value = ArgExpr("uint", "0")
        while self._peek() is not None and self._peek().kind == "COMMA":  # type: ignore[union-attr]
            self.i += 1
            kw = self._expect("IDENT")
            self._expect("EQ")
            if kw.text == "args":
                args = self.parse_arg_list()
            elif kw.text == "value":
                value = self.parse_expr()
            else:
                raise SkeletonParseError(f"unknown splice() keyword arg: {kw.text!r}")
        self._expect("RPAREN")
        return SpliceStep(
            contract=contract,
            selector=selector,
            call_site=call_site,
            body=tuple(body),
            args=args,
            value=value,
        )

    def parse_expr(self) -> ArgExpr:
        tok = self._peek()
        if tok is None:
            raise SkeletonParseError("expected expression, got EOF")
        self.i += 1
        if tok.kind == "HOLE":
            return ArgExpr("hole", tok.text[1:])
        if tok.kind == "HEX":
            if len(tok.text) > 66:
                raise SkeletonParseError(f"hex literal exceeds 32 bytes: {tok.text!r}")
            return ArgExpr("hex", tok.text.lower())
        if tok.kind == "INT":
            return ArgExpr("uint", tok.text)
        if tok.kind == "IDENT":
            if tok.text in _VALID_ROLES:
                return ArgExpr("role", tok.text)
            m = _CONTRACT_RE.match(tok.text)
            if m:
                return ArgExpr("contract", m.group(1))
            if tok.text in _KEYWORDS:
                raise SkeletonParseError(f"keyword {tok.text!r} cannot be used as expr")
            return ArgExpr("ref", tok.text)
        raise SkeletonParseError(f"unexpected token in expr: {tok.text!r}")


def parse_skeleton(source: str) -> SkeletonProgram:
    """Parses a λ_EVM source string (stripping optional markdown fences) into a SkeletonProgram."""
    cleaned = source.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    return _Parser(_tokenize(cleaned)).parse_program()


def validate_against_graph(prog: SkeletonProgram, graph: ExportedGraph) -> list[str]:
    """Validates a parsed λ_EVM skeleton against an ExportedGraph's contracts, selectors, and ABIs.

    Returns a list of error strings (empty list means strictly valid).
    """
    errors: list[str] = []
    num_contracts = max(len(graph.contracts), 1)
    known_entries: dict[tuple[int, str], int | None] = {}
    for c in graph.contracts:
        for ent in c.entries:
            known_entries[(c.id, ent.selector.lower())] = len(ent.params)
    for n in graph.nodes:
        if n.kind.value == "Entry" and n.selector:
            known_entries.setdefault((n.contract, n.selector.lower()), None)

    known_call_sites: set[tuple[int, str, int]] = set()
    for n in graph.nodes:
        if n.kind.value == "CallSite" and n.selector and n.call_site is not None:
            known_call_sites.add((n.contract, n.selector.lower(), n.call_site))

    defined_vars: set[str] = set()

    def _check_expr(expr: ArgExpr, ctx: str) -> None:
        if expr.kind == "ref" and expr.value not in defined_vars:
            errors.append(f"{ctx}: undefined let variable {expr.value!r}")
        elif expr.kind == "contract":
            idx = int(expr.value)
            if idx >= num_contracts:
                errors.append(f"{ctx}: contract ref c{idx} out of range (0..{num_contracts - 1})")

    def _check_steps(steps: Sequence[Step], step_count_before: int = 0) -> None:
        executed_steps = step_count_before
        for step in steps:
            if isinstance(step, CallStep):
                if step.contract >= num_contracts:
                    errors.append(f"call c{step.contract}: contract index out of range")
                key = (step.contract, step.selector.lower())
                if known_entries and key not in known_entries:
                    errors.append(f"call c{step.contract}.{step.selector}: selector not in ExportedGraph")
                elif key in known_entries and known_entries[key] is not None:
                    expected_arity = known_entries[key]
                    if expected_arity is not None and len(step.args) != expected_arity:
                        errors.append(
                            f"call c{step.contract}.{step.selector}: expected {expected_arity} args, got {len(step.args)}"
                        )
                for a in step.args:
                    _check_expr(a, f"call c{step.contract}.{step.selector}")
                _check_expr(step.value, f"call value c{step.contract}.{step.selector}")
                executed_steps += 1
            elif isinstance(step, LetStep):
                if step.source.step >= executed_steps:
                    errors.append(
                        f"let {step.name}: references step {step.source.step} before it executed (have {executed_steps})"
                    )
                defined_vars.add(step.name)
            elif isinstance(step, SpliceStep):
                if step.contract >= num_contracts:
                    errors.append(f"splice c{step.contract}: contract index out of range")
                if known_call_sites and (step.contract, step.selector.lower(), step.call_site) not in known_call_sites:
                    errors.append(
                        f"splice c{step.contract}.{step.selector}@{step.call_site}: unknown call_site in ExportedGraph"
                    )
                for a in step.args:
                    _check_expr(a, f"splice args c{step.contract}.{step.selector}")
                _check_expr(step.value, f"splice value c{step.contract}.{step.selector}")
                _check_steps(step.body, executed_steps)
                executed_steps += 1
            elif isinstance(step, (WarpStep, RollStep)):
                _check_expr(step.delta, type(step).__name__)
                executed_steps += 1

    _check_steps(prog.steps, 0)
    return errors


# =========================================================================
# Incremental Prefix Validator & Token-Level Grammar Mask
# =========================================================================

_PREFIX_ALLOWED_CHARS = re.compile(r"^[a-zA-Z0-9_?()\[\],.;@<= \t\r\n]+$")
_STEP_STARTERS = ("call(", "splice(", "let ", "warp(", "roll(")


def is_valid_lambda_evm_prefix(prefix: str) -> bool:
    """Fast incremental prefix soundness check used by token-level grammar masking."""
    s = prefix.lstrip()
    if not s:
        return True
    if not _PREFIX_ALLOWED_CHARS.match(s):
        return False

    paren = 0
    brack = 0
    for ch in s:
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
            if paren < 0:
                return False
        elif ch == "[":
            brack += 1
        elif ch == "]":
            brack -= 1
            if brack < 0:
                return False

    if paren == 0 and brack == 0:
        last_stmt = re.split(r"[;\n]", s)[-1].lstrip()
        if last_stmt:
            if not any(st.startswith(last_stmt) or last_stmt.startswith(st) for st in _STEP_STARTERS):
                return False
    return True


class LambdaEvmGrammarMask:
    """HuggingFace-compatible LogitsProcessor enforcing λ_EVM syntax at every decode step."""

    def __init__(self, tokenizer: Any, eos_token_id: int | None = None, prompt_len: int = 0) -> None:
        self.tokenizer = tokenizer
        self.eos_token_id = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        self.prompt_len = prompt_len
        vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
        self._id_to_piece: list[str] = []
        self._always_illegal: list[int] = []
        for tid in range(vocab_size):
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            self._id_to_piece.append(piece)
            if tid != self.eos_token_id and piece and not _PREFIX_ALLOWED_CHARS.match(piece):
                self._always_illegal.append(tid)

    def allowed_token_ids(self, generated_text: str) -> list[int]:
        allowed: list[int] = []
        can_stop = False
        if generated_text.strip():
            try:
                parse_skeleton(generated_text)
                can_stop = True
            except SkeletonParseError:
                can_stop = False

        illegal_set = set(self._always_illegal)
        for tid, piece in enumerate(self._id_to_piece):
            if tid == self.eos_token_id:
                if can_stop:
                    allowed.append(tid)
                continue
            if tid in illegal_set:
                continue
            if is_valid_lambda_evm_prefix(generated_text + piece):
                allowed.append(tid)
        return allowed

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        batch = input_ids.shape[0]
        if self._always_illegal:
            scores[:, self._always_illegal] = float("-inf")
        for b in range(batch):
            gen_ids = input_ids[b, self.prompt_len :].tolist()
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            allowed = set(self.allowed_token_ids(text))
            if not allowed:
                continue
            vocab = scores.shape[-1]
            if vocab <= 4096:
                disallowed = [t for t in range(vocab) if t not in allowed]
                if disallowed:
                    scores[b, disallowed] = float("-inf")
            else:
                row = scores[b]
                if hasattr(row, "topk"):
                    _, idxs = row.topk(min(512, vocab))
                    cand = idxs.tolist()
                else:
                    import numpy as np

                    cand = np.argpartition(row, -min(512, vocab))[-min(512, vocab) :].tolist()
                disallowed = [t for t in cand if t not in allowed]
                if disallowed:
                    scores[b, disallowed] = float("-inf")
        return scores
