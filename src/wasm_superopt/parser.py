"""Parser and printer for a WAT-like textual syntax.

Two surface forms are accepted and may be mixed:

* flat instructions, one per line::

      local.get 0
      i32.const 10
      i32.mul

* folded s-expressions::

      (i32.mul (local.get 0) (i32.const 10))

``;;`` starts a line comment.  ``select`` in folded form takes three
sub-expressions ``(select <val1> <val2> <cond>)`` matching the WebAssembly
operand order.  The printer always emits the flat form, and
``parse(program.to_wat(), ...)`` round-trips.
"""

from __future__ import annotations

import re

from .ir import ARG_OPS, STACK_EFFECT, Instr, Program

_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


class ParseError(ValueError):
    pass


def _strip_comments(text: str) -> str:
    return "\n".join(line.split(";;", 1)[0] for line in text.splitlines())


def _parse_int(token: str) -> int:
    token = token.replace("_", "")
    try:
        return int(token, 0)
    except ValueError:
        raise ParseError(f"expected integer, got {token!r}") from None


def parse(text: str, n_params: int, n_locals: int | None = None,
          name: str = "") -> Program:
    """Parse *text* into a validated :class:`Program`."""
    if n_locals is None:
        n_locals = n_params
    tokens = _TOKEN_RE.findall(_strip_comments(text))
    instrs: list[Instr] = []
    pos = 0

    def parse_folded() -> None:
        """Parse one folded expression; '(' already consumed."""
        nonlocal pos
        if pos >= len(tokens):
            raise ParseError("unexpected end of input inside '('")
        op = tokens[pos]
        pos += 1
        if op not in STACK_EFFECT:
            raise ParseError(f"unknown instruction {op!r}")
        pops, _ = STACK_EFFECT[op]
        if op in ARG_OPS:
            if pos >= len(tokens):
                raise ParseError(f"{op} is missing its argument")
            arg = _parse_int(tokens[pos])
            pos += 1
            instrs.append(Instr(op, arg))
        else:
            for _ in range(pops):
                parse_operand()
            instrs.append(Instr(op))
        if pos >= len(tokens) or tokens[pos] != ")":
            raise ParseError(f"expected ')' to close ({op} ...)")
        pos += 1

    def parse_operand() -> None:
        nonlocal pos
        if pos >= len(tokens):
            raise ParseError("unexpected end of input")
        if tokens[pos] == "(":
            pos += 1
            parse_folded()
        elif tokens[pos] in STACK_EFFECT and STACK_EFFECT[tokens[pos]][0] == 0:
            op = tokens[pos]
            pos += 1
            arg = None
            if op in ARG_OPS:
                if pos >= len(tokens):
                    raise ParseError(f"{op} is missing its argument")
                arg = _parse_int(tokens[pos])
                pos += 1
            instrs.append(Instr(op, arg))
        else:
            raise ParseError(f"expected folded operand, got {tokens[pos]!r}")

    while pos < len(tokens):
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            parse_folded()
        elif tok == ")":
            raise ParseError("unbalanced ')'")
        elif tok in STACK_EFFECT:
            pos += 1
            arg = None
            if tok in ARG_OPS:
                if pos >= len(tokens):
                    raise ParseError(f"{tok} is missing its argument")
                arg = _parse_int(tokens[pos])
                pos += 1
            instrs.append(Instr(tok, arg))
        else:
            raise ParseError(f"unknown token {tok!r}")

    program = Program(tuple(instrs), n_params, n_locals, name)
    program.validate()
    return program
