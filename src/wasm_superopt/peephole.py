"""Naive peephole-rules baseline.

A deliberately modest set of local rewrite rules, applied to a fixed
point: constant folding, identity operations, strength reduction of
multiply/divide/remainder by powers of two, ``local.set``/``local.get``
fusion into ``local.tee``, and select with a constant condition.  It has
no reassociation, no cancellation across non-adjacent instructions and no
idiom recognition beyond the rules below — that gap is what the
superoptimiser is measured against.
"""

from __future__ import annotations

from .ir import BINARY_OPS, UNARY_OPS, Instr, Program, to_i32
from .semantics import Trap, apply_binary, apply_unary


def _is_pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def _rewrite_once(instrs: list[Instr]) -> list[Instr] | None:
    """Apply the first matching rule; return None if none applies."""
    n = len(instrs)
    for i in range(n):
        ins = instrs[i]
        # Constant folding: const, unary -> const
        if (ins.op == "i32.const" and i + 1 < n
                and instrs[i + 1].op in UNARY_OPS):
            value = apply_unary(instrs[i + 1].op, ins.arg)
            return instrs[:i] + [Instr("i32.const", value)] + instrs[i + 2:]
        # Constant folding: const, const, binary -> const (if no trap)
        if (ins.op == "i32.const" and i + 2 < n
                and instrs[i + 1].op == "i32.const"
                and instrs[i + 2].op in BINARY_OPS):
            try:
                value = apply_binary(instrs[i + 2].op, ins.arg,
                                     instrs[i + 1].arg)
            except Trap:
                continue
            return instrs[:i] + [Instr("i32.const", value)] + instrs[i + 3:]
        # select with constant condition: needs the two values below the
        # constant; only safe when they are single instructions that push.
        if (ins.op == "i32.const" and i + 1 < n
                and instrs[i + 1].op == "select" and i >= 2):
            # The values are produced by earlier instructions of unknown
            # shape; dropping one is unsafe in general, so skip.
            continue
        # local.set x; local.get x -> local.tee x
        if (ins.op == "local.set" and i + 1 < n
                and instrs[i + 1].op == "local.get"
                and instrs[i + 1].arg == ins.arg):
            return (instrs[:i] + [Instr("local.tee", ins.arg)]
                    + instrs[i + 2:])
        # const c; binary identity / strength-reduction rules.  The value
        # below the constant is untouched, so these are stack-safe.
        if ins.op == "i32.const" and i + 1 < n:
            c, nxt = ins.arg, instrs[i + 1].op
            drop_both = (
                (nxt in ("i32.add", "i32.sub", "i32.or", "i32.xor") and c == 0)
                or (nxt in ("i32.mul", "i32.div_s", "i32.div_u") and c == 1)
                or (nxt == "i32.and" and c == -1)
                or (nxt in ("i32.shl", "i32.shr_s", "i32.shr_u",
                            "i32.rotl", "i32.rotr") and c % 32 == 0)
            )
            if drop_both:
                return instrs[:i] + instrs[i + 2:]
            if nxt == "i32.mul" and c == 0:
                return instrs[:i] + [Instr("drop"),
                                      Instr("i32.const", 0)] + instrs[i + 2:]
            if nxt == "i32.mul" and _is_pow2(c):
                return (instrs[:i]
                        + [Instr("i32.const", c.bit_length() - 1),
                           Instr("i32.shl")] + instrs[i + 2:])
            if nxt == "i32.div_u" and _is_pow2(c):
                return (instrs[:i]
                        + [Instr("i32.const", c.bit_length() - 1),
                           Instr("i32.shr_u")] + instrs[i + 2:])
            if nxt == "i32.rem_u" and _is_pow2(c):
                return (instrs[:i] + [Instr("i32.const", c - 1),
                                       Instr("i32.and")] + instrs[i + 2:])
            if nxt in ("i32.rem_s", "i32.rem_u") and c == 1:
                return instrs[:i] + [Instr("drop"),
                                      Instr("i32.const", 0)] + instrs[i + 2:]
            if nxt == "i32.and" and c == 0:
                return instrs[:i] + [Instr("drop"),
                                      Instr("i32.const", 0)] + instrs[i + 2:]
        # eqz of a comparison with 0 is not an identity; nothing to do.
        _ = to_i32  # keep import meaningful for future rules
    return None


def peephole_optimize(program: Program) -> Program:
    """Apply the naive rules to a fixed point."""
    instrs = list(program.instrs)
    for _ in range(200):
        rewritten = _rewrite_once(instrs)
        if rewritten is None:
            break
        instrs = rewritten
    result = program.with_instrs(instrs)
    result.validate()
    return result
