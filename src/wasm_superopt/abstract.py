"""Interval + known-bits abstract interpretation.

Each abstract value tracks a signed interval ``[lo, hi]`` and two bit
masks: bits known to be 0 and bits known to be 1.  The analysis is sound
(every concrete result lies inside the abstract result) but deliberately
simple: operations it cannot bound precisely widen to the full i32 range.
It is used to prove constant programs in the equivalence checker and is
exercised directly by the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import BINARY_OPS, INT_MAX, INT_MIN, MASK32, UNARY_OPS, Program, to_i32

FULL = None  # sentinel replaced below after class definition


@dataclass(frozen=True)
class AbstractValue:
    lo: int = INT_MIN
    hi: int = INT_MAX
    known0: int = 0
    known1: int = 0

    @property
    def is_constant(self) -> bool:
        return self.lo == self.hi

    @property
    def constant(self) -> int:
        return self.lo

    @staticmethod
    def of_const(value: int) -> "AbstractValue":
        v = to_i32(value)
        u = v & MASK32
        return AbstractValue(v, v, (~u) & MASK32, u)

    @staticmethod
    def boolean() -> "AbstractValue":
        return AbstractValue(0, 1, MASK32 & ~1, 0)

    def join(self, other: "AbstractValue") -> "AbstractValue":
        return AbstractValue(min(self.lo, other.lo), max(self.hi, other.hi),
                             self.known0 & other.known0,
                             self.known1 & other.known1)


def _widen(lo: int, hi: int) -> AbstractValue:
    if lo < INT_MIN or hi > INT_MAX:
        return AbstractValue()
    return AbstractValue(lo, hi)


def _from_known_bits(known0: int, known1: int) -> AbstractValue:
    """Tightest signed interval consistent with the known bits."""
    known0 &= MASK32
    known1 &= MASK32
    max_unsigned = MASK32 & ~known0
    if known0 >> 31:  # sign bit known 0: non-negative
        return AbstractValue(known1, max_unsigned, known0, known1)
    if known1 >> 31:  # sign bit known 1: negative
        return AbstractValue(to_i32(known1), to_i32(max_unsigned),
                             known0, known1)
    # Sign unknown: range straddles zero.
    return AbstractValue(to_i32(known1 | (1 << 31)),
                         max_unsigned & INT_MAX, known0, known1)


def _abstract_binary(op: str, a: AbstractValue, b: AbstractValue) -> AbstractValue:
    name = op.split(".", 1)[1]
    if a.is_constant and b.is_constant:
        from .semantics import Trap, apply_binary
        try:
            return AbstractValue.of_const(apply_binary(op, a.lo, b.lo))
        except Trap:
            return AbstractValue()
    if name == "add":
        r = _widen(a.lo + b.lo, a.hi + b.hi)
    elif name == "sub":
        r = _widen(a.lo - b.hi, a.hi - b.lo)
    elif name == "mul":
        products = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]
        r = _widen(min(products), max(products))
    elif name == "and":
        r = _from_known_bits(a.known0 | b.known0, a.known1 & b.known1)
    elif name == "or":
        r = _from_known_bits(a.known0 & b.known0, a.known1 | b.known1)
    elif name == "xor":
        known1 = (a.known1 & b.known0) | (a.known0 & b.known1)
        known0 = (a.known1 & b.known1) | (a.known0 & b.known0)
        r = _from_known_bits(known0, known1)
    elif name in ("shl", "shr_s", "shr_u", "rotl", "rotr"):
        r = AbstractValue()
        if name == "shr_u" and b.is_constant and 0 <= (b.lo & 31):
            s = b.lo & 31
            r = _from_known_bits((MASK32 << (32 - s)) & MASK32 if s else 0, 0)
        if name == "shr_s" and b.is_constant and (b.lo & 31) == 31:
            r = AbstractValue(-1, 0, 0, 0)
    elif name in ("div_s", "div_u", "rem_s", "rem_u"):
        r = AbstractValue()
        if name.startswith("rem") and b.is_constant and b.lo not in (0,):
            bound = abs(b.lo) - 1
            r = AbstractValue(-bound if name == "rem_s" else 0, bound)
    elif name in ("eq", "ne", "lt_s", "lt_u", "gt_s", "gt_u",
                  "le_s", "le_u", "ge_s", "ge_u"):
        r = AbstractValue.boolean()
        # Interval-disjointness can decide some comparisons exactly.
        if name == "lt_s" and a.hi < b.lo:
            r = AbstractValue.of_const(1)
        elif name == "lt_s" and a.lo >= b.hi:
            r = AbstractValue.of_const(0)
        elif name == "eq" and (a.hi < b.lo or b.hi < a.lo):
            r = AbstractValue.of_const(0)
    else:  # pragma: no cover
        r = AbstractValue()
    return r


def _abstract_unary(op: str, a: AbstractValue) -> AbstractValue:
    if a.is_constant:
        from .semantics import apply_unary
        return AbstractValue.of_const(apply_unary(op, a.lo))
    if op == "i32.eqz":
        if a.lo > 0 or a.hi < 0 or a.known1:
            return AbstractValue.of_const(0)
        return AbstractValue.boolean()
    if op in ("i32.clz", "i32.ctz"):
        return AbstractValue(0, 32)
    if op == "i32.popcnt":
        return AbstractValue(0, 32)
    return AbstractValue()  # pragma: no cover


def analyse(program: Program) -> AbstractValue:
    """Abstractly execute *program*; inputs are unknown i32 values."""
    locals_ = [AbstractValue() for _ in range(program.n_locals)]
    for i in range(program.n_params, program.n_locals):
        locals_[i] = AbstractValue.of_const(0)
    stack: list[AbstractValue] = []
    for ins in program.instrs:
        op = ins.op
        if op == "i32.const":
            stack.append(AbstractValue.of_const(ins.arg))
        elif op == "local.get":
            stack.append(locals_[ins.arg])
        elif op == "local.set":
            locals_[ins.arg] = stack.pop()
        elif op == "local.tee":
            locals_[ins.arg] = stack[-1]
        elif op == "drop":
            stack.pop()
        elif op == "select":
            cond, val2, val1 = stack.pop(), stack.pop(), stack.pop()
            if cond.is_constant:
                stack.append(val1 if cond.lo != 0 else val2)
            else:
                stack.append(val1.join(val2))
        elif op in UNARY_OPS:
            stack.append(_abstract_unary(op, stack.pop()))
        elif op in BINARY_OPS:
            b, a = stack.pop(), stack.pop()
            stack.append(_abstract_binary(op, a, b))
    return stack[0]
