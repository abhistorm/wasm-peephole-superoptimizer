"""Exact scalar semantics for every instruction in the subset.

All arithmetic wraps modulo 2**32.  Shift/rotate counts are masked with
31, exactly as in WebAssembly.  ``i32.div_s``/``i32.div_u``/``i32.rem_s``/
``i32.rem_u`` trap on a zero divisor; ``i32.div_s`` also traps on
``INT_MIN / -1`` (the quotient would overflow), while ``i32.rem_s`` of the
same operands is defined and equals 0.
"""

from __future__ import annotations

from .ir import INT_MIN, MASK32, to_i32, to_u32


class Trap(Exception):
    """Raised when an instruction traps (division by zero / overflow)."""


def _clz(x: int) -> int:
    x = to_u32(x)
    return 32 if x == 0 else 32 - x.bit_length()


def _ctz(x: int) -> int:
    x = to_u32(x)
    return 32 if x == 0 else (x & -x).bit_length() - 1


def apply_unary(op: str, a: int) -> int:
    a = to_i32(a)
    if op == "i32.eqz":
        return 1 if a == 0 else 0
    if op == "i32.clz":
        return _clz(a)
    if op == "i32.ctz":
        return _ctz(a)
    if op == "i32.popcnt":
        return bin(to_u32(a)).count("1")
    raise ValueError(f"unknown unary op {op}")


def _div_trunc(a: int, b: int) -> int:
    """Truncating (toward zero) signed division, as in WebAssembly."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def apply_binary(op: str, a: int, b: int) -> int:
    a, b = to_i32(a), to_i32(b)
    ua, ub = to_u32(a), to_u32(b)
    name = op.split(".", 1)[1]
    if name == "add":
        return to_i32(a + b)
    if name == "sub":
        return to_i32(a - b)
    if name == "mul":
        return to_i32(a * b)
    if name == "div_s":
        if b == 0:
            raise Trap("integer divide by zero")
        if a == INT_MIN and b == -1:
            raise Trap("integer overflow")
        return _div_trunc(a, b)
    if name == "div_u":
        if ub == 0:
            raise Trap("integer divide by zero")
        return to_i32(ua // ub)
    if name == "rem_s":
        if b == 0:
            raise Trap("integer divide by zero")
        return to_i32(a - _div_trunc(a, b) * b)
    if name == "rem_u":
        if ub == 0:
            raise Trap("integer divide by zero")
        return to_i32(ua % ub)
    if name == "and":
        return to_i32(ua & ub)
    if name == "or":
        return to_i32(ua | ub)
    if name == "xor":
        return to_i32(ua ^ ub)
    if name == "shl":
        return to_i32(ua << (ub & 31))
    if name == "shr_s":
        return to_i32(a >> (ub & 31))
    if name == "shr_u":
        return to_i32(ua >> (ub & 31))
    if name == "rotl":
        s = ub & 31
        return to_i32(((ua << s) | (ua >> ((32 - s) & 31))) & MASK32)
    if name == "rotr":
        s = ub & 31
        return to_i32(((ua >> s) | (ua << ((32 - s) & 31))) & MASK32)
    if name == "eq":
        return 1 if a == b else 0
    if name == "ne":
        return 1 if a != b else 0
    if name == "lt_s":
        return 1 if a < b else 0
    if name == "lt_u":
        return 1 if ua < ub else 0
    if name == "gt_s":
        return 1 if a > b else 0
    if name == "gt_u":
        return 1 if ua > ub else 0
    if name == "le_s":
        return 1 if a <= b else 0
    if name == "le_u":
        return 1 if ua <= ub else 0
    if name == "ge_s":
        return 1 if a >= b else 0
    if name == "ge_u":
        return 1 if ua >= ub else 0
    raise ValueError(f"unknown binary op {op}")
