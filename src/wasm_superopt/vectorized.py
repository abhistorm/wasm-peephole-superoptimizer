"""NumPy-vectorised evaluation over many input vectors at once.

Used by the enumerative synthesiser and the stochastic search, where a
candidate must be scored against a signature set of inputs thousands of
times.  Semantics are identical to the scalar reference interpreter
(including trap behaviour, tracked as a boolean mask); the test-suite
cross-checks the two engines on random programs.
"""

from __future__ import annotations

import numpy as np

from .ir import BINARY_OPS, INT_MIN, UNARY_OPS, Program

_POPCNT_TABLE = np.array([bin(i).count("1") for i in range(256)],
                         dtype=np.int32)


def _clz_arr(x: np.ndarray) -> np.ndarray:
    ux = x.astype(np.uint32)
    out = np.full(x.shape, 32, dtype=np.int32)
    nonzero = ux != 0
    if nonzero.any():
        # bit_length via frexp on float64 is exact for uint32 values.
        _, exp = np.frexp(ux[nonzero].astype(np.float64))
        out[nonzero] = 32 - exp
    return out


def _ctz_arr(x: np.ndarray) -> np.ndarray:
    ux = x.astype(np.uint32)
    out = np.full(x.shape, 32, dtype=np.int32)
    nonzero = ux != 0
    if nonzero.any():
        low = ux[nonzero] & (~ux[nonzero] + np.uint32(1))
        _, exp = np.frexp(low.astype(np.float64))
        out[nonzero] = exp - 1
    return out


def apply_unary_vec(op: str, a: np.ndarray) -> np.ndarray:
    if op == "i32.eqz":
        return (a == 0).astype(np.int32)
    if op == "i32.clz":
        return _clz_arr(a)
    if op == "i32.ctz":
        return _ctz_arr(a)
    if op == "i32.popcnt":
        b = a.astype(np.uint32).view(np.uint8).reshape(a.shape + (4,))
        return _POPCNT_TABLE[b].sum(axis=-1).astype(np.int32)
    raise ValueError(op)


def apply_binary_vec(op: str, a: np.ndarray, b: np.ndarray):
    """Return ``(result, trap_mask)`` int32/bool arrays."""
    name = op.split(".", 1)[1]
    ua, ub = a.astype(np.uint32), b.astype(np.uint32)
    no_trap = np.zeros(a.shape, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if name == "add":
            return (a + b).astype(np.int32), no_trap
        if name == "sub":
            return (a - b).astype(np.int32), no_trap
        if name == "mul":
            return (a * b).astype(np.int32), no_trap
        if name == "div_s":
            trap = (b == 0) | ((a == INT_MIN) & (b == -1))
            safe_b = np.where(b == 0, 1, b)
            q = (np.abs(a.astype(np.int64)) // np.abs(safe_b.astype(np.int64)))
            q = np.where((a < 0) != (safe_b < 0), -q, q)
            return np.where(trap, 0, q).astype(np.int32), trap
        if name == "div_u":
            trap = ub == 0
            safe = np.where(trap, np.uint32(1), ub)
            return np.where(trap, 0, ua // safe).astype(np.int32), trap
        if name == "rem_s":
            trap = b == 0
            safe_b = np.where(b == 0, 1, b).astype(np.int64)
            aa = a.astype(np.int64)
            q = np.abs(aa) // np.abs(safe_b)
            q = np.where((aa < 0) != (safe_b < 0), -q, q)
            return np.where(trap, 0, aa - q * safe_b).astype(np.int32), trap
        if name == "rem_u":
            trap = ub == 0
            safe = np.where(trap, np.uint32(1), ub)
            return np.where(trap, 0, ua % safe).astype(np.int32), trap
        if name == "and":
            return (ua & ub).astype(np.int32), no_trap
        if name == "or":
            return (ua | ub).astype(np.int32), no_trap
        if name == "xor":
            return (ua ^ ub).astype(np.int32), no_trap
        if name == "shl":
            return (ua << (ub & np.uint32(31))).astype(np.int32), no_trap
        if name == "shr_s":
            return (a >> (b & np.int32(31))).astype(np.int32), no_trap
        if name == "shr_u":
            return (ua >> (ub & np.uint32(31))).astype(np.int32), no_trap
        if name == "rotl":
            s = ub & np.uint32(31)
            r = (ua << s) | (ua >> ((np.uint32(32) - s) & np.uint32(31)))
            return r.astype(np.int32), no_trap
        if name == "rotr":
            s = ub & np.uint32(31)
            r = (ua >> s) | (ua << ((np.uint32(32) - s) & np.uint32(31)))
            return r.astype(np.int32), no_trap
        if name == "eq":
            return (a == b).astype(np.int32), no_trap
        if name == "ne":
            return (a != b).astype(np.int32), no_trap
        if name == "lt_s":
            return (a < b).astype(np.int32), no_trap
        if name == "lt_u":
            return (ua < ub).astype(np.int32), no_trap
        if name == "gt_s":
            return (a > b).astype(np.int32), no_trap
        if name == "gt_u":
            return (ua > ub).astype(np.int32), no_trap
        if name == "le_s":
            return (a <= b).astype(np.int32), no_trap
        if name == "le_u":
            return (ua <= ub).astype(np.int32), no_trap
        if name == "ge_s":
            return (a >= b).astype(np.int32), no_trap
        if name == "ge_u":
            return (ua >= ub).astype(np.int32), no_trap
    raise ValueError(op)


def evaluate_program_vec(program: Program, inputs: np.ndarray):
    """Evaluate *program* on each row of *inputs* (shape ``(n, n_params)``).

    Returns ``(results, trap_mask)``.  Once a lane traps it stays trapped
    (its result value is meaningless and reported as 0).
    """
    inputs = np.asarray(inputs, dtype=np.int32)
    n = inputs.shape[0]
    locals_ = [np.zeros(n, dtype=np.int32) for _ in range(program.n_locals)]
    for i in range(program.n_params):
        locals_[i] = inputs[:, i].copy()
    stack: list[np.ndarray] = []
    trap = np.zeros(n, dtype=bool)
    for ins in program.instrs:
        op = ins.op
        if op == "i32.const":
            stack.append(np.full(n, ins.arg, dtype=np.int32))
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
            stack.append(np.where(cond != 0, val1, val2).astype(np.int32))
        elif op in UNARY_OPS:
            stack.append(apply_unary_vec(op, stack.pop()))
        elif op in BINARY_OPS:
            b, a = stack.pop(), stack.pop()
            result, new_trap = apply_binary_vec(op, a, b)
            trap = trap | new_trap
            stack.append(result)
    return np.where(trap, 0, stack[0]).astype(np.int32), trap
