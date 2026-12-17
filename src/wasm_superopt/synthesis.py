"""Enumerative (bottom-up) synthesis of shorter equivalent programs.

Expressions are built by increasing size (instruction count) from a
component set: the program's input locals, a constant pool (constants
from the original program, small fixed constants, and derived constants
such as pairwise sums/products and ``-(2**c)``), unary ops, binary ops and
— when the original uses it — ``select``.  Each expression is evaluated
on a signature set of inputs with the vectorised engine; only the
cheapest expression per distinct signature (output vector + trap mask) is
kept, which prunes the search enormously (observational-equivalence
pruning, as in Brahma-style component-based synthesis).  The first size
at which the target signature appears is the smallest expression over the
component set matching the target on the signature inputs; candidates are
always re-verified with the full equivalence checker before acceptance.

A sharing pass then rewrites repeated subtrees through a scratch local
(``local.tee``/``local.get``) when the program has one spare.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cost import instr_cost
from .equivalence import INTERESTING_VALUES
from .ir import (COMMUTATIVE_OPS, COMPARISON_OPS, Instr, Program, to_i32)
from .vectorized import apply_binary_vec, apply_unary_vec, evaluate_program_vec

CORE_BINARY = (
    "i32.add", "i32.sub", "i32.mul", "i32.div_s",
    "i32.and", "i32.or", "i32.xor",
    "i32.shl", "i32.shr_s", "i32.shr_u", "i32.rotl",
)
FIXED_CONSTANTS = (0, 1, -1, 2, 3, 7, 8, 15, 16, 31)


@dataclass
class SynthesisResult:
    program: Program | None
    candidates_evaluated: int = 0
    expressions_kept: int = 0
    exhausted: bool = False
    seconds: float = 0.0


@dataclass
class _Expr:
    tree: tuple
    cost: int
    size: int
    values: np.ndarray = field(repr=False)
    trap: np.ndarray = field(repr=False)
    uid: int = 0


def constant_pool(program: Program) -> list[int]:
    """Constants the synthesiser may use, most relevant first."""
    pool: list[int] = []

    def add(v: int) -> None:
        v = to_i32(v)
        if v not in pool:
            pool.append(v)

    original = program.constants()
    for v in original:
        add(v)
    # Derived constants, in priority order.  Shift amounts in the
    # original suggest powers of two, align-down masks -(2**a), low-bit
    # masks 2**a - 1 and sums 2**a + 2**b (so (x<<3)+(x<<1) suggests the
    # constant 10); a power-of-two constant suggests its log2 (shift
    # amount replacing division).  Pairwise sums/differences/products of
    # the original constants follow (x*10 then x*10 suggests 100).
    derived = []
    for a in original:
        if a > 0 and (a & (a - 1)) == 0:
            derived.append(a.bit_length() - 1)
        if 0 <= a <= 10:
            derived += [2**a, -(2**a), 2**a - 1]
    for a in original:
        for b in original:
            if 0 <= a <= 10 and 0 <= b <= 10:
                derived.append(2**a + 2**b)
    for a in original:
        for b in original:
            derived += [a + b, a - b, a * b]
    for v in derived:
        if len(pool) >= 18:
            break
        if abs(v) <= 8192:
            add(v)
    for v in FIXED_CONSTANTS:
        add(v)
    return pool


def signature_inputs(n_params: int, seed: int = 1234,
                     count: int = 36) -> np.ndarray:
    """Signature inputs for observational-equivalence pruning.

    A structured prefix guarantees the relations random sampling almost
    never produces — all parameters equal, parameters differing by one,
    boundary values — without which e.g. ``a <= b`` and ``a < b`` are
    indistinguishable.  The remaining rows draw each parameter
    independently from interesting values, small magnitudes and uniform
    i32 values.
    """
    rng = np.random.default_rng(seed)
    interesting = np.array(INTERESTING_VALUES, dtype=np.int64)
    rows: list[list[int]] = []
    for v in (0, 1, -1, 2, -2, 7, 8, 31, 32, 255, 256, -1000,
              2**31 - 1, -(2**31)):
        rows.append([v] * n_params)
    for v in (0, 1, -1, 254, 255):
        rows.append([v + (1 if p % 2 else 0) for p in range(n_params)])
        rows.append([v - (1 if p % 2 else 0) for p in range(n_params)])
    while len(rows) < count:
        row = []
        for _ in range(n_params):
            r = rng.random()
            if r < 0.45:
                row.append(int(rng.choice(interesting)))
            elif r < 0.75:
                row.append(int(rng.integers(-64, 65)))
            else:
                row.append(int(rng.integers(-(2**31), 2**31 - 1)))
        rows.append(row)
    return np.array(rows[:count], dtype=np.int32).reshape(count, n_params)


def _tree_to_instrs(tree: tuple, scratch_locals: list[int]) -> list[Instr]:
    """Compile an expression tree to stack code, sharing repeated subtrees
    through scratch locals when that saves instructions."""
    counts: dict[tuple, int] = {}

    def count(t):
        counts[t] = counts.get(t, 0) + 1
        for child in t[2:] if t[0] in ("un", "bin") else t[1:] if t[0] == "sel" else ():
            count(child)

    def size(t) -> int:
        if t[0] == "leaf":
            return 1
        if t[0] == "un":
            return 1 + size(t[2])
        if t[0] == "bin":
            return 1 + size(t[2]) + size(t[3])
        return 1 + size(t[1]) + size(t[2]) + size(t[3])

    count(tree)
    shared: dict[tuple, int] = {}
    # Largest repeated subtrees first; each needs its own scratch local.
    repeats = sorted(
        (t for t, c in counts.items() if c > 1 and size(t) >= 3),
        key=size, reverse=True)
    for t in repeats:
        if not scratch_locals:
            break
        # Saving: (c-1)*(size-1) - 1 (the tee) must be positive.
        if (counts[t] - 1) * (size(t) - 1) - 1 > 0:
            shared[t] = scratch_locals.pop(0)

    emitted: set[tuple] = set()
    out: list[Instr] = []

    def emit(t):
        if t in shared and t in emitted:
            out.append(Instr("local.get", shared[t]))
            return
        if t[0] == "leaf":
            out.append(t[1])
        elif t[0] == "un":
            emit(t[2])
            out.append(Instr(t[1]))
        elif t[0] == "bin":
            emit(t[2])
            emit(t[3])
            out.append(Instr(t[1]))
        else:  # select
            emit(t[1])
            emit(t[2])
            emit(t[3])
            out.append(Instr("select"))
        if t in shared:
            out.append(Instr("local.tee", shared[t]))
            emitted.add(t)

    emit(tree)
    return out


# Fast paths for non-trapping binary ops (trap mask is inherited from the
# children).  Division/remainder go through apply_binary_vec.
_FAST_BINARY = {
    "i32.add": lambda a, b: a + b,
    "i32.sub": lambda a, b: a - b,
    "i32.mul": lambda a, b: a * b,
    "i32.and": lambda a, b: a & b,
    "i32.or": lambda a, b: a | b,
    "i32.xor": lambda a, b: a ^ b,
    "i32.shl": lambda a, b: a << (b & 31),
    "i32.shr_s": lambda a, b: a >> (b & 31),
    "i32.shr_u": lambda a, b: (a.astype(np.uint32)
                               >> (b & 31).astype(np.uint32)).astype(np.int32),
    "i32.rotl": lambda a, b: (
        (a.astype(np.uint32) << (b & 31).astype(np.uint32))
        | (a.astype(np.uint32)
           >> ((32 - (b & 31)) & 31).astype(np.uint32))).astype(np.int32),
    "i32.rotr": lambda a, b: (
        (a.astype(np.uint32) >> (b & 31).astype(np.uint32))
        | (a.astype(np.uint32)
           << ((32 - (b & 31)) & 31).astype(np.uint32))).astype(np.int32),
    "i32.eq": lambda a, b: (a == b).astype(np.int32),
    "i32.ne": lambda a, b: (a != b).astype(np.int32),
    "i32.lt_s": lambda a, b: (a < b).astype(np.int32),
    "i32.le_s": lambda a, b: (a <= b).astype(np.int32),
    "i32.ge_s": lambda a, b: (a >= b).astype(np.int32),
    # Unsigned compare via sign-bit flip, staying in int32.
    "i32.lt_u": lambda a, b: ((a ^ -2147483648)
                              < (b ^ -2147483648)).astype(np.int32),
}
_TRAPPING = {"i32.div_s", "i32.div_u", "i32.rem_s", "i32.rem_u"}


def synthesize(program: Program, max_size: int, time_budget: float = 2.0,
               seed: int = 1234, extra_inputs=None) -> SynthesisResult:
    """Search for an expression of size <= ``max_size`` matching *program*
    on the signature inputs.  Returns the cheapest found at the smallest
    size, or ``program=None`` if none was found within the budget."""
    start = time.perf_counter()
    inputs = signature_inputs(program.n_params, seed=seed)
    if extra_inputs:
        extra = np.array(extra_inputs, dtype=np.int32).reshape(
            len(extra_inputs), program.n_params)
        inputs = np.vstack([inputs, extra])
    n = inputs.shape[0]
    no_trap = np.zeros(n, dtype=bool)
    target_values, target_trap = evaluate_program_vec(program, inputs)
    if target_trap.any():
        target_sig = (target_trap.tobytes(),
                      np.where(target_trap, 0, target_values).tobytes())
    else:
        target_sig = (b"", target_values.tobytes())

    ops_used = program.ops_used()
    unary_ops = ["i32.eqz"] + [op for op in ("i32.clz", "i32.ctz", "i32.popcnt")
                               if op in ops_used]
    binary_ops = list(CORE_BINARY)
    for op in ("i32.div_u", "i32.rem_s", "i32.rem_u", "i32.rotr"):
        if op in ops_used:
            binary_ops.append(op)
    if ops_used & (set(COMPARISON_OPS) | {"i32.eqz"}):
        binary_ops += ["i32.eq", "i32.ne", "i32.lt_s", "i32.lt_u",
                       "i32.le_s", "i32.ge_s"]
    use_select = "select" in ops_used
    op_cost = {op: instr_cost(Instr(op)) for op in binary_ops + unary_ops}

    leaves: list[tuple[Instr, np.ndarray]] = []
    for i in range(program.n_params):
        leaves.append((Instr("local.get", i), inputs[:, i].copy()))
    for c in constant_pool(program):
        leaves.append((Instr("i32.const", c),
                       np.full(n, c, dtype=np.int32)))

    by_size: dict[int, list[_Expr]] = {}
    seen: dict[tuple, _Expr] = {}
    uid_counter = [0]
    evaluated = [0]

    def register(tree, cost, values, trap, size) -> None:
        if trap is no_trap or not trap.any():
            sig = (b"", values.tobytes())
            trap = no_trap
        else:
            values = np.where(trap, 0, values).astype(np.int32)
            sig = (trap.tobytes(), values.tobytes())
        existing = seen.get(sig)
        if existing is not None and (existing.size, existing.cost) <= (size, cost):
            return
        expr = _Expr(tree, cost, size, values, trap, uid_counter[0])
        uid_counter[0] += 1
        seen[sig] = expr
        by_size.setdefault(size, []).append(expr)

    def is_const_leaf(tree) -> bool:
        return tree[0] == "leaf" and tree[1].op == "i32.const"

    for ins, values in leaves:
        register(("leaf", ins), instr_cost(ins), values, no_trap, 1)

    def over_budget() -> bool:
        return time.perf_counter() - start > time_budget

    exhausted = True
    size = 2
    with np.errstate(over="ignore", invalid="ignore"):
        while size <= max_size:
            if target_sig in seen and size > 2:
                break
            # Unary extensions of size-1 expressions.
            for child in list(by_size.get(size - 1, [])):
                if is_const_leaf(child.tree):
                    continue
                for op in unary_ops:
                    evaluated[0] += 1
                    values = ((child.values == 0).astype(np.int32)
                              if op == "i32.eqz"
                              else apply_unary_vec(op, child.values))
                    register(("un", op, child.tree),
                             child.cost + op_cost[op],
                             values, child.trap, size)
            # select(a, b, cond) before binary combinations: the ternary
            # space is restricted (branches/cond size <= 3), so it is
            # comparatively cheap and often where the target lives.
            if use_select:
                for a_size in range(1, size - 2):
                    for b_size in range(1, size - 1 - a_size):
                        c_size = size - 1 - a_size - b_size
                        if c_size < 1 or max(a_size, b_size, c_size) > 3:
                            continue
                        for a in by_size.get(a_size, []):
                            for b in by_size.get(b_size, []):
                                if a.uid == b.uid:
                                    continue
                                for c in by_size.get(c_size, []):
                                    if is_const_leaf(c.tree):
                                        continue
                                    evaluated[0] += 1
                                    values = np.where(
                                        c.values != 0, a.values,
                                        b.values).astype(np.int32)
                                    trap = a.trap | b.trap | c.trap
                                    register(("sel", a.tree, b.tree, c.tree),
                                             a.cost + b.cost + c.cost + 2,
                                             values, trap, size)
                        if over_budget():
                            exhausted = False
                            break
                    if not exhausted:
                        break
            if target_sig in seen:
                # First hit at this size is length-optimal (all smaller
                # sizes were fully explored); skip the rest of the level.
                break
            # Binary combinations.  Extreme partitions (leaf op big-expr
            # and big-expr op leaf) come first: most idioms have that
            # shape, so the target is usually found early in the level.
            if exhausted:
                partitions = []
                for left_size in range(1, size - 1):
                    right_size = size - 1 - left_size
                    if right_size >= 1:
                        partitions.append((left_size, right_size))
                partitions.sort(key=lambda p: (min(p), p[0]))
                stop = False
                for left_size, right_size in partitions:
                    for left in by_size.get(left_size, []):
                        left_const = is_const_leaf(left.tree)
                        for right in by_size.get(right_size, []):
                            if left_const and is_const_leaf(right.tree):
                                continue
                            for op in binary_ops:
                                if op in COMMUTATIVE_OPS and left.uid > right.uid:
                                    continue
                                evaluated[0] += 1
                                if op in _TRAPPING:
                                    values, trap = apply_binary_vec(
                                        op, left.values, right.values)
                                    trap = trap | left.trap | right.trap
                                else:
                                    values = _FAST_BINARY[op](
                                        left.values, right.values)
                                    trap = (left.trap if right.trap is no_trap
                                            else right.trap
                                            if left.trap is no_trap
                                            else left.trap | right.trap)
                                register(("bin", op, left.tree, right.tree),
                                         left.cost + right.cost + op_cost[op],
                                         values, trap, size)
                            if evaluated[0] & 4095 == 0 and (
                                    target_sig in seen or over_budget()):
                                stop = True
                                break
                        if stop:
                            break
                    if stop:
                        break
                if stop and target_sig not in seen:
                    exhausted = False
            if not exhausted:
                break
            size += 1

    found = seen.get(target_sig)
    result_program = None
    if found is not None:
        scratch = list(range(program.n_params, program.n_locals))
        instrs = _tree_to_instrs(found.tree, scratch)
        candidate = program.with_instrs(instrs)
        if candidate.is_valid():
            result_program = candidate
    return SynthesisResult(
        program=result_program,
        candidates_evaluated=evaluated[0],
        expressions_kept=len(seen),
        exhausted=exhausted and found is None,
        seconds=time.perf_counter() - start,
    )
