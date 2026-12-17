"""Static cost model.

The optimiser primarily minimises instruction count; the weighted cost is
a tie-breaker that prefers cheap instructions (a shift over a multiply, a
multiply over a divide) and small constants (which encode in fewer LEB128
bytes in real WebAssembly).  Weights are rough relative latencies, not
cycle-accurate figures for any specific engine.
"""

from __future__ import annotations

from .ir import Instr, Program

_WEIGHTS = {
    "i32.div_s": 12, "i32.div_u": 12, "i32.rem_s": 12, "i32.rem_u": 12,
    "i32.mul": 3,
    "i32.clz": 2, "i32.ctz": 2, "i32.popcnt": 2,
    "i32.shl": 2, "i32.shr_s": 2, "i32.shr_u": 2,
    "i32.rotl": 2, "i32.rotr": 2,
    "select": 2,
}


def _leb128_signed_bytes(value: int) -> int:
    n = 1
    more = True
    v = value
    while more:
        byte = v & 0x7F
        v >>= 7  # arithmetic shift keeps the sign
        if (v == 0 and not (byte & 0x40)) or (v == -1 and (byte & 0x40)):
            more = False
        else:
            n += 1
    return n


def instr_cost(ins: Instr) -> int:
    if ins.op == "i32.const":
        return _leb128_signed_bytes(ins.arg)
    return _WEIGHTS.get(ins.op, 1)


def program_cost(program: Program) -> int:
    return sum(instr_cost(i) for i in program.instrs)


def objective(program: Program) -> tuple[int, int]:
    """Lexicographic objective: (instruction count, weighted cost)."""
    return (len(program), program_cost(program))
