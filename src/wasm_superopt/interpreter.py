"""Reference interpreter: executes a program on concrete i32 inputs."""

from __future__ import annotations

from .ir import BINARY_OPS, UNARY_OPS, Program, to_i32
from .semantics import Trap, apply_binary, apply_unary

__all__ = ["Trap", "run", "run_or_trap"]


def run(program: Program, inputs) -> int:
    """Run *program* with *inputs* in locals ``0..n_params-1``.

    Returns the single i32 result; raises :class:`Trap` on division traps
    and ``ValueError`` on a wrong number of inputs.
    """
    inputs = list(inputs)
    if len(inputs) != program.n_params:
        raise ValueError(
            f"expected {program.n_params} inputs, got {len(inputs)}")
    locals_ = [to_i32(v) for v in inputs] + [0] * (
        program.n_locals - program.n_params)
    stack: list[int] = []
    for ins in program.instrs:
        op = ins.op
        if op == "i32.const":
            stack.append(ins.arg)
        elif op == "local.get":
            stack.append(locals_[ins.arg])
        elif op == "local.set":
            locals_[ins.arg] = stack.pop()
        elif op == "local.tee":
            locals_[ins.arg] = stack[-1]
        elif op == "drop":
            stack.pop()
        elif op == "select":
            cond = stack.pop()
            val2 = stack.pop()
            val1 = stack.pop()
            stack.append(val1 if cond != 0 else val2)
        elif op in UNARY_OPS:
            stack.append(apply_unary(op, stack.pop()))
        elif op in BINARY_OPS:
            b = stack.pop()
            a = stack.pop()
            stack.append(apply_binary(op, a, b))
        else:  # pragma: no cover - IR validation prevents this
            raise ValueError(f"unknown op {op}")
    if len(stack) != 1:  # pragma: no cover - validate() prevents this
        raise ValueError("program did not leave exactly one value")
    return stack[0]


def run_or_trap(program: Program, inputs):
    """Like :func:`run` but returns the string ``"trap"`` instead of raising."""
    try:
        return run(program, inputs)
    except Trap:
        return "trap"
