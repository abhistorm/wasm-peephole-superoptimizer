"""Intermediate representation for a WebAssembly-like i32 stack machine.

The subset modelled here is deliberately small and precisely defined:

* Values are 32-bit integers with two's-complement wraparound.
* A program is a straight-line sequence of instructions (no control flow,
  no memory, no calls).  It receives ``n_params`` inputs in locals
  ``0 .. n_params-1``; locals ``n_params .. n_locals-1`` are scratch slots
  initialised to zero.  A valid program never underflows the operand stack
  and leaves exactly one value on the stack: its result.
* Instructions: ``i32.const``, ``local.get``, ``local.set``, ``local.tee``,
  ``drop``, ``select``, the unary ops ``i32.eqz/clz/ctz/popcnt`` and the
  binary arithmetic, bitwise, shift/rotate and comparison ops listed in
  :data:`BINARY_OPS`.  Division/remainder trap exactly as in WebAssembly
  (division by zero, and ``INT_MIN / -1`` for ``i32.div_s``).
"""

from __future__ import annotations

from dataclasses import dataclass

INT_MIN = -(2**31)
INT_MAX = 2**31 - 1
MASK32 = 0xFFFFFFFF

UNARY_OPS = ("i32.eqz", "i32.clz", "i32.ctz", "i32.popcnt")

BINARY_OPS = (
    "i32.add", "i32.sub", "i32.mul",
    "i32.div_s", "i32.div_u", "i32.rem_s", "i32.rem_u",
    "i32.and", "i32.or", "i32.xor",
    "i32.shl", "i32.shr_s", "i32.shr_u", "i32.rotl", "i32.rotr",
    "i32.eq", "i32.ne",
    "i32.lt_s", "i32.lt_u", "i32.gt_s", "i32.gt_u",
    "i32.le_s", "i32.le_u", "i32.ge_s", "i32.ge_u",
)

COMPARISON_OPS = tuple(op for op in BINARY_OPS if op.split(".")[1] in {
    "eq", "ne", "lt_s", "lt_u", "gt_s", "gt_u", "le_s", "le_u", "ge_s", "ge_u"})

COMMUTATIVE_OPS = frozenset({
    "i32.add", "i32.mul", "i32.and", "i32.or", "i32.xor", "i32.eq", "i32.ne"})

# (values popped, values pushed) for every instruction kind.
STACK_EFFECT = {
    "i32.const": (0, 1),
    "local.get": (0, 1),
    "local.set": (1, 0),
    "local.tee": (1, 1),
    "drop": (1, 0),
    "select": (3, 1),
}
STACK_EFFECT.update({op: (1, 1) for op in UNARY_OPS})
STACK_EFFECT.update({op: (2, 1) for op in BINARY_OPS})

ARG_OPS = frozenset({"i32.const", "local.get", "local.set", "local.tee"})


def to_i32(value: int) -> int:
    """Wrap an arbitrary integer into the signed i32 range."""
    value &= MASK32
    return value - 2**32 if value > INT_MAX else value


def to_u32(value: int) -> int:
    return value & MASK32


@dataclass(frozen=True)
class Instr:
    op: str
    arg: int | None = None

    def __post_init__(self) -> None:
        if self.op not in STACK_EFFECT:
            raise ValueError(f"unknown instruction: {self.op!r}")
        if self.op in ARG_OPS and self.arg is None:
            raise ValueError(f"{self.op} requires an argument")
        if self.op not in ARG_OPS and self.arg is not None:
            raise ValueError(f"{self.op} takes no argument")
        if self.op == "i32.const":
            object.__setattr__(self, "arg", to_i32(int(self.arg)))

    def __str__(self) -> str:
        return f"{self.op} {self.arg}" if self.arg is not None else self.op


def const(value: int) -> Instr:
    return Instr("i32.const", value)


def get(index: int) -> Instr:
    return Instr("local.get", index)


@dataclass(frozen=True)
class Program:
    """A straight-line program over ``n_locals`` locals (first ``n_params``
    are inputs)."""

    instrs: tuple[Instr, ...]
    n_params: int
    n_locals: int
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "instrs", tuple(self.instrs))
        if not (0 <= self.n_params <= self.n_locals):
            raise ValueError("need 0 <= n_params <= n_locals")

    def __len__(self) -> int:
        return len(self.instrs)

    def constants(self) -> list[int]:
        return [i.arg for i in self.instrs if i.op == "i32.const"]

    def ops_used(self) -> set[str]:
        return {i.op for i in self.instrs}

    def validate(self) -> None:
        """Raise ValueError unless the program is stack-valid."""
        depth = 0
        for pos, ins in enumerate(self.instrs):
            pops, pushes = STACK_EFFECT[ins.op]
            if depth < pops:
                raise ValueError(
                    f"stack underflow at instruction {pos} ({ins})")
            depth += pushes - pops
            if ins.op in ("local.get", "local.set", "local.tee"):
                if not (0 <= ins.arg < self.n_locals):
                    raise ValueError(
                        f"local index {ins.arg} out of range at {pos}")
        if depth != 1:
            raise ValueError(
                f"program leaves {depth} values on the stack, expected 1")

    def is_valid(self) -> bool:
        try:
            self.validate()
        except ValueError:
            return False
        return True

    def with_instrs(self, instrs) -> "Program":
        return Program(tuple(instrs), self.n_params, self.n_locals, self.name)

    def to_wat(self) -> str:
        return "\n".join(str(i) for i in self.instrs)
