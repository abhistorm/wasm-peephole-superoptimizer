"""Superoptimiser for a WebAssembly-like i32 stack-machine subset."""

from .equivalence import EquivalenceReport, check_equivalent
from .interpreter import Trap, run
from .ir import Instr, Program
from .optimizer import OptimizationResult, optimize
from .parser import parse
from .peephole import peephole_optimize

__all__ = [
    "EquivalenceReport", "Instr", "OptimizationResult", "Program", "Trap",
    "check_equivalent", "optimize", "parse", "peephole_optimize", "run",
]
