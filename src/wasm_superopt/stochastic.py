"""STOKE-style stochastic local search over instruction sequences.

Starting from a seed program (usually the peephole result), random
mutations — replace an opcode with a same-arity opcode, change a
constant, change a local index, delete or insert an instruction, swap
adjacent instructions — are accepted when they do not worsen a score of
``1000 * signature_mismatches + 10 * length + weighted_cost``.  Only
stack-valid mutants are considered.  The search is seeded and therefore
reproducible; anything it returns is re-verified with the full
equivalence checker by the optimiser before acceptance.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np

from .cost import program_cost
from .ir import BINARY_OPS, UNARY_OPS, Instr, Program
from .synthesis import constant_pool, signature_inputs
from .vectorized import evaluate_program_vec


@dataclass
class StochasticResult:
    program: Program | None
    iterations: int = 0
    seconds: float = 0.0


def _mismatches(program: Program, inputs: np.ndarray,
                target_values: np.ndarray, target_trap: np.ndarray) -> int:
    values, trap = evaluate_program_vec(program, inputs)
    return int(np.sum((values != target_values) | (trap != target_trap)))


def _score(program: Program, mismatches: int) -> float:
    return 1000.0 * mismatches + 10.0 * len(program) + program_cost(program)


def stochastic_search(program: Program, seed_program: Program,
                      iterations: int = 1500, seed: int = 99,
                      time_budget: float = 2.0) -> StochasticResult:
    """Try to beat *seed_program*'s length while matching *program*."""
    start = time.perf_counter()
    rng = random.Random(seed)
    inputs = signature_inputs(program.n_params, seed=1234)
    target_values, target_trap = evaluate_program_vec(program, inputs)
    pool = constant_pool(program)

    current = seed_program
    current_mm = _mismatches(current, inputs, target_values, target_trap)
    current_score = _score(current, current_mm)
    best = current if current_mm == 0 else None

    def random_instr() -> Instr:
        kind = rng.random()
        if kind < 0.3:
            return Instr("i32.const", rng.choice(pool))
        if kind < 0.55:
            return Instr("local.get", rng.randrange(program.n_locals))
        if kind < 0.75:
            return Instr(rng.choice(BINARY_OPS))
        if kind < 0.9:
            return Instr(rng.choice(UNARY_OPS))
        return Instr("drop")

    done = 0
    for _ in range(iterations):
        if time.perf_counter() - start > time_budget:
            break
        done += 1
        instrs = list(current.instrs)
        if not instrs:
            break
        move = rng.random()
        idx = rng.randrange(len(instrs))
        if move < 0.35:  # replace opcode, same stack arity
            ins = instrs[idx]
            if ins.op in BINARY_OPS:
                instrs[idx] = Instr(rng.choice(BINARY_OPS))
            elif ins.op in UNARY_OPS:
                instrs[idx] = Instr(rng.choice(UNARY_OPS))
            elif ins.op == "i32.const":
                instrs[idx] = Instr("i32.const", rng.choice(pool))
            elif ins.op in ("local.get", "local.set", "local.tee"):
                instrs[idx] = Instr(ins.op, rng.randrange(program.n_locals))
            else:
                continue
        elif move < 0.55:  # delete
            if len(instrs) <= 1:
                continue
            del instrs[idx]
        elif move < 0.75:  # insert
            instrs.insert(idx, random_instr())
        elif move < 0.9:  # change a constant / local somewhere
            spots = [i for i, x in enumerate(instrs)
                     if x.op in ("i32.const", "local.get",
                                 "local.set", "local.tee")]
            if not spots:
                continue
            i = rng.choice(spots)
            if instrs[i].op == "i32.const":
                instrs[i] = Instr("i32.const", rng.choice(pool))
            else:
                instrs[i] = Instr(instrs[i].op,
                                  rng.randrange(program.n_locals))
        else:  # swap adjacent
            if idx + 1 >= len(instrs):
                continue
            instrs[idx], instrs[idx + 1] = instrs[idx + 1], instrs[idx]

        candidate = program.with_instrs(instrs)
        if not candidate.is_valid():
            continue
        mm = _mismatches(candidate, inputs, target_values, target_trap)
        score = _score(candidate, mm)
        # Hill-climb with sideways moves; rare uphill step to escape.
        if score <= current_score or rng.random() < 0.002:
            current, current_mm, current_score = candidate, mm, score
            if mm == 0 and (best is None
                            or (len(candidate), program_cost(candidate))
                            < (len(best), program_cost(best))):
                best = candidate
        # Restart from the best known equivalent program occasionally.
        if done % 400 == 0 and best is not None:
            current = best
            current_mm = 0
            current_score = _score(current, 0)

    return StochasticResult(program=best, iterations=done,
                            seconds=time.perf_counter() - start)
