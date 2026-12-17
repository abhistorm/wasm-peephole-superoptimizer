"""Equivalence checking by exhaustive interesting values + random testing.

Two programs are considered equivalent when, on every checked input, they
either both trap or both return the same i32.  Checking combines:

* a structured cross-product of "interesting" values (0, ±1, ±2, powers of
  two and their neighbours, INT_MIN/INT_MAX, sign-boundary values, ...),
* seeded random inputs, mixing uniform i32 values with small magnitudes
  (where boundary behaviour concentrates).

This is testing, not formal proof: a passing check is strong evidence,
not a guarantee.  The README states this limitation explicitly.  As a
cheap first line of defence the abstract interpreter
(:mod:`wasm_superopt.abstract`) can sometimes *prove* both programs
constant and equal; that proof path is reported separately.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from .abstract import analyse
from .interpreter import run_or_trap
from .ir import INT_MAX, INT_MIN, Program

INTERESTING_VALUES = [
    0, 1, -1, 2, -2, 3, -3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33,
    63, 64, 127, 128, 255, 256, 1000, -1000, 65535, 65536,
    2**30, -(2**30), INT_MAX, INT_MIN, INT_MAX - 1, INT_MIN + 1,
    0x55555555 - 2**32, 0xAAAAAAAA - 2**32,
]

# Smaller cross-product set for multi-parameter programs.
_CROSS_VALUES = [0, 1, -1, 2, -2, 7, 8, 15, 16, 31, 255,
                 INT_MAX, INT_MIN, -1000]


@dataclass
class EquivalenceReport:
    equivalent: bool
    cases_checked: int
    mismatches: int
    counterexample: tuple | None = None
    proven_by_abstract: bool = False


def generate_cases(n_params: int, seed: int = 0,
                   n_random: int = 1500) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    cases: list[tuple[int, ...]] = []
    if n_params == 0:
        return [()]
    if n_params == 1:
        cases += [(v,) for v in INTERESTING_VALUES]
        cases += [(v,) for v in range(-64, 65)]
    elif n_params == 2:
        cases += list(itertools.product(_CROSS_VALUES, repeat=2))
    else:
        small = [0, 1, -1, 2, INT_MIN, INT_MAX]
        cases += list(itertools.product(small, repeat=n_params))
        # Pairwise-style structured cases: vary two params, fix the rest.
        for i in range(n_params):
            for j in range(n_params):
                if i == j:
                    continue
                for a in _CROSS_VALUES:
                    for b in _CROSS_VALUES[::3]:
                        row = [0] * n_params
                        row[i], row[j] = a, b
                        cases.append(tuple(row))
    for _ in range(n_random):
        row = []
        for _ in range(n_params):
            r = rng.random()
            if r < 0.4:
                row.append(rng.randint(-64, 64))
            elif r < 0.7:
                row.append(rng.choice(INTERESTING_VALUES))
            else:
                row.append(rng.randint(INT_MIN, INT_MAX))
        cases.append(tuple(row))
    # De-duplicate, preserving order.
    seen, unique = set(), []
    for case in cases:
        if case not in seen:
            seen.add(case)
            unique.append(case)
    return unique


def check_equivalent(a: Program, b: Program, seed: int = 0,
                     n_random: int = 1500) -> EquivalenceReport:
    if a.n_params != b.n_params:
        raise ValueError("programs take different numbers of inputs")
    # Abstract proof attempt: both provably the same constant.
    abs_a, abs_b = analyse(a), analyse(b)
    if (abs_a.is_constant and abs_b.is_constant
            and abs_a.constant == abs_b.constant):
        return EquivalenceReport(True, 0, 0, None, proven_by_abstract=True)

    cases = generate_cases(a.n_params, seed=seed, n_random=n_random)
    mismatches = 0
    counterexample = None
    for case in cases:
        ra, rb = run_or_trap(a, case), run_or_trap(b, case)
        if ra != rb:
            mismatches += 1
            if counterexample is None:
                counterexample = (case, ra, rb)
    return EquivalenceReport(mismatches == 0, len(cases), mismatches,
                             counterexample)
