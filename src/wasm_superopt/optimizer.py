"""Optimiser pipeline: peephole baseline -> enumerative synthesis ->
stochastic search, with every accepted candidate verified by the full
equivalence checker.  The optimiser never returns a program that is
longer than the input or that failed verification."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .cost import objective, program_cost
from .equivalence import EquivalenceReport, check_equivalent
from .ir import Program
from .peephole import peephole_optimize
from .stochastic import stochastic_search
from .synthesis import synthesize


@dataclass
class OptimizationResult:
    original: Program
    baseline: Program
    optimized: Program
    method: str  # which stage produced the winner
    verification: EquivalenceReport
    search_seconds: float = 0.0
    candidates_evaluated: int = 0
    stochastic_iterations: int = 0
    synthesis_exhausted: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def shortened(self) -> bool:
        return len(self.optimized) < len(self.original)

    @property
    def beats_baseline(self) -> bool:
        return objective(self.optimized) < objective(self.baseline)


def optimize(program: Program, seed: int = 7,
             synthesis_budget: float = 3.5,
             stochastic_iterations: int = 1500,
             verify_random: int = 1500) -> OptimizationResult:
    start = time.perf_counter()
    program.validate()
    baseline = peephole_optimize(program)
    best, method = baseline, "peephole"
    notes: list[str] = []
    candidates = 0
    exhausted = False

    # Enumerative synthesis: look for something strictly shorter than the
    # current best (allowing equal tree size when sharing might shrink it
    # and the best is already small).
    max_size = len(best) - 1
    if len(best) <= 7:
        max_size = len(best)
    max_size = min(max_size, 7)
    if max_size >= 1:
        # Counterexample-guided loop: if a synthesised candidate matches
        # the signature inputs but fails full verification, add the
        # counterexample to the signature set and search again.
        extra_inputs: list[tuple] = []
        for _round in range(3):
            synth = synthesize(program, max_size=max_size,
                               time_budget=synthesis_budget,
                               extra_inputs=extra_inputs or None)
            candidates += synth.candidates_evaluated
            exhausted = synth.exhausted
            if synth.program is None:
                if not synth.exhausted:
                    notes.append("synthesis hit its time budget before "
                                 "exhausting expressions up to size "
                                 f"{max_size}")
                break
            candidate = peephole_optimize(synth.program)
            if objective(candidate) >= objective(best):
                break
            report = check_equivalent(program, candidate, seed=seed,
                                      n_random=verify_random)
            if report.equivalent:
                best, method = candidate, "enumerative synthesis"
                break
            notes.append("synthesis candidate failed verification on "
                         f"{report.mismatches} cases; counterexample "
                         "added to signature set and search repeated")
            if report.counterexample is None:
                break
            extra_inputs.append(report.counterexample[0])

    # Stochastic search when synthesis did not already reach a tiny size.
    iterations_done = 0
    if len(best) > 3 and stochastic_iterations > 0:
        stoch = stochastic_search(program, best,
                                  iterations=stochastic_iterations,
                                  seed=seed)
        iterations_done = stoch.iterations
        if stoch.program is not None and objective(stoch.program) < objective(best):
            report = check_equivalent(program, stoch.program, seed=seed + 1,
                                      n_random=verify_random)
            if report.equivalent:
                best, method = stoch.program, "stochastic search"
            else:
                notes.append("stochastic candidate failed verification; "
                             "rejected")

    if objective(best) > objective(program):  # safety net, should not happen
        best, method = program, "original (no improvement found)"
    if best is baseline and len(best) == len(program):
        method = "none (already minimal for this search)"

    verification = check_equivalent(program, best, seed=seed + 2,
                                    n_random=verify_random)
    if not verification.equivalent:  # pragma: no cover - defensive
        best, method = program, "original (verification failed)"
        verification = check_equivalent(program, best, seed=seed + 2,
                                        n_random=verify_random)

    return OptimizationResult(
        original=program, baseline=baseline, optimized=best, method=method,
        verification=verification,
        search_seconds=time.perf_counter() - start,
        candidates_evaluated=candidates,
        stochastic_iterations=iterations_done,
        synthesis_exhausted=exhausted,
        notes=notes,
    )
