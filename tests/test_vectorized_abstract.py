import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from wasm_superopt import parse, run  # noqa: E402
from wasm_superopt.abstract import analyse  # noqa: E402
from wasm_superopt.interpreter import run_or_trap  # noqa: E402
from wasm_superopt.ir import BINARY_OPS, UNARY_OPS, Instr, Program  # noqa: E402
from wasm_superopt.vectorized import evaluate_program_vec  # noqa: E402


def random_program(rng: random.Random, n_params: int = 2) -> Program:
    """Random expression tree compiled to stack code."""
    instrs: list[Instr] = []

    def emit(depth: int) -> None:
        if depth == 0 or rng.random() < 0.3:
            if rng.random() < 0.6:
                instrs.append(Instr("local.get", rng.randrange(n_params)))
            else:
                instrs.append(Instr("i32.const",
                                    rng.choice([0, 1, -1, 2, 7, 31, 255,
                                                -1000])))
            return
        kind = rng.random()
        if kind < 0.2:
            emit(depth - 1)
            instrs.append(Instr(rng.choice(UNARY_OPS)))
        elif kind < 0.3:
            emit(depth - 1)
            emit(depth - 1)
            emit(depth - 1)
            instrs.append(Instr("select"))
        else:
            emit(depth - 1)
            emit(depth - 1)
            instrs.append(Instr(rng.choice(BINARY_OPS)))

    emit(4)
    return Program(tuple(instrs), n_params, n_params + 1)


class TestVectorized(unittest.TestCase):
    def test_matches_scalar_on_random_programs(self):
        rng = random.Random(2026)
        inputs = np.array(
            [[0, 0], [1, -1], [-2147483648, -1], [255, 8], [-7, 3],
             [123456, -789], [2147483647, 2], [-1, 0]], dtype=np.int32)
        for _ in range(60):
            program = random_program(rng)
            values, trap = evaluate_program_vec(program, inputs)
            for row, value, trapped in zip(inputs, values, trap):
                expected = run_or_trap(program, [int(x) for x in row])
                if expected == "trap":
                    self.assertTrue(bool(trapped))
                else:
                    self.assertFalse(bool(trapped))
                    self.assertEqual(int(value), expected)


class TestAbstract(unittest.TestCase):
    def test_mask_bounds_result(self):
        p = parse("local.get 0\ni32.const 255\ni32.and", 1, 2)
        result = analyse(p)
        self.assertEqual((result.lo, result.hi), (0, 255))

    def test_eqz_of_nonzero_constant(self):
        p = parse("i32.const 5\ni32.eqz", 0)
        self.assertEqual(analyse(p).constant, 0)

    def test_comparison_boolean_range(self):
        p = parse("local.get 0\nlocal.get 1\ni32.lt_s", 2, 3)
        result = analyse(p)
        self.assertEqual((result.lo, result.hi), (0, 1))

    def test_interval_add(self):
        p = parse("local.get 0\ni32.const 255\ni32.and\ni32.const 1\ni32.add",
                  1, 2)
        result = analyse(p)
        self.assertEqual((result.lo, result.hi), (1, 256))

    def test_known_bits_of_or(self):
        p = parse("local.get 0\ni32.const 8\ni32.or", 1, 2)
        result = analyse(p)
        self.assertTrue(result.known1 & 8)

    def test_soundness_on_random_programs(self):
        rng = random.Random(7)
        for _ in range(40):
            program = random_program(rng)
            abstract = analyse(program)
            for case in [(0, 0), (5, -3), (-100, 7), (255, 255)]:
                value = run_or_trap(program, list(case))
                if value != "trap":
                    self.assertLessEqual(abstract.lo, value)
                    self.assertLessEqual(value, abstract.hi)


if __name__ == "__main__":
    unittest.main()
