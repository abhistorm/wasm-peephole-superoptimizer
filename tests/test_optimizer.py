import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wasm_superopt import check_equivalent, optimize, parse, peephole_optimize  # noqa: E402
from wasm_superopt.benchmarks import BENCHMARKS  # noqa: E402
from wasm_superopt.cost import instr_cost, program_cost  # noqa: E402
from wasm_superopt.ir import Instr  # noqa: E402
from wasm_superopt.stochastic import stochastic_search  # noqa: E402
from wasm_superopt.synthesis import constant_pool, synthesize  # noqa: E402

BY_NAME = {b.name: b for b in BENCHMARKS}


class TestPeephole(unittest.TestCase):
    def test_identity_removed(self):
        p = parse("local.get 0\ni32.const 0\ni32.add\ni32.const 1\ni32.mul", 1)
        self.assertEqual(len(peephole_optimize(p)), 1)

    def test_constant_folding(self):
        p = parse("i32.const 6\ni32.const 7\ni32.mul", 0)
        out = peephole_optimize(p)
        self.assertEqual([str(i) for i in out.instrs], ["i32.const 42"])

    def test_strength_reduction_mul_pow2(self):
        p = parse("local.get 0\ni32.const 8\ni32.mul", 1)
        out = peephole_optimize(p)
        self.assertEqual([str(i) for i in out.instrs],
                         ["local.get 0", "i32.const 3", "i32.shl"])

    def test_strength_reduction_rem_pow2(self):
        p = parse("local.get 0\ni32.const 8\ni32.rem_u", 1)
        out = peephole_optimize(p)
        self.assertEqual(out.instrs[-1].op, "i32.and")

    def test_set_get_fused_to_tee(self):
        p = parse("local.get 0\nlocal.set 1\nlocal.get 1", 1, 2)
        out = peephole_optimize(p)
        self.assertEqual([str(i) for i in out.instrs],
                         ["local.get 0", "local.tee 1"])

    def test_peephole_preserves_semantics_on_benchmarks(self):
        for bench in BENCHMARKS[:10]:
            program = bench.program
            report = check_equivalent(program, peephole_optimize(program),
                                      n_random=300)
            self.assertTrue(report.equivalent, bench.name)


class TestSynthesis(unittest.TestCase):
    def test_constant_pool_derives_10_from_shifts(self):
        pool = constant_pool(BY_NAME["mul_by_10"].program)
        self.assertIn(10, pool)

    def test_constant_pool_derives_align_mask(self):
        pool = constant_pool(BY_NAME["align_up_16"].program)
        self.assertIn(-16, pool)
        self.assertIn(15, pool)

    def test_synthesize_rotl_idiom(self):
        program = BY_NAME["rotl8_idiom"].program
        result = synthesize(program, max_size=5, time_budget=5.0)
        self.assertIsNotNone(result.program)
        self.assertEqual(len(result.program), 3)
        self.assertTrue(check_equivalent(program, result.program,
                                         n_random=500).equivalent)

    def test_synthesize_double_not_to_identity(self):
        program = BY_NAME["double_not"].program
        result = synthesize(program, max_size=5, time_budget=5.0)
        self.assertEqual(len(result.program), 1)


class TestOptimizer(unittest.TestCase):
    def test_mul_by_10_shortened_and_equivalent(self):
        program = BY_NAME["mul_by_10"].program
        result = optimize(program, stochastic_iterations=0)
        self.assertLess(len(result.optimized), len(program))
        self.assertTrue(result.verification.equivalent)
        self.assertEqual(result.verification.mismatches, 0)

    def test_never_returns_longer_or_non_equivalent(self):
        for name in ("mul_by_7", "xor_cancel", "lowbit", "gray_code",
                     "le_via_eqz_lt", "popcnt_byte"):
            program = BY_NAME[name].program
            result = optimize(program, synthesis_budget=1.5,
                              stochastic_iterations=300, verify_random=400)
            self.assertLessEqual(len(result.optimized), len(program), name)
            self.assertTrue(result.verification.equivalent, name)

    def test_stochastic_search_seeded_and_valid(self):
        program = BY_NAME["double_not"].program
        seed = peephole_optimize(program)
        first = stochastic_search(program, seed, iterations=400, seed=5)
        second = stochastic_search(program, seed, iterations=400, seed=5)
        self.assertIsNotNone(first.program)
        self.assertEqual(first.program.instrs, second.program.instrs)
        self.assertTrue(check_equivalent(program, first.program,
                                         n_random=400).equivalent)

    def test_cost_model_prefers_shift_over_mul_over_div(self):
        self.assertLess(instr_cost(Instr("i32.shl")),
                        instr_cost(Instr("i32.mul")))
        self.assertLess(instr_cost(Instr("i32.mul")),
                        instr_cost(Instr("i32.div_s")))
        small = parse("i32.const 10", 0)
        big = parse("i32.const 100000", 0)
        self.assertLess(program_cost(small), program_cost(big))


if __name__ == "__main__":
    unittest.main()
