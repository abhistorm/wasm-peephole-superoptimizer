import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wasm_superopt import check_equivalent, parse  # noqa: E402
from wasm_superopt.equivalence import generate_cases  # noqa: E402


class TestEquivalence(unittest.TestCase):
    def test_equivalent_pair_passes(self):
        a = parse("local.get 0\ni32.const 3\ni32.shl\nlocal.get 0\n"
                  "i32.const 1\ni32.shl\ni32.add", 1, 2)
        b = parse("local.get 0\ni32.const 10\ni32.mul", 1, 2)
        report = check_equivalent(a, b, n_random=500)
        self.assertTrue(report.equivalent)
        self.assertEqual(report.mismatches, 0)
        self.assertGreater(report.cases_checked, 250)  # after de-duplication

    def test_le_vs_lt_caught(self):
        # Differ only when a == b: the structured cases must include it.
        a = parse("local.get 0\nlocal.get 1\ni32.le_s", 2, 3)
        b = parse("local.get 0\nlocal.get 1\ni32.lt_s", 2, 3)
        report = check_equivalent(a, b, n_random=200)
        self.assertFalse(report.equivalent)
        self.assertIsNotNone(report.counterexample)

    def test_eq_vs_const_zero_caught(self):
        a = parse("local.get 0\nlocal.get 1\ni32.eq", 2, 3)
        b = parse("i32.const 0", 2, 3)
        self.assertFalse(check_equivalent(a, b, n_random=200).equivalent)

    def test_trap_mismatch_caught(self):
        # div_s traps on INT_MIN / -1 and on /0; shr_s never traps.
        a = parse("local.get 0\ni32.const 8\ni32.div_s", 1, 2)
        b = parse("local.get 0\ni32.const 3\ni32.shr_s", 1, 2)
        self.assertFalse(check_equivalent(a, b, n_random=500).equivalent)

    def test_both_trap_is_equivalent(self):
        a = parse("local.get 0\nlocal.get 1\ni32.div_s", 2, 3)
        b = parse("local.get 0\nlocal.get 1\ni32.div_s\ni32.const 0\ni32.add",
                  2, 3)
        self.assertTrue(check_equivalent(a, b, n_random=500).equivalent)

    def test_cases_include_equal_parameters(self):
        cases = generate_cases(2, n_random=10)
        self.assertIn((0, 0), cases)
        self.assertIn((255, 255), cases)

    def test_abstract_constant_proof(self):
        a = parse("i32.const 6\ni32.const 7\ni32.mul", 1, 2)
        b = parse("i32.const 42", 1, 2)
        report = check_equivalent(a, b)
        self.assertTrue(report.equivalent)
        self.assertTrue(report.proven_by_abstract)

    def test_param_count_mismatch_raises(self):
        a = parse("local.get 0", 1)
        b = parse("local.get 0", 2)
        with self.assertRaises(ValueError):
            check_equivalent(a, b)


if __name__ == "__main__":
    unittest.main()
