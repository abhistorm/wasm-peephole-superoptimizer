import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wasm_superopt import parse, run  # noqa: E402
from wasm_superopt.benchmarks import BENCHMARKS  # noqa: E402
from wasm_superopt.parser import ParseError  # noqa: E402


class TestParser(unittest.TestCase):
    def test_flat_form(self):
        p = parse("local.get 0\ni32.const 10\ni32.mul", 1)
        self.assertEqual(run(p, [4]), 40)

    def test_folded_form(self):
        p = parse("(i32.mul (local.get 0) (i32.const 10))", 1)
        self.assertEqual(run(p, [4]), 40)

    def test_folded_select(self):
        p = parse("(select (local.get 0) (i32.const 0) "
                  "(i32.lt_s (i32.const 0) (local.get 0)))", 1)
        self.assertEqual(run(p, [5]), 5)
        self.assertEqual(run(p, [-5]), 0)

    def test_comments_and_blank_lines(self):
        p = parse(";; double it\nlocal.get 0\n\nlocal.get 0 ;; again\n"
                  "i32.add", 1)
        self.assertEqual(run(p, [21]), 42)

    def test_hex_and_underscored_constants(self):
        p = parse("i32.const 0xff\ni32.const 1_000\ni32.add", 0)
        self.assertEqual(run(p, []), 1255)

    def test_round_trip_all_benchmarks(self):
        for bench in BENCHMARKS:
            program = bench.program
            again = parse(program.to_wat(), program.n_params,
                          program.n_locals)
            self.assertEqual(program.instrs, again.instrs, bench.name)

    def test_unknown_instruction_rejected(self):
        with self.assertRaises(ParseError):
            parse("local.get 0\ni32.frobnicate", 1)

    def test_stack_underflow_rejected(self):
        with self.assertRaises(ValueError):
            parse("i32.add", 1)

    def test_leftover_stack_rejected(self):
        with self.assertRaises(ValueError):
            parse("local.get 0\nlocal.get 0", 1)

    def test_local_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            parse("local.get 3", 1)

    def test_unbalanced_paren_rejected(self):
        with self.assertRaises(ParseError):
            parse("(i32.add (local.get 0) (i32.const 1)", 1)


if __name__ == "__main__":
    unittest.main()
