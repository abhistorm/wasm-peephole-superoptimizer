import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from wasm_superopt import Trap, parse, run  # noqa: E402
from wasm_superopt.ir import INT_MAX, INT_MIN  # noqa: E402


def prog(source, n_params=1, n_locals=None):
    return parse(source, n_params, n_locals)


class TestInterpreter(unittest.TestCase):
    def test_add_wraparound(self):
        p = prog("local.get 0\ni32.const 1\ni32.add")
        self.assertEqual(run(p, [INT_MAX]), INT_MIN)

    def test_mul_wraparound(self):
        p = prog("local.get 0\ni32.const 2\ni32.mul")
        self.assertEqual(run(p, [2**30]), INT_MIN)

    def test_sub_wraparound(self):
        p = prog("local.get 0\ni32.const 1\ni32.sub")
        self.assertEqual(run(p, [INT_MIN]), INT_MAX)

    def test_shift_count_masked(self):
        p = prog("local.get 0\ni32.const 33\ni32.shl")
        self.assertEqual(run(p, [1]), 2)  # 33 & 31 == 1

    def test_shr_s_sign_extends(self):
        p = prog("local.get 0\ni32.const 31\ni32.shr_s")
        self.assertEqual(run(p, [-8]), -1)
        self.assertEqual(run(p, [8]), 0)

    def test_shr_u_zero_fills(self):
        p = prog("local.get 0\ni32.const 1\ni32.shr_u")
        self.assertEqual(run(p, [INT_MIN]), 2**30)

    def test_rotl_rotr(self):
        p = prog("local.get 0\ni32.const 8\ni32.rotl")
        self.assertEqual(run(p, [0x12345678]), 0x34567812)
        q = prog("local.get 0\ni32.const 8\ni32.rotr")
        self.assertEqual(run(q, [0x12345678]), 0x78123456)

    def test_rotate_by_zero_and_32(self):
        for count in (0, 32):
            p = prog(f"local.get 0\ni32.const {count}\ni32.rotl")
            self.assertEqual(run(p, [-12345]), -12345)

    def test_div_s_truncates_toward_zero(self):
        p = prog("local.get 0\ni32.const -2\ni32.div_s")
        self.assertEqual(run(p, [7]), -3)
        self.assertEqual(run(p, [-7]), 3)

    def test_div_by_zero_traps(self):
        for op in ("i32.div_s", "i32.div_u", "i32.rem_s", "i32.rem_u"):
            p = prog(f"local.get 0\ni32.const 0\n{op}")
            with self.assertRaises(Trap):
                run(p, [5])

    def test_div_s_overflow_traps_but_rem_is_zero(self):
        p = prog("local.get 0\ni32.const -1\ni32.div_s")
        with self.assertRaises(Trap):
            run(p, [INT_MIN])
        q = prog("local.get 0\ni32.const -1\ni32.rem_s")
        self.assertEqual(run(q, [INT_MIN]), 0)

    def test_rem_s_sign_of_dividend(self):
        p = prog("local.get 0\ni32.const 3\ni32.rem_s")
        self.assertEqual(run(p, [-7]), -1)
        self.assertEqual(run(p, [7]), 1)

    def test_div_u_large(self):
        p = prog("local.get 0\ni32.const 2\ni32.div_u")
        self.assertEqual(run(p, [-1]), 2**31 - 1)

    def test_eqz_clz_ctz_popcnt(self):
        self.assertEqual(run(prog("local.get 0\ni32.eqz"), [0]), 1)
        self.assertEqual(run(prog("local.get 0\ni32.eqz"), [9]), 0)
        self.assertEqual(run(prog("local.get 0\ni32.clz"), [0]), 32)
        self.assertEqual(run(prog("local.get 0\ni32.clz"), [1]), 31)
        self.assertEqual(run(prog("local.get 0\ni32.ctz"), [0]), 32)
        self.assertEqual(run(prog("local.get 0\ni32.ctz"), [8]), 3)
        self.assertEqual(run(prog("local.get 0\ni32.popcnt"), [-1]), 32)
        self.assertEqual(run(prog("local.get 0\ni32.popcnt"), [0b1011]), 3)

    def test_select_operand_order(self):
        # select(val1, val2, cond): cond != 0 picks val1.
        p = prog("i32.const 10\ni32.const 20\nlocal.get 0\nselect")
        self.assertEqual(run(p, [1]), 10)
        self.assertEqual(run(p, [0]), 20)
        self.assertEqual(run(p, [-3]), 10)

    def test_local_set_tee_and_scratch_zero(self):
        p = prog("local.get 1", 1, 2)  # scratch local starts at 0
        self.assertEqual(run(p, [42]), 0)
        q = prog("local.get 0\ni32.const 1\ni32.add\nlocal.tee 1\n"
                 "local.get 1\ni32.add", 1, 2)
        self.assertEqual(run(q, [10]), 22)
        r = prog("local.get 0\nlocal.set 1\nlocal.get 1", 1, 2)
        self.assertEqual(run(r, [7]), 7)

    def test_signed_vs_unsigned_compare(self):
        p = prog("local.get 0\ni32.const 1\ni32.lt_s")
        q = prog("local.get 0\ni32.const 1\ni32.lt_u")
        self.assertEqual(run(p, [-1]), 1)
        self.assertEqual(run(q, [-1]), 0)

    def test_wrong_input_count(self):
        with self.assertRaises(ValueError):
            run(prog("local.get 0"), [1, 2])

    def test_const_wraps_to_i32(self):
        p = prog("i32.const 4294967295", 0)
        self.assertEqual(run(p, []), -1)


if __name__ == "__main__":
    unittest.main()
