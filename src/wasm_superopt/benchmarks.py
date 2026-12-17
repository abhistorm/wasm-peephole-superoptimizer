"""Benchmark suite: realistic i32 kernels written the way an unoptimising
compiler (or a careful human expanding identities by hand) might emit
them — shift/add expansions of multiplication, branchless idioms with the
sign mask recomputed, comparisons routed through ``i32.eqz``, redundant
identity operations, manual division correction, and so on.

Each benchmark declares its parameter count; most also get one scratch
local so the optimiser may share subexpressions through ``local.tee``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import Program
from .parser import parse


@dataclass(frozen=True)
class Benchmark:
    name: str
    description: str
    n_params: int
    source: str
    scratch: int = 1

    @property
    def program(self) -> Program:
        return parse(self.source, self.n_params,
                     self.n_params + self.scratch, name=self.name)


BENCHMARKS: list[Benchmark] = [
    Benchmark("mul_by_10", "x * 10 expanded as (x << 3) + (x << 1)", 1, """
        local.get 0
        i32.const 3
        i32.shl
        local.get 0
        i32.const 1
        i32.shl
        i32.add
        i32.const 0
        i32.add
    """),
    Benchmark("mul_by_7", "x * 7 expanded as (x << 3) - x", 1, """
        local.get 0
        i32.const 3
        i32.shl
        local.get 0
        i32.sub
        i32.const 1
        i32.mul
    """),
    Benchmark("mul_by_100", "x * 100 as (x * 10) * 10 with identity ops", 1, """
        local.get 0
        i32.const 10
        i32.mul
        i32.const 10
        i32.mul
        i32.const 0
        i32.add
        i32.const -1
        i32.and
    """),
    Benchmark("mul_3_plus_mul_5", "x*3 + x*5, distributivity not applied", 1, """
        local.get 0
        i32.const 3
        i32.mul
        local.get 0
        i32.const 5
        i32.mul
        i32.add
        i32.const 0
        i32.or
    """),
    Benchmark("double_not", "bitwise NOT applied twice: ~(~x)", 1, """
        local.get 0
        i32.const -1
        i32.xor
        i32.const -1
        i32.xor
        i32.const 0
        i32.or
    """),
    Benchmark("xor_cancel", "(a ^ b) ^ b", 2, """
        local.get 0
        local.get 1
        i32.xor
        local.get 1
        i32.xor
        i32.const 0
        i32.add
    """),
    Benchmark("add_sub_cancel", "(a + b) - b", 2, """
        local.get 0
        local.get 1
        i32.add
        local.get 1
        i32.sub
        i32.const 1
        i32.mul
    """),
    Benchmark("rotl8_idiom", "rotate-left-by-8 written as shift/or", 1, """
        local.get 0
        i32.const 8
        i32.shl
        local.get 0
        i32.const 24
        i32.shr_u
        i32.or
        i32.const 0
        i32.or
    """),
    Benchmark("swap_halves_idiom", "rotate-left-by-16 written as shift/or", 1, """
        local.get 0
        i32.const 16
        i32.shl
        local.get 0
        i32.const 16
        i32.shr_u
        i32.or
        i32.const -1
        i32.and
    """),
    Benchmark("abs_branchless", "branchless abs with sign mask recomputed", 1, """
        local.get 0
        local.get 0
        i32.const 31
        i32.shr_s
        i32.xor
        local.get 0
        i32.const 31
        i32.shr_s
        i32.sub
        i32.const 1
        i32.mul
    """),
    Benchmark("min_select", "min(a, b) via select with eqz-routed comparison", 2, """
        local.get 0
        local.get 1
        local.get 1
        local.get 0
        i32.le_s
        i32.eqz
        select
    """),
    Benchmark("max_select", "max(a, b) via select with eqz-routed comparison", 2, """
        local.get 0
        local.get 1
        local.get 1
        local.get 0
        i32.ge_s
        i32.eqz
        select
    """),
    Benchmark("clamp_0_255", "clamp(x, 0, 255) as nested select, eqz comparisons", 1, """
        local.get 0
        i32.const 0
        i32.const 0
        local.get 0
        i32.ge_s
        i32.eqz
        select
        i32.const 255
        local.get 0
        i32.const 0
        i32.const 0
        local.get 0
        i32.ge_s
        i32.eqz
        select
        i32.const 255
        i32.ge_s
        i32.eqz
        select
    """),
    Benchmark("signum", "sign(x) as (0 < x) - (x < 0), eqz-routed", 1, """
        i32.const 0
        local.get 0
        i32.ge_s
        i32.eqz
        local.get 0
        i32.const 0
        i32.ge_s
        i32.eqz
        i32.sub
        i32.const 0
        i32.add
    """),
    Benchmark("is_power_of_two_or_zero", "(x & (x - 1)) == 0 expanded", 1, """
        local.get 0
        local.get 0
        i32.const -1
        i32.add
        i32.and
        i32.eqz
        i32.const 1
        i32.mul
    """),
    Benchmark("gray_code", "x ^ (x >> 1) with identity ops", 1, """
        local.get 0
        local.get 0
        i32.const 1
        i32.shr_u
        i32.xor
        i32.const 0
        i32.or
        i32.const 1
        i32.mul
    """),
    Benchmark("align_up_16", "align up to 16 via add/shift/shift", 1, """
        local.get 0
        i32.const 8
        i32.add
        i32.const 7
        i32.add
        i32.const 4
        i32.shr_s
        i32.const 4
        i32.shl
    """),
    Benchmark("lowbit", "lowest set bit x & -x, negation expanded", 1, """
        local.get 0
        local.get 0
        i32.const -1
        i32.xor
        i32.const 1
        i32.add
        i32.and
    """),
    Benchmark("div8_signed_manual", "signed x/8 via bias-and-shift correction", 1, """
        local.get 0
        local.get 0
        i32.const 31
        i32.shr_s
        i32.const 7
        i32.and
        i32.add
        i32.const 3
        i32.shr_s
        i32.const 0
        i32.add
    """),
    Benchmark("le_via_eqz_lt", "a <= b written as !(b < a)", 2, """
        local.get 1
        local.get 0
        i32.lt_s
        i32.eqz
        i32.const 1
        i32.mul
    """),
    Benchmark("eq_via_sub_eqz", "a == b written as (a - b) == 0", 2, """
        local.get 0
        local.get 1
        i32.sub
        i32.eqz
        i32.const 0
        i32.or
    """),
    Benchmark("max_with_zero", "max(x, 0) via select, eqz comparison", 1, """
        local.get 0
        i32.const 0
        i32.const 0
        local.get 0
        i32.ge_s
        i32.eqz
        select
    """),
    Benchmark("popcnt_byte", "popcount of low byte, mask applied twice", 1, """
        local.get 0
        i32.const 255
        i32.and
        i32.const 255
        i32.and
        i32.popcnt
        i32.const 0
        i32.add
    """),
    Benchmark("byte_extract", "second byte via div_u by 256 and mask", 1, """
        local.get 0
        i32.const 256
        i32.div_u
        i32.const 255
        i32.and
        i32.const 0
        i32.add
    """),
    Benchmark("double_sum", "(a + b) + (a + b) with recomputation", 2, """
        local.get 0
        local.get 1
        i32.add
        local.get 0
        local.get 1
        i32.add
        i32.add
    """),
    Benchmark("distributive_mul", "a*7 + b*7, distributivity not applied", 2, """
        local.get 0
        i32.const 7
        i32.mul
        local.get 1
        i32.const 7
        i32.mul
        i32.add
        i32.const 0
        i32.add
    """),
    Benchmark("square_plus_self", "x*x + x, factorisation not applied", 1, """
        local.get 0
        local.get 0
        i32.mul
        local.get 0
        i32.add
        i32.const 0
        i32.add
    """),
    Benchmark("rem8_unsigned", "x rem_u 8 with identity ops (cost win only)", 1, """
        local.get 0
        i32.const 8
        i32.rem_u
        i32.const 0
        i32.add
    """),
]
