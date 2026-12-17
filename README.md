# wasm-peephole-superoptimizer

A superoptimiser for a precisely defined subset of WebAssembly's i32
stack machine. Given a straight-line instruction sequence, it searches
for a **shorter equivalent sequence** using enumerative (bottom-up)
synthesis with observational-equivalence pruning, a STOKE-style
stochastic local search, and a naive peephole-rules baseline for
comparison. Every accepted result is re-verified against the original on
thousands of structured and random inputs, including trap behaviour.

On the 28-kernel benchmark suite it shortens **28/28** programs, beats
the peephole baseline on **22/28**, and reduces the total instruction
count from **234 to 129** (mean reduction 3.75 instructions, 46.4% per
benchmark), with **0 mismatches in 25,792 verification cases**.

## The instruction subset

Values are 32-bit integers with two's-complement wraparound. A program
is a straight-line sequence (no control flow, memory or calls) taking
inputs in locals `0..n_params-1`, with any further locals as zeroed
scratch, never underflowing the operand stack and leaving exactly one
value as its result.

| Category | Instructions |
|---|---|
| Stack / locals | `i32.const`, `local.get`, `local.set`, `local.tee`, `drop`, `select` |
| Unary | `i32.eqz`, `i32.clz`, `i32.ctz`, `i32.popcnt` |
| Arithmetic | `i32.add`, `i32.sub`, `i32.mul`, `i32.div_s`, `i32.div_u`, `i32.rem_s`, `i32.rem_u` |
| Bitwise / shifts | `i32.and`, `i32.or`, `i32.xor`, `i32.shl`, `i32.shr_s`, `i32.shr_u`, `i32.rotl`, `i32.rotr` |
| Comparisons | `i32.eq`, `i32.ne`, `i32.lt_s`, `i32.lt_u`, `i32.gt_s`, `i32.gt_u`, `i32.le_s`, `i32.le_u`, `i32.ge_s`, `i32.ge_u` |

Semantics match WebAssembly exactly: shift/rotate counts are masked
with 31, division truncates toward zero, and `div`/`rem` trap on a zero
divisor (plus `INT_MIN / -1` for `i32.div_s`; `i32.rem_s` of the same
operands is 0). Two programs are equivalent only if they trap on exactly
the same inputs and otherwise agree.

Input syntax is WAT-like, flat or folded, with `;;` comments:

```wat
(i32.mul (local.get 0) (i32.const 10))
```

## Method

1. **Peephole baseline** (`peephole.py`) — constant folding, identity
   removal, strength reduction (multiply/divide/remainder by powers of
   two), `local.set`/`local.get` fusion into `local.tee`, applied to a
   fixed point. Deliberately naive: no reassociation, no cancellation,
   no idiom recognition.
2. **Enumerative synthesis** (`synthesis.py`) — expressions are built by
   increasing size from the input locals, a constant pool and the
   operators. The constant pool is derived from the original program:
   its own constants, pairwise sums/differences/products, powers of two
   and align-down masks suggested by shift amounts (`(x<<3)+(x<<1)`
   suggests the constant 10; aligning to 16 suggests `-16`), `log2` of
   power-of-two constants, plus small fixed constants. Each expression
   is evaluated on a 36-row signature input set with a NumPy-vectorised
   engine; only the cheapest expression per distinct signature (output
   vector + trap mask) is kept. The first size at which the target
   signature appears is length-optimal over the component set. Repeated
   subtrees are then shared through a scratch local with
   `local.tee`/`local.get` when that saves instructions.
3. **Stochastic search** (`stochastic.py`) — seeded hill-climbing over
   instruction sequences (replace opcode/constant/local, insert, delete,
   swap), scored by signature mismatches, length and weighted cost.
4. **Verification** (`equivalence.py`) — structured cross-products of
   interesting values (0, ±1, powers of two and neighbours,
   `INT_MIN`/`INT_MAX`, ...) plus seeded random inputs, comparing results
   *and* traps through the scalar reference interpreter. If a synthesised
   candidate matches the signature set but fails verification, the
   counterexample is added to the signature set and synthesis repeats
   (a small counterexample-guided loop). An interval + known-bits
   abstract interpreter (`abstract.py`) additionally proves equivalence
   when both programs are provably the same constant.

The objective is lexicographic: instruction count first, then a weighted
cost (divide ≫ multiply > shift > add; constants cost their signed
LEB128 byte length).

A signature-design lesson baked into the code: random signature inputs
almost never have `a == b`, so `a <= b` and `a < b` look identical and
`a == b` looks like constant 0. The signature set therefore starts with
structured rows (all parameters equal, differing by one, boundary
values) — and the verification stage caught exactly this failure during
development before the structured rows were added.

## Results

From `results/results.json` (regenerate with
`python3 scripts/run_experiment.py`; search is seeded but synthesis is
time-budgeted, so borderline rows can differ slightly on other
machines). Verification: 25,792 cases checked across the suite, 0
mismatches. Total candidates evaluated during synthesis: 1,883,476;
total search time 22.57 s.

| Benchmark | Original | Peephole | Superoptimised | Method | Search (s) |
|---|---:|---:|---:|---|---:|
| mul_by_10 | 9 | 7 | 3 | enumerative synthesis | 0.02 |
| mul_by_7 | 7 | 5 | 3 | enumerative synthesis | 0.05 |
| mul_by_100 | 9 | 5 | 3 | enumerative synthesis | 0.03 |
| mul_3_plus_mul_5 | 9 | 7 | 3 | enumerative synthesis | 0.02 |
| double_not | 7 | 5 | 1 | enumerative synthesis | 0.04 |
| xor_cancel | 7 | 5 | 1 | enumerative synthesis | 0.04 |
| add_sub_cancel | 7 | 5 | 1 | enumerative synthesis | 0.03 |
| rotl8_idiom | 9 | 7 | 3 | enumerative synthesis | 0.04 |
| swap_halves_idiom | 9 | 7 | 3 | enumerative synthesis | 0.02 |
| abs_branchless | 11 | 9 | 7 | enumerative synthesis | 3.88 |
| min_select | 7 | 7 | 6 | enumerative synthesis | 2.88 |
| max_select | 7 | 7 | 6 | enumerative synthesis | 2.10 |
| clamp_0_255 | 19 | 19 | 18 | stochastic search | 4.07 |
| signum | 11 | 9 | 9 | peephole | 3.97 |
| is_power_of_two_or_zero | 8 | 6 | 6 | peephole | 1.05 |
| gray_code | 9 | 5 | 5 | peephole | 0.72 |
| align_up_16 | 9 | 9 | 5 | enumerative synthesis | 0.81 |
| lowbit | 7 | 7 | 5 | enumerative synthesis | 0.33 |
| div8_signed_manual | 11 | 9 | 3 | enumerative synthesis | 0.07 |
| le_via_eqz_lt | 6 | 4 | 3 | enumerative synthesis | 0.10 |
| eq_via_sub_eqz | 6 | 4 | 3 | enumerative synthesis | 0.14 |
| max_with_zero | 7 | 7 | 5 | enumerative synthesis | 0.35 |
| popcnt_byte | 8 | 6 | 4 | enumerative synthesis | 0.12 |
| byte_extract | 7 | 5 | 5 | peephole | 0.39 |
| double_sum | 7 | 7 | 5 | enumerative synthesis | 0.53 |
| distributive_mul | 9 | 7 | 5 | enumerative synthesis | 0.50 |
| square_plus_self | 7 | 5 | 5 | peephole | 0.25 |
| rem8_unsigned | 5 | 3 | 3 | peephole | 0.01 |

### Discovered optimisations (exact before/after from results.json)

Branchless abs, 11 → 7. The synthesiser found `x * (1 | (x >> 31))`:
for `x >= 0` the factor is 1, for `x < 0` it is `-1` — shorter than the
classic xor/subtract form, and correct even at `INT_MIN` (wraparound):

```wat
;; before
local.get 0 ; local.get 0 ; i32.const 31 ; i32.shr_s ; i32.xor ;
local.get 0 ; i32.const 31 ; i32.shr_s ; i32.sub ; i32.const 1 ; i32.mul
;; after
local.get 0 ; i32.const 1 ; local.get 0 ; i32.const 31 ; i32.shr_s ;
i32.or ; i32.mul
```

Manual signed-division correction recognised as a plain divide, 11 → 3:

```wat
;; before: (x + ((x >> 31) & 7)) >> 3, plus an identity add
local.get 0 ; local.get 0 ; i32.const 31 ; i32.shr_s ; i32.const 7 ;
i32.and ; i32.add ; i32.const 3 ; i32.shr_s ; i32.const 0 ; i32.add
;; after
local.get 0 ; i32.const 8 ; i32.div_s
```

Align-up via shifts recognised as add-and-mask, 9 → 5:

```wat
;; before
local.get 0 ; i32.const 8 ; i32.add ; i32.const 7 ; i32.add ;
i32.const 4 ; i32.shr_s ; i32.const 4 ; i32.shl
;; after
i32.const -16 ; local.get 0 ; i32.const 15 ; i32.add ; i32.and
```

`max(x, 0)` via select replaced by a multiply, 7 → 5:
`local.get 0 ; local.get 0 ; i32.const 0 ; i32.ge_s ; i32.mul`.

Honest non-wins: `signum` (optimum needs a 7-instruction expression;
synthesis hit its time budget before reaching it), `clamp_0_255`
(stochastic search shaved one instruction off a 19-instruction nested
select; the clean form is beyond the current search), and several
kernels where the peephole baseline was already optimal
(`gray_code`, `byte_extract`, `rem8_unsigned`, ...).

![Instruction counts](docs/images/instruction_counts.png)
![Reduction distribution](docs/images/reduction_distribution.png)
![Search time](docs/images/search_time.png)

## Running

```bash
pip install -r requirements.txt   # numpy, matplotlib
python3 scripts/run_experiment.py # writes results/results.json + figures
python3 -m unittest discover -s tests   # 59 tests
```

Library use:

```python
import sys; sys.path.insert(0, "src")
from wasm_superopt import parse, optimize

program = parse("""
    local.get 0
    i32.const 3
    i32.shl
    local.get 0
    i32.const 1
    i32.shl
    i32.add
""", n_params=1, n_locals=2)
result = optimize(program)
print(result.optimized.to_wat())   # local.get 0 / i32.const 10 / i32.mul
print(result.verification)         # cases checked, 0 mismatches
```

## Layout

```
src/wasm_superopt/
  ir.py           instruction set, program validation
  parser.py       WAT-like flat + folded syntax, printer
  semantics.py    exact scalar i32 semantics incl. traps
  interpreter.py  reference interpreter
  vectorized.py   NumPy engine (cross-checked against the interpreter)
  abstract.py     interval + known-bits abstract interpretation
  equivalence.py  structured + random equivalence checking
  cost.py         weighted cost model
  peephole.py     naive rules baseline
  synthesis.py    enumerative synthesis, constant pool, sharing pass
  stochastic.py   seeded stochastic local search
  optimizer.py    pipeline + counterexample-guided loop
  benchmarks.py   28 kernels
scripts/run_experiment.py
tests/            59 unittest tests
results/results.json
docs/images/      figures from actual run data
```

## Limitations

- **Equivalence is tested, not formally proven.** Verification covers
  structured boundary cases plus ~1,500 seeded random inputs per
  benchmark (25,792 cases total, 0 mismatches), which is strong evidence
  but not a proof. A solver-backed checker (e.g. bit-blasting to SAT)
  would be the natural next step; the abstract interpreter only proves
  the constant case.
- Straight-line code only: no control flow, memory, calls, i64 or
  floating point. `select` synthesis is restricted to small branches.
- Synthesis is exponential in expression size; it is time-budgeted
  (3.5 s per benchmark by default) and reports when it did not exhaust
  the search space, so "no improvement found" does not mean "optimal".
- Benchmarks are hand-written verbose kernels in the style of
  unoptimising compiler output, not harvested from a real compiler;
  savings on already-optimised code would be far smaller.
- The cost model is a rough relative-latency heuristic, not
  cycle-accurate for any particular WebAssembly engine.

## License

MIT — see [LICENSE](LICENSE).
