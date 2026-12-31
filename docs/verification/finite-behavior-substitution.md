# Finite behavior substitution counterexamples (#4674)

> **Scope & evidence posture:** This note records bounded, host-only verification for [`faberlang/faber#4674`](https://github.com/faberlang/faber/issues/4674) (part of `#4656`). The fixture uses **existing Faber syntax and semantics only** with exact integer counts and a fixed denominator (`10`). It defines **no** language equality and does **not** overload `≡`, `≅`, or `≈`.

## Fixture

- Corpus case: [`corpus/behavior/finite-behavior-substitution/main.fab`](../../corpus/behavior/finite-behavior-substitution/main.fab)
- Independent reference: literal 3×3 boolean truth tables (`expected_inc_1`, `expected_strict_1`, `expected_exact`), a two-outcome L1 total variation computation cross-checked against `|a - b|`, and explicit exact-equality witnesses.
- Arithmetic: exact `unsigned` integer counts only (no floating-point tolerances).

## Counterexample 1 — Nontransitivity of approximate TV substitution

Bernoulli distributions over `{false, true}` are represented as `BernoulliCount { hits, denom }` with fixed denominator `BERNOULLI_DENOM = 10`: `p0 = 0/10`, `p1 = 1/10`, `p2 = 2/10`.

For two distributions with the same denominator `D = 10`, the fixture computes the exact total variation numerator in two ways and asserts agreement:

- Two-outcome L1 definition: `(|a - b| + |(D - a) - (D - b)|) / 2` (asserting evenness before integer `/`).
- Closed form: `|a - b|`.

At tolerance `1/10` (`tol_num = 1`), the 3×3 matrix matches the literal reference tables:

| Relation | Passing ordered pairs (out of 9) | `(0/10, 1/10)` & `(1/10, 2/10)` | `(0/10, 2/10)` | Symmetric | Transitive |
| --- | ---: | --- | --- | --- | --- |
| `within_inclusive_tv` (`≼ 1/10`) | 7 | pass (`1 ≼ 1`, exact threshold) | fail (`2 ≻ 1`) | yes | **no** |
| `within_strict_tv` (`≺ 1/10`) | 3 | fail (`¬(1 ≺ 1)`) | fail (`¬(2 ≺ 1)`) | yes | yes (diagonal only here) |
| `bernoulli_exact_eq` (`hits ≡`) | 3 | fail (`0 ≢ 1`, `1 ≢ 2`) | fail (`0 ≢ 2`) | yes | yes |

Additional threshold boundaries verified:

- At `tol_num = 0` (`0/10`): only diagonal pairs pass; adjacent pairs fail (`1 ≻ 0`).
- At `tol_num = 2` (`2/10`): endpoints `(0/10, 2/10)` pass inclusive (`2 ≼ 2`) and fail strict (`¬(2 ≺ 2)`).
- Four ordered pairs (`(0,1), (1,0), (1,2), (2,1)`) pass inclusive TV tolerance `1/10` while failing exact equality. Because `within_inclusive_tv` is not transitive, merging adjacent pairs would falsely collapse `0/10` and `2/10` into one class.

## Counterexample 2 — Directional asymmetry despite symmetric distance

Two records hold `(multiplier, payload)`:

- `r0 = ContextRecord { multiplier ← 1, payload ← 0 }` (baseline observation `1 * 0 = 0`)
- `r1 = ContextRecord { multiplier ← 2, payload ← 1 }` (baseline observation `2 * 1 = 2`)

Substitution inserts the candidate's payload into the receiver's multiplier context: `observe(receiver.multiplier, candidate.payload)`.

| Direction | Receiver context | Baseline | Substituted observation | Distance `|base - sub|` | Inclusive `tol = 1` | Strict `tol = 1` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `r0 ← r1` | `multiplier = 1` | `1 * 0 = 0` | `1 * 1 = 1` | `|0 - 1| = |1 - 0| = 1` | **accept** (`1 ≼ 1`) | reject (`¬(1 ≺ 1)`) |
| `r1 ← r0` | `multiplier = 2` | `2 * 1 = 2` | `2 * 0 = 0` | `|2 - 0| = |0 - 2| = 2` | **reject** (`2 ≻ 1`) | reject (`¬(2 ≺ 1)`) |

Why distance is symmetric while substitution is not:

- The integer metric `abs_diff(a, b)` is symmetric on every pair (`|0 - 1| = |1 - 0| = 1`, `|2 - 0| = |0 - 2| = 2`), and the raw payload distance `abs_diff(r0.payload, r1.payload) = abs_diff(r1.payload, r0.payload) = 1` is also symmetric.
- Directional substitution compares **different observation pairs**: `r0 ← r1` compares `(0, 1)` scaled by `r0.multiplier = 1`, whereas `r1 ← r0` compares `(2, 0)` scaled by `r1.multiplier = 2`.
- Additional threshold boundaries verified: self-substitutions have distance `0` (pass at `tol = 0`); at `tol = 0`, both cross-substitutions fail; at `tol = 2` inclusive, both pass (`1 ≼ 2`, `2 ≼ 2`); at `tol = 2` strict, `r0 ← r1` passes (`1 ≺ 2`) and `r1 ← r0` fails (`¬(2 ≺ 2)`).

## Exact equivalence separation

Exact class merging requires reflexivity, symmetry, and transitivity on an exact identity predicate:

- `within_inclusive_tv` at `1/10` fails transitivity (`p0 ~ p1` and `p1 ~ p2`, yet `¬(p0 ~ p2)`).
- `can_substitute` at `1` fails symmetry (`r0 ← r1` accepts, yet `r1 ← r0` rejects).
- Exact predicates (`bernoulli_exact_eq`, `record_exact_eq`) satisfy reflexivity, symmetry, and transitivity, and distinguish both non-equal pairs with explicit witnesses:
  - `p0.hits ≡ 0 ≢ 1 ≡ p1.hits` (and `1 ≢ 2`).
  - Under `r1`'s context (`multiplier = 2`), payload `0` yields `0` while payload `1` yields `2` (`0 ≢ 2`), and baselines differ (`0 ≢ 2`).

Approximate substitutability therefore never authorizes merging exact equivalence classes.

## Verification route, limits, and remaining refusals

Measured with the installed `faber 1.45.0-danger-zone` binary (no Rust crates rebuilt):

| Check / Route | Command | Status |
| --- | --- | --- |
| Common-mode format | `faber format --common --check corpus/behavior/finite-behavior-substitution/main.fab` | pass (`1 files already formatted`) |
| Semantic check + `W0046` | `faber check --library-home native --deny W0046 corpus/behavior/finite-behavior-substitution/main.fab` | pass |
| MIR lowering + validation | `faber check --lower --library-home native corpus/behavior/finite-behavior-substitution/main.fab` | pass |
| Host execution | `faber run --library-home native corpus/behavior/finite-behavior-substitution/main.fab` | pass (`engine: clif-jit`) |
| Corpus CLIF-JIT | `faber corpus corpus/behavior/finite-behavior-substitution --target clif-jit` | pass (`1 passed, failed: 0`) |
| Corpus roundtrip | `faber corpus corpus/behavior --target roundtrip --filter finite-behavior-substitution` | pass (`1 passed, failed: 0`) |

### Limits and remaining refusals

- **Bounded finite scope:** Only integer counts with fixed denominator `10` and two 2-field records are checked. Continuous probabilities, floating-point tolerances, unbounded domains, probabilistic process equivalence, and dependent types remain out of scope for `#4674`.
- **Targets not exercised:** Only the host `clif-jit` and `roundtrip` routes were executed here. Device/GPU lanes and external source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`, `isa`) were not executed for this host fixture. On `faber 1.45.0-danger-zone`, `fortran`, `haskell`, `pascal`, `wasm`, and `wgsl` are reported unavailable (`E1933`: plugin HIR schema `169` vs host schema `173`).
- **Out-of-scope compiler observation:** While authoring the fixture, indexing `list<bool>` with a `let unsigned flat ← i * 3 + j` local passed `faber check --library-home native --deny W0046` but failed `faber check --lower` with `error[E0470]: invalid MIR: array index is not int`. The fixture therefore keeps the computed flat index in the `for exclusive` binder's inferred integer type (`let _ flat ← i * 3 + j`). No Rust compiler changes were made in this PR.
