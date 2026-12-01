# Faber Operators and the Error-Conversion Seam

Scan aid, not a replacement for the live grammar. Every row was probed against
the built `faber` binary (`faber check` / `faber run`, en locale).
Rows give the en spelling, with the stable Latin identity in parentheses where
it helps; word forms follow the active pack, glyphs are the same in every locale. When this
file and the repo disagree, the repo wins: `grammar/EBNF.md` (generated from
`grammar/sources/source.fg`) and the operator exempla under `corpus/reference/operator-group/`. A tree-sitter grammar
is a highlighting consumer and never grammar truth.

**Glyph law:** arrows mark runtime effects or typed boundaries. `←` stores,
`↢` awaits then stores (an await-directed declaration initializer only:
`let T x ↢ future`; it is not an expression operator, and `↤` is refused on
awaited bindings), `↤` converts then stores, `↦` converts, `→` appears only in a
return clause or function type (`"5" → int` is a parse error), `⇥` names the
error channel type.
`=` and `:` state compile-time facts or labels, never a runtime store. There is
no `x += 1`, no `x++`, no `x = 5` statement; the only runtime store is `←`, with
postfix `↑` / `↓` as statements (not expressions).

## Operator table

| Surface | Meaning and boundary |
| --- | --- |
| `+` `-` `*` `/` `%` | add, subtract, multiply, floor-divide, floor-remainder; unary `-` negates. Integer arithmetic is exact; a value is checked only at a store into a typed slot (or traps when an intermediate leaves [−2⁶³, 2⁶⁴ − 1]). `/` floors (`-7 / 2` is `-4`); `%` takes the divisor's sign (`-7 % 2` is `1`). `+` concatenates strings only (`"x" + 1` is `SEM011`). |
| `÷` | true division on every numeric family: `7 ÷ 2` is `3.5`; on integers the result is `f32` when the widest operand is 8/16-bit, else `f64`; never an integer. Same precedence as `/`. |
| `⋅` `⊗` `⊙` `⊘` `×` | tensor dot/matvec/matmul (rank dispatch), outer/Kronecker, Hadamard product, Hadamard divide, cross product. Shapes must match exactly, with no broadcasting (`glyph_hadamard_shapes_mismatch`, `glyph_inner_dim_mismatch`, `glyph_cross_width_three_required`). `tensor * tensor` is rejected (`numeric_operands_required`); use `⊙`. Glyphs are canonical; method twins (`.dot`, `.matmul`) also exist. A scalar operator lifts elementwise over a tensor. |
| `⊺` | postfix rank-2 transpose. |
| `⊔` / `⊓` | infix maximum/minimum, additive tier, left-associative; chains on tensors express elementwise clamp. Whole-tensor reductions are `reduce via max from` / `reduce via min from` (`reducta via maxima` / `reducta via minima`), which take a shaped tensor or matrix, or a written range with a term body (`reduce via max from 0 ‥ n let k { return f(k) }`); a `list` operand is `reducta_requires_shaped_iterable`, and an empty-possible result needs a `coalesce` (la `vel`) identity or nullable handling. |
| `⌊x⌋` / `⌈x⌉` / `⌊x⌉` | floor, ceiling and nearest, infallible twins of `.floor()`, `.ceiling()` and `.round()`; `.truncate()` rounds toward zero. An unconstrained result defaults to `i64`; a float, decimal or integer destination can receive the rounded whole value directly without an `i64` detour. Nearest ties go to even (`⌊2.5⌉` is 2, `⌊3.5⌉` is 4). `⌈x⌋` is `PARSE030 ceiling_floor_delimiters`; tensor glyph operands are `SEM011 glyph_rounding_tensor_unsupported`. |
| `√` `∛` `∜` | radical prefixes, spaced prefix sugar binding like unary `-` / `¬` (`√ x + 1` is `(√ x) + 1`): `√` is `.sqrt()` exactly where the method is legal (floats and float tensors; an int operand is the `.sqrt()` error), `∛` is the real cube root of `.cbrt()` (`∛ -8.0` is `-2.0`), `∜` is `.sqrt().sqrt()` (NaN for negatives, as `sqrt`). Locale-invariant math glyphs, no word twin. |
| `π` | Exact real literal, rounded once to its receiving width. `ℯ`, `ⅇ`, and `𝑒` are ordinary identifiers normalized to `e`; use `exp 1.0`, `exp x`, or `x.exp()` for natural exponentials. |
| Math prefix words | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, plus `sigmoid`, `exp`, `ln` and `abs` read as `x.method()` in a unary slot. They bind like unary `-` and are unreserved; when a binding with the same spelling is in scope, the prefix form (`sin x`, `sin(x)`) is refused with `SEM001.math_word_shadowed`. Operand uses mean the binding, whose declaration warns `WARN021.builtin_word_shadowed`; reach the built-in with the method form (`x.sin()`). The next same-line token must only start an operand; spacing before `(` never matters, so `sin(x)`, `sin (x)` and `sin x` are one prefix (formatted `sin x`, or tight `sin(-x)` when grouped). See [Math prefix words](grammar.md#math-prefix-words) for the full rule and locale details. |
| `.argmax()` / `.argmin()` | list-only (a tensor gives `SEM004 unknown_method`). First-index tie law; empty source yields the null value; NaN never wins while a number participates, and an all-NaN source keeps index 0. Keep the result as `int ∪ none` or coalesce it: a plain `int` store is rejected during checking as `SEM010 optional_into_plain_cell`, including when the source list is empty; there is no `-1` sentinel. |
| `≡` / `≢` | strict equality and its one negation; identical types are required (`≡` between different widths, or between `T ∪ none` and `T`, is `SEM010 equality_exact_types_required`). |
| `≅` / `≇` | promoted-exact equality for numbers: widths join losslessly and compare exactly (`i8` -1 `≇` `u64` max). Text compares by character sequence across `string`, `ascii` and bounded variants. On lists, tensors, vectors and matrices, these compare whole values and return one `bool`, not a mask; aggregate-to-scalar comparison is refused. |
| `≈` / `≉` | fuzzy equality: relative 1e-9, absolute 0 (`0.0 ≈ 1e-13` is false), in the operands' joined precision. Between integers the exact rule is `10⁹·|a − b| ≤ max(|a|, |b|)`. Tensor, vector and matrix comparisons return a whole-value `bool`, not a mask; aggregate-to-scalar comparisons are refused. |
| `.eq(rhs)` / `.neq(rhs)` | Elementwise exact equality masks for numeric tensors, vectors and matrices. A shaped operand may compare with a scalar or compatible shape; reduce a mask with `reduce via all` or `reduce via any` before using it as a condition. |
| `is` / `not is` (la `est` / `non est`) | type test; the right side is a type, or the float value class `finite` (la `finitus`) that operator 2026-10-31 approved. `x is 3` is a parse error, `b is true` is `SEM011 est_value_rhs`. The null test is `x is none` (la `x est nihil`); `x is null` is `PARSE040 null_value_in_type_position`; the null-value comparison is `x ≡ null`. `x is int` works on `int ∪ none`. The value class is not a type and takes a float scalar only: a non-float operand is `SEM011 est_finite_requires_float`, naming its type, and the test runs as `x.abs() ≺ ∞` (negated for `not is`) with no backend intrinsic, so NaN, both infinities and zero need no special case and nothing folds the test away on any tier or target. Negation in en is `not is`, never `is not`. |
| `≺` / `≻` / `≼` / `≽` | less-than, greater-than, inclusive ordering; ASCII `<` / `>` are generic delimiters only and are rejected in comparison position (`PARSE030:comparison_ascii_retired`). On shaped aggregates, these produce a shaped boolean mask. |
| `⊏` / `⊑` / `⊐` / `⊒` | fused whole-aggregate all-element comparisons on numeric `tensor`, `vector`, and `matrix`, at the comparison tier, backed 1-for-1 by `.below`, `.beloweq`, `.above`, `.aboveeq` (untranslated across all locale packs). Return one scalar `bool` without allocating a mask (`a ⊏ b` is ∀ i, a_i < b_i, all-strict; NaN yields `false`; empty shapes yield `true`). Accept same-family equal-shape pairs with matching numeric element type or scalar broadcasts in either direction (`0.0 ⊑ probs`, `scales ⊐ 0.0`); reject non-shaped operands (sets, ranges, lists, strings, scalar pairs), cross-family pairs, non-numeric elements, shape mismatches, and element-type mismatches (`SEM011:shaped_compare_*`). |
| `∈` / `∉` | membership and its first-class negation; comparison tier; no ASCII spelling. `x ∈ [v1, v2, …]`, `x ∈ set`, and `k ∈ map` (map keys) test collection membership; `x ∈ a ‥ b` / `x ∈ 0 … 10` test range containment. Never over text: `"a" ∈ s` is `SEM010 membership_over_text`, use `s.contains("a")` (la `continet`). Set intersection (`.intersect(...)`; la `.inter(...)`) is unrelated to membership. A bounds check is `x ∈ lo … hi`, not `x ≽ lo and x ≼ hi`; over a range the form checks, emits on Rust, Go, Swift, and TS, and runs on `clif-jit` and in kernels. |
| `⊂` / `⊆` / `⊃` / `⊇` | set and range inclusion (strict subset, subset or equal, strict superset, superset or equal); comparison tier; no ASCII spelling. Backed 1-to-1 by `a.subset(b)`, `a.subseteq(b)`, `a.supset(b)`, and `a.supseteq(b)` on matching-element `set<T>` pairs (`(set<T>, set<T>) → bool`) and unit-step matching-bound `range<T>` pairs (`(range<T>, range<T>) → bool`). On ranges, inclusion compares represented point sets (normalizing inclusive `…` vs half-open `‥`, descending spans, and empty ranges without overflow). Non-set/non-range operands report `SEM010 inclusion_requires_set`, mismatched element/bound types report `SEM010 inclusion_operand_type_mismatch`, and stepped ranges report `SEM010 intervallum_value_step_unsupported`. |
| `∨` / `⊻` / `∧` | bitwise OR, XOR, AND on integers and on matching raw-bit widths (`b8`, `b16`, `b32`, `b64`); host integer operands may mix widths and store policies, subject to representable integer joins (including the signed/`u64` restriction). This does not extend the arithmetic or device rules. Booleans use `or` / `and` / `not` (la `aut` / `et` / `non`). |
| `⇐` / `⇒` | left/right shift, unmasked: `x ⇐ n` is `x·2ⁿ`, `x ⇒ n` is `floor(x / 2ⁿ)`; a negative count is `SEM010 shift_count_negative`. |
| `¬` / `not` | on integers `¬ x` is width-free complement, `-x - 1`; on `b8`/`b16`/`b32`/`b64` it complements within that raw-bit width (`¬ true` is `SEM011`); `not` (la `non`) is boolean not (booleans only); `not is` (la `non est`) is the negated type test. |
| `‥` / `…` / `exclusive` / `inclusive` / `step` | exclusive/inclusive ranges and their word forms (la `ante` / `usque` / `per`); `step` supplies a stride. A descending `5 ‥ 0` iterates 5,4,3,2,1. |
| `coalesce` (la `vel`) | nullable coalesce/default; it is not logical `or` (`1 or 2` is `boolean_operands_required`). Binds tighter than `*`, so `n coalesce 2 * 3` is `6`. A `coalesce` right side may carry a range tail. |
| `or` / `and` | logical OR / AND (la `aut` / `et`). |
| `✓` `✗` | the one value conditional: `c ✓ a ✗ b`; nesting is rejected. The conditional form is `✓` / `✗`, not `?:`; `?` still starts optional access. |
| `¶` | display-format operator: `value ¶ "spec"` renders to a string (en `string`, la `textus`); same glyph in every locale; binds looser than arithmetic, tighter than comparison; does not chain (`format_chained`); the spec must be a literal. |
| `⊥` | default/fallback on a failing conversion or failable call: `↦ T ⊥ expr`, `call() ⊥ expr`. After a plain `←` it is `default_requires_failable`; `⇥ E` names an error type. |
| `←` / `↤` / `↦` | store, convert-then-store, explicit conversion. Prefer `↤` whenever the destination already fixes the type (`let tensor<f32, [4]> t ↤ [1.0, 1.5, 2.0, -3.0]`, `let list<b8> raw ↤ floats via le`) rather than repeating the type with `← … ↦ T`. For integer widths `↦` into `wrapping<W>` reduces and into `saturating<W>` clamps (the slot type must match); neither fails. A float `saturating<W>` clamps overflow and infinity to `[W.min_finite, W.max_finite]` and traps on NaN, exactly as `saturating<W, W.min_finite … W.max_finite>`. A `via Hint` clause carries a hint (`x ↦ u16 via le`, `let u16 y ↤ x via le`). A float or `d64` into an integer needs `via floor|ceil|half_even|trunc` (bare is `SEM016 float_to_integer_requires_rounding`). In a `↤` chain `⊥` attaches to the nearest `↤`. |
| `let size N ← n` (la `sit magnitudo N ← n`) | the run-time int-to-size lift, and it is explicit and checked at the store: a negative value reports a recoverable error, and a bare identifier is never a lift. The size is a write-once witness usable in tensor extents, where `size n` is the inline lift. Reading a size as an ordinary value is a safe read-only widening to `int` (`N + 1`, `print N`). `const size N = 64` is the static form. See `corpus/reference/concept/size-law/size-law.fab`. |
| `⇇` | into, `target ⇇ value`: with tensor storage it writes the values of `value` into the existing storage of a writable tensor `target`; with a `Sink<T>` it adds one exactly typed item (e.g. `console.out ⇇ "§\n"(x)` after `import from "norma:console"`). The `(value, target)` pair decides (a statement, single, no chain; see Into in `references/grammar.md` for the rules). `←` rebinds, `⇇` writes in place or sinks. Loosest operator. |
| `↑` / `↓` | postfix increment/decrement statements on an assignable place (not expressions); on a `let` it is `SEM020`. |
| `∇` | postfix gradient selection; parses, but `check` rejects it with `SEM010 gradient_expression_unsupported` until the autograd surface lands. |
| `∷` | static type ascription, a compile-time fact. A narrowing or int/float-crossing ascription is `SEM016 numeric_ascription_requires_conversion` (use `↦`); a redundant one warns `WARN005`. |
| `.` / `[]` / `?.` / `?[` / `?(` / `!.` / `![` / `!(` | member, index, optional-chain, and non-null-assertion suffixes. A member access on `T ∪ none` needs `?.` or `!.` (`SEM004 optional_receiver_requires_chain`); a nullable passed to a non-null slot checks and traps at run, so test with `is none` or `coalesce` first. |
| `then` (la `ergo`) / `∴` | `then` is the one-statement body joint of `if`/`while`/`for`/`case`/`default` arms (la `si`/`dum`/`itera`/`casu`/`ceterum`; `if c then return x`); `∴` is the compact-closure joint (`let (i32) → i32 dupla ← i32 x ∴ x * 2`) and the compact reduction body (`∑ from xs let x ∴ 2 * x`, rewriting to `{ return expr }`), and is `PARSE026` in a statement body. |
| `∑` / `∏` / `∀` / `∃` | `∑` (`U+2211`, `reduce via sum`), `∏` (`U+220F`, `reduce via product`), `∀` (`U+2200`, `reduce via all`), and `∃` (`U+2203`, `reduce via any`) are Mathematical Operators reduction glyph heads over `reduce` (`reducta`) sources (`∑ from xs let x ∴ 2 * x`). Greek `Σ` and `Π` remain ordinary identifiers. |
| `require … throw` / `reject … throw` (la `requirit … iace` / `reice … iace`) | guard statements: `require` throws into `⇥ E` when the condition is false; `reject` is the opposite and throws when the condition holds. The `throw` particle is required, and both need a declared `⇥ E` channel (`iace_requires_alternate_exit`); neither is fatal `assert` (la `adfirma`). |
| `=` / `:` / `<` / `>` / `@` | compile-time defaults, labels, generic delimiters, annotations; never a runtime store or width-blind equality. |
| `∪` / `∩` | `T ∪ U` unions and `A ∩ B` nominal intersections in type position. Value-level set union/intersection are not admitted: `a ∪ b` is parse-refused, and the refusal names the enclosing construct — `PARSE030 expected_expression` as a statement or after a `let` initializer, `PARSE001 call_arguments_end` inside a call's argument list, `PARSE001 item_list_missing_separator` in `print` (la `nota`) arguments; they have no value semantics yet. |

Precedence, loosest to tightest: `⇇`; `✓ ✗`; `or`; `and`; equality (`≡ ≅ ≈ is`);
comparison (`≺ ≻ ≼ ≽ ∈ ∉ ⊂ ⊆ ⊃ ⊇ ⊏ ⊑ ⊐ ⊒`); `¶`; `∨`; `⊻`; `∧`; `⇐ ⇒`; ranges; `+ - ⊔ ⊓`;
`* / ÷ % ⋅ ⊙ ⊗ ⊘ ×`; `coalesce`; unary (`- ¬ not √ ∛ ∜` and math prefix words). In la, `or`, `and`, `is`, `coalesce` and `not` are `aut`, `et`,
`est`, `vel` and `non`. So `1 ∨ 2 ≡ 3` is true, `1 ⇐ 2 + 1`
is 8, and `10 - 3 ⊔ 5` is 7. Confirm against the `EBNF.md` expression productions
before relying on a corner.

List values reach exactness through a typed cast: `X ≡ ([…] ↦ list<int>)`.

## Tensor glyph operators

Tensor/vector arithmetic is glyph operators; `⊘` requires identical shapes and
waits for its first device consumer, matching the `⊗` fail-closed posture.
Legal device glyphs are documented per admitted consumer. Exemplars:
`corpus/reference/operator-group/*/glyph-*.fab` and
`references/idioms.md`.

`t.length()` is the element count, `t.rank()` the number of extents and `t.norm()` the Euclidean norm (vectors have `norm()` too); `rank` and `norm` are spelled that way in every locale. Vectors and matrices lift the cataloged unary math methods (`abs`, `sqrt`, `rsqrt`, `sin`, …), fused `.fma(b, c)` (equal-shape float operands, single rounding), and `.lerp(b, t)` (scalar broadcast or equal-shape weight `t`) elementwise like tensors, and an untyped literal in a lifted comparison adopts the aggregate's element type (`corpus/behavior/register-lane/runner-lifts-unary-math-over-vector-lanes/main.fab`, `corpus/behavior/register-lane/runner-lifts-unary-math-over-matrix-cells/main.fab`, `corpus/behavior/register-lane/runner-lifts-comparisons-logic-and-select-over-registers-lane-by-lane/main.fab`). English edge-policy calls are `.edge<clamp>()`, `.edge<wrap>()` and `.edge<reflect>()`; Latin keeps `.limes<…>()`, and `limes` in an English file is wrong (`corpus/reference/type/tensor/rank-norm.fab`, `corpus/reference/type/tensor-edge-shift-policies/edge-shift-policies.fab`).

## Error-conversion seam law

`@ conversion` (en) / `@ conversio` (la) marks one named standalone function,
the conversion-fn form, declaring one direct error-union pair: a source
error-union parameter and a destination error-union return (the compiler does
not check that both ends are unions; treat it as the convention). Each function
enrolls once in the shared conversion table, the same table the
compiler-shipped builtin rows use; it is a whole-source mapping seam, not a
general implicit conversion. A union declaration is pure fields plus variants. Working example:
`lib/norma/exempla/error-conversio/`.

```fab
union WireError {
    @ shared
    string message

    Invalid
}

union BoundaryError {
    @ shared
    string message

    WireFailure {
        WireError inner
    }
}

@ conversion
fn from_wire_error(WireError err) → BoundaryError {
    return variant WireFailure { message = err.message, inner = err }
}
```

- At an **administrative boundary** (alias or re-export), declare the
  conversion function once and let a failable call propagate directly. Delete
  the repeated catch-and-reconstruct wrapper family.
- At a **trust boundary**, keep explicit matching in the conversion-function
  body. Preserve, narrow, or reject source variants deliberately.
- Name the source parameter `err`. The compiler rejects `self` (la `ego`) outside a
  method (`ego_outside_method`), so a receiver spelling cannot serve as the
  whole-source binding in either locale.
- One row per concrete source→destination pair per scope. A duplicate pair is
  `conversio_registry_duplicate_pair`, a generic function cannot key a row
  (`conversio_generic_row`), and user rows may not shadow builtin rows. The
  function body is a pure re-presentation (no I/O or side effects) and stays
  callable by its declared name.
- The lookup is direct and fail-closed. A missing pair reports
  `failable_call_conversion_absent`; the table never composes a transitive
  A→B→C chain. A local `do { … } catch err { … }` (la `fac … cape`) sees the
  original source error.
- A failable `↦` or `↤` outside `main` must be handled: `⊥ default`, a local
  handler, or an enclosing `⇥ E` function (`SEM011 failable_conversio_requires_handler`;
  `main` is exempt and panics). A call into a `⇥ E2` caller converts only through
  a declared `@ conversion` row.
