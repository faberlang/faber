# Faber Operators and the Error-Conversion Seam

Scan aid, not a replacement for the live grammar. Every row was probed against
the built `faber` binary (`faber check` / `faber run`, en locale).
Rows give the en spelling, with the stable Latin identity in parentheses where
it helps; word forms follow the active pack, glyphs are the same in every locale. When this
file and the repo disagree, the repo wins: `grammar/sources/source.fg` (+ `prose.en.md`)
and the operator exempla under `corpus/reference/operator-group/`. A tree-sitter grammar
is a highlighting consumer and never grammar truth.

**Glyph law:** arrows mark runtime effects or typed boundaries. `←` stores,
`↢` awaits then stores (an await-directed declaration initializer only:
`let T x ↢ future`; it is not an expression operator, and `↤` is refused on
awaited bindings), `↤` converts then stores, `↦` converts, `→` appears only in a
return clause or function type (`"5" → signed` is a parse error), `⇥` names the
error channel type.
`=` and `:` state compile-time facts or labels, never a runtime store. There is
no `x += 1`, no `x++`, no `x = 5` statement; the only runtime store is `←`, with
postfix `↑` / `↓` as statements (not expressions).

## Operator table

| Surface | Meaning and boundary |
| --- | --- |
| `+` `-` `*` `/` `%` | add, subtract, multiply, floor-divide, floor-remainder; unary `-` negates. Host integer arithmetic widens across exact static widths (`u64 + u64 → u128`, `u64 - u64 → i128`) and checks width and store policy only at a store into a typed slot; device kernels remain capped at 64-bit integers. `/` floors (`-7 / 2` is `-4`); `%` takes the divisor's sign (`-7 % 2` is `1`). `+` concatenates strings only (`"x" + 1` is `E1260`). |
| `÷` | true division on every numeric family: `7 ÷ 2` is `3.5`; on integers an explicit `f32` or `f64` destination stores in that width (a wider quotient may round at the store); with a hole, typed integer operands of at most 16 bits infer `f32` if any constant operand also fits in 16 bits; wider operands or constants, and constant-only expressions, infer `f64`; never an integer. Same precedence as `/`. |
| `⋅` `⊗` `⊙` `⊘` `×` | tensor dot/matvec/matmul (rank dispatch), outer/Kronecker, Hadamard product, Hadamard divide, cross product. Shapes must match exactly, with no broadcasting (`E1154`, `E1155`, `E1152`). `tensor * tensor` is rejected (`E1208`); use `⊙`. Glyphs are canonical; method twins (`.dot`, `.matmul`) also exist. A scalar operator lifts elementwise over a tensor. |
| `.dot4(b)` | Four-lane `i8`/`u8` vector dot product, independently signed or unsigned, returning `i32`; other widths and elements are `E1836`. |
| `.scaled(scales[, biases])` | Lazy block-scaled view of `tensor<Q, [N, K]>` weights (`Q` a plain integer or narrow float) as `tensor<S, [N, K]>`; `scales`/`biases` are `tensor<S, [N, G]>` with literal `G > 0` dividing `K`. Only `⋅` consumes it, fusing convert, scale and bias into the tile load; refusals are `E1893`–`E1905`. |
| `.routed(ids, gates, x)` | Routed expert contraction: bank `[E, Out, In]`, ids and gates `[T, K]`, input `[T, In]`, result `[T, Out]`. Repeated ids contribute once per slot; invalid shapes or elements are `E1957`. Reverse differentiation is not yet implemented. |
| `⊺` | postfix rank-2 transpose. |
| `⊔` / `⊓` | infix maximum/minimum, additive tier, left-associative; chains on tensors express elementwise clamp. Whole-tensor reductions are `reduce via max from` / `reduce via min from` (`reducta via maxima` / `reducta via minima`), which take a shaped tensor or matrix, or a written range with a term body (`reduce via max from 0 ‥ n let k { return f(k) }`); a `list` operand is `E1027`, and an empty-possible result needs a `coalesce` (la `vel`; the `⁇` glyph is the same tier) identity or nullable handling. |
| `⌊x⌋` / `⌈x⌉` / `⌊x⌉` | floor, ceiling and nearest, infallible twins of `.floor()`, `.ceiling()` and `.round()`; `.truncate()` rounds toward zero. On both scalar floats/`d64` and float `tensor`, `vector`, and `matrix` receivers, they yield an uncommitted whole number (`ℝ → ℤ` with `ℤ ↪ ℝ`): an unconstrained result defaults to `signed` (same-shape `signed` for shaped receivers), an integer destination materializes directly with its width and store policy, and a float destination or float peer (e.g. `tf - ⌊tf⌋`) stays float with no `i64` detour. `.sign()` lifts elementwise keeping the float element type; integer shaped operands report `E1280`. Nearest ties go to even, preserving `-0.0`. `⌈x⌋` is `E0378`. |
| `√` `∛` `∜` | radical prefixes, spaced prefix sugar binding like unary `-` / `∼` (`√ x + 1` is `(√ x) + 1`): `√` is `.sqrt()` exactly where the method is legal (floats, float tensors, and `d64`/bare `decimal` — half-even at the operand's own scale, negative faults; an signed or non-`d64` decimal operand is the `.sqrt()` error), `∛` is the real cube root of `.cbrt()` (`∛ -8.0` is `-2.0`), `∜` is `.sqrt().sqrt()` (NaN for negative floats, fatal fault for negative `d64`). Locale-invariant math glyphs, no word twin. |
| `π` | Exact real literal, rounded once to its receiving width. `ℯ`, `ⅇ`, and `𝑒` are ordinary identifiers normalized to `e`; use `exp 1.0`, `exp x`, or `x.exp()` for natural exponentials. |
| Math prefix words | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, plus `sigmoid`, `rsqrt`, `exp`, `ln` and `abs` read as `x.method()` in a unary slot. They bind like unary `-` and are unreserved; a binding with the same spelling refuses the prefix form with `E0504` (operand uses mean the binding, whose declaration warns `W0036`; reach the built-in via `x.sin()`); spacing before `(` never matters. Scalar float activations `x.gelu()` and `x.silu()` stay method-only, sharing the tensor activation formulas and untranslated names across packs. See [Math prefix words](grammar.md#math-prefix-words) for the full rule and locale details. |
| `.cross_entropy(ids[, weights])` | Fused device loss for `f32` logits `[B,V]`, `i32`/`u32` class IDs `[B]`, and optional `f32` row weights `[B]` (not a Boolean mask). Returns a scalar weighted mean (unit weights if omitted), with gradients only for logits. Zero weights skip IDs and logits and give exact zero gradients. Invalid active IDs, negative/non-finite weights, overflow and a zero total fault. The dense one-argument overload is separate. |
| `.gelu()` / `.silu()` | Scalar float and floating tensor activation methods, not prefix words. GELU uses the tanh approximation; SiLU is `x / (1 + exp(-x))`. Scalar methods also accept policy-wrapped floats; convert integers to float first. |
| Output words | A same-named binding warns and refuses the prefix output statement; calls resolve to the binding. For print use the console namespace, otherwise rename the binding. |
| `.argmax()` / `.argmin()` | zero-arg forms are list-only (a tensor gives `E0547`); rank-2+ tensors support `.argmax(axis k)` / `.argmin(axis k)`. First-index tie law; empty source yields the null value; NaN never wins while a number participates, and an all-NaN source keeps index 0. Keep the result as `signed ∪ none` or coalesce it: a plain `signed` store is rejected during checking as `E0974`, including when the source list is empty; there is no `-1` sentinel. |
| `≡` / `≢` | exact equality and its negation. Integer values compare exactly across widths, signedness, ranges and store policies (`i64` -1 `≢` `u64` max); type tests remain type-sensitive. Other operands generally require identical types (`T ∪ none` versus `T` is `E0872`); raw bits are not integers. |
| `≅` / `≇` | promoted-exact equality for numbers: widths join losslessly and compare exactly (`i8` -1 `≇` `u64` max). Text compares by character sequence across `string`, `ascii` and bounded variants. On lists, tensors, vectors and matrices, these compare whole values and return one `bool`, not a mask; aggregate-to-scalar comparison is refused. |
| `≈` / `≉` | fuzzy equality: relative 1e-9, absolute 0 (`0.0 ≈ 1e-13` is false), in the operands' joined precision. Between integers the exact rule is `10⁹·|a − b| ≤ max(|a|, |b|)`. Tensor, vector and matrix comparisons return a whole-value `bool`, not a mask; aggregate-to-scalar comparisons are refused. |
| `.eq(rhs)` / `.neq(rhs)` | Elementwise exact equality masks for numeric tensors, vectors and matrices. A shaped operand may compare with a scalar or compatible shape; reduce a mask with `reduce via all` or `reduce via any` before using it as a condition. |
| `⊨` / `⊭` | pure type satisfaction and its negation (locale-invariant glyphs at equality precedence); the right side is always a type or union type set (`x ⊨ signed ∪ string`, `x ⊭ none`), never a value or float value class (`x ⊨ 3` is a parse error, `b ⊨ true` is `E1133`). The null test is `x ⊨ none` (la `x ⊨ nihil`); `x ⊨ null` is `E0427`; the null-value comparison is `x ≡ null`. `x ⊨ signed` narrows `signed ∪ none`, and `x ⊨ signed ∪ string` narrows both branches. `is` / `not` (`est` / `non`) are ordinary identifiers; using them as type-test words reports `E1886`. To classify IEEE floats, use `.finite()`, `.infinite()`, and `.nan()`. |
| `.finite()` / `.infinite()` / `.nan()` | zero-argument `→ bool` classification methods on float scalars (`f16`, `bf16`, `f32`, `f64`, `float`, and policy/ranged floats), mirroring `string[1]` / `ascii[1]` classification methods. Single-evaluation of the receiver on host and inside `@kernel` device reductions. |
| `≺` / `≻` / `≼` / `≽` | less-than, greater-than, inclusive ordering; ASCII `<` / `>` are generic delimiters only and are rejected in comparison position (`E0381`). On shaped aggregates, these produce a shaped boolean mask. |
| `⊏` / `⊑` / `⊐` / `⊒` | fused whole-aggregate all-element comparisons on numeric `tensor`, `vector`, and `matrix`, at the comparison tier, backed 1-for-1 by `.below`, `.beloweq`, `.above`, `.aboveeq` (untranslated across all locale packs). Return one scalar `bool` without allocating a mask (`a ⊏ b` is ∀ i, a_i < b_i, all-strict; NaN yields `false`; empty shapes yield `true`). Accept same-family equal-shape pairs with matching numeric element type or scalar broadcasts in either direction (`0.0 ⊑ probs`, `scales ⊐ 0.0`); reject non-shaped operands (sets, ranges, lists, strings, scalar pairs), cross-family pairs, non-numeric elements, shape mismatches, and element-type mismatches (`E1726`–`E1730`). |
| `∈` / `∉` | membership and its first-class negation; comparison tier; no ASCII spelling. `x ∈ [v1, v2, …]`, `x ∈ set`, and `k ∈ map` (map keys) test collection membership; `x ∈ a ‥ b` / `x ∈ 0 … 10` test range containment. Never over text: `"a" ∈ s` is `E0964`, use `s.contains("a")` (la `continet`). Set intersection (`.intersect(...)`; la `.inter(...)`) is unrelated to membership. A bounds check is `x ∈ lo … hi`, not `x ≽ lo and x ≼ hi`; over a range the form checks, emits on Rust, Go, Swift, and TS, and runs on `clif-jit` and in kernels. |
| `⊂` / `⊆` / `⊃` / `⊇` | set and range inclusion (strict subset, subset or equal, strict superset, superset or equal); comparison tier; no ASCII spelling. Backed 1-to-1 by `a.subset(b)`, `a.subseteq(b)`, `a.supset(b)`, and `a.supseteq(b)` on matching-element `set<T>` pairs (`(set<T>, set<T>) → bool`) and unit-step matching-bound `range<T>` pairs (`(range<T>, range<T>) → bool`). On ranges, inclusion compares represented point sets (normalizing inclusive `…` vs half-open `‥`, descending spans, and empty ranges without overflow). Non-set/non-range operands report `E1773`, mismatched element/bound types report `E1774`, and stepped ranges report `E0907`. |
| `∨` / `⊻` / `∧` | bitwise OR, XOR, AND on integers and on matching raw-bit widths `bits[W]` (`1..=65535`, shorthands `b8`–`b512`), `words[N]`, and `pages[N]`; host integer operands may mix widths and store policies, subject to representable integer joins (including the signed/`u64` restriction). This does not extend the arithmetic or device rules. Booleans use `or` / `and` / `¬` (la `aut` / `et` / `¬`). |
| `⇐` / `⇒` | left/right shift, unmasked: `x ⇐ n` is `x·2ⁿ`, `x ⇒ n` is `floor(x / 2ⁿ)`; a negative count is `E1057`. |
| `∼` / `¬` | on integers `∼ x` is width-free complement, `-x - 1`; on `bits[W]` (`1..=65535`, shorthands `b8`–`b512`), `words[N]`, and `pages[N]` it complements within that raw-bit width (`∼ true` is `E1173`); `¬` is the sole logical negation operator (booleans only; `¬` on integers or `bits[W]` is `E1884` pointing to `∼`, while `not` / `non` is an ordinary identifier in expression position). |
| `‥` / `…` / `exclusive` / `inclusive` / `reverse` / `step` | exclusive/inclusive ranges and their word forms (la `ante` / `usque` / `retro` / `per`); `step` supplies a positive integer stride (decimal carriers such as `d64` are rejected). All two-bound ranges are strictly ascending intervals and empty when inverted (`5 ‥ 0` is empty); `exclusive n` is empty for n ≤ 0, `inclusive n` for n < 0, and `inclusive 0` visits 0 once. `for reverse a ‥ b [step k]` / `for reverse a … b [step k]` walks `[a, b)` / `[a, b]` downward (`for reverse 0 … 10 step 4` yields `10, 6, 2`; `for reverse 1 … 5` yields `5, 4, 3, 2, 1`). Empty `reduce via` reductions yield the identity for `sum`/`product`/`count`/`all`/`any`, or `none` for `max`/`min`/`first`. Bounds and explicit step are evaluated once at entry; a non-positive step traps `range step must be positive` even on an empty range. |
| `⁇` (la word `vel`, en word `coalesce`) | nullable coalesce/default; it is not logical `or` (`1 or 2` is `E1113`). The glyph and the word share the tier; `faber format` preserves whichever spelling was authored. Binds tighter than `*`, so `n ⁇ 2 * 3` is `(n ⁇ 2) * 3`. A coalesce right side may carry a range tail (`a ⁇ 1 ‥ 5`), and `⁇ each` (la `⁇ singula`) fills every none cell of a shaped aggregate. `⊥` binds tighter: `f() ⊥ e ⁇ n` is `(f() ⊥ e) ⁇ n` — error recovery first, then optional unwrapping. ASCII `??` is refused (`E1851`). |
| `or` / `and` | logical OR / AND (la `aut` / `et`). |
| `ubi … ergo … secus` (en `when … then … else`) | the one value conditional: `ubi c ergo a secus b`; the glyphs `✓` `✗` (`c ✓ a ✗ b`) are temporary input compatibility. A scalar condition evaluates only the selected arm; a lifted mask evaluates both arms. Nesting in the condition or either arm is rejected; `?:` is not a conditional form; `?` still starts optional access. |
| `¶` | display-format operator: `value ¶ "spec"` renders to a string (en `string`, la `textus`); same glyph in every locale; binds looser than arithmetic, tighter than comparison; does not chain (`E0401`); the spec must be a literal. |
| `⊥` | default/fallback on a failing conversion or failable call: `↦ T ⊥ expr`, `call() ⊥ expr`. After a plain `←` it is `E0394`; `⇥ E` names an error type. |
| `←` / `↤` / `↦` | store, convert-then-store, explicit conversion. Prefer `↤` whenever the destination already fixes the type rather than repeating the type with `← … ↦ T`. For integer widths `↦` into `wrapping<W>` reduces and into `saturating<W>` clamps (the slot type must match); neither fails. A float `saturating<W>` clamps overflow and infinity to `[W.min_finite, W.max_finite]` and traps on NaN, exactly as `saturating<W, W.min_finite … W.max_finite>`. A `via Hint` clause carries a hint (`x ↦ u16 via le`). A float or `d64` into an integer needs `via floor|ceil|half_even|trunc` (bare is `E1367`). In a `↤` chain `⊥` attaches to the nearest `↤`. |
| `↠` / `↞` | elementwise type conversion for fixed-rank numeric or complex-element tensor, vector, and matrix values (both components on the CLIF host). `x ↠ Elem` preserves family and shape; `place ↞ x` requires the same family and shape. `via` and `⊥` apply per element. Same-family casts do not use the scalar arrows. |
| `let size N ← n` (la `sit magnitudo N ← n`) | the run-time signed-to-size lift, and it is explicit and checked at the store: a negative value reports a recoverable error, and a bare identifier is never a lift. The size is a write-once witness usable in tensor extents, where `size n` is the inline lift. Reading a size as an ordinary value is a safe read-only widening to `signed` (`N + 1`, `print N`). `const size N = 64` is the static form. See `corpus/reference/concept/size-law/size-law.fab`. |
| `⇇` | into, `target ⇇ value`: with tensor storage it writes the values of `value` into the existing storage of a writable tensor `target`; with a `Sink<T>` it adds one exactly typed item (e.g. `console.out ⇇ "§\n"(x)` after `import from "norma:console"`). The `(value, target)` pair decides (a statement, single, no chain; see Into in `references/grammar.md` for the rules). `←` rebinds, `⇇` writes in place or sinks. Tighter than assignment (`←`/`↤`/`↞`), looser than `when … then … else`. |
| `↑` / `↓` | postfix increment/decrement statements on an assignable place (not expressions); on a `let` it is `E1502`. |
| `∇` | postfix gradient selection; parses, but `check` rejects it with `E0888` until the autograd surface lands. |
| `∷` | static type ascription, a compile-time fact. A narrowing or signed/float-crossing ascription is `E1392` (use `↦`); a redundant one warns `W0018`. |
| `.` / `[]` / `?` / `?[` / `?(` / `!` / `![` / `!(` | member, index, optional-chain, and non-null-assertion suffixes. A member access on `T ∪ none` needs `?` or `!` (`E0539`); a nullable passed to a non-null slot checks and traps at run, so test with `⊨ none` or `⁇` first. |
| `then` (la `ergo`) / `∴` | `then` introduces one statement in control-flow arms, named callables and anonymous functions; `∴ expr` is `then return expr`. Reduce, sort and scan accept a block or `∴ expr`, which becomes `{ return expr }`. Bare void return uses `then return`. |
| `∑` / `∏` / `∀` / `∃` | `∑` (`U+2211`, `reduce via sum`), `∏` (`U+220F`, `reduce via product`), `∀` (`U+2200`, `reduce via all`), and `∃` (`U+2203`, `reduce via any`) are Mathematical Operators reduction glyph heads over `reduce` (`reducta`) sources (`∑ from xs let x ∴ 2 * x`). Greek `Σ` and `Π` remain ordinary identifiers. |
| `require … throw` / `reject … throw` (la `requirit … iace` / `reice … iace`) | guard statements: `require` throws into `⇥ E` when the condition is false; `reject` is the opposite and throws when the condition holds. The `throw` particle is required, and both need a declared `⇥ E` channel (`E0889`); neither is fatal `assert` (la `adfirma`). |
| `=` / `:` / `<` / `>` / `@` | compile-time defaults, labels, generic delimiters, annotations; never a runtime store or width-blind equality. |
| `∪` / `∩` | `T ∪ U` unions and `A ∩ B` nominal intersections in type position. Value-level set union/intersection are not admitted: `a ∪ b` is parse-refused, and the refusal names the enclosing construct — `E0397` as a statement or after a `let` initializer, `E0114` inside a call's argument list, `E0174` in `print` (la `nota`) arguments; they have no value semantics yet. |

Precedence, loosest to tightest: assignment (`← ↤ ↞`); `⇇`; `ubi … ergo … secus`; `or`; `and`; equality (`≡ ≢ ≅ ≇ ≈ ≉ ⊨ ⊭`);
comparison (`≺ ≻ ≼ ≽ ∈ ∉ ⊂ ⊆ ⊃ ⊇ ⊏ ⊑ ⊐ ⊒`); `¶`; `∨`; `⊻`; `∧`; `⇐ ⇒`; conversions (`↦ ↠`); ranges; `+ - ⊔ ⊓`;
`* / ÷ % ⋅ ⊙ ⊗ ⊘ ×`; `⁇` (word `coalesce` / la `vel`); unary (`- ∼ ¬ √ ∛ ∜` and math prefix words); postfix (`∷ . [] () ? ! ⊺ ⅈ ∇ ⊥`). In la, `or` and `and` are `aut` and `et`,
and the coalesce word is `vel`. So `1 ∨ 2 ≡ 3` is true, `1 ⇐ 2 + 1`
is 8, and `10 - 3 ⊔ 5` is 7. Confirm against the `grammar/sources/source.fg` expression productions
before relying on a corner. Group a value conditional used as a tighter operand:
`k * (when c then a else b)` (en).

List values reach exactness through a typed cast: `X ≡ ([…] ↦ list<signed>)`.

## Tensor glyph operators

Tensor/vector arithmetic is glyph operators; `⊘` requires identical shapes and
waits for its first device consumer, matching the `⊗` fail-closed posture.
Legal device glyphs are documented per admitted consumer. Exemplars:
`corpus/reference/operator-group/*/glyph-*.fab` and
`references/idioms.md`.

`t.length()` is the element count, `t.rank()` the number of extents and `t.norm()` the Euclidean norm (vectors have `norm()` too); `rank` and `norm` are spelled that way in every locale. Vectors and matrices lift the cataloged unary math methods (`abs`, `sqrt`, `rsqrt`, `sin`, …), fused `.fma(b, c)` (equal-shape float operands, single rounding), and `.lerp(b, t)` (scalar broadcast or equal-shape weight `t`) elementwise like tensors, and an untyped literal in a lifted comparison adopts the aggregate's element type (`corpus/behavior/register-lane/runner-lifts-unary-math-over-vector-lanes/main.fab`, `corpus/behavior/register-lane/runner-lifts-unary-math-over-matrix-cells/main.fab`, `corpus/behavior/register-lane/runner-lifts-comparisons-logic-and-select-over-registers-lane-by-lane/main.fab`). English edge-policy calls are `.edge<via clamp>()`, `.edge<via wrap>()` and `.edge<via reflect>()`; Latin keeps `.limes<…>()`, and `limes` in an English file is wrong (`corpus/reference/type/tensor/rank-norm.fab`, `corpus/reference/type/tensor-edge-shift-policies/edge-shift-policies.fab`).

## Error-conversion seam law

`@ conversion` (en) / `@ conversio` (la) marks one named standalone function,
the conversion-fn form, declaring one direct error-union pair: a source
error-union parameter and a destination error-union return (the compiler does
not check that both ends are unions; treat it as the convention). Each function
enrolls once in the shared conversion table, the same table the
compiler-shipped builtin rows use; it is a whole-source mapping seam, not a
general implicit conversion. A union declaration is pure fields plus variants. Working example:
`native/norma/exempla/error-conversio/`.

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
    return variant WireFailure { message ← err.message, inner ← err }
}
```

- At an **administrative boundary** (alias or re-export), declare the
  conversion function once and let a failable call propagate directly. Delete
  the repeated catch-and-reconstruct wrapper family.
- At a **trust boundary**, keep explicit matching in the conversion-function
  body. Preserve, narrow, or reject source variants deliberately.
- Name the source parameter `err` by convention across locales (an unbound
  `self` / la `ego` outside a method is `E0615`, whereas a live parameter or
  local named `self` / `ego` binds normally in expression position; inside a
  method it shadows the receiver with `W0038`).
- One row per concrete source→destination pair per scope. A duplicate pair is
  `E0556`, a generic function cannot key a row
  (`E0606`), and user rows may not shadow builtin rows. The
  function body is a pure re-presentation (no I/O or side effects) and stays
  callable by its declared name.
- The lookup is direct and fail-closed. A missing pair reports
  `E1136`; the table never composes a transitive
  A→B→C chain. A local `do { … } catch err { … }` (la `fac … cape`) sees the
  original source error.
- A failable `↦` or `↤` outside `main` must be handled: `⊥ default`, a local
  handler, or an enclosing `⇥ E` function (`E1138`;
  `main` is exempt and panics). A call into a `⇥ E2` caller converts only through
  a declared `@ conversion` row.

## Single-word bit methods

Concrete fixed-width integers (`signed[W]` with `2 ≤ W ≤ 64`, `unsigned[W]` with
`1 ≤ W ≤ 64`, `i8`–`i64`, `u8`–`u64`) and concrete raw bits (`bits[W]` with
`1 ≤ W ≤ 64`, `b8`–`b64`, `words[1]`/`words[2]`) provide seven pure bit methods
over their logical `W`-bit pattern:

- `.clz()`, `.ctz()`, `.ones()` — count leading zeros, trailing zeros, or set
  bits (`0` yields `W`, `W`, `0`). Returns same-width unsigned (`i32 → u32`,
  `signed[13] → unsigned[13]`) or same-width `bits[W]`.
- `.rotl(k)`, `.rotr(k)` — circular rotation modulo logical `W` (`k` is an
  integer; static negative `k` is `E1951`; negative dynamic signed `k` faults).
  Returns the receiver type.
- `.bswap()` — byte swap (`W % 8 == 0` required, else `E1949`). Returns the
  receiver type.
- `.reverse()` (la `inverte`) — exact `W`-bit reversal (pure value-returning on
  word bits, distinct from in-place mutating list `.reverse()`).

Bare `signed`/`signed`/`unsigned`/`inf` are rejected (`E1947`), oversized `W > 64`
or symbolic widths are rejected (`E1948`), and non-integer rotate counts are
rejected (`E1950`). Floating-point, decimal, and `wrapping`/`saturating` policy
wrappers do not admit these methods.
