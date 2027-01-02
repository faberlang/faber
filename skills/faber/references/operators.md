# Faber Operators and the Error-Conversion Seam

Scan aid, not a replacement for the live grammar. Every row reflects the live
`faber` binary (`en` locale, with stable Latin identities in parentheses where
helpful; word forms follow the active pack, glyphs are identical in every
locale). When this file and the repo disagree, the repo wins:
`grammar/sources/source.fg` and `corpus/reference/operator-group/`.

**Glyph law:** arrows mark runtime effects or typed boundaries. `←` stores,
`↢` awaits then stores (declaration initializer only: `let T x ↢ future`; never
an expression operator, and `↤` is refused on awaited bindings), `↤` converts
then stores, `↦` converts, `→` marks a return clause, function type, or finite function space
(`"5" → signed` is a parse error), and `⇥` names the error channel type. `=`
and `:` state compile-time facts or labels, never runtime stores. There is no
`x += 1`, `x++`, or `x = 5` statement; the only runtime store is `←`, with
postfix `↑` / `↓` as statements (not expressions).

## Operator Table

| Surface | Meaning and boundary |
| --- | --- |
| `+` `-` `*` `/` `%` | Add, subtract, multiply, floor-divide, floor-remainder; unary `-` negates. Host integer arithmetic widens across exact static widths (`u64 + u64 → u128`, `u64 - u64 → i128`) and checks width and store policy only at a store into a typed slot; device kernels cap integers at 64 bits. `/` floors (`-7 / 2` is `-4`); `%` takes the divisor's sign (`-7 % 2` is `1`). `+` concatenates strings only (`"x" + 1` is `E1260`). |
| `÷` | True division on every numeric family: `7 ÷ 2` is `3.5`. On integers, an explicit `f32` or `f64` destination stores in that width; with `_`, typed integer operands of at most 16 bits infer `f32` if any constant operand also fits in 16 bits, else `f64`; never an integer. Same precedence as `/`. |
| `⋅` `⊗` `⊙` `⊘` `×` | Tensor dot/matvec/matmul (rank dispatch), outer/Kronecker, Hadamard product, Hadamard divide, cross product. Shapes must match exactly with no broadcasting (`E1154`, `E1155`, `E1152`). `tensor * tensor` is rejected (`E1208`); use `⊙`. Glyphs are canonical; method twins (`.dot`, `.matmul`) also exist. A scalar operator lifts elementwise over a tensor. |
| `.dot4(b)` | Four-lane `i8`/`u8` vector dot product, independently signed or unsigned, returning `i32`; other widths and elements are `E1836`. |
| `.scaled(scales[, biases])` | Lazy block-scaled view of `tensor<Q, [N, K]>` weights (`Q` a plain integer or narrow float) as `tensor<S, [N, K]>`; `scales`/`biases` are `tensor<S, [N, G]>` with literal `G > 0` dividing `K`. Only `⋅` consumes it, fusing convert, scale, and bias into the tile load (`E1893`–`E1905`). |
| `.routed(ids, gates, x)` | Routed expert contraction: bank `[E, Out, In]`, ids and gates `[T, K]`, input `[T, In]`, result `[T, Out]`. Repeated ids contribute once per slot; invalid shapes or elements are `E1957`. |
| `⊺` | Postfix rank-2 transpose (batched on rank 3+: leading axes kept, last two swapped; rank-1 is `E1162`). |
| `⊔` / `⊓` | Infix maximum/minimum, additive tier, left-associative; chains on scalars or tensors express elementwise clamp (`x ⊔ lo ⊓ hi`). Whole-tensor reductions use `reduce via max from` / `reduce via min from` (`reducta via maxima` / `reducta via minima`) over a shaped tensor/matrix or written range (`list` is `E1027`; empty-possible results return `T ∪ none` unless coalesced with `⁇` / `coalesce`). |
| `⌊x⌋` / `⌈x⌉` / `⌊x⌉` | Floor, ceiling, and nearest (half-even, preserving `-0.0`), infallible twins of `.floor()`, `.ceiling()`, and `.round()` (`.truncate()` rounds toward zero). On scalar floats/`d64` and float `tensor`/`vector`/`matrix`, they yield an uncommitted whole number: unconstrained defaults to `signed`, an integer destination materializes directly with its width/policy, and a float destination or peer (`tf - ⌊tf⌋`) stays float without an `i64` detour. `.sign()` lifts elementwise keeping the float element type; integer shaped operands report `E1280`. `⌈x⌋` is `E0378`. |
| `√` `∛` `∜` | Spaced radical prefixes binding like unary `-` / `∼` (`√ x + 1` is `(√ x) + 1`): `√` is `.sqrt()` (floats, float tensors, and `d64`/bare `decimal` — half-even at the operand's scale, negative faults; a signed integer or non-`d64` decimal is `E0547`), `∛` is real cube root `.cbrt()` (`∛ -8.0` is `-2.0`), `∜` is `.sqrt().sqrt()` (NaN for negative floats, fatal fault for negative `d64`). Locale-invariant glyphs with no word twin. |
| `π` | Exact real literal rounded once into its receiving width. `ℯ`, `ⅇ`, and `𝑒` normalize to ordinary identifier `e`; use `exp 1.0`, `exp x`, or `x.exp()`. |
| Math prefix words & float math | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `sigmoid`, `rsqrt`, `exp`, `ln`, and `abs` read as `x.method()` in a unary slot, binding like unary `-` (unreserved; a same-named binding refuses the prefix form with `E0504` — reach the builtin via `x.sin()`). Method-only float/shaped intrinsics also include `.exp2()`, `.expm1()`, `.log2()`, `.log10()`, `.log1p()`, `.sincos()` (scalar float `[sin, cos]` pair), `.gelu()`, `.silu()`, `.fma(b, c)`, `.ldexp(k)`, `.lerp(b, t)`, `y.atan2(x)`, and `y.hypot(x)`. See [Math prefix words](grammar.md#math-prefix-words). |
| `.cross_entropy(ids[, weights])` | Fused device loss for `f32` logits `[B, V]`, `i32`/`u32` class IDs `[B]`, and optional `f32` row weights `[B]`. Returns a scalar weighted mean (unit weights if omitted) with gradients only for logits. Zero weights skip IDs/logits with exact zero gradients; invalid active IDs, negative/non-finite weights, overflow, or zero total fault. |
| `.argmax()` / `.argmin()` | Zero-arg forms are list-only (tensors give `E0547`); rank-2+ tensors take `.argmax(axis k)` / `.argmin(axis k)`. First-index tie law; empty source yields `null`; NaN never wins against a number (all-NaN keeps index 0). Result is `signed ∪ none`; storing directly into plain `signed` is `E0974`. |
| `≡` / `≢` | Exact equality and its negation. Integer values compare exactly across widths, signedness, ranges, and store policies (`i64` `-1 ≢ u64` max); other operands require matching types (`T ∪ none` vs `T` is `E0872`); raw bits are not integers. |
| `≅` / `≇` | Promoted-exact equality: numeric widths join losslessly (`i8` `-1 ≇ u64` max); text compares by scalar sequence across `string`, `ascii`, and bounded variants. On lists, tensors, vectors, and matrices, compares whole values and returns one `bool` (aggregate-to-scalar is refused). Prefer `≡` when operand types already match (`W0065`). |
| `≈` / `≉` | Fuzzy equality: relative `1e-9`, absolute `0` (`0.0 ≈ 1e-13` is false) in the operands' joined precision. Between integers of any width (including `inf`), the exact rule is `10⁹ · |a − b| ≤ max(|a|, |b|)`. On tensors, vectors, and matrices, returns a whole-value `bool` (list `≈` is `E1263`). |
| `.eq(rhs)` / `.neq(rhs)` | Elementwise exact equality masks for numeric tensors, vectors, and matrices (same shape or scalar broadcast); reduce a mask with `reduce via all` / `reduce via any` before branching. |
| `⊨` / `⊭` | Pure type satisfaction and its negation (equality precedence, locale-invariant). Right side is always a type or union type set (`x ⊨ signed ∪ string`, `x ⊭ none`), never a value (`x ⊨ 3` is a parse error, `b ⊨ true` is `E1133`). Null type test is `x ⊨ none` (la `x ⊨ nihil`; `x ⊨ null` is `E0427`); null value comparison is `x ≡ null`. Narrows union types in taken/else branches. |
| `.finite()` / `.infinite()` / `.nan()` | Zero-argument `→ bool` classification methods on float scalars (`f16`, `bf16`, `f32`, `f64`, `float`, and policy/ranged floats). Single evaluation of receiver on host and inside `kernel` device reductions. |
| `≺` / `≻` / `≼` / `≽` | Less-than, greater-than, inclusive ordering; ASCII `<` / `>` are generic delimiters only (`E0381` in comparison position). On shaped aggregates, produces a shaped boolean mask. |
| `⊏` / `⊑` / `⊐` / `⊒` | Fused whole-aggregate all-element comparisons on numeric `tensor`, `vector`, and `matrix` at the comparison tier, backed 1-for-1 by `.below`, `.beloweq`, `.above`, and `.aboveeq` (untranslated across all locales). Returns one scalar `bool` without allocating a mask (`a ⊏ b` is all-strict `a_i < b_i`; any NaN yields `false`; empty shapes yield `true`). Accepts equal-shape same-family numeric pairs or scalar broadcasts in either direction (`0.0 ⊑ probs`, `scales ⊐ 0.0`); mismatches report `E1726`–`E1730`. |
| `∈` / `∉` / `∋` / `∌` | Symmetric membership (`x ∈ C` / `x ∉ C`) and reverse membership (`C ∋ x` / `C ∌ x`) at the comparison tier (no ASCII alias). Tests collections (`x ∈ [v1, v2]`, `x ∈ set`, map/ledger keys `k ∈ map`), ranges (`x ∈ a ‥ b`, `x ∈ 0 … 10`), nominal/dependent spaces, and literal case-sensitive contiguous substring containment over text (`"bird" ∈ "Bluebird"`, `"Bluebird" ∋ "bird"`; lists of strings still compare whole elements). Bounds checks prefer `x ∈ lo … hi`. On the CLIF host path, each operand evaluates once (no general order is claimed for unverified targets): forward nontext collection membership (`∈` / `∉` on `list`, `set`, `map`, `ledger`) evaluates the RHS collection receiver before the LHS probe (legacy host path, `#4958`), whereas forward text (`"bird" ∈ s`), forward range (`x ∈ a ‥ b`), and all reverse containment (`∋` / `∌` on collections, ranges, and text) evaluate LHS then RHS in written left-to-right order. |
| `⊂` / `⊆` / `⊃` / `⊇` | Set and unit-step range inclusion (strict subset, subset-or-equal, strict superset, superset-or-equal) at the comparison tier (no ASCII alias), backed 1-for-1 by `.subset`, `.subseteq`, `.supset`, and `.supseteq` on matching `set<T>` or `range<T>` pairs. On ranges, compares represented point sets (normalizing `…` vs `‥` and empty ranges without overflow). Invalid operands report `E1773`, type mismatches `E1774`, stepped ranges `E0907`. |
| `∨` / `⊻` / `∧` | Bitwise OR, XOR, AND on integers and matching raw-bit widths `bits[W]` (`1..=65535`, shorthands `b8`–`b512`), `words[N]`, and `pages[N]`. Booleans use `or` / `and` / `¬` (la `aut` / `et` / `¬`). |
| `⇐` / `⇒` | Left/right shift: on integers unmasked (`x ⇐ n` is `x · 2ⁿ`, `x ⇒ n` is `floor(x / 2ⁿ)`); on `bits[W]` and `words[N]` masked to width `W` (shift `≥ W` yields zero). Negative count is `E1057`. |
| `∼` / `¬` | `∼ x` is width-free complement (`-x - 1`) on integers and `W`-bit complement on `bits[W]`, `words[N]`, `pages[N]` (`∼ true` is `E1173`). `¬` is the sole logical negation operator (booleans only; `¬` on integers or bits is `E1884` pointing to `∼`). |
| `‥` / `…` / `exclusive` / `inclusive` / `reverse` / `step` | Half-open/inclusive ranges and head words (la `ante` / `usque` / `retro` / `per`); `step` supplies a positive integer stride. Two-bound ranges are strictly ascending and empty when inverted (`5 ‥ 0` is empty); `exclusive n` is empty for `n ≤ 0`, `inclusive n` for `n < 0`, and `inclusive 0` visits `0` once. Walk downward with `for reverse a ‥ b [step k]` / `for reverse a … b [step k]` (`for reverse 0 … 10 step 4` yields `10, 6, 2`). Empty `reduce via` yields the identity for `sum`/`product`/`count`/`all`/`any`, or `none` for `max`/`min`/`first`. Bounds and step evaluate once at entry; non-positive step traps unconditionally even when empty. |
| `⁇` (en `coalesce`, la `vel`) | Nullable coalesce/default; not logical `or` (`1 or 2` is `E1113`). Glyph and word share the tier (`faber format` preserves authored spelling). Binds tighter than `*` (`n ⁇ 2 * 3` is `(n ⁇ 2) * 3`), tighter-than-coalesce `⊥` (`f() ⊥ e ⁇ n` is `(f() ⊥ e) ⁇ n`). Supports range tails (`a ⁇ 1 ‥ 5`) and `⁇ each` (la `⁇ singula`) for shaped aggregates. ASCII `??` is `E1851`. |
| `or` / `and` | Logical OR / AND (la `aut` / `et`). |
| `when … then … else` (la `ubi … ergo … secus`) | Single-level value conditional. A scalar condition evaluates only the selected arm; a lifted mask evaluates both arms. Nesting in condition or arms is rejected; `?:` is `E0383`. Group inside tighter operands: `k * (when c then a else b)`. |
| `¶` | Display-format operator: `value ¶ "spec"` renders to `string` (same glyph in every locale; binds looser than arithmetic, tighter than comparison; does not chain `E0401`; spec must be a literal). |
| `⊥` | Inline fallback on a failable conversion or call (`↦ T ⊥ expr`, `call() ⊥ expr`, `flush() ⊥ pass`). After plain `←` it is `E0394`; `⇥ E` names an error type only. |
| `←` / `↤` / `↦` | Store, convert-then-store, explicit conversion. Prefer `↤` whenever the destination fixes the type rather than `← … ↦ T`. Integer `↦ wrapping<W>` reduces and `↦ saturating<W>` clamps (infallible). Float `saturating<W>` clamps overflow/`±∞` to `[W.MIN, W.MAX]` and traps NaN. `via Hint` carries an encoding/rounding hint (`x ↦ u16 via le`; float/`d64` to int requires `via floor\|ceil\|half_even\|trunc`, else `E1367`). In a `↤` chain, `⊥` attaches to the nearest `↤`. |
| `↠` / `↞` | Elementwise width conversion for fixed-rank numeric or complex `tensor`, `vector`, and `matrix` values. `x ↠ Elem` preserves family and shape; `place ↞ x` uses destination type and requires matching family and shape. `via` and `⊥` apply per element. |
| `let size N ← n` (la `sit magnitudo N ← n`) | Explicit checked run-time signed-to-size witness (negative value is a recoverable error; usable in tensor extents, where `size n` is the inline lift). Reading a `size` as an ordinary value widens to read-only `signed` (`N + 1`, `console.out ⇇ "§\n"(N)`). `const size N = 64` is the static form. |
| `⇇` | Into statement (`target ⇇ value`): with writable tensor storage, writes values into existing storage in place; with a `Sink<T>`, appends one exactly typed item (e.g. `console.out ⇇ "§\n"(x)` after `import from "faber:console"`). Single statement, no chain (`E0393`); tighter than assignment (`←`/`↤`/`↞`), looser than `when … then … else`. |
| `↑` / `↓` | Postfix increment/decrement statements on an assignable place (not expressions); on `let` it is `E1502`. |
| `∇` | Postfix gradient selection (parses; currently rejected at check with `E0888`). |
| `∷` | Static type ascription (compile-time fact). Narrowing or family-crossing ascription is `E1392` (use `↦`); redundant ascription warns `W0018`. |
| `.` / `[]` / `?` / `?[` / `?(` / `!` / `![` / `!(` | Member, index, optional-chain, and non-null assertion suffixes. Accessing a member on `T ∪ none` requires `?` or `!` (`E0539`); passing a nullable to a non-null slot checks and traps at run time. |
| `then` (la `ergo`) / `∴` | `then` introduces one statement in control-flow arms, named callables, and anonymous functions; `∴ expr` is `then return expr`. Reduce, sort, and scan accept a block or `∴ expr`. Bare void return uses `then return`. |
| `∑` / `∏` / `∀` / `∃` | Reduction glyph heads (`U+2211`, `U+220F`, `U+2200`, `U+2203`) for `reduce via sum` / `product` / `all` / `any` (`∑ from xs let x ∴ 2 * x`). Greek `Σ` and `Π` remain ordinary identifiers. |
| `require … throw` / `reject … throw` (la `requirit` / `reice`) | Guard statements requiring a declared `⇥ E` channel (`E0889`): `require` throws when false; `reject` throws when true. Distinct from fatal `assert` (la `adfirma`). |
| `=` / `:` / `<` / `>` / `@` | Compile-time defaults/facts, labels, generic delimiters, annotations; never runtime stores or comparisons. |
| `∪` / `∩` | Type-level union `T ∪ U` and nominal intersection `A ∩ B`. Value-level `a ∪ b` is parse-refused (`E0397` / `E0114`). |

**Precedence (loosest to tightest):**
1. Assignment: `←` `↤` `↞`
2. Into: `⇇`
3. Value conditional: `when … then … else` (`ubi … ergo … secus`)
4. Logical OR: `or` (`aut`)
5. Logical AND: `and` (`et`)
6. Equality & type test: `≡` `≢` `≅` `≇` `≈` `≉` `⊨` `⊭`
7. Comparison, membership, inclusion, shaped compare: `≺` `≻` `≼` `≽` `∈` `∉` `∋` `∌` `⊂` `⊆` `⊃` `⊇` `⊏` `⊑` `⊐` `⊒`
8. Display format: `¶`
9. Bitwise OR: `∨`
10. Bitwise XOR: `⊻`
11. Bitwise AND: `∧`
12. Shifts: `⇐` `⇒`
13. Conversions: `↦` `↠`
14. Ranges: `‥` `…`
15. Additive & extrema: `+` `-` `⊔` `⊓`
16. Multiplicative & tensor products: `*` `/` `÷` `%` `⋅` `⊙` `⊗` `⊘` `×`
17. Coalesce: `⁇` (`coalesce` / `vel`)
18. Unary: `-` `∼` `¬` `√` `∛` `∜` and math prefix words
19. Postfix: `∷` `.` `[]` `()` `?` `!` `⊺` `ⅈ` `∇` `⊥`

So `1 ∨ 2 ≡ 3` is true, `1 ⇐ 2 + 1` is `8`, and `10 - 3 ⊔ 5` is `7`. Group a
value conditional inside a tighter operand: `k * (when c then a else b)`.

## Tensor Glyph Operators

Tensor/vector arithmetic uses glyph operators; `⊘` requires identical shapes.
`t.length()` is the total element count, `t.rank()` the number of extents, and
`t.norm()` the Euclidean norm (`rank` and `norm` stay untranslated across
locales). Vectors and matrices lift unary math methods (`abs`, `sqrt`, `rsqrt`,
`sin`, `exp2`, `log2`, …), fused `.fma(b, c)`, and `.lerp(b, t)` elementwise
like tensors, and an untyped literal in a lifted comparison adopts the
aggregate's element type. Edge policies in English are `.edge<via clamp>()`,
`.edge<via wrap>()`, and `.edge<via reflect>()` (Latin `.limes<…>()`). See
`corpus/reference/type/tensor/rank-norm.fab` and
`corpus/reference/type/tensor-edge-shift-policies/edge-shift-policies.fab`.

## Error-Conversion Seam Law

`@ conversion` (la `@ conversio`) marks one named standalone function declaring
a direct error-union conversion pair: a concrete source error parameter and a
concrete destination error return. Each function enrolls once in the shared
conversion table alongside compiler-shipped builtin rows. Working example:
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

@ public
@ conversion
fn from_wire_error(WireError err) → BoundaryError {
    return variant WireFailure { message ← err.message, inner ← err }
}
```

- At an **administrative boundary**, declare the conversion function once and
  let failable calls propagate directly instead of repeating catch-and-rewrap
  boilerplate.
- At a **trust boundary**, match explicitly in the conversion body to preserve,
  narrow, or reject source variants deliberately.
- Name the source parameter `err` by convention across locales.
- One row per concrete `Source → Destination` pair per scope. Duplicates are
  `E0556`, generic functions cannot key a row (`E0606`), user rows cannot
  shadow builtin rows, and the declaring module must own, define, or re-export
  the source or destination type. The body must be a pure re-presentation (no
  I/O or side effects) and remains callable by its declared name.
- Lookup is direct and fail-closed: a missing pair is `E1136` (no transitive
  `A → B → C` chaining). A local `do { … } catch err { … }` sees the original
  source error before conversion.
- A failable `↦` or `↤` outside `main` must be handled (`⊥ default`, local
  `do/catch`, or enclosing `⇥ E`, else `E1138`; `main` is exempt and traps).

## Single-Word Bit Methods

Concrete fixed-width integers (`signed[W]` with `2 ≤ W ≤ 64`, `unsigned[W]`
with `1 ≤ W ≤ 64`, `i8`–`i64`, `u8`–`u64`) and concrete raw bits (`bits[W]` with
`1 ≤ W ≤ 64`, `b8`–`b64`, `words[1]`/`words[2]`) expose seven pure bit methods
over their logical `W`-bit pattern:

- `.clz()`, `.ctz()`, `.ones()` — count leading zeros, trailing zeros, or set
  bits (`0` yields `W`, `W`, `0`). Returns same-width unsigned (`i32 → u32`,
  `signed[13] → unsigned[13]`) or same-width `bits[W]`.
- `.rotl(k)`, `.rotr(k)` — circular rotation modulo logical `W` (`k` is an
  integer; static negative `k` is `E1951`; dynamic negative signed `k` faults).
  Returns the receiver type.
- `.bswap()` — byte swap (`W % 8 == 0` required, else `E1949`). Returns the
  receiver type.
- `.reverse()` (la `.inverte()`) — exact `W`-bit reversal (pure value-returning
  on word bits, distinct from in-place mutating list `.reverse()`).

Bare `signed`/`unsigned`/`inf` are rejected (`E1947`), oversized `W > 64` or
symbolic widths are rejected (`E1948`), and non-integer rotate counts are
rejected (`E1950`). Floating-point, decimal, and `wrapping`/`saturating` policy
wrappers do not admit these methods.
