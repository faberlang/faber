# Numeric model

## Integer sign domains: signed and unsigned

Faber names integer types by their sign domain. `signed` (Latin `signatus`) admits negative and nonnegative exact integer values; `unsigned` (Latin `insignatus`) admits only nonnegative values. The retired spellings `int` (English) and `numerus` (Latin) are refused with `E1980` (`IntTypeSpellingRetired`), which points at the active signed surface and explains the signed/unsigned choice.

## Why signed and unsigned, not int/uint

- **`int` conflates two independent axes.** It says neither whether negatives are allowed nor how wide the storage is; across hosts `int` means 32 bits, 64 bits, or an implementation-chosen natural width. Faber's expression-side numbers are exact mathematical values with no width of their own. Width belongs to a separate layer (`i64`, `u32`, `signed[W]`, `unsigned[W]`, `inf`) or to target lowering.
- **`unsigned` states a nonnegative invariant in the type.** Counts, sizes, indices, ranges like `0 ‥ N`, and extents cannot be negative. Keeping that fact in the type lets the compiler and every target omit negative-domain checks; using `signed` for a provably nonnegative range would discard the fact and force checks downstream. `signed` remains the right domain when a value may be negative.
- **`uint` repeats `int`'s problem.** It would still hide the width and keep `int` as an implicit signed default. `signed` and `unsigned` are symmetric domain names that compose with explicit widths and store policies.

## Layers and interaction with store policies

Integer types have three orthogonal layers:

1. **Sign domain:** `signed` or `unsigned`.
2. **Width or representation:** bare defaults (`signed` defaults to `i64` and `unsigned` to `u64` on the host), fixed widths (`signed[W]`/`unsigned[W]`, `i8`…`i512`, `u8`…`u512`), or the unbounded integer `inf`.
3. **Destination store policy:** `trapping` (also the bare-width default), `saturating`, or `wrapping`, optionally refined by a range (`lo ‥ hi` half-open, `lo … hi` inclusive).

Expression arithmetic is exact ("math in the ether"). `+`, `-`, and `*` compute the exact mathematical result and widen across static containers; the destination applies its policy once when the value is stored. Sign domain does not choose arithmetic behavior by itself: an `unsigned` cell does **not** wrap on underflow the way C unsigned arithmetic does. Modular behavior is always the explicit `wrapping<W>` store policy. Conversely, `trapping`, `saturating`, and `wrapping` describe stores into a destination cell, not the value read out of it.

- **`trapping<W>`** checks the exact value at the store and aborts when it does not fit. With a range, it checks both ends; for floats, trapping rejects non-finite values, and `NaN` is never in any range.
- **`saturating<W>`** clamps once at the store to the width or range. For a float range with half-open `‥ ∞`, `+∞` clamps to the width's maximum finite value, while `saturating` still traps on `NaN` because there is no position to clamp it to.
- **`wrapping<W>`** reduces the exact value modulo the width or range span (`hi - lo` offset by `lo` for `lo ‥ hi`). Wrapping over a float is refused by name.
- **Ranges refine the destination and must respect the sign domain.** A negative lower bound such as `-1 ‥ 5` is refused on an unsigned width; integer widths, ranges, and witness ends intersect, and an empty intersection fails every store under every policy, including `saturating` and `wrapping`. Float ranges distinguish `0.0 ‥ ∞` (excludes `+∞`) from `0.0 … ∞` (includes `+∞`); `-0.0` equals `0.0` for bounds and is preserved when already in range. `inf` is an unbounded integer, never the float `∞`.

This separation is why a sign-domain word is the right name instead of a width word: changing `unsigned` to `signed` changes which values are representable; changing `u8` to `saturating<u8>` changes what happens at a store; changing the range narrows where that store policy applies.

## TypeScript integer numeric model

The TypeScript backend implements 64-bit integer cells with a split carrier rather than mapping every integer to `bigint`. This preserves a fast JavaScript-number path for ordinary values while keeping integer cells exact beyond JavaScript's safe-integer range. It changes only the backend representation; Faber's integer semantics and source syntax are unchanged.

The operator ruling of 2026-11-05 reverses the earlier TypeScript-only rule that bounded integers outside ±(2^53−1) trap. The limit now selects the carrier, not the integer cell's range: the cell's declared width and trapping, wrapping or saturating store policy still determine which values it can hold.

## Carrier capability matrix

| Faber integer cell | TypeScript carrier | Range and behavior |
| --- | --- | --- |
| `i8`–`i32`, `u8`–`u32` | `number` | Values remain numbers; normal width and store-policy checks apply. |
| `i64`, `u64`, bare `signed` / `unsigned` (defaults `i64` / `u64`) | `number | bigint` | Exact values in [−(2^53−1), 2^53−1] use `number`; exact values outside that interval use `bigint`, subject to the cell's signed/unsigned 64-bit bounds and store policy. |
| `inf` | `bigint` | Unbounded integer values use the existing always-BigInt carrier. |

The split applies to trapping, wrapping and saturating 64-bit integer cells. Narrower integer cells stay on `number`; the implementation does not make every numeric cell a BigInt.

## Operations and boundaries

The shared TypeScript exact-integer helpers keep operations on `number` while the operands and result remain safe integers. They use BigInt arithmetic before an operation could round, then normalize exact results back to `number` inside the safe range and retain `bigint` outside it. Promotion preserves the runner's bounded exact-intermediate envelope [−2^63, 2^64−1]: a trapping or saturating arithmetic chain still reports `integer overflow` if an intermediate leaves that envelope, even if a later operation would bring it back. Stores enforce the destination width and policy. Integer/float comparisons compare the represented integer against the exact binary floating-point value rather than coercing a wide integer to an inexact `number`. Integer/integer `≈` uses the exact scaled relative-tolerance rule, without a float detour.

JavaScript APIs that require numeric indexes or numeric arguments receive normalized numeric values at the boundary (including array indexing, `Math` calls and typed-array access). Structural numbers such as tensor dimensions and regex capture positions remain numbers; promoting an integer cell does not change those host API contracts. These conversions are local to the API boundary, not a conversion of the stored integer cell back to an inexact number. Process exit statuses are checked against 0–255 on the exact carrier before conversion to `number`, for both synchronous and asynchronous entry blocks. Checked integer conversions likewise accept either carrier and preserve wide results for a 64-bit destination; only a narrower destination converts the range-checked result to `number`.

JSON is a separate boundary: its BigInt-aware codec emits large integer payloads as unquoted JSON number tokens. It does not stringify them as quoted decimal strings or silently round them through `number`.

This representation is deliberately different from `inf`: a bounded 64-bit cell can contain only its declared range, and its ordinary safe-range path remains a JavaScript number. It is also different from the former TypeScript behavior, where bounded integer computations outside ±(2^53−1) trapped with `integer overflow`.

## Evidence

With a branch-built `faber` and TypeScript compiler, the focused behavior rows passed on `--target ts`:

- `exact-integer/integer-float-comparison-is-exact`
- `fractus/runner-runs-fractus-approximata-fixture` (includes large `i64` and `u64` literals)
- `numerus-faults/runner-shifts-numerus-by-exact-width-in-range` (the exact `2^63` result)
- `saturating-word/saturating-64-bit-widths-clamp-exactly`

The TypeScript `map-histogram` and `list-sort` benchmark rows also pass with their former TypeScript known-failure pins removed; their generator intermediates exceed the safe-number range while their stored values and checksums remain exact.

## Float model: host and kernels (operator ruling 2026-11-21)

Host code and kernel code round differently on purpose.

## Host

A float expression computes in `f64` and rounds once, at the store. `f64` is the ceiling: an `f64` expression rounds per operation, with no double-double. A literal-only expression already folds exactly.

The store is where a value lands in a typed place:

- `let` and `mut` bindings and assignments;
- struct fields and list or tensor elements;
- call arguments and returned values;
- `print` and a method receiver.

A comparison is not a store: both sides compare as exact `f64`, so `a * b ≻ c` over `f32` compares the unrounded product. A math call (`sin`, `radix`, ...) counts as one rounding operation: alone it is unchanged, inside a larger expression it computes in `f64` with the rest.

A single operation is identical in both models, because binary64 carries a binary32, binary16 or bfloat16 operation without double rounding. Only trees of two or more rounding operations (or a comparison over one or more) are rewritten.

### Where it lives

The rewrite is the HIR pass `float_widen` (`crates/radix-semantic/src/passes/float_widen.rs`), run by `qualify_for_target` after the literal fold. It lifts each leaf to `f64` exactly, types the interior nodes `f64`, and wraps the root in a conversion back to the declared type, which is the store. Every executable host route (clif-jit, Rust, C, Go, TypeScript, Swift) sees the same rewritten tree, so none needs its own widening. The Faber and FHIR targets keep the authored form.

Left per-operation by design: kernel and `nucleum_fragment` bodies, device helpers, and generic callables (instantiated at MIR lowering). Python does not round `f32` stores at all, an older gap this pass does not change.

### Float store policies (unranged and ranged)

Float store cells govern what happens when a value lands in a typed float slot or explicit conversion (`↦`); arithmetic over a cell computes without trapping or clamping per operation.

- **Unranged cells** (`trapping<W>`, `saturating<W>`): `saturating<W>` is identical to `saturating<W, W.min_finite … W.max_finite>`: it clamps finite overflow and `±∞` to `W.max_finite` (and underflow / `-∞` to `W.min_finite`, preserving signed `-0.0`) and traps on NaN. `trapping<W>` is `trapping<W, W.min_finite … W.max_finite>`: it checks at the store or conversion and traps on any non-finite value (±∞ or NaN).
- **Ranged cells** (`trapping<W, lo…hi>`, `trapping<W, lo‥hi>`, `saturating<W, lo…hi>`, `saturating<W, lo‥hi>` across `f16`, `bf16`, `f32`, `f64`, and parameterized `float[S, E, M]`): a range refines any binary float width with two limits checked at the store or conversion. See [`parameterized-floats.md`](parameterized-floats.md) for the complete parameterized binary float encoding, store-policy, `.ldexp(k)`, and target-support contract.
  - **`trapping<W, lo…hi>` / `trapping<W, lo‥hi>`:** traps if the stored value lies outside the range or is NaN (NaN is never in range).
  - **`saturating<W, lo…hi>` / `saturating<W, lo‥hi>`:** clamps out-of-range values into the range (for half-open `‥hi`, the upper clamp bound is the next representable float below `hi` at the cell's width, so `‥∞` clamps to `MAX`), and **traps on NaN** (operator ruling 2026-11-24: NaN has no position to clamp to and never becomes a number).
  - **`wrapping` over any float width** is refused by name (`SEM008:modular_word_unsigned_width_required`).
  - **IEEE bounds and zero:** `∞` and `-∞` are IEEE infinities (`0.0…∞` includes `+∞`, `0.0‥∞` excludes it so `trapping<f64, 0.0‥∞>` means finite and non-negative). Comparisons follow IEEE: `-0.0` equals `0.0`, lies inside `0.0…1.0`, and is preserved as `-0.0` by clamping when already in range.
  - **Kernels:** ranged float cells are currently refused in kernels by name (`SEM008:nucleum_ranged_policy_not_built`).

### Complex floating-point values (`complex<T>`, `cf32`, `cf64`)

First-class scalar complex values pair two signed IEEE binary float components (`re`, `im`) of any bare signed binary float format (`f16`, `bf16`, `f32`, `f64`, or signed `float[E, M]` with `M ≥ 1`), with width sugars `cf32` (`complex<f32>`) and `cf64` (`complex<f64>`). See [`complex.md`](complex.md) for the complete component contract, constructors, elementary math, `via le|be` binary layout, and target support matrix.

### Parameterized fixed-point decimals (`decimal[W, S]` / `decimal[S]`, bare `decimal`, `<decimal D>`)

Parameterized decimals generalize `d64` (`decimal[64, 8]` ≡ `decimal[8]`) to any `W`-bit signed two's-complement carrier scaled by `10^-S` satisfying `W ∈ 2..=64`, `S ≥ 0`, and `10^S ≤ 2^(W - 1) - 1` (e.g. `decimal[2]` for 64-bit currency, `decimal[32, 2]` for 32-bit currency). Bare `decimal` (`la`: `decimalis`) defaults to `d64` on the host and is refused in kernel signatures/bodies and `<decimal D>` instantiations. Generic `<decimal D>` admits all concrete `decimal[W, S]` widths (including `d64`) and refuses bare `decimal` and non-decimal types. Intermediates remain exact via the existing arbitrary-precision/128-bit decimal engine; stores round half-even to scale `S` and trap outside `[-2^(W-1), 2^(W-1)-1]`. Exact-width raw-bits bitcasts (`decimal[W, S] ↔ bW`) reinterpret the signed carrier bits. Execution of custom `decimal[W, S]` is shipped on CLIF, CLIF-JIT, and the MIR interpreter; other executable targets decline by name (`param_decimal_width_target_unsupported`).

## Kernels

Every printer and device, `--device cpu` included, rounds floats per operation at their declared width. Fused multiply-add and reduction reordering are allowed at the default tier (`--deterministic` pins both). Results are judged by the tolerance policy, so a kernel case checks its output within tolerance, never byte for byte against a host value.

Kernels widen integers by the same lossless join as host arithmetic, and a kernel refuses an implicit float join that would yield `f64` (`kernel_float_widening_requires_conversion`; write `x ↦ f64`).

## Evidence

- `corpus/reference/type/f32/float-f32-round-once` (probes)
- `corpus/behavior/host-float-round-once/` (field, element, argument, comparison, math call, kernel within tolerance)
- `corpus/reference/literal/float-fold` (literal folding and `f64` per operation)

## Raw-bits decisions

The parameterized `bits[W]` family (`W ∈ 1..=65535`, static `size` expressions including `size` generics such as `bits[S + E + M]` or `bits[32 * N]`) is the source-level raw-bits family. Power-of-two shorthands `b8` ≡ `bits[8]`, `b16` ≡ `bits[16]`, `b32` ≡ `bits[32]`, `b64` ≡ `bits[64]`, `b128` ≡ `bits[128]`, `b256` ≡ `bits[256]`, and `b512` ≡ `bits[512]` are the sole bare short markers; bare `bits` without `[W]` is not a concrete type (only the generic kind-parameter head `<bits B>`, which admits all `bits[1..=65535]`). A byte string is `lista<b8>`.

- **C3, `octetus`.** Retired with the byte word. There is no alias: `b8` is raw bits and `u8` is a number. The word is no longer a type, so using it in a type position is an ordinary unknown type (`SEM002` `unknown_type`); `corpus/reference/reject/list-b8/octetus-retired-reject.fab` pins that diagnostic.
- **C7, windows.** A `[lo ‥ hi]` window is a list operation available on every `lista<T>`, not a byte-list special case. Endian decoding and encoding remain the `lista<b8>` rows.
- **P1, operations.** A `bits[W]` has equality, ordering by its unsigned bit pattern, and the bit operations (`∧ ∨ ⊻ ¬ ⇐ ⇒`) masked cleanly to `W` bits every operation; it has no arithmetic and does not mix with a number without `↦`.
- **P2, literals.** An integer literal in a `bits[W]` cell takes the cell's type when it fits `0..2^W`, so `b8 v ← 0x7f`, `bits[4] n ← 0x0f`, and `buf[0] ≡ 0x7f` stay legal without a conversion.
- **P3, text.** `lista<b8> ↦ textus` is UTF-8 decode and can fail. `lista<b16> ↦ textus` is UTF-16 decode and `lista<b32> ↦ textus` is UTF-32 decode; both can fail, and the reverse `textus ↦ lista<bN>` is the infallible encode. Width 64 and non-byte widths have no text row.
- **P4, universal exact-width bitcasts & neutral markers.** `bits[W]` means raw bits, not Unicode, integer, or float; the meaning belongs to `↦`. Exact-width scalar bitcasts are admitted whenever total bit widths match: `signed[W] ↔ bits[W]`, `unsigned[W] ↔ bits[W]`, and `float[S, E, M] ↔ bits[S + E + M]` (including sub-byte floats such as `float[2, 1] ↔ bits[4]` and `float[3, 2] ↔ bits[6]`, as well as `u16 ↔ b16 ↔ f16`), both concretely and symbolically across `size` generics. Non-byte `tensor<bits[W], …>` packs into dense `u32` words (`PackedWords`), matching `tensor<uK, …>` / `tensor<iK, …>`.
- **P5, byte order.** A `bits[W]` value has no byte order. A byte-aligned multi-byte same-width list conversion (`lista<b16>` ↔ `lista<u16>`) takes no clause; a byte-aligned width change (`lista<b8>` ↔ `lista<b16>`, `lista<b8>` ↔ `lista<b32>`) requires `via le` or `via be`. On 8-bit elements (`lista<b8>` ↔ `lista<b8|u8|i8>`, `lista<b8>` ↔ `tensor<u8|i8, …>`) a lone `via le` or `via be` is an optional no-op, because one byte reads the same in either order.
- **P6, `littera`.** `b32 ↦ littera` can fail and `littera ↦ b32` cannot; neither type stands in for the other silently. These conversions are ruled and not built.

## Store policy belongs to the destination (ruling 51)

**Ruled 2026-10-27 (operator), amended 2026-11-25. Being implemented under prior work.** The operator's words:

> "Anything on the right-hand side is essentially treated as math in the ether, regardless of how it was originally defined in the store."

**The rule.** A value read from any cell is a number. A cell's policy (`saturating`, `wrapping`, `trapping`, or a range on one of them)
governs stores into that cell only. At every store the destination traps, clamps or reduces the exact value, whatever policy the source
had: `saturating<u8> c ← x` with `x: signed` clamps, `signed ← s` with `s: saturating<u8>` widens without a check, `u8 ← s` is a checked
narrowing that traps, `wrapping<u8> ← s` reduces. An `inf` destination is total. This holds at every store row of ruling 21, `↑ ↓`
included, and a check is still omitted where the range rule proves the value fits.

**Why.** The cross-policy refusal ("crossing policy families needs `↦`", rulings 21, 24 and 38, the delivery-spec §3(a) sentence, and
`saturating_word_family_mismatch` / `modular_word_family_mismatch`) dates from when `wrapping` and `saturating` did their arithmetic at
their own width, so a word and a plain integer really were different kinds of value. U9 (2026-09-29) moved `saturating` to a clamp at the
store and the operator's wrapping ruling of 2026-10-02 moved `wrapping` there too; after both, arithmetic over a word is exact and typed
by the range rule, and the reason for the refusal was gone while the refusal stayed. Every place that states it cites ruling 16 for its
reason, and ruling 16 covers only the number families (integer, decimal, float), never policy words. What survived was inconsistent: a
literal stored into `saturating<u8>` clamped but a typed value of the same number was refused, `s + 0` stored where `s` did not, a policy
that cannot fail needed `↦` where one that can (`trapping<u8, 0 ‥ 200>`) did not, and a named `const` was not a constant at the store.

**Amendments the operator accepted with it.**

- **A1. Policy drops; width and family stay.** The range rule still types every expression from the operands' declared widths or ranges,
  which is what lets a store be proven safe, sets `÷`'s float width (ruling 23), the `u64`-with-signed refusal (ruling 8) and the sign at
  the cap (ruling 13). Floats round per operation at their width (`f32` and `f64` arithmetic give different numbers), and a mixed-width
  float operation stays refused. Ruling 16's integer / decimal / float split and the raw-bits `bN` family are unchanged.
- **A2. The wrapping per-step reduction keys on the destination.** A `+ - * ⇐ ∧ ∨ ⊻ ¬` tree feeding a `wrapping<W>` store may be lowered
  modulo 2^W whatever its integer operands are. The difference is unobservable (reduction is a homomorphism), and it is what keeps
  64-bit hash and rotate code (FNV, SHA-512's `rotate_right64`) inside ruling 17's cap and what a 32-bit device needs.
- **A3. Compile-time known values.** A literal, a named `const` (module, block, `genus` member or imported), or an expression made only
  of those. There is no flow analysis: `let signed x ← 300; let u8 c ← x` stays a run-time check, so the compile-time check never depends on
  the optimiser. The store check of such a value happens at compile time: a misfit into a trapping cell is a compile error, and a
  `saturating` or `wrapping` cell applies its policy. So `const signed K = 300` makes `u8 c ← K` a compile error and
  `saturating<u8> c ← K` gives 255.
- **A4. Inferred slots.** `let _ c ← e` takes the range-rule type of `e` without the policy. `mut _ c ← e` with an initialiser whose
  static type carries a policy is a named compile error, because the policy matters only to later stores and a silent plain type would
  turn a later clamp into a trap.
- **A5. Binding a generic `T` is not a store.** `T` binds the argument's full static type, policy included; every later `T`-typed argument
  is a store into it. A later argument that would narrow into an already-bound `T` stays refused, as `duo<T>(T a, T b)` with `u8` and
  `i16` is today.
- **A6. `↦` applies to its own operand.** `(a + b) ↦ wrapping<u8>` wraps the sum; `(a ↦ wrapping<u8>) + b` reduces `a` and then adds
  exactly. `↦` remains for crossing number families (with `via` where rounding is a choice), the recoverable `⊥` narrowing, applying a
  policy in the middle of an expression on purpose, and parsing and encoding. In a store position `x ↦ saturating<u8>` is redundant and
  stays legal.
- **A7. Values, not types.** `list<…>` and function types stay invariant (ruling 21 row 25); a whole-list store is not a read, so
  `list<u8> → list<saturating<u8>>` keeps `↦`. A read of `saturating<u8> ∪ none` gives a number or `none` and stores into `u8 ∪ none`
  under row 23.

**Defaults the operator accepted.**

- `≡` and `≢` compare integers by exact value across widths and policies, as `≺` already does. This updates F9 (b), including `u8 ≡ i16`.
- Across number families `≡` is not changed.
- A union whose members differ only in policy (`saturating<u8> ∪ wrapping<u8>`) is refused by name: a value carries no policy, so
  nothing could choose a member.
- **Superseded by prior work (2026-12-01):** Runtime struct, record, and variant construction uses `←` and `↤` (`Box { v ← expr }`, `Box { v ↤ expr [via ...] [⊥ ...] }`, with legacy `=` temporarily accepted during migration) so `=` is strictly compile-time everywhere. Compile-time `=` (`const` declarations and class/union field defaults) applies the exact same destination store policy as runtime `←`: `trapping` and bare integers error when out of range (`SEM010:store_constant_out_of_range`), `saturating` folds at compile time by clamping into `[L, U]` (while rejecting `NaN` on saturating floats), and `wrapping` folds at compile time by modular reduction.
- A constant stored with `←` follows the cell's policy identically.
- A pattern type test (`casu u8 sit x`, ruling 21 row 22) matches the declared type, not the value's range.
- **Superseded by prior work (2026-12-01): Static width domain up to 65535, power-of-two `let _` widening, and exact host intermediates.**
  - **Static width domain:** `signed[W]` admits `W ∈ 2..=65535`, `unsigned[W]` admits `W ∈ 1..=65535`, and `bits[W]` admits `W ∈ 1..=65535`. Power-of-two bare shorthands extend through 512 bits: `i128`/`u128`/`b128`, `i256`/`u256`/`b256`, `i512`/`u512`/`b512` are canonical aliases for `signed[128]`/`unsigned[128]`/`bits[128]`, etc. Arbitrary non-power-of-two widths use parameterized syntax (`signed[200]`, `unsigned[192]`, `bits[1024]`).
  - **Power-of-two `let _` inference:** An inferred integer binding (`let _ s ← expr`) selects the smallest power-of-two byte container (`8, 16, 32, 64, 128, 256, …` bits, capped at `65535`; `unsigned` when `lo ≥ 0`, `signed` when `lo < 0`) holding the expression's static interval: `u16 + u16 → u32`, `u64 + u64 → u128`, `u64 - u64 → i128`, `u64 + i8 → i128`, `u128 + u128 → u256`.
  - **Exact host intermediates (64-bit intermediate cap lifted; `E1296:u64_signed_arithmetic_requires_conversion` retired):** Host integer expressions evaluate exact mathematical values across arbitrary static widths and apply width/policy checks only at the destination store. `(u64_max + u64_max) / 2` succeeds and stores `u64_max` without trapping when the intermediate sum crosses `2^64`, and `u64 + i8` / `u64 - u64` join cleanly in `i128` without requiring explicit conversion.
  - **Fixed-width limbs vs `inf`:** Wide static types (`W > 64`) remain fixed-width value types with compile-time width checking and destination store policies, lowered through native 128-bit carriers (`i128`/`u128` fast paths in CLIF runtime and Rust emitter) for `W ≤ 128` and fixed-count `[u64; ceil(W / 64)]` value limbs for `W > 128`, distinct from dynamically sized heap `inf`. Device `kernel` targets and secondary backends without wide carriers fail closed by name (`wide_int_width_target_unsupported_not_yet` / `wide_bits_target_unsupported_not_yet`).
- `f64 → f32` is a store and rounds at the `f32` cell (nearest even; overflow gives ±∞; `trapping<f32>` traps on a non-finite value).

**Diagnostics.** Retire `saturating_word_family_mismatch`, `modular_word_family_mismatch` and the integer arm of
`numeric_arithmetic_operands_identical` (rows in all eight packs). The float counterpart `policy_float_family_mismatch` (a `trapping<F>` or
`saturating<F>` operand beside a bare float or another cell) is the same refusal for float cells and retires for operands of one width; a
float operation across widths stays refused, under the float arm of `numeric_arithmetic_operands_identical` (A1). Add a named error for `mut _` over a policy-typed initialiser (A4) and
one for a union whose members differ only in policy.

**What does not change.** Ruling 16 (number families), ruling 17 (the cap, every store checked), the range rule, and the recoverable `⊥` narrowing remain. Ruling 24's explicit conversions into words reduce or clamp and cannot fail; an empty witness intersection is different, making every implicit store fail.

**Saturating expressions on the host (operator ruling 2026-12-19).** On the host, an
expression that reads a `saturating` integer cell computes the exact value and
clamps only at the store. With `top` at the `u64` maximum, `top + 1 - 5` stored in
a `saturating<u64>` gives 18446744073709551611. This replaces the decision of
2026-09-29 that a `saturating` chain traps when an intermediate leaves
[−2⁶³, 2⁶⁴ − 1]. Kernels are not covered.

Evidence:
`corpus/behavior/saturating-word/a-saturating-u64-chain-past-two-to-the-64-is-exact-until-the-store`
and `corpus/behavior/saturating-word/saturating-u64-past-its-bounds-clamps-at-every-store`.
The TypeScript backend does not follow this yet and still traps.

**Width and range intersect (ruling 2026-11-02).** Each part of a ranged integer
type adds a restriction; the tighter bound controls at both ends. A runtime size
end is legal even above the width and is not checked at binding: a size end by
itself never fails, and only a store applies the intersection. A literal range the
compiler knows is outside the width remains refused (`trapping<u8, 0 ‥ 300>`).
Trapping stores fail outside the intersection and name the witness range;
saturating stores clamp into it; wrapping stores wrap over it, so an oversized
`wrapping<u8>` witness range wraps exactly like `wrapping<u8>`. An empty
intersection is legal at the type, but every store fails under all three policies
(including saturating and wrapping). For an index cell ranged `0 ‥ N`, the
bounds-guard elision still holds because a stored index remains below `N`.
Whether a statically known `const size` end above the width follows this rule is
unruled; current behavior remains unchanged.

**Evidence.**

- `corpus/reference/operator-group/range/ranged-witness-wide-trapping.fab` (size end above the width; the trapping store traps naming the witness range)
- `corpus/reference/operator-group/range/ranged-witness-wide-saturating.fab` (the store clamps into the intersection)
- `corpus/reference/operator-group/range/ranged-witness-wide-wrapping.fab` (the store wraps over the intersection, exactly like `wrapping<u8>`)
- `corpus/reference/operator-group/range/ranged-witness-empty-{trapping,saturating,wrapping}.fab` (an empty witness intersection fails at the store under all three policies, including saturating and wrapping)
- `corpus/reference/operator-group/range/ranged-witness-zero-size.fab` (empty intersection, `0 ‥ N` with `N = 0`; the store traps)
- `corpus/reference/operator-group/range/ranged-witness-inverted.fab` (inverted intersection, `1 ‥ N − 1` with `N = 1`; the store traps)
- `corpus/reference/reject/range/ranged-outside-width-reject.fab` (a literal range the compiler knows is outside the width stays refused, `SEM008 ranged_policy_range_outside_width`)
- `crates/radix-types/src/numeric_width_test.rs` (`integer_width_intersection_clips_both_ends_and_preserves_empty_ranges`)
- `crates/radix-types/tests/size_witness_range.rs` (`size_index_ends_intern_a_witness_range_with_inclusive_terms`, `size_index_interns_inverted_affine_witness_for_every_policy`, `size_witness_range_keeps_const_snapshot_behavior_unruled`)
- `crates/radix-mir-interpreter/src/lib_test.rs` (`witness_ended_stores_apply_runtime_bounds_and_all_policies`)
- trap-ending rows for these cases in `crates/corpus-matrix/src/exempla_e2e/mir_target_matrix.rs`

**The cost, disclosed.** A call `f(total)` against `fn f(wrapping<u8> p)` now stores 232 from 1000 with nothing on the line saying so, and
changing a cell from `u8` to `saturating<u8>` changes every store into it. The design already puts the visibility at the cell: the
policy lives in the type, read once at the declaration (design note), and a range requires its policy word. Untrusted input should still use
a trapping cell or `↦ … ⊥`. A warning on "plain value into a word parameter" would need no language change.
