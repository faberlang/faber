# AIR wire v1 — numeric encodings and materialization

Parent epic: prior work (§4 C–D, §6).  
This slice: prior work.

**Sibling.** Graph structure, IDs, scopes, origins, companions, and node-family inventory live in [`air-wire-v1-graph-validation.md`](air-wire-v1-graph-validation.md). This file owns only numeric/type payloads, widthless values, materialization, range/policy encodings, host-vs-kernel rounding, and the closed `sym_const` vocabulary.

**Ground truth (live code).**

| Concern | Source |
| --- | --- |
| Integer / float range resolution | `crates/radix-types/src/numeric_width.rs` — `RangeEnd`, `resolve_ranged_int`, `resolve_ranged_float` |
| Ranged / policy float cells | `crates/radix-types/src/types.rs` — `Type::RangedFloat`, `Type::PolicyFloat`, `Type::RangedInt`, `IntPolicy`, `FloatPolicy`, `TypeTable::ranged_float` |
| Width constants (`MIN`/`MAX`/`NAN`/…) | `numeric_width::width_constant` / `WidthConstant` |
| Host vs kernel float rounding | [`numeric-model.md`](numeric-model.md) (operator ruling 2026-11-21) |
| Widthless HIR literals | `crates/radix-hir/src/nodes.rs` — `HirLiteral::{FloatText, Infinity, NaN, Float}` |
| Live AIR literals (today) | `crates/radix-air-nodes/src/nodes.rs` — `AirLiteral::{Int, Float, ExactDec, SymConst, …}` and `AirExpr::Materialize` |
| Function rounding posture | `crates/radix-air-nodes/src/nodes.rs` — `AirFunction.device: bool`, encoded as `(device true\|false)` in `sexp_functions.rs` |

**Out of scope.** Codec / encode-decode implementation, public-mirror edits, Lean backends, graph/section rules, and frontmatter/tier wiring.

**Status.** Schema-v1 contract reconciled with the live `crates/radix-air-nodes` codec. `AirLiteral::{ExactDec, SymConst}`, `AirExpr::Materialize`, and `AirFunction.device` (`(device true|false)`) are live in schema 1; `(width-const WIDTH MEMBER)` (§2.5) is **deferred** from v1.

---

## 1. Decisions (epic §6 open questions)

### D1 — Compound widthless values

**Ruling:** Schema 1 carries a dedicated types-table sort `(exact)` for widthless values. Leaves **and** compounds may inhabit `(exact)` before materialization.

| Rule | Detail |
| --- | --- |
| Leaves | Widthless atoms are `(exact_dec "…")` and `(sym_const …)`. On the wire they appear as `(literal ATOM)` under a binding whose `ty` is `(exact)`, matching the graph contract’s `(literal LIT)` wrapper (§7.2). |
| Compounds | Pure arithmetic / unary negation over `(exact)` **value ids** stays `(exact)`. Live `AirExpr::Binary` / `Unary` take `AirValueId` operands (graph §7.1); schema 1 does **not** nest literal atoms inside `binary` / `unary` / `materialize`. |
| Exit | The only way out of `(exact)` into a machine float width is `(materialize WIDTH vN)` where `vN` is an `(exact)`-typed value (or a store/annotation the codec lowers to the same form). |
| No silent fold | Encoders must **not** constant-fold widthless symbols or exact decimals into raw `f64` bits before emit. That matches HIR’s widthless-until-store model (`FloatText` / `Infinity` / `NaN`) and the epic §4 D Lean payoff (`Real.pi`, `1/10`, …). |
| Why not leaves-only | Graph bindings require a `ty` handle. A dedicated `(exact)` sort gives compounds a legal type without inventing a parallel untyped zone. Leaf-only tagging would force decoders to reconstruct widthless-ness from expression shape and leaves Lean without a place to put `2 * pi` as a typed binding. |

**Let-normal shape (normative).** Compounds and materialize are expressed as bindings that reference prior `vN`s:

```lisp
(bind vA (ty tExact) (origin o1) (span S E) (literal (exact_dec "2")))
(bind vB (ty tExact) (origin o1) (span S E) (literal (sym_const pi)))
(bind vC (ty tExact) (origin o1) (span S E) (binary mul vA vB))
(bind vD (ty tF32)   (origin o1) (span S E) (materialize f32 vC))
```

Live `AirLiteral::Float(f64)` remains the **post-materialize** machine atom. Schema 1’s widthless forms are wire/HIR-faithful extensions the codec must admit even if today’s AIR AST has already folded some sites.

### D2 — Finite float endpoint encoding

**Ruling:** Finite float range endpoints use **IEEE-754 binary64 bit patterns** as the sole wire identity. Infinite endpoints use the closed symbols `neg_inf` / `pos_inf`. Human decimal tokens are **not** a second identity for range ends.

| Endpoint kind | Wire form | Rationale |
| --- | --- | --- |
| Finite | `(bits #xHHHHHHHHHHHHHHHH)` — 16 uppercase hex digits, binary64 bit pattern | Matches live storage: `Type::RangedFloat.{lo,hi}` are `u64` bits after `resolve_ranged_float` / `TypeTable::ranged_float` rounding. Bits round-trip without decimal ambiguity. |
| Open / infinite | `neg_inf` (low) or `pos_inf` (high) | Epic §4 C spelling; never a bare float token, never a locale `∞` glyph on the wire. Decoders map these to the IEEE ±∞ bit patterns the live type already stores. |
| Wrong-sided ∞ | Rejected | `resolve_ranged_float` returns `RangedOutsideWidth` for `+∞` low or `-∞` high. |

**Not chosen for v1 endpoints:** bare decimal tokens (`0.0`, `1.0`) as identity — they appear in the epic’s *illustrative* sketch only. Authored exact decimals belong in **value** expressions as `(exact_dec …)`, not as ranged-type endpoint identity. Optional pretty-printers may show decimals locally; the codec reads and writes bits/symbols only.

### D3 — Closed `sym_const` vocabulary

**Ruling:** Schema 1’s closed, locale-independent symbol set is exactly:

```text
pi  tau  e  pos_inf  neg_inf  nan
```

| Symbol | Meaning (widthless) | Lean-facing intent (informative) |
| --- | --- | --- |
| `pi` | Circle constant π | `Real.pi` |
| `tau` | 2π | `2 * Real.pi` |
| `e` | Base of natural log | `Real.exp 1` |
| `pos_inf` | +∞ | omit upper bound / IEEE +∞ under Float model |
| `neg_inf` | −∞ | omit lower bound / IEEE −∞ under Float model |
| `nan` | NaN | no ℝ inhabitant; IEEE NaN under Float model |

**Closed.** Unknown `sym_const` names are rejected. Source-locale spellings (`pi` / `PI` / `π`, `∞`, …) resolve to these keys before emit. `norma:math`’s `PI` / `E` / `TAU` catalog functions are **already f64 folds** in library source and are not additional wire symbols; when an AIR graph still holds the mathematical constants widthlessly, they use `pi` / `e` / `tau` above.

**Not in v1:** width-tied constants (`f32.MIN`, `f64.NAN`, … from `width_constant`) — those are `(width-const WIDTH MEMBER)` forms (§2.5), not `sym_const`. Extra catalog constants beyond the six names require a schema bump.

---

## 2. Types-table numeric forms

Handles and allocation rules are in the graph contract. This section defines **payloads** under `(types …)`.

### 2.1 Width markers

Wire width symbols follow Faber English markers used by `NumericWidth::faber_marker` for the binary / decimal widths AIR admits in practice:

`f16`, `bf16`, `f32`, `f64`, `d64`, and integer markers (`i8`…`i64`, `u8`…`u64`, …) as required by a given program. Parameterized `float[S,E,M]` / `decimal[W,S]` spellings, when present, use the same structural forms the type table already interns; schema 1 does not invent a second marker language.

`(exact)` is a types-table sort with **no** storage width.

### 2.2 Plain numerics

```lisp
(t0 (f64))
(t1 (i64))
(t2 (exact))
```

### 2.3 Integer ranges and policies

Grounded in `resolve_ranged_int` + `IntPolicy`:

- Integer ranges on the wire are always **concrete finite inclusive** `[lo, hi]` after resolution. `RangeEnd::NegInf` / `PosInf` have already been replaced by the width’s own bounds (epic §4 C). Unbounded `NumericWidth::Inf` is rejected by `air_purity` and does not appear in `sexp air`.
- Policy words: `trapping` | `wrapping` | `saturating` (`IntPolicy::word`).

```lisp
(tN (ranged-int WIDTH POLICY lo hi))
;; lo, hi : signed decimal integers (i128 carrier), inclusive–inclusive
;; example:
(t2 (ranged-int i64 trapping 0 16))
```

Full-width ranges that the arena canonicalizes to the plain width may be emitted as the plain width; decoders accept either and normalize like the live constructor.

### 2.4 Float policies and ranges

Grounded in `FloatPolicy`, `Type::PolicyFloat`, `Type::RangedFloat`, `resolve_ranged_float`:

```lisp
;; Unranged policy float
(tN (policy-float WIDTH POLICY))
;; POLICY ∈ {trapping, saturating}  — wrapping over floats is refused in the language

;; Ranged policy float
(tN (ranged-float WIDTH POLICY LO HI POSTURE))
;; POSTURE ∈ {inclusive, exclusive}  — maps to hi_inclusive (exclusive ⇒ half-open high end)
;; LO/HI  ∈ (bits #x…) | neg_inf | pos_inf
```

Examples matching the epic sketch’s *meaning* (with D2 bit identity):

```lisp
(t3 (ranged-float f64 trapping (bits #x0000000000000000) pos_inf inclusive))
(t4 (ranged-float f64 trapping neg_inf (bits #x3FF0000000000000) exclusive))
```

**Zero.** Returned / stored zero endpoints are **positive zero** (`resolve_ranged_float` / `ranged_float` canonicalize `-0.0` → `+0.0` for bounds).

**NaN endpoints.** Rejected (`RangedOutsideWidth`).

### 2.5 Width constants (deferred in v1)

```lisp
;; Deferred — not emitted or decoded in schema 1:
(width-const WIDTH MEMBER)
;; MEMBER ∈ {MIN, MAX, NAN, INFINITY, NEG_INFINITY} where width_constant allows it
```

**Deferred from schema 1.** Width-tied constants (`f32.MIN`, `f64.NAN`, `i64.MAX`, … from `numeric_width::width_constant`) are lowered to concrete machine integer or float bit-pattern literals (`(int N)` / `(float (bits #x…))`) in v1 rather than carrying a separate `(width-const …)` wire form. A future schema revision may introduce this form if symbolic width-constant retention is required.

---

## 3. Value expressions (numeric atoms)

### 3.1 Machine / widthless literal atoms

Numeric atoms always sit inside the graph contract’s `(literal LIT)` wrapper when used as a binding expression. Bare atoms are not expression heads.

| Live / role | `LIT` atom inside `(literal …)` |
| --- | --- |
| `AirLiteral::Int(i64)` | `(int N)` signed decimal (graph contract) |
| Post-materialize `AirLiteral::Float(f64)` | `(float (bits #xHHHHHHHHHHHHHHHH))` |
| `HirLiteral::FloatText` (exact decimal, still widthless) | `(exact_dec "…")` — authored digit text (§3.3) |
| `HirLiteral::Infinity` / negated | `(sym_const pos_inf)` / `(sym_const neg_inf)` |
| `HirLiteral::NaN` | `(sym_const nan)` |

The graph contract’s schematic `(float-atom "0")` is replaced by the forms above. Decoders reject bare decimal float tokens as `AirLiteral::Float` identity.

### 3.2 Symbolic constants

```lisp
(literal (sym_const pi))
(literal (sym_const tau))
(literal (sym_const e))
(literal (sym_const pos_inf))
(literal (sym_const neg_inf))
(literal (sym_const nan))
```

Unknown names → reject. Bindings of these literals have type `(exact)` until materialize (including ±∞ / NaN as widthless IEEE-bound / NaN literals in the epic sense).

### 3.3 Exact decimals

```lisp
(literal (exact_dec "0.1"))
(literal (exact_dec "2"))
(literal (exact_dec "1e-5"))
```

| Rule | Detail |
| --- | --- |
| Payload | UTF-8 decimal digit text with optional leading `-`, digits, optional `.` fraction, and optional exponent (`[eE][+-]?digits`); no `_` separators, no hex/binary prefixes. Matches live `FloatText` authored spelling (lexer retains exponent markers, e.g. `1e-3`). |
| Type | `(exact)`. |
| Lean intent | Map to an exact rational / `ℝ` value (`0.1` → `1/10`, `1e-5` → `1/100000`), never a pre-rounded `f64`. |
| Relation to HIR | Corresponds to `HirLiteral::FloatText.text` (authored spelling). The companion `value: f64` field is a host approximation only and is **not** the wire identity. |

### 3.4 Materialize

```lisp
(materialize WIDTH vN)
```

| Rule | Detail |
| --- | --- |
| `WIDTH` | Concrete float/decimal storage width (`f32`, `f64`, `d64`, …). |
| `vN` | An `(exact)`-typed **value id** (leaf or prior compound binding). Nested expression trees are refused — use let-normal binds first (D1). |
| Result type | The concrete `WIDTH` type (policy wrappers, if any, come from the binding/store type, not from `materialize` itself). |
| Semantics | The unique rounding/store boundary for widthless → machine float. Matches Faber's “widthless until store” model and localizes Lean rounding obligations (`roundTo f32 Real.pi`). |
| Host vs kernel | Rounding mode follows §4 for the enclosing function’s device posture. |

`materialize` is a wire expression head beside graph §7.1. Codecs may lower it to a conversion / store in live AIR; they must not drop it by folding the operand to bits at encode time.

### 3.5 Tensor / LayerNorm epsilon bits

Graph contract tensor attrs that already carry `(epsilon-bits U)` store a binary64 pattern. That `U` is interpreted under the same bit identity as `(float (bits #x…))` / finite range endpoints — nearest-even rounding into the op’s working float width happens at materialization/lowering time per §4, not by re-parsing a decimal.

---

## 4. Host vs kernel rounding

Authoritative language rule: [`numeric-model.md`](numeric-model.md) (“Float model: host and kernels”, ruling 2026-11-21). AIR wire records **which** rule applies; it does not invent a third model.

| Context | How floats round | AIR signal |
| --- | --- | --- |
| **Host** (`device false`) | Expressions compute in `f64` and round **once at the store** (bindings, fields, elements, args, returns). Literal-only folds stay exact until that store. | `AirFunction.device == false`, encoded as required `(device false)` on `(fn fN …)`. Widthless `(exact)` trees plus `(materialize …)` are the wire spelling of “round at store”. |
| **Kernel / device** (`device true`) | Every printer/device (including `--device cpu`) rounds **per operation** at the declared width. FMA / reduction reordering allowed at default tier; `--deterministic` pins both. | `AirFunction.device == true`, encoded as required `(device true)` on `(fn fN …)`. Materialize and machine arithmetic both round at the op width; tolerance judging stays on the execution side, not the wire. |

Comparisons are not stores on the host: both sides compare as exact `f64` before a narrowing store. Kernel float widening that would yield `f64` still requires an explicit conversion in source; the wire preserves the converted form.

Integer host intermediates remain exact until the destination store (ruling 51 / numeric-model store-policy section). That is unchanged by this contract; ranged-int wire forms already expose the store policy.

---

## 5. Acceptance vectors

These vectors bind codec tests later (prior work+). Expected encode → decode → validate behaviour:

### 5.1 Exact decimal

| Input intent | Wire fragment | Notes |
| --- | --- | --- |
| Authored `0.1` still widthless | `(bind v0 (ty tExact) … (literal (exact_dec "0.1")))` | Must **not** become `(literal (float (bits #x3FB999999999999A)))` before materialize. |
| Authored exponent | `(bind v0 (ty tExact) … (literal (exact_dec "1e-5")))` | Retains FloatText spelling; Lean maps to `1/100000`. |
| Store into `f64` | `(bind v1 (ty tF64) … (materialize f64 v0))` with `v0` from the row above | Bits after materialize are the binary64 round; Lean ℝ proofs use the pre-materialize binding. |
| Reject | `(exact_dec "0x1")`, `(exact_dec "0_1")` | Hex prefixes and `_` separators (§3.3). |

### 5.2 Infinities

| Input intent | Wire fragment | Notes |
| --- | --- | --- |
| Widthless +∞ / −∞ / NaN | `(literal (sym_const pos_inf))` / `neg_inf` / `nan` | Closed vocabulary (D3); always under `(literal …)`. |
| Range `[0, +∞]` inclusive | `(ranged-float f64 trapping (bits #x0000000000000000) pos_inf inclusive)` | Symbols, not infinity bit patterns, on the open side. |
| Range `(-∞, 1)` exclusive | `(ranged-float f64 trapping neg_inf (bits #x3FF0000000000000) exclusive)` | |
| Reject wrong-sided | `(ranged-float f64 trapping pos_inf …)` as **low** end | Mirrors `resolve_ranged_float`. |
| Reject NaN endpoint | `(ranged-float f64 trapping (bits #x7FF8000000000000) …)` | |
| Materialize +∞ into `f32` | `(bind v0 (ty tExact) … (literal (sym_const pos_inf)))` then `(bind v1 (ty tF32) … (materialize f32 v0))` | Yields IEEE +∞ at `f32`; trapping stores may still fault per cell policy. |

### 5.3 Materialization

Canonical let-normal vector for `2 * pi` then `f32` (D1):

```lisp
(types
  (tExact (exact))
  (tF32 (f32)))
;; …
(bind vA (ty tExact) (origin o1) (span S E) (literal (exact_dec "2")))
(bind vB (ty tExact) (origin o1) (span S E) (literal (sym_const pi)))
(bind vC (ty tExact) (origin o1) (span S E) (binary mul vA vB))
(bind vD (ty tF32)   (origin o1) (span S E) (materialize f32 vC))
```

| Input intent | Wire fragment | Notes |
| --- | --- | --- |
| Named widthless binding | `(bind vK (ty tExact) … (literal (sym_const e)))` | Legal. |
| Nested materialize refused | `(materialize f32 (binary mul …))` | Must bind the compound first; `materialize` takes a `vN`. |
| Silent fold refused | Encoding `pi` as `(literal (float (bits #x400921FB54442D18)))` without materialize | Reject / treat as different program. |
| Host vs kernel | Same materialize bind under `(device false)` vs `(device true)` | Wire text may be identical; rounding *interpretation* follows §4. Execution tests, not the codec, judge numeric outputs. |

### 5.4 Policy cells

| Form | Wire |
| --- | --- |
| `trapping<f32>` | `(policy-float f32 trapping)` |
| `saturating<f64, 0…1>` | `(ranged-float f64 saturating (bits #x0000000000000000) (bits #x3FF0000000000000) inclusive)` |
| `trapping<i64, 0…16>` | `(ranged-int i64 trapping 0 16)` |

---

## 6. Rejection summary (numeric layer)

After the graph layer accepts shape/handles, the numeric layer rejects:

- Unknown `sym_const` name or unknown policy / posture / width marker in a numeric form.
- Finite range endpoints that are not `(bits #x…)` with **16 uppercase** hex digits.
- Infinite endpoints spelled as float bits or locale glyphs instead of `neg_inf` / `pos_inf`.
- Wrong-sided infinities, NaN endpoints, or empty/reversed ranges (same outcomes as `resolve_ranged_*`).
- `(exact_dec …)` text outside the v1 grammar (hex/`_` separators; missing digits around `.` / `e`).
- `(materialize …)` whose operand is not an `(exact)`-typed **value id**, nested expression trees under `materialize` / `binary` / `unary`, or a widthless value claimed at a machine float type without materialize/store.
- Bare decimal / hex-float tokens used as `AirLiteral::Float` identity; widthless atoms used as expression heads outside `(literal …)`.

---

## 7. Relation to later work

| Later issue | Consumes |
| --- | --- |
| Preservation / expression codecs | Atoms in §3, types in §2, rejection in §6 |
| Type-table codec | §2 ranged/policy/`exact` forms |
| Full round-trip | §5 vectors |
| Lean emitter (out of epic scope here) | D1–D3 + materialize boundary |

Implementation of the codec belongs in `crates/radix-air-nodes` beside the node definitions (epic plan correction). This document is the schema freeze those codecs code against.

---

## 8. Acceptance for prior work

- [x] D1: compound widthless values use dedicated `(exact)` type in let-normal form; `(materialize WIDTH vN)` is the exit.
- [x] D2: finite float endpoints are `(bits #x…)`; infinities are `neg_inf` / `pos_inf`.
- [x] D3: closed `sym_const` list `{pi, tau, e, pos_inf, neg_inf, nan}`.
- [x] Range/policy encodings and host vs kernel rounding documented.
- [x] Vectors for exact decimal, infinities, and materialization included.
- [x] Grounded in epic §4 C–D / §6 and live numeric-width / HIR / AIR literal code.
- [x] Docs only — no codec or Lean/public-mirror work.
