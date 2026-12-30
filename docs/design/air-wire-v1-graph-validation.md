# AIR wire v1 — graph structure and validation contract

Parent epic: prior work.  
This slice: prior work.

**Ground truth.** Live AIR AST and IDs live in `crates/radix-air-nodes/src/nodes.rs`. Structural binding/order validation lives in `crates/radix-air/src/validate.rs`. Companion/backward metadata today is prepared in `crates/radix-module/src/driver/air_backward.rs` (`AirBackwardPrimal`) and related companion-relation proofs in `crates/radix-air/src/companion_relation.rs`. The parent epic’s S-expression sketch is **illustrative only**; this document is the v1 graph contract against the live node set.

**Out of scope here.** Numeric ranges, float endpoint encoding, symbolic constants, materialization, host-vs-kernel rounding, and the closed `sym_const` vocabulary are specified separately in [`air-wire-v1-numeric-materialization.md`](air-wire-v1-numeric-materialization.md). Do not duplicate that slice in this file. Codec implementation, public-mirror work, and Lean backends are later issues.

---

## 1. Envelope

A complete AIR wire document is one top-level list:

```lisp
(air
  (schema 1)
  …sections…)
```

Rules:

| Rule | Detail |
| --- | --- |
| Head | First element is the symbol `air`. |
| Schema | Second element is exactly `(schema 1)`. Unknown schema versions are rejected; there is no silent fallback. |
| Payload | Remaining elements are named sections (lists headed by a symbol). |
| Unknown section heads | Rejected. Never ignored. |
| Duplicate section heads | Rejected. |
| Missing required sections | Rejected. |

Envelope parsing follows the MIR precedent in `crates/radix-mir/src/sexp.rs` (`parse_envelope`): check the head and schema first, then hand the remaining fields to the decoder. Envelope success does **not** imply a validated AIR program.

---

## 2. Top-level sections

Schema 1 requires these sections, in **deterministic emit order** (decoders accept any order of distinct heads; encoders always write this order):

| Order | Head | Role |
| --- | --- | --- |
| 1 | `types` | Deduplicated type arena referenced by `tN` handles. Element shapes for ranges, policies, and materialization forms are owned by the numeric contract; this graph contract only defines how `tN` handles are allocated and referenced. |
| 2 | `origins` | Deduplicated provenance table referenced by `oN` handles. |
| 3 | `functions` | Every `AirFunction` in program order. |
| 4 | `companions` | Explicit primal ↔ backward links (may be empty). |

Optional future sections are refused in schema 1. A document with only `functions` and no `types`/`origins`/`companions` is invalid for the self-contained wire; companions may be the empty list `(companions)`.

---

## 3. Identity and reference vocabulary

### 3.1 Handles

All wire IDs are zero-based unsigned integers. Encoders print them as decimal tokens; decoders reject negatives, floats, and non-integral forms.

| Handle | Live type | Wire atom | Scope |
| --- | --- | --- | --- |
| Function | `AirFunctionId` | `fN` | Document |
| Value | `AirValueId` | `vN` | **One function** (params and bindings share one namespace) |
| Type | `TypeId` | `tN` | Document (`types` table) |
| Origin | wire-only table index | `oN` | Document (`origins` table) |
| Index shape | `IndexId` | `iN` | Document (embedded under `types` / shape payloads; numeric contract owns encoding) |
| Definition | `DefId` | `(def N)` | Document (raw `u32`; bands are metadata, not separate namespaces) |

**Unified value namespace.** Live AIR does **not** split parameter IDs from binding IDs. `AirParam.value` and `AirBinding.value` are both `AirValueId`. The parent sketch’s `p0` / `b0` split is illustrative only; schema 1 uses `vN` everywhere a value is named or referenced.

**Function list identity.** Each `(fn fN …)` carries `AirFunctionId(N)`. Within `(functions …)`, functions appear in `AirProgram.functions` order. Duplicate `fN`, gaps filled by inventing empty functions, or reordering by name are rejected on decode/validate.

### 3.2 Names

| Live field | Wire form | Rules |
| --- | --- | --- |
| `AirFunction.name: Symbol` | `(name "…")` UTF-8 string | Required. Encoder resolves the interner; decoder stores the string (codec owns interning on load). Empty string is allowed only when the live symbol text is empty; missing `(name …)` is rejected. |
| `AirParam.name: Option<Symbol>` | `(name "…")` or omitted | `None` (compiler-generated anonymous params, e.g. reverse-AD upstream placeholders) omits the field. `Some` always carries interned source text — generated identity tokens never ride this field (ARCH2-2). |
| Struct/record field `AirStructField.name` | string in the field pair | Required text. |
| `AirFieldKey::Name(Symbol)` | `(field "…")` | Text name. |
| `AirFieldKey::Position(u32)` | `(field-index N)` | Numeric tuple position — never encoded as a `Symbol` (ARCH2-2). |
| Pattern `Binding` / `Alias` names | string beside `(def N)` | Required when the pattern variant carries a `Symbol`. |

Strings use the handroll S-expression string atom (UTF-8, escaped). Locale spellings are irrelevant on the wire: names are already resolved symbols from the analyzed unit.

### 3.3 Spans

Live `Span` (`radix_diagnostics::Span`, re-exported via `radix_lexer`) is a half-open byte range `{ start: u32, end: u32 }` in one source buffer, with **no** embedded file identity.

Wire form:

```lisp
(span START END)
```

Rules:

- `START` and `END` are unsigned decimals; reject if `START > END`.
- Spans do not carry file paths or buffer digests in schema 1; file identity travels with the emitting unit / cache envelope, not inside each node.
- Synthetic / default `0 0` spans are legal and must round-trip; absence of a required `(span …)` on a node that has a live `span` field is rejected.
- Every `AirFunction`, `AirParam`, `AirBinding`, `AirBlock`, and `AirMatchArm` that has a live `span` emits one.

### 3.4 Definition IDs

`DefId` is the raw `u32` (`(def N)`). Classification bands (builtin / user / HIR synthetic / closure-lift / package-MIR / provider / companion flag) are defined in `crates/radix-types/src/def_id.rs`. The wire does not remap bands; consumers that need companion detection use `DefId` predicates on the raw value. `(def 0)` is reserved/unallocated by convention but is not structurally rejected by the graph decoder (matching live construction).

---

## 4. Function-local and nested scopes

Live AIR stores each function as an ordered let-binding block with **expression-shaped** control flow (`Block`, `If`, `Match`) — not a CFG. Schema 1 preserves that shape. Encoders must **not** flatten nested blocks into a single top-level binding list, and decoders must **not** drop nested structure.

### 4.1 Function frame

For each `AirFunction`:

1. Parameters are bound in declaration order: each `AirParam.value` enters the visible set.
2. The function body is an `AirBlock`: bindings in order, then optional `result`.
3. `AirValueId` allocation is **monotonic per function** and is **not** rewound when entering a nested block (see lowering in `crates/radix-module/src/air/lower.rs`). Structural validation (`validate_program`) additionally requires each `AirValueId` to be assigned **at most once anywhere in the function** (`bound_anywhere`).

### 4.2 Visibility

Matching `crates/radix-air/src/validate.rs`:

| Region | Inherits outer visible values? | Bindings visible outside? |
| --- | --- | --- |
| Function params | — | Entire function (as initial visible set) |
| Top-level body block | Params | Bindings visible to later bindings in the same block and to nested regions entered later |
| Nested `AirExpr::Block` | Yes (clone of outer visible) | No — nested bindings stay inside that block |
| `If` then / else blocks | Yes (after `cond` is checked) | No — branch-local |
| `Match` arm bodies | Yes (after scrutinees are checked) | No — arm-local |

References to a value not in the current visible set are rejected (`air_used_before_binding`). Duplicate assignment of the same `AirValueId` anywhere in the function is rejected (`air_duplicate_binding_value`), even across mutually exclusive branches.

### 4.3 Pattern bindings are not value bindings

`AirPattern::Binding` / `Alias` carry `(def N)` + name for source identity. Lowering **does not** introduce `AirValueId`s for pattern bindings (`lower_arm` documents this explicitly). The wire must preserve patterns as patterns; inventing synthetic `vN` entries for them would invent semantics AIR does not have. An arm body that needs a bound name must already expose it through ordinary AIR values if/when lowering gains that mapping — schema 1 does not fabricate it.

### 4.4 Block result

`(result vN)` is optional at the AST level (`AirBlock.result: Option<AirValueId>`). When present, `vN` must be visible in that block. Omitting `(result …)` round-trips as `None`.

---

## 5. Provenance (`origins`) and companion identity

### 5.1 Origins table

Live `AirFunction` / `AirBinding` carry `source: DefId` (functions), `span` (functions, params, bindings, blocks, arms), and `role: AirOriginRole` (`primal` / `unroll` / `lifted` / `vjp`). Reverse-AD construction stamps `vjp` on generated cotangent bindings with stable `primal_fn` / `primal_bind` handles. The wire still introduces a deduplicated `origins` table so every function and binding can point at structured provenance without repeating spans; encoders project live `source`/`span`/`role` into that table.

Each origin entry:

```lisp
(oN
  (def D)
  (span START END)
  (role ROLE))
```

`ROLE` is one of:

| Role | Form | Meaning |
| --- | --- | --- |
| Primal / direct forward | `primal` | Authored or forward expression with no transform wrapper |
| Loop unroll | `(unroll (loop SPAN_START) (iter K))` | Introduced by `air_unroll`; `K` is the zero-based iteration index |
| Closure lift | `(lifted (closure SPAN_START))` | Introduced by `air_closure_lift` |
| Reverse-mode VJP | `(vjp (primal_fn fN) (primal_bind vM))` | Introduced by reverse AD; points at the primal function handle and the primal binding value that this cotangent corresponds to |

**Overlapping roles.** Each origin row carries exactly one role. When multiple roles could apply to the same live node, resolve with precedence **Vjp > Unroll > Lifted > Primal** (`AirOriginRole::resolve` in `radix-air-nodes`). Among Unroll candidates the highest `iter` wins; among Lifted candidates the smallest `closure_span_start` wins; among Vjp candidates the smallest `(primal_fn, primal_bind)` wins. Live `AirFunction.role` / `AirBinding.role` carry this resolved role; the wire `origins` table is a later codec projection of the same facts.

Rules:

- Every `(fn …)` carries `(origin oN)`.
- Every `(bind …)` carries `(origin oN)`.
- Origin rows are emitted in ascending `oN` order with no gaps.
- **Strict `(def, span)` ownership equality (all roles).** Every `(origin oN)` reference must resolve to an origin row whose `(def D)` and `(span START END)` exactly equal the referencing node’s owning function `source` `(def D)` and the node’s own `(span START END)` — for `(fn …)` its own `source` and `span`, and for `(bind …)` its enclosing function’s `source` and the binding’s own `span`. This applies to **all** roles (`primal`, `unroll`, `lifted`, `vjp`) with no exception, matching both the Rust codec (`crates/radix-air-nodes/src/sexp_functions.rs`, `origin_role`) and the Norma codec/validator (`native/norma/src/air/decode.fab`, `origin_role_checked`; `native/norma/src/air/validate.fab`, `validate_function_origin` / `validate_binding_origin`). Distinct bind spans cannot share an origin handle.
- Unknown role heads are rejected.
- `(vjp …)` must reference an `fN` present in `functions` and a `vM` that exists as a binding (not merely a parameter) in that primal’s body **or** a nested block of that primal; unresolved references fail validation after decode.

Encoders that lack transform metadata today emit `primal` with the live `DefId` + `span`. That is a faithful projection, not an omission of nested AIR structure.

### 5.2 Companions

The `companions` section records explicit primal ↔ backward links. It mirrors the fields collected on `AirBackwardPrimal` (device-gated preparation today), projected into stable wire form:

```lisp
(companion
  (primal fN)
  (backward fM)
  (wrt vA vB …)          ; selected differentiable params, as primal value IDs
  (explicit_wrt true|false)
  (device true|false)
  (companion_name "…")   ; annotated @ radix backward name
  ;; optional forward-saved pair when present:
  (forward_saved (saves_def (def D)) (companion_def (def E)) (name "…")))
```

Rules:

- `primal` and `backward` must be distinct function handles present in `functions`.
- `wrt` lists selected differentiable **parameter** value IDs of the primal, in declaration order when `explicit_wrt` is false, or in written `wrt` order when true.
- Each `wrt` `vN` must name a parameter of the primal. Round-trip to live `AirBackwardPrimal::selected_param_sources: Vec<DefId>` resolves each `vN` through that parameter’s required `(source (def D))` field (§6). Encoding `wrt` as bare `(def …)` without the value handle is rejected; the value ID is the stable in-function identity and the DefId is recovered from the param row.
- `selected_input_types` and `ret_ty` on `AirBackwardPrimal` are **not** duplicated on the companion row: they are recovered from the primal’s selected params’ `(ty …)` fields and the primal’s `(ret …)`.
- Empty `companions` is `(companions)` — valid.
- Duplicate companion rows for the same primal are rejected.
- Companion rows do not replace function bodies; both primal and backward remain full `functions` entries.

Error-channel / oracle proof metadata in `AirCompanionRelation` is a separate compiler-internal proof surface; schema 1 companions do not embed oracle packet names. Later issues may extend the companion row once that surface is part of the public wire.

---

## 6. Function and binding layout

```lisp
(fn fN
  (name "…")
  (source (def D))
  (origin oN)
  (span START END)
  (device true|false)
  (params
    (param vI
      (source (def P))
      [(name "…")]
      (ty tJ)
      (mode MODE)
      (span START END))
    …)
  (ret tK)
  (body BLOCK))
```

`BLOCK` is an `AirBlock` (§6.3). The function’s top-level body is not a bare binding list: dropping the block span would lose `AirFunction.body.span`.

### 6.1 Parameter mode

`HirParamMode` on the wire:

| Live | Wire symbol |
| --- | --- |
| `Owned` | `owned` |
| `Ref` (`de`) | `ref` |
| `Mut` (`in`) | `mut` |
| `From` (`ex`) | `from` |
| `Axis` | `axis` |

Unknown modes are rejected.

Every param carries `(source (def P))` for live `AirParam.source: DefId` (set from the HIR param’s `def_id` at lowering). Omitting it is rejected. Companion `wrt` recovery (§5.2) depends on this field.

### 6.2 Binding form

```lisp
(bind vX (ty tY) (origin oZ) (span START END) EXPR)
```

Each binding is exactly one `AirExpr` (below). The binding’s `ty`, `origin`, and `span` are mandatory. Expression heads unknown to schema 1 are rejected — never skipped.

### 6.3 `AirBlock` and `AirMatchArm` wire forms

Live `AirBlock` has `{ bindings, result, span }`. Live `AirMatchArm` has `{ patterns, body, span }`. Schema 1 preserves all three fields on each:

```lisp
(block
  (span START END)
  (bind …) …
  [(result vN)])

(arm
  (span START END)
  (patterns PAT …)
  BODY_BLOCK)
```

Rules:

- `(span …)` is required on every block and every arm (including nested then/else blocks and nested `AirExpr::Block`).
- `BODY_BLOCK` is itself a full `(block …)` carrying its own span.
- `If` and `Match` use these forms for their nested regions (§7.1); they must not flatten arms into a binding-only list.

---

## 7. Supported node families (live inventory)

Schema 1 must encode **every** variant below. Silently dropping or rewriting a live variant into another is a contract violation.

### 7.1 `AirExpr`

| Live variant | Wire head / shape (informative) |
| --- | --- |
| `Copy(v)` | `(copy vN)` |
| `Literal(lit)` | `(literal LIT)` — literal atoms in §7.2; numeric literal bit-level forms defer to prior work where noted |
| `Unit` | `(unit)` |
| `Unary { op, operand }` | `(unary OP vN)` |
| `Binary { op, lhs, rhs }` | `(binary OP vA vB)` |
| `Field { object, field }` | `(field-proj vN (field "…")\|(field-index K))` |
| `Index { object, index }` | `(index vObj vIdx)` |
| `Range { start, end, step }` | `(range vStart vEnd)` or `(range vStart vEnd vStep)` |
| `Array(vs)` | `(array v…)` |
| `Struct { def_id, fields }` | `(struct (def D) (("…" vN) …))` |
| `Record { fields }` | `(record (("…" vN) …))` |
| `Tuple(vs)` | `(tuple v…)` |
| `Block(block)` | `(block (span …) BINDINGS… [(result vN)])` — **nested, not flattened**; span required (§6.3) |
| `If { cond, then, else }` | `(if vCond THEN_BLOCK [ELSE_BLOCK])` where each branch is a full `(block …)` |
| `Match { scrutinees, arms }` | `(match (scrutinees v…) ARM…)` where each `ARM` is `(arm (span …) (patterns PAT…) BODY_BLOCK)` (§6.3) |
| `Call { callee, args }` | `(call (def D) v…)` |
| `TensorOp { op, args }` | `(tensor OP v…)` plus op-specific trailing attrs |
| `ScaledContraction { contract, args }` | `(scaled-contraction CONTRACT v…)` — args order is peer, weights, scales, optional biases |
| `ShapeSize { shape, axis }` | `(shape-size iN)` or `(shape-size iN (axis K))` |
| `Materialize { width, value }` | `(materialize WIDTH vN)` — widthless→machine exit; numeric contract (prior work / prior work) |

### 7.2 `AirLiteral`

| Live | Wire |
| --- | --- |
| `Int(i64)` | `(int N)` (signed decimal) |
| `Float(f64)` | Numeric contract owns canonical float atoms; graph layer treats the slot as an opaque literal payload that round-trips under that contract |
| `ExactDec(Symbol)` | `(exact_dec "…")` — widthless authored decimal (prior work / prior work) |
| `SymConst(AirSymConst)` | `(sym_const NAME)` — closed `{pi,tau,e,pos_inf,neg_inf,nan}` (prior work / prior work) |
| `String` / `Ascii` / `Bytes` | `(string "…")` / `(ascii "…")` / `(bytes "…")` (interned text resolved to string) |
| `Regex { pattern, flags }` | `(regex "…" [flags "…"])` |
| `Bool` | `(bool true)` / `(bool false)` |
| `Nil` | `(nil)` |

### 7.3 `AirUnOp`

Wire symbols: `neg`, `not`, `bit-not`.

### 7.4 `AirBinOp`

Wire symbols (stable English keys, not locale glyphs):

`add`, `sub`, `mul`, `div`, `mod`,
`eq`, `not-eq`, `approx-eq`, `approx-not-eq`, `fuzzy-eq`, `fuzzy-not-eq`, `strict-eq`, `strict-not-eq`,
`lt`, `gt`, `lt-eq`, `gt-eq`,
`and`, `or`, `coalesce`,
`bit-and`, `bit-or`, `bit-xor`, `shl`, `shr`,
`is`, `is-not`, `in-range`, `between`, `not-in-range`, `not-between`.

### 7.5 `AirPattern`

| Live | Wire |
| --- | --- |
| `Wildcard` | `(wildcard)` |
| `Binding(def, name)` | `(binding (def D) "…")` |
| `Alias(def, name, inner)` | `(alias (def D) "…" PATTERN)` |
| `Variant(def, fields)` | `(variant (def D) PATTERN…)` |
| `Literal(lit)` | `(pattern-literal LIT)` |

Or-patterns, type-test patterns, and family patterns have **no** live AIR representation (lowering fails closed). Schema 1 must not invent them.

### 7.6 `AirTensorOp`

Encoder op symbols are the canonical snake/kebab forms below. Op-specific attributes ride as trailing named fields on the `(tensor …)` form; argument vectors stay in live canonical order.

| Live variant | Wire op symbol | Extra fields |
| --- | --- | --- |
| `Cast` | `cast` | — |
| `Add` / `Sub` / `Mul` / `Div` / `Neg` | `add` / `sub` / `mul` / `div` / `neg` | — |
| `Abs` / `Round` | `abs` / `round` | — |
| `Sum` / `Mean` / `Max` / `Min` | `sum` / `mean` / `max` / `min` | — |
| `MatMul` / `Transpose` | `matmul` / `transpose` | — |
| `Permute(AirPermutation)` | `permute` | `(axes N…)` nonempty bijection, length ≤ 255 |
| `Concat { axis }` | `concat` | `(axis N)` |
| `SliceAxis { axis, index }` | `slice-axis` | `(axis N) (index N)` |
| `Fill` / `Reshape` | `fill` / `reshape` | — |
| `Exp` | `exp` | — |
| `Log` | `log` | — |
| `Relu` | `relu` | — |
| `Sqrt` | `sqrt` | — |
| `Gelu` | `gelu` | — |
| `Tanh` | `tanh` | — |
| `Softmax` | `softmax` | — |
| `LogSumExp { axis }` / `LogSumExpVjp { axis }` | `log-sum-exp` / `log-sum-exp-vjp` | `(axis K)` signed |
| `LayerNorm { axis, epsilon_bits, has_gamma, has_beta }` | `layer-norm` | `(axis K) (epsilon-bits U) (gamma bool) (beta bool)` — bit pattern of the f64 literal; numeric contract interprets rounding |
| `SumAxis { axis }` | `sum-axis` | `(axis K)` |
| `CrossEntropy` | `cross-entropy` | — |
| `CrossEntropyInteger` | `cross-entropy-integer` | — |
| `CrossEntropyIntegerVjp` | `cross-entropy-integer-vjp` | — |
| `RmsNorm { axis, epsilon_bits }` | `rms-norm` | `(axis K)` and either `(epsilon-bits U)` or `(epsilon-operand)` when `None` |
| `Rope { pos, dim }` | `rope` | `(pos K) (dim K)` |
| `BatchedAttention { policy, kv_heads, q_per_kv, seq, head_dim, hidden }` | `batched-attention` | `(policy full\|causal)` plus the five `i64` fields |
| Lifted compares / logic / `Select` | `lt` `gt` `lt-eq` `gt-eq` `eq` `not-eq` `and` `or` `not` `select` | — |
| `Gather` / `ScatterAdd` | `gather` / `scatter-add` | — |
| `IndexedGather { axis }` | `indexed-gather` | `(axis N)` |
| `IndexedScatter { axis, policy }` | `indexed-scatter` | `(axis N) (policy overwrite\|sum\|product\|max\|min)` |
| `Scan { combine }` | `scan` | `(combine (def D))` |
| `Detach` | `detach` | — |

`AirPermutation` must remain a validated nonempty bijection; invalid maps are rejected (same rules as `AirPermutation::new`).

Wire op symbols are **distinct per `AirTensorOp` variant**. They are not required to equal `AirTensorOp::method_name()` strings: that helper collapses `CrossEntropy` and `CrossEntropyInteger` onto the same source spelling (`cross_entropy`), which must not happen on the wire.

### 7.7 Scaled contraction payload

`(scaled-contraction …)` carries the live `ScaledContraction` facts. Informative shape:

```lisp
(scaled-contraction
  (orientation left|transposed-left|transposed-right|untransposed-right)
  (peer tN)
  (element tN)
  (operand
    (weights tN)
    (scales tN)
    [(biases tN)])
  (evidence
    (rows AXIS_SIZE)
    (contracted AXIS_SIZE)
    (groups U)
    (group-width GROUP_WIDTH))
  vPeer vWeights vScales [vBiases])
```

`AXIS_SIZE` is either `(literal U)` or `(parameter "…")` (`AxisSize`).  
`GROUP_WIDTH` is either `(literal U)` or `(quotient (coefficient U) (factor "…")…)` (`GroupWidth::Literal` / `GroupWidth::Quotient` over `CountTerm`). Parameter spelling resolves through the document interner like other names. Argument vector order remains **peer, weights, scales, [, biases]**; unknown orientation / axis-size / group-width heads are rejected. Literal extents that interact with numeric policy still defer bit-level rules to prior work.

---

## 8. Deterministic ordering

Encoders produce byte-identical text for equal live programs under a fixed interner snapshot:

1. Section order: `types`, `origins`, `functions`, `companions`.
2. Inside `types` / `origins`: ascending handle order, no gaps.
3. Inside `functions`: `AirProgram.functions` order (`AirFunctionId` ascending as stored).
4. Params / bindings: declaration / vector order.
5. Struct/record fields: live `fields` vector order (do not sort by name).
6. Match arms: live `arms` vector order; patterns left-to-right.
7. Tensor / call / array / tuple argument lists: live vector order.
8. Companion `wrt` lists: order mandated in §5.2.
9. Whitespace: one space between atoms; nested lists may use newline + two-space indent per depth for human diffs, but a compact single-line mode is allowed only if a later codec issue freezes one canonical pretty-printer. Round-trip tests compare the decoded AST, not pretty-print bytes, until that freeze.

Decoders must not rely on section order. They must reject sparse handle tables (missing `t3` when `t4` exists), duplicate handles, and out-of-range references.

---

## 9. Rejection rules (graph layer)

Fail closed on any of the following (illustrative issue tags for later diagnostic mapping — not yet allocated `E####` codes):

| Class | Reject when |
| --- | --- |
| Envelope | Wrong head, missing/malformed `(schema 1)`, unsupported schema |
| Sections | Unknown head, duplicate head, missing required section |
| Handles | Duplicate/gap in `fN`/`tN`/`oN` tables; `vN` duplicate inside one function; reference to missing handle |
| Scopes | Use-before-bind; nested binding escaping its block; block result not visible |
| Names / spans | Missing required name/span (including param/`AirBlock`/`AirMatchArm` spans); `span` with `start > end`; `field` encoded as a numeric symbol or `field-index` encoded as text |
| Parameters | Missing `(source (def …))`; unknown param mode |
| Expressions | Unknown expr/op/literal/pattern/tensor head; wrong arity; invalid permutation; unknown attention/scatter policy; collapsing distinct tensor variants onto one wire symbol |
| Origins / companions | Unknown role; `vjp` pointing at missing primal/bind; companion primal=backward; `wrt` ID that is not a primal parameter; `wrt` that cannot resolve a param `source` DefId; duplicate companion for one primal; origin `(def …)` or `(span …)` that disagrees with the referencing node’s owning function `source` and the node’s own `(span …)` (enforced for all roles: `primal`, `unroll`, `lifted`, `vjp`) |
| Semantics preservation | Any transform that flattens `Block`/`If`/`Match` away, drops block/arm spans, drops `ScaledContraction` evidence/`AxisSize`/`GroupWidth`, or invents `AirValueId`s for pattern bindings |

Type well-formedness beyond handle existence (range bounds, dtype policies, materialize forms) is validated under the numeric contract after the graph layer accepts the shape.

---

## 10. Canonical example

Illustrative **graph** shape only. Float/range payloads are placeholders; see prior work for numeric atoms. Nested `if` is intentional: schema 1 keeps expression-shaped control flow.

```lisp
(air
  (schema 1)
  (types
    (t0 (f64))
    (t1 (tensor f64 (2)))
    (t2 (bivalens)))
  (origins
    (o0 (def 12) (span 100 240) (role primal))
    (o1 (def 12) (span 130 145) (role primal))
    (o2 (def 12) (span 146 165) (role primal))
    (o3 (def 12) (span 170 230) (role primal))
    (o4 (def 12) (span 180 200) (role primal))
    (o5 (def 12) (span 210 225) (role primal))
    (o6 (def 13) (span 300 420) (role primal))
    (o7 (def 13) (span 360 400) (role primal)))
  (functions
    (fn f0
      (name "abs_if_positive")
      (source (def 12))
      (origin o0)
      (span 100 240)
      (device false)
      (params
        (param v0 (source (def 20)) (name "x") (ty t0) (mode owned) (span 110 120)))
      (ret t0)
      (body
        (block
          (span 125 240)
          ;; `(literal …)` float atoms are owned by the numeric contract.
          (bind v1 (ty t0) (origin o1) (span 130 145)
            (literal (float-atom "0")))
          (bind v2 (ty t2) (origin o2) (span 146 165)
            (binary gt v0 v1))
          (bind v3 (ty t0) (origin o3) (span 170 230)
            (if v2
              (block
                (span 180 200)
                (bind v4 (ty t0) (origin o4) (span 180 200) (copy v0))
                (result v4))
              (block
                (span 210 225)
                (bind v5 (ty t0) (origin o5) (span 210 225) (unary neg v0))
                (result v5))))
          (result v3))))
    (fn f1
      (name "abs_if_positive_grad")
      (source (def 13))
      (origin o6)
      (span 300 420)
      (device false)
      (params
        (param v0 (source (def 20)) (name "x") (ty t0) (mode owned) (span 310 320))
        (param v1 (source (def 21)) (name "cot_out") (ty t0) (mode owned) (span 321 330)))
      (ret t0)
      (body
        (block
          (span 340 420)
          (bind v2 (ty t0) (origin o7) (span 360 400) (copy v1))
          (result v2)))))
  (companions
    (companion
      (primal f0)
      (backward f1)
      (wrt v0)
      (explicit_wrt false)
      (device false)
      (companion_name "abs_if_positive_grad"))))
```

Notes on the example:

- Value IDs are unified (`v0` is a parameter in both functions; nested then/else allocate `v4`/`v5` without rewinding the function allocator).
- Each function’s and binding’s `(origin …)` cites a row whose `(def …)` and `(span …)` exactly match that node’s owning function `source` DefId (`f0`→`def 12`, `f1`→`def 13`) and the node’s own `(span …)` (`o0`–`o7`).
- Nested then/else blocks carry their own `(span …)`; a flattened binding list would be a different program.
- Param rows carry `(source (def …))` so companion `(wrt v0)` recovers `AirBackwardPrimal::selected_param_sources` as `(def 20)`.
- `types` entries and `(float-atom …)` are schematic; authoritative numeric/type encoding is prior work.
- The companion row names both functions already present under `functions`.

---

## 11. Relation to later codec work

| Later issue (epic plan) | Consumes this contract for |
| --- | --- |
| Preservation / envelope codecs | Section heads, rejection posture, schema gate |
| Expression / function codecs | Node family inventory, nested scopes, ID rules |
| Origins codec | Role grammar in §5.1 |
| Full round-trip | Ordering + rejection + companion identity |

Implementation belongs in `crates/radix-air-nodes` beside the node definitions (epic correction). Tier registration of `+++ sexp air` is a separate frontmatter issue.

---

## 12. Acceptance for prior work

- [x] Section and ID/reference rules documented against live AIR.
- [x] Function-local and nested scope rules match `validate_program` + lowering notes.
- [x] Provenance roles and companion identity specified.
- [x] Supported node families inventoried from `AirExpr` / literals / ops / patterns / tensor ops / scaled contraction.
- [x] Deterministic ordering, name/span representations, and rejection rules defined.
- [x] Canonical example included; numeric details deferred to [`air-wire-v1-numeric-materialization.md`](air-wire-v1-numeric-materialization.md).
- [x] No silent flattening of live nested AIR semantics; parent wire sketch treated as illustrative only.
