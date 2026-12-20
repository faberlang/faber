# IR Versioning & Capabilities Contract (Format Major, Tagged Optional Fields & `requires`)

- **Tracking**: [#770](https://github.com/faberlang/faber/issues/770) (part of [#195](https://github.com/faberlang/faber/issues/195), Epic [#14](https://github.com/faberlang/faber/issues/14))
- **Status**: **Target design specification** (no compiler, codec, cache, or plugin behavior is changed by this document)
- **Next implementation step**: [#771](https://github.com/faberlang/faber/issues/771) — multi-version schema and per-program feature-set negotiation in [`faber-emitter-protocol`](../../crates/faber-emitter-protocol/src/lib.rs)
- **Related specs**: [Compiler ownership & canonical IR](canonical-ir-and-backend-ownership.md), [BFAB v1 specification](bfab-v1-spec.md), [LIR wire schema 1](lir-wire-v1.md), [Document Signing v1](document-signing-v1.md)

---

## 1. Problem & Goals

Today every IR tier uses a **single sequential integer schema** with **strict equality matching** between compiler and consumer. HIR additionally embeds a reflected structural fingerprint (`wire_shape_hash()`) inside its header and checks it before decoding:

| Tier | Live sequential constant | Source | Wire header form today |
| --- | ---: | --- | --- |
| HIR | `169` (+ `wire_shape_hash: u64`) | [`crates/radix-hir-fhir/src/artifact.rs`](../../crates/radix-hir-fhir/src/artifact.rs) | `(artifact (header 169 <hash>) ...)` |
| AIR | `1` | [`crates/radix-air-nodes/src/sexp.rs`](../../crates/radix-air-nodes/src/sexp.rs) | `(air (schema 1) ...)` |
| MIR (standalone) | `2` | [`crates/radix-mir/src/sexp.rs`](../../crates/radix-mir/src/sexp.rs) | `(mir (schema 2) ...)` |
| MIR (arena/package) | `4` | [`crates/radix-mir/src/sexp/serde_codec/arena_document.rs`](../../crates/radix-mir/src/sexp/serde_codec/arena_document.rs) | `(mir (schema 4) ...)` |
| LIR | `1` | [`crates/radix-lir/src/sexp.rs`](../../crates/radix-lir/src/sexp.rs) | `(lir (schema 1) ...)` |
| KIR | `1` | [`crates/radix-kir/src/program_codec.rs`](../../crates/radix-kir/src/program_codec.rs) | `(kir (object ("schema" (number 1)) ...))` |

This coupling causes three concrete failure modes:

1. **False breakage on additive releases.** HIR moved from `164` to `169` over additive or localized changes. At `169`, adding `is_arena: bool` as positional slot `flags[9]` (list element `10` in `(flags ...)` — see [`hir_function.rs`](../../crates/radix-hir-fhir/src/sexp/hir_function.rs) and [`is_arena_wire_test.rs`](../../crates/radix-hir-fhir/tests/is_arena_wire_test.rs)) changed both `SCHEMA_VERSION` and `wire_shape_hash` (`8_636_301_201_451_487_047`), breaking every installed emitter even when a program never used arena allocation.
2. **Ad hoc capability booleans.** [`Capabilities`](../../crates/faber-emitter-protocol/src/lib.rs) mixes tier schema integers with one-off flags (for example `supports_rational`), and [`check_schema`](../../crates/radix-codegen-shared/src/emitter_operation.rs) rejects any scalar mismatch with `EmitterSchemaMismatch` (`E1933`). Adding a new semantic feature forces another protocol field and another compiler-side special case.
3. **Conflating external wire compatibility with internal cache freshness.** `wire_shape_hash()` derives a 64-bit SHA-256 prefix from `serde_reflection` over Rust `HirArtifact::Deserialize` types ([`shape.rs`](../../crates/radix-hir-fhir/src/shape.rs)). It changes on Rust field renames that do not affect consumers, cannot represent feature subsets, and silently falls back to `0` if reflection fails.

### Goals

This contract adapts the **WebAssembly / SPIR-V capability model** to Faber's S-expression IR (both UTF-8 text and [BFAB v1](bfab-v1-spec.md) binary caching):

- Additive advisory metadata **never** breaks older consumers.
- A new semantic construct breaks **only** programs that actually use it on consumers that do not implement it.
- Plain programs remain portable across compiler and emitter minor releases.
- External wire compatibility is cleanly decoupled from compiler-internal cache keying.
- BFAB v1 containers require **zero** format changes.

---

## 2. Three-Part Versioning Contract

Every canonical IR document (`hir`, `air`, `mir`, `lir`, `kir`) uses three orthogonal mechanisms:

1. **`format` major (`u32`)** — versions only the structural wire grammar and envelope.
2. **Named/tagged optional & advisory fields** — omitted when default; unknown tags skipped cleanly by older readers.
3. **Per-program `(requires (...))` feature set** — the exact sorted set of semantic feature tags used by *that* document.

### 2.1 `format` major (`u32`)

`format` is a non-zero unsigned 32-bit integer (`u32`, starting at `1` for each canonical tier). It versions **only**:

- Top-level envelope grammar and section header placement.
- Core value/atom encodings (for example `(def band offset)`, `(f64-bits <u64>)`, `Uint` vs `Int` vs `Nil`).
- Required positional slots on core structural nodes.
- The skipping contract for tagged optional fields and the semantics of `(requires (...))`.

`format` is **rarely bumped**. Adding an advisory field or a new opt-in semantic construct gated by `requires` does **not** bump `format`.

#### Canonical text envelope shape

In canonical mode, the first two children of the tier root list MUST be `(format <u32>)` and `(requires (<tag> ...))`:

```lisp
(<tier>
  (format 1)
  (requires (<feature-tag> ...))
  ...)
```

- Child `0` is the tier head symbol (`hir`, `air`, `mir`, `lir`, or `kir`).
- Child `1` is `(format <u32>)`, where `<u32>` is an unsigned integer atom (`Sexp::Uint`).
- Child `2` is `(requires (<tag> ...))`, where the inner list contains zero or more bare symbols (`Sexp::Symbol`) sorted in strictly ascending raw ASCII/UTF-8 byte order with zero duplicates.
- Plain programs emit `(requires ())` (explicit empty list, never omitted).
- Canonical `format >= 1` headers **MUST NOT** emit `wire_shape_hash`.

> **Separation from BFAB container version:** A BFAB file's `header.format_version` (`1`) versions the *binary container and S-expression token stream* ([`bfab-v1-spec.md` §3](bfab-v1-spec.md)). Each section's IR `format` major is an independent `u32` carried both in `TOC[i].tier_schema_version` and in the section root's `(format <u32>)` form (§5).

### 2.2 External wire compatibility vs. internal `ir_cache` keys

External interchange and internal incremental compilation have **different** soundness requirements and MUST NOT share one gate:

| Boundary | Compatibility / freshness key | Failure policy |
| --- | --- | --- |
| **External wire** (compiler ↔ emitter, cross-version readers, archived IR) | `format` major + `program.requires ⊆ emitter.features` | Refuse with named diagnostic before dispatch (missing feature + span, or `format` mismatch). Never gates on `wire_shape_hash` or compiler commit SHA. |
| **Internal `ir_cache`** ([`crates/radix-program/src/ir_cache/`](../../crates/radix-program/src/ir_cache/mod.rs)) | `producer_build_identity` + `format` major + `EffectivePolicyFingerprint` + encoding + source/dependency digests | **Fail-closed** cache miss forcing fresh lowering whenever `producer_build_identity` is unknown, empty, or changed (`PolicyDisableReason::UnknownProducerBuildIdentity`). |

In the live codebase, [`EffectivePolicyFingerprint`](../../crates/radix-program/src/ir_cache/policy_fingerprint.rs), [`clif_build.rs`](../../crates/faber/src/package/clif_build.rs), [`kir_document.rs`](../../crates/faber/src/package/kir_document.rs), and [`standalone_air.rs`](../../crates/radix-program/src/ir_cache/standalone_air.rs) already bind internal caches to `producer_build_identity`. Retiring `wire_shape_hash` from the external wire contract keeps `ir_cache` strict and sound: a compiler change that alters lowering output without bumping `format` still invalidates internal caches via `producer_build_identity`, while leaving installed emitters working across releases.

As canonical HIR replaces legacy schema `169` (tracked separately), `wire_shape_hash` is removed from [`FrontendSkipBaseline`](../../crates/radix-program/src/ir_cache/frontend_skip.rs) and [`TransportReuseKey`](../../crates/radix-program/src/ir_cache/transport_reuse.rs) in favor of `format` major paired with `producer_build_identity`.

---

## 3. Named/Tagged Optional & Advisory Fields

Instead of appending booleans or nullable slots to fixed positional lists (such as HIR's 10-element `(flags ...)` node), extensible metadata and non-default properties are emitted as **tagged optional sublists**.

### 3.1 Encoding rules

- **Form:** `(<tag> <value> ...)` for valued fields, or `(<tag>)` / `(<tag> #true)` for boolean markers (each tier spec fixes the arity of its own tags).
- **Omit defaults:** When a field equals its documented default (for example `false`, `0`, empty list, or absent), encoders **MUST omit** the tagged form entirely. This keeps canonical byte output minimal and prevents new default-valued fields from perturbing existing documents.
- **Canonical order:** When multiple tagged optional fields appear in the same container list (typically as a trailing `(meta ...)` or inline option tail), encoders **MUST** emit them sorted in strictly ascending raw ASCII/UTF-8 byte order by `<tag>`.
- **Duplicate tags:** Decoders **MUST** reject duplicate occurrences of the same `<tag>` within a single scope as malformed.

### 3.2 Forward-compatibility skip rule

Within the same `format` major, an older reader encountering an **unrecognized** tagged optional form in an extension position:

1. **MUST** validate that it is structurally well-formed S-expression data within the reader's depth and node resource limits (so hostile inputs cannot bypass bounds checks).
2. **MUST** skip it cleanly without error and without altering the semantics of surrounding required fields.
3. **MUST NOT** treat an unknown tag as a required semantic feature — any construct whose absence would alter observable behavior belongs in `(requires (...))` (§4), not in an ignorable advisory tag.

> **Why this never silences a real semantic mismatch:** The forward-compatibility skip rule applies *only* to optional/advisory extension slots. Core semantic AST/IR nodes, security envelopes (such as [Document Signing v1](document-signing-v1.md)), and container headers/TOCs ([BFAB v1](bfab-v1-spec.md)) remain strictly validated.

### 3.3 Examples of advisory vs. non-advisory fields

| Field / metadata | Advisory / skippable? | Notes |
| --- | --- | --- |
| Presentation metadata, trivia, display tokens, source-anchor hints | Yes | Ignored by codegen consumers that do not render source. |
| Proof/optimization hints (e.g., alignment hint, provenance tag) | Yes | Sound to ignore; consumer may miss an optimization, never miscompile. |
| Deprecation notices (`since`, `note`, `replace`, `retired`) | Yes | Diagnostic-only metadata. |
| Target-optional hints (e.g., `(is-arena #true)` when purely an allocation hint) | Yes, *only* if ignoring it preserves semantics | If a program *requires* arena semantics for correctness or contract, it MUST use a `requires` feature tag instead. |
| Exact rational values, targeted breaks, custom numeric policies | **No** | Ignoring them changes program meaning; gate via `(requires (...))`. |

> **Promotion rule:** Never silently reinterpret an existing optional advisory tag as semantically mandatory. If an advisory hint later becomes load-bearing for correctness, either introduce a new `requires` feature tag (§4) or bump `format` major (§2.1, §5).

### 3.4 Round-tripping & preservation

- Consumers (emitters, verifiers, analyzers) may drop unknown advisory tags after parsing.
- Lossless formatters or canonical re-encoders operating on a document whose `format` they support SHOULD preserve unknown advisory tags untouched when rewriting within the same scope; if a tool strips unknown tags, it MUST declare that it produces a derived document rather than canonical bytes for the original.

---

## 4. Per-Program `(requires (...))` Feature Set

### 4.1 Feature tag grammar

Every feature tag in `(requires (...))` is a bare lowercase ASCII symbol matching:

```text
^[a-z][a-z0-9-]*-v[1-9][0-9]*$
```

- The `-v<N>` suffix versions the individual feature contract independently of `format` major.
- Changing the semantics of an existing feature in an incompatible way introduces `<name>-v2`; `<name>-v1` keeps its frozen meaning.
- Tags are scoped per tier (for example, `hir` and `lir` maintain separate registries, though matching semantics should reuse the same name where practical).

Illustrative feature tags:

- `rational-v1` — exact arbitrary-precision rational type and constants (generalizing today's `Capabilities::supports_rational` boolean).
- `targeted-break-v1` — labeled / multi-level loop break semantics.
- `partial-output-v1` — partial-output kernel write contract.
- Tier-local capabilities in [LIR wire schema 1](lir-wire-v1.md) (such as `int-64`, `i128-arith`, `float-32`, `float-64`, `simd-128`, `multi-return`) map directly onto this model once given version suffixes (`int-64-v1`, `i128-arith-v1`, `simd-128-v1`, `multi-return-v1`, etc.).

### 4.2 Producer obligations

1. **Per-program minimalism:** The producer computes `(requires (...))` from *the constructs actually present in this document* — never from the compiler's full supported feature list. A program that does not use exact rationals MUST NOT emit `rational-v1`.
2. **Canonical ordering:** Sort tags in strictly ascending raw ASCII/UTF-8 byte order and deduplicate. Plain programs emit `(requires ())`.
3. **Soundness (no under-reporting):** Every construct whose semantics would be lost, miscompiled, or unrecognized by a baseline `format` reader MUST emit its corresponding feature tag. Each feature tag should ship with at least two fixture tests: one program using the construct (asserting tag presence) and one plain program (asserting tag absence).
4. **Diagnostic provenance:** While lowering or collecting requirements, the producer records at least one primary source span for each emitted feature tag (so the host driver can report *where* the unsupported feature originated without embedding extra span noise into canonical IR bytes when spans are not otherwise needed).

### 4.3 Consumer & host admission rule (`⊆` check)

Before emitting or executing a document, the compatibility check is:

1. Negotiate a mutually supported `format` major between producer and consumer (see §7.3).
2. Verify set inclusion:

```text
program.requires ⊆ emitter.features[tier][format]
```

**Host pre-dispatch check (compiler driver):**

- Performed **before** spawning the emitter plugin; plugin `stdin` is never opened on mismatch.
- Reports **all** missing tags (in sorted order), the target name, tier, negotiated `format` major, and the primary source span(s) introducing each missing feature.
- Replaces ad hoc pre-dispatch checks such as the current `if !caps.supports_rational` branch in [`crates/faber/src/commands/emitter_plugin.rs`](../../crates/faber/src/commands/emitter_plugin.rs).

**Defensive consumer check (standalone readers):**

- An emitter or standalone tool handed a document directly (outside the host driver) **MUST** still check `program.requires ⊆ self.supported_features` before decoding the body and refuse explicitly if any required tag is unknown.

---

## 5. Change Classification Rule

Every change to a canonical IR MUST be classified into exactly one category:

| Category | Change description | Wire mechanism | `format` major bump? | Breaks existing plain programs on older emitters? |
| --- | --- | --- | --- | --- |
| **(a) Advisory / ignorable** | Metadata, presentation info, proof/optimization hint, target-optional hint safe to ignore | Tagged optional field (omitted at default); **not** in `requires` | No | **No** |
| **(b) New semantic construct** | New operation, type, control-flow form, or opt-in policy whose meaning cannot be ignored | Named `<name>-v1` tag in `(requires (...))` emitted **only when used** | No | **No** (fails cleanly only for programs using the new construct) |
| **(c) Breaking structural change** | Changes envelope grammar, reorders/removes/retypes required positional fields, changes core value/ID encoding, or alters meaning of unflagged existing constructs | Increment `format` major (`format` + 1) | **Yes** | Yes (negotiated / refused before dispatch) |

### Concrete examples

- **Category (a):** Adding `(is-arena #true)` as a tagged optional allocation hint (only when safe to ignore), adding source-display tokens, or attaching a new optimization/alignment fact.
- **Category (b):** Adding exact rationals (`rational-v1`), targeted multi-level break (`targeted-break-v1`), or a partial-output contract (`partial-output-v1`).
- **Category (c):** Replacing `(artifact (header 169 <hash>) ...)` with `(hir (format 1) (requires ...) ...)`, changing `(def band offset)` to a different representation, or removing an unflagged core expression form.

---

## 6. BFAB v1 Alignment

This contract requires **zero changes** to the [BFAB v1 container specification](bfab-v1-spec.md):

| BFAB v1 field | Size | Value under this contract |
| --- | ---: | --- |
| `header.format_version` | `u16` LE | Unchanged (`1`) — versions only the BFAB container and token stream. |
| `TOC[i].name` | `[u8; 15]` | Tier name (`"hir"`, `"air"`, `"mir"`, `"lir"`, `"kir"`). |
| `TOC[i].tier_schema_version` | `u32` LE | Carries the tier's canonical `format` major (e.g., `1`), or the legacy sequential schema integer (e.g., `169`) for legacy sections. |
| `TOC[i].encoding_flags` | `u32` LE | Bit `0` (`SECTION_FLAG_ITEM_INDEX = 0x0000_0001`) enables O(1) header & `requires` seek. |
| Section `token_stream` root | varint | Exact same S-expression tree as UTF-8 text: `(<tier> (format <u32>) (requires (...)) ...)`. |

### Streaming & direct-seek friendliness

With `SECTION_FLAG_ITEM_INDEX` set, [`handroll::bfab`](../../crates/handroll/src/bfab.rs) records every **depth-1 and depth-2** node in strict pre-order inside `item_index` (matching [`bfab-v1-spec.md` §5](bfab-v1-spec.md) and [`bfab_roundtrip_test.rs`](../../crates/radix-hir-fhir/src/sexp/envelope/bfab_roundtrip_test.rs)). Because the canonical header `(format <u32>)` always has exactly two depth-2 children (`format` and `<u32>`), the prefix indices are fixed:

- `item_index[0]` → tier head symbol (e.g., `hir`, depth 1)
- `item_index[1]` → `(format <u32>)` (depth 1; or legacy `(header ...)` / `(schema ...)`)
- `item_index[2]` → `format` (depth 2 child of `(format <u32>)`)
- `item_index[3]` → `<u32>` (depth 2 child of `(format <u32>)`)
- `item_index[4]` → `(requires (<tag> ...))` (depth 1)

A BFAB reader can validate container/section SHA-256 integrity, seek directly to `item_index[1]` and `item_index[4]`, and perform both `format` negotiation and `program.requires ⊆ emitter.features` admission **without decoding the rest of the section payload**. (Readers that also handle legacy headers inspect `item_index[1]` first, since a legacy header may have a different number of depth-2 children — for example HIR's `(header 169 <hash>)` has three.)

### Signing boundary preserved

Per [`bfab-v1-spec.md` §8.2](bfab-v1-spec.md), text v1 `+++ signature` trailers remain strictly forbidden on BFAB bytes (`signed_binary_forbidden`). Cached BFAB blobs are authenticated by external manifest SHA-256 digests.

---

## 7. Legacy Transition, Disambiguation & Rollback

### 7.1 Legacy vs. canonical mapping

| Tier | Legacy sequential schema(s) | Canonical starting point |
| --- | --- | --- |
| HIR | `169` (+ `wire_shape_hash`) | `(hir (format 1) (requires (...)) ...)` |
| AIR | `1` | `(air (format 1) (requires (...)) ...)` |
| MIR | `2` (standalone), `4` (arena/package) | `(mir (format 1) (requires (...)) ...)` |
| LIR | `1` | `(lir (format 1) (requires (...)) ...)` |
| KIR | `1` | `(kir (format 1) (requires (...)) ...)` |

### 7.2 Disambiguating `schema 1` vs. `format 1`

AIR, LIR, and KIR already use sequential schema integer `1`, which numerically equals canonical `format` major `1`. Three rules prevent aliasing:

1. **On the wire (text & BFAB):** Child `1`'s tag is authoritative. Legacy uses `(schema 1)` (or HIR `(header 169 <hash>)`, or KIR `(object ("schema" (number 1)) ...)`), whereas canonical uses `(format 1)` followed by `(requires (...))`. A BFAB reader **MUST** inspect `item_index[1]`'s head symbol and never infer legacy vs. canonical from `TOC[i].tier_schema_version` alone.
2. **In `capabilities` JSON ([#771](https://github.com/faberlang/faber/issues/771)):** Legacy descriptors keep scalar `schema_version` / `schema_versions`. Canonical descriptors declare `format` / `formats` + per-tier `features` under distinct keys so legacy `1` and canonical `1` cannot collide.
3. **In `ir_cache` records:** Cache entries tag the wire contract family (`legacy` vs. `canonical`) alongside the version number and `producer_build_identity`.

### 7.3 Multi-version negotiation (handoff to #771)

When negotiating a tier between the host compiler and an emitter plugin:

1. **Canonical preferred over legacy:** If both host and plugin support at least one canonical `format` major for the tier, select canonical.
2. **Highest mutual version:** Within the selected family, choose the highest mutually supported version (`max(host ∩ plugin)`).
3. **Legacy compatibility:** Single-version legacy plugins advertising only `schema_version` continue to work unchanged as long as the host still builds that legacy serializer.
4. **Fail closed:** If the supported sets are disjoint (or `program.requires ⊈ emitter.features`), refuse cleanly **before** preparing the tier or opening plugin `stdin`.

### 7.4 Reader-first upgrade & rollback order

1. **Contract (this document, #770):** Zero runtime or plugin changes.
2. **Negotiation (#771):** Land multi-version and `features` negotiation in `faber-emitter-protocol` and CLI dispatch. Legacy-only plugins remain unchanged.
3. **Upgrade readers first:** Ship emitter releases advertising both their legacy `schema_version` and canonical `format: 1` with their supported `features`.
4. **Add canonical producer (dual-capable):** Compiler emits canonical `format: 1` for consumers that negotiate it, while continuing to emit legacy for legacy-only plugins. Verify cross-emitter byte equality and per-feature fixture suites.
5. **Flip defaults:** Make canonical `format: 1` the default only after released consumers support it and corpus/integration gates are green.
6. **Retire legacy:** Remove legacy sequential schemas, `wire_shape_hash` external gates, and ad hoc boolean capability fields only in a dedicated follow-up after no supported consumer requires them.

**Rollback policy:**

- **Producer rollback (stages 2–5):** Reverting the producer default (or removing canonical from the producer's advertised set) causes dual-capable emitters to fall back cleanly to legacy negotiation with no plugin reinstall.
- **Feature rollback:** Stopping the producer from emitting a newly introduced `<name>-v1` tag restores compatibility for all plain programs immediately without bumping `format` or replacing emitters.
- **Consumer rollback:** Older emitters remain usable for all plain programs and any program whose `(requires (...))` is a subset of their advertised `features`.

---

## 8. Concrete Wire Examples

### 8.1 Text S-expression headers

Plain program (no optional semantic features used; default optional flags omitted):

```lisp
(hir
  (format 1)
  (requires ())
  (source-identity ...)
  (function "main" ...))
```

Program using exact rationals and targeted breaks, plus an optional advisory hint (`is-arena`) that older `format 1` readers may safely skip:

```lisp
(hir
  (format 1)
  (requires (rational-v1 targeted-break-v1))
  (source-identity ...)
  (function "scale"
    ...
    (meta
      (doc-hint "generated helper")
      (is-arena #true))))
```

Notice that:

- Tags inside `(requires (...))` are sorted ascending (`rational-v1` < `targeted-break-v1`).
- Tags inside `(meta ...)` are sorted ascending (`doc-hint` < `is-arena`).
- An older `format 1` reader that does not know `doc-hint` or `is-arena` skips them without error, while checking `rational-v1` and `targeted-break-v1` against its supported `features`.

### 8.2 BFAB v1 TOC & `ITEM_INDEX` mapping

A single-section BFAB v1 container storing the second HIR document above:

```text
Header (offset 0..56):
  magic              = "BFAB"
  format_version     = 1                  (container/token stream version)
  flags              = 0x0000
  section_count      = 1
  reserved           = 0
  file_length        = <exact byte len>
  header_toc_sha256  = SHA-256(...)

TOC[0] (offset 56..128):
  name_len            = 3
  name                = "hir\0\0\0\0\0\0\0\0\0\0\0\0"
  tier_schema_version = 1                 (HIR canonical format major)
  encoding_flags      = 0x0000_0001       (SECTION_FLAG_ITEM_INDEX)
  byte_offset         = 128
  byte_len            = <section byte len>
  payload_sha256      = SHA-256(section)

Section[0] token_stream (root = ListSmall / ListVarint):
  item_index[0] -> Symbol("hir")                              (depth 1)
  item_index[1] -> (format 1)                                 (depth 1; disambiguates from legacy)
  item_index[2] -> Symbol("format")                           (depth 2)
  item_index[3] -> 1                                          (depth 2)
  item_index[4] -> (requires (rational-v1 targeted-break-v1)) (depth 1; O(|requires|) gate)
  item_index[5] -> Symbol("requires")                         (depth 2)
  item_index[6] -> (rational-v1 targeted-break-v1)            (depth 2; elements are depth 3)
  item_index[7] -> (source-identity ...)                      (depth 1; remaining forms follow)
```

### 8.3 `capabilities` JSON descriptors

Legacy-only descriptor (exact live shape accepted by [`RawCapabilities`](../../crates/faber-emitter-protocol/src/lib.rs) today):

```json
{
  "protocol_version": 1,
  "target": "example",
  "output_extension": "ex",
  "supports_rational": false,
  "input_tiers": [
    { "tier": "hir", "schema_version": 169 }
  ]
}
```

Illustrative transitional dual-capable descriptor (target shape to be finalized in [#771](https://github.com/faberlang/faber/issues/771)):

```json
{
  "protocol_version": 1,
  "target": "example",
  "output_extension": "ex",
  "input_tiers": [
    {
      "tier": "hir",
      "schema_version": 169,
      "formats": [1],
      "features": ["partial-output-v1", "rational-v1"]
    }
  ]
}
```

Illustrative canonical-only descriptor (no sequential `schema_version`, no `wire_shape_hash`):

```json
{
  "protocol_version": 1,
  "target": "example",
  "output_extension": "ex",
  "input_tiers": [
    {
      "tier": "hir",
      "formats": [1],
      "features": ["partial-output-v1", "rational-v1"]
    }
  ]
}
```

> **Note:** Exact JSON field names for multi-version canonical declarations (`formats` vs. `schema_versions`, per-tier `features` typing, and legacy `supports_rational` bridging) are finalized and fixture-tested in [#771](https://github.com/faberlang/faber/issues/771).

### 8.4 Pre-dispatch missing-feature diagnostic

When a program requires `rational-v1` and `targeted-break-v1`, and the selected `example` plugin advertises `hir` `format 1` with `features: ["partial-output-v1"]`, the compiler refuses **before** opening plugin `stdin` and reports all missing features with their source spans (exact diagnostic code allocated in [#771](https://github.com/faberlang/faber/issues/771)):

```text
error[emitter_missing_features] target=example tier=hir format=1 missing=rational-v1,targeted-break-v1: plugin `example` does not support required IR feature(s)
  --> src/calc.fab:14:9  (`rational-v1` required here)
  --> src/calc.fab:29:13 (`targeted-break-v1` required here)
```

For `format` major mismatches (or legacy scalar schema mismatches), existing `EmitterSchemaMismatch` (`E1933`) continues to apply.

---

## 9. Open Implementation Items (Out of Scope for #770)

- Exact JSON schema, negotiation precedence tests, and missing-feature diagnostic code allocation in [`faber-emitter-protocol`](../../crates/faber-emitter-protocol/src/lib.rs) and [`emitter_operation.rs`](../../crates/radix-codegen-shared/src/emitter_operation.rs) — tracked by [#771](https://github.com/faberlang/faber/issues/771).
- Per-tier canonical `format 1` encoder/decoder rollout, advisory field registries, and feature-tag registries (starting with canonical HIR in [#775](https://github.com/faberlang/faber/issues/775)).
- Retirement of `wire_shape_hash` from external headers and internal `FrontendSkipBaseline` / `TransportReuseKey` structures once canonical HIR replaces legacy schema `169`.
