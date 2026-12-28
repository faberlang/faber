# Format 2 Canonical IR Wire Specification (`[2, 0]`)

- **Tracking**: [#1330](https://github.com/faberlang/faber/issues/1330) (Phase 0 of [#1328](https://github.com/faberlang/faber/issues/1328)), [#1384](https://github.com/faberlang/faber/issues/1384), [#1385](https://github.com/faberlang/faber/issues/1385)
- **Status**: **Frozen Phase 0 Specification** (operator decisions locked 2026-12-22; zero runtime behavior changes in Phase 0)
- **Related specs**: [IR Versioning & Capabilities Contract](ir-versioning-and-capabilities.md), [BFAB v1 Specification](bfab-v1-spec.md), [Compiler Ownership & Canonical IR](canonical-ir-and-backend-ownership.md)
- **Conformance vectors**: [`docs/design/ir-format-2-vectors/`](ir-format-2-vectors/README.md)

---

## 1. Architectural Decisions Frozen in Phase 0

1. **Straight to Format 2 (`[2, 0]`) — no Format-1 bridge.** Legacy schema `169` stays untouched until Phase 4 removal ([#1334](https://github.com/faberlang/faber/issues/1334)). There is no transitional positional Format 1 (`(format 1 R)`).
2. **All-key-value structural records.** Every structural record node uses `(tag (key value) ...)` with strictly ascending raw UTF-8 byte key order, unique keys, declared defaults omitted, and bounded unknown-key skipping. `(meta ...)` is permanently forbidden.
3. **Compact positional atoms & variants.** Small value-shaped atoms and variant payloads stay compact and positional, strictly disjoint in tag namespace from keyed record tags.
4. **BFAB v1 TOC version packing.** `TOC[i].tier_schema_version` (`u32` LE) packs `(format << 16) | revision`. Format `[2, 0]` encodes as `(2 << 16) | 0 = 0x0002_0000` (`131072`). Legacy sequential schemas (`<= 65535`) naturally sit in `format == 0` with zero BFAB container format changes.
5. **Clean `PROTOCOL_MAJOR = 2` capability cutover.** External emitter capabilities bump to `protocol_version: 2` with numeric list-of-pairs `"tiers": { "hir": [[2, 0]] }` (always list-of-pairs, never bare pairs or strings) and no multi-release dual-parse window across release registries. The duplicate private `Caps` parser in `release_registry.rs` ([#807](https://github.com/faberlang/faber/issues/807)) is deleted and delegated to `faber-emitter-protocol`.
6. **Derived-fact ownership.** Compiler-computed tables are carried as optional keyed root side tables (omitted when empty; consumers that do not need them skip them cleanly). Post-decode `host_float_widen` lives once in the shared Norma/wire decode layer and is never duplicated per emitter.
7. **Coded wire diagnostics.** Format-2 malformed/unsupported wire errors surface through stable coded diagnostics with structured arguments rather than ad hoc uncoded errors.

---

## 2. Root Envelope & Document Wrapper

### 2.1 Root S-expression envelope

Every Format-2 HIR payload has the exact root shape:

```lisp
(hir
  (format 2 0)
  (requires (<feature-tag> ...))
  (<section-tag> (<key> <value>) ...)
  ...)
```

- **Child `0`:** Tier symbol (`hir`; future canonical record tiers use `air`, `mir`, `kir`).
- **Child `1`:** Positional two-atom version header `(format <u32:major> <u32:revision>)`. For Format 2 initial revision this is `(format 2 0)` using `Sexp::Uint`. Readers **MUST** verify both atoms before decoding any section; mismatch fails closed with `E1933`.
- **Child `2`:** Positional feature gate `(requires (<tag> ...))`.
  - Inner list elements are bare `Sexp::Symbol` tokens matching `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
  - Tags **MUST** be strictly ascending in raw UTF-8/ASCII byte order with no duplicates.
  - Plain programs emit `(requires ())` (never omitted).
  - Readers **MUST** check `program.requires ⊆ consumer.supported_features` before decoding sections and refuse missing tags with `E1979`.
- **Children `3..`:** Root section records, each a keyed record `(<section-tag> (<key> <value>) ...)`, ordered by `<section-tag>` in strictly ascending raw UTF-8 byte order with no duplicates.
- **No `wire_shape_hash`:** Format-2 envelopes never emit or verify `wire_shape_hash`.

### 2.2 Document wrapper & bare payloads

- **IR-only `.fab` document files** wrap the pretty-printed Format-2 S-expression inside the standard `.fab` frontmatter and digest section:
  ```text
  +++ toml
  locale = "en"

  +++ sexp hir sha256:<64-hex-lowercase>
  (
    hir
    (format 2 0)
    (requires ())
    ...
  )
  ```
  - The SHA-256 digest is computed over the exact pretty-printed Format-2 payload bytes **including its single trailing `\n`**.
  - `edition` propagates in `+++ toml` when non-default.
  - `analysis-stamp` is omitted (zeroed) on emitted portable documents.
- **Bare Format-2 payloads** (starting directly at `(hir (format 2 0) ...)`) are legal on plugin `stdin` pipes and inside BFAB v1 section token streams.

---

## 3. Keyed Records vs. Compact Positional Atoms/Variants

### 3.1 Keyed record rules

Every structural record node has the form:

```lisp
(<record-tag>
  (<key-1> <val-1>)
  (<key-2> <val-2>)
  ...)
```

1. **Key syntax:** Every field is a 2-element list `(key value)` where `key` is a lowercase ASCII kebab-case `Sexp::Symbol` (`^[a-z][a-z0-9-]*$`).
2. **Strict ascending order & uniqueness:** Field keys **MUST** be in strictly ascending raw UTF-8 byte order (`prev.as_bytes() < next.as_bytes()`). Unsorted or duplicate keys are malformed and **MUST** be rejected.
3. **Default omission:** Encoders **MUST** omit fields equal to their declared defaults:
   - `bool`: `#false`
   - `Option<T>`: `#nil` / `None`
   - Lists / maps / tables: empty `()`
   - Optional strings: `""`
   - Declared default counters/bitmasks/enums: `0`, `owned` parameter mode, default posture, default local size, zero `analysis-stamp`, default display tokens.
4. **Unknown-key skipping (forward compatibility):** Within Format 2 (`format == 2`), a reader encountering an unknown key `(k v)` inside a known record (or an unknown optional root section):
   - **MUST** structurally validate `v` within bounded depth and node limits (rejecting malformed S-expressions, nested `(meta ...)`, or resource-limit violations);
   - **MUST** skip `(k v)` without error and without altering surrounding fields;
   - **MUST NOT** skip a missing required key.
   Any semantically mandatory addition **MUST** be gated by `(requires (...))` rather than relying on an unknown key.
5. **Forbidden `(meta ...)`:** The tag `meta` is permanently forbidden both as a record/node head and as a record field key anywhere in a Format-2 tree.

### 3.2 Compact positional atoms and variants

The following small value-shaped payloads remain positional lists (never keyed records):

| Category | Compact positional form |
| --- | --- |
| Definition identity | `(def <band> <offset>)` (e.g., `(def user 0)`, `(def hir-synthetic 0)`, `(def builtin 2)`) |
| Source span | `(span <start-byte> <end-byte>)` |
| HIR IDs / semantic type-form heads | `(hir-id <u32>)`, `(semantic <type-form-level>)` (bare `Uint` level) |
| Literals | `(int-text "<digits>")`, `(big-int "<digits>")`, `(float-text "<text>")`, `(f64-bits <u64>)`, `(rational "<num>" "<den>")`, `(bool #true|#false)`, `(string "...")`, `(char <u32>)` |
| Paths & operators | `(path ...)`, `(binary <op> <lhs> <rhs>)`, `(unary <op> <operand>)`, `(int <op> <lhs> <rhs>)`, `(float <op> <lhs> <rhs>)` |
| Type & index constructors | `(prim <name>)`, `(list <elem-ty>)`, `(map <k-ty> <v-ty>)`, `(option <ty>)`, `(tuple <ty> ...)`, `(fn (<param-ty> ...) <ret-ty>)`, `(named <def> (<arg-ty> ...))`, `(index-const <u64>)`, `(index-var <u32>)` |
| Provenance / callable keys | `(callable-function <def>)`, `(callable-method <def> <name>)`, `(callable-interface-method <def> <name>)`, `(callable-closure <id>)` (bare `Uint` ID; method names are strings), `(borrow-none)`, `(borrow-param <idx>)`, `(borrow-fresh)` |
| Conversion routes | `(route-builtin <name>)`, `(route-fn <def>)`, `(route-exact)`, `(route-narrow <policy>)` |

**Global namespace separation rule:** Compact variant tags and keyed record tags live in strictly disjoint namespaces. No tag in the keyed record registry (§4) may be reused as a compact positional variant tag.

---

## 4. Frozen HIR Record Registry (`[2, 0]`)

`crates/radix-wire` owns the generic keyed-record validator/builder; `crates/radix-hir-fhir` (and its mirror `native/norma/src/hir/`) owns the HIR record registry below.

### 4.1 Root sections under `(hir (format 2 0) (requires (...)) ...)`

- **Required root sections (4):**
  - `interner` — optional key: `symbols`
  - `module` — optional keys: `entry`, `entry-args-name`, `entry-is-async`, `items`
  - `source` — optional keys: `content-hash`, `path`
  - `type-table` — optional keys: `authored-bits`, `authored-over-128-int`, `authored-page-width`, `authored-wide-int`, `indices`, `next-index-var`, `types`, `unspecified-shape`
- **Optional keyed root side tables (omitted when default-empty; consumers skip unneeded tables):**
  - *Already implemented in `#1336` spike (11):*
    - `analysis-stamp` — required: `value` *(omitted/zeroed on emitted portable docs)*
    - `callable-discipline` — optional: `rows` (`discipline-row`: req `key`, opt `authored-pure`, `authored-static`, `settled-pure`, `settled-static`)
    - `display-tokens` — optional: `false`, `none`, `true`, `tuple`
    - `function-facts` — optional: `entries`, `entry` (`entry`: req `def`, `fact`; `fact`: opt `calls`, `captures`, `direct-failure`, `err-ty`, `is-async`, `is-generator`, `may-fail`, `parameters`, `requires-await`; `capture`/`param-mode`: req `def`, `mode`)
    - `gpu-builtins` — optional: `builtins` (`builtin`: req `def`, `name`)
    - `kernel-eligibility` — optional: `functions` (`elig`: req `def`, `status`, opt `dependencies`, `reasons`; `diag`: req `code`, `span`, opt `args`, `issue`)
    - `presentation` — optional: `authored-types`, `trivia`
      - `trivia` — optional: `attachments`, `block-ends`, `entry`, `owners`, `program-end`
      - `owner` — required: `id` (bare `Uint`), `kind`; optional: `semantic`
      - `attachment` — required: `anchor`; optional: `leading`
      - `block-end` — required: `id` (bare `Uint`), `span`
      - `program-end` — required: `id` (bare `Uint`), `span`
      - `authored` — required: `form`, `site`
      - `site` — required: `owner`, `slot`
      - `slot` — required: `kind`; optional: `annotation`, `field`, `ordinal`
      - `form` — required: `head`, `ty`; optional: `args`, `label`
    - `provenance` — optional: `functions` (`provenance-row`: req `function`, `returned-borrow`, opt `last-uses`, `regions`; `region`: req `from`, `to`; `last-use`: req `borrower`, `site`)
    - `resolved-generic-calls` — optional: `calls` (`generic-call`: req `span`, opt `bindings`, `call-id`, `callee`; `binding`: req `name`, `source`, `witness`)
    - `resolved-uses` — optional: `uses` (`use`: req `key`, `kind`, opt `enclosing`, `local`)
    - `resolver` — optional: `conversions` (`conv`: req `destination`, `source`, `span`, opt `builtin`, `fn`)
  - *Completed in Phase 1 (`#1331`) as optional keyed root sections (14):*
    - `cli-program` — optional: `commands`, `global-options`, `name`, `root`, `version`
    - `contract-roles` — optional: `closing`, `ordering`, `ordering-bindings`, `sinking`, `sinking-bindings`
    - `conversation-constructor` — required: `def`
    - `conversion-policy-verdicts` — optional: `verdicts`
    - `deprecations` — optional: `entries`
    - `discard-binding-exprs` — optional: `exprs`
    - `kernel-requirements` — optional: `entries`, `launch-guards`, `region-reports`
    - `libraries` — optional: `bindings`, `exports`, `items`, `reexports`
    - `local-constant-facts` — optional: `facts`
    - `portable-policy` — required: `policy` *(replaces spike's rejection of non-empty `portable_policy`)*
    - `provider-units` — optional: `units`
    - `radix-lanes` — optional: `lanes`
    - `shape-obligations` — optional: `obligations`
    - `tensor-edge-policies` — optional: `policies`

### 4.2 Core HIR body records (frozen from `#1336` spike)

> **Node `id` encoding:** On `item`, `end`, `statement`, `expression`, `owner`, `block-end`, and `program-end` records, the `id` field value is a **bare `Sexp::Uint`** (for example `(id 6)`, matching `valid-plain.hir.fab`). An `owner` record’s `semantic` field can contain a tagged owner reference, for example `(semantic (hir-id 6))`; here `semantic` is a field key, not a compact variant tag. By contrast, a semantic type-form head uses `(semantic <type-form-level>)`, and a callable closure uses `(callable-closure <id>)` with a bare `Uint` ID.

| Record tag | Required keys | Optional keys |
| --- | --- | --- |
| `item` | `def`, `id` (bare `Uint`), `kind`, `span` | — |
| `function` | `name` | `body`, `cli-args`, `err-ty`, `field-walk-instance`, `field-walk-template`, `is-arena`, `is-async`, `is-capturing`, `is-generator`, `is-kernel`, `is-pure`, `is-readonly`, `is-static`, `parameters`, `posture`, `ret-ty` |
| `parameter` | `def`, `name`, `span`, `ty` | `default`, `mode`, `optional`, `sponte` |
| `block` | `span` | `breakable`, `end`, `expr`, `pure`, `readonly`, `statements`, `static` |
| `end` | `id` (bare `Uint`), `span` | — |
| `statement` | `id` (bare `Uint`), `kind`, `span` | — |
| `local` | `def`, `name` | `await-store`, `init`, `is-await`, `mutable`, `runtime-provided`, `size`, `ty` |
| `return` | — | `value` |
| `expression` | `id` (bare `Uint`), `kind`, `span` | `ty` |
| `argument` | `expr`, `span` | `marker`, `name`, `spread` |
| `call` | `callee` | `arguments`, `error`, `type-args` |
| `conversion` | `source`, `target` | `implicit`, `params`, `recovery`, `route` |
| `widen` | `from`, `operand`, `to` | — |
| `assert` | `condition` | `message` |
| `store` | `kind` | `inferred-from`, `inferred-text`, `slot` |

Additional HIR declaration/statement/expression node tags (structs, enums, contracts, loops, matches, closures, tensors, kernels) added in Phase 1 (`#1331`) follow the exact same rules: lowercase kebab-case tags and keys, strictly disjoint from compact variant tags, required/optional schema registered in `radix-hir-fhir` and mirrored in `norma:hir`.

---

## 5. BFAB v1 Packing & `item_index` Seek Layout

BFAB v1 container framing ([`bfab-v1-spec.md`](bfab-v1-spec.md)) requires **zero container changes**:

### 5.1 Packed `tier_schema_version` (`u32` LE)

```text
tier_schema_version = (format << 16) | (revision & 0xFFFF)
```

| Meaning | `format` (high 16 bits) | `revision` (low 16 bits) | `tier_schema_version` (`u32`) |
| --- | ---: | ---: | ---: |
| Legacy schema `169` | `0` | `169` | `169` (`0x0000_00A9`) |
| Format 2, revision 0 | `2` | `0` | `131072` (`0x0002_0000`) |
| Format 2, revision `R` | `2` | `R` | `(2 << 16) \| R` |

Readers **MUST**:
1. Unpack `(toc_format, toc_rev) = (v >> 16, v & 0xFFFF)` at TOC scan time (rejecting unsupported `(format, revision)` before decompressing or decoding the body).
2. Cross-check `(toc_format, toc_rev)` against the section root's `(format F R)` header (`item_index[1..=4]`); any mismatch is malformed.

### 5.2 Fixed `item_index` positions (`SECTION_FLAG_ITEM_INDEX = 0x1`)

Because `(format 2 0)` has **three** depth-2 children (`format`, `2`, `0`), pre-order depth-1/depth-2 indexing puts the header and `requires` gate at fixed offsets:

| Index | Depth | Node |
| --- | ---: | --- |
| `item_index[0]` | 1 | `Symbol("hir")` |
| `item_index[1]` | 1 | `(format 2 0)` |
| `item_index[2]` | 2 | `Symbol("format")` |
| `item_index[3]` | 2 | `Uint(2)` |
| `item_index[4]` | 2 | `Uint(0)` |
| `item_index[5]` | 1 | `(requires (<tag> ...))` |
| `item_index[6]` | 2 | `Symbol("requires")` |
| `item_index[7]` | 2 | `(<tag> ...)` (tags themselves are depth 3) |
| `item_index[8]` | 1 | First sorted root section record |

---

## 6. `PROTOCOL_MAJOR = 2` Capability Contract

External emitter capability descriptors bump cleanly to `protocol_version: 2`:

```json
{
  "protocol_version": 2,
  "target": "python",
  "output_extension": "py",
  "tiers": {
    "hir": {
      "formats": [[2, 0]],
      "features": ["rational-v1"]
    }
  }
}
```

Rules:
- `formats` is **always** a non-empty array of numeric `[format, revision]` 2-element integer arrays (never bare `[2, 0]`, never strings).
- `features` is a sorted, deduplicated array of feature tags matching `^[a-z][a-z0-9-]*-v[1-9][0-9]*$`.
- Negotiation requires exact `[format, revision]` match (`E1933` on disjoint sets) and `program.requires ⊆ emitter.tiers[tier].features` (`E1979` with primary source spans before opening plugin `stdin`).
- `crates/faber/src/package/release_registry.rs` deletes its duplicate private `Caps` parser ([#807](https://github.com/faberlang/faber/issues/807)) and delegates directly to `faber-emitter-protocol`.
- No `supports_rational` boolean or `wire_shape_hash` field exists in `protocol_version: 2`.

---

## 7. Derived-Fact Ownership Inventory (`LoadedUnit` / Norma)

Every field reconstructed by [`crates/radix-hir-fhir/src/loaded.rs`](../../crates/radix-hir-fhir/src/loaded.rs) has a single authoritative owner under Format 2—**no emitter may reimplement these derivations locally**:

| Field / derived artifact | Authoritative owner under Format 2 | Notes |
| --- | --- | --- |
| `types` (`TypeTable`) | **Wire (`type-table` required section)** + shared reader arena rebuild | `restore_field_walk_origins` and `contract-roles` attachment run inside the shared wire reader (`radix-hir-fhir` / `norma:hir`). |
| `interner` (`Interner`) | **Wire (`interner` required section)** | Direct table reconstruction in shared wire reader. |
| `hir` (`HirModule`) | **Wire (`module` required section)** | Direct keyed-record decode. |
| `source_identity` | **Wire (`source` required section)** | Direct keyed-record decode. |
| `failable_facts` (`FailableFacts`) | **Wire (`function-facts` optional section)** | Directly consumable wire table; shared reader exposes query view. |
| `tensor_edge_policies` | **Wire (`tensor-edge-policies` optional section)** | Directly consumable wire table; skipped by non-tensor emitters. |
| `shape_obligations` | **Wire (`shape-obligations` optional section)** | Directly consumable wire table; skipped if unused. |
| `cli_program` | **Wire (`cli-program` optional section)** | Normalized CLI metadata carried directly; shared reader maps to emitter view. |
| `display_tokens` | **Wire (`display-tokens` optional section)** | Omitted when all tokens equal defaults; shared reader fills defaults. |
| `presentation` | **Wire (`presentation` optional section)** | Advisory source/trivia data; skipped by codegen-only emitters. |
| `resolver`, `resolved-generic-calls`, `resolved-uses` | **Wire (optional sections)** | Authoritative semantic resolution tables; skipped by emitters that only need typed HIR. |
| `capability_provenance`, `callable_discipline`, `gpu_builtins`, `kernel_eligibility`, `kernel_requirements`, `local_constant_facts`, `radix_lanes`, `conversion_policy_verdicts`, `contract_roles`, `libraries`, `provider_units`, `conversation_constructor`, `discard_binding_exprs`, `deprecations`, `portable_policy` | **Wire (optional keyed root sections)** | Each omitted when empty/default; emitters decode only the sections they consume. |
| `host_float_widen` | **Shared wire-reader post-decode pass** (`norma:hir` / `radix-hir-fhir`) | Never baked into canonical HIR bytes and never duplicated per emitter. |
| `analysis_stamp` | **Internal cache only** | Omitted/zeroed in emitted portable Format-2 documents; internal `ir_cache` keys on `(wire_family, format, revision)` + `producer_build_identity`. |

---

## 8. Wire Diagnostic Policy

Phase 1 (`#1331`) allocates stable coded diagnostics (in `docs/design/diagnostic-code-allocation.tsv` and core `en`/`la` locale packs) for Format-2 wire failures, replacing the spike's uncoded tool-phase errors:

- **Version mismatch (`(format F R)` unsupported or BFAB TOC mismatch):** existing `EmitterSchemaMismatch` (`E1933`).
- **Missing required feature (`program.requires ⊈ consumer.features`):** existing `E1979`, preserving primary source spans in both single-file and package modes.
- **Malformed Format-2 wire structure** (missing header, non-pair field, unsorted/duplicate keys, missing required key, forbidden `(meta ...)`, invalid `requires` tag syntax, depth/node limit exceeded): dedicated coded diagnostic carrying structured `(path, detail)` arguments; always fail-closed with zero stdout/`-o`/cache output and no fallback to legacy 169.
