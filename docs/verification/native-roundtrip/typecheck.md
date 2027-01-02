# Native Frontend B9 · Rust Inventory: Type Checking and Intrinsics

Phase B inventory (`faberlang/faber#5267`) under epic `#23` / `#4989`, mapping
`crates/radix-semantic-typecheck` and `crates/radix-intrinsics` to Phase E
destination leaves `#5029–#5034` (plus bounded cross-phase handoffs where
needed).

- **Recorded `origin/main` SHA:** `3a46992891900a471f843ea20212d8cf8df988e2`
- **Immutable Phase A (A6) baseline SHA:** `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`
  ([`native-roundtrip.md`](../native-roundtrip.md), `2,344` reference cases:
  `1,460` `emitted`, `884` `expected_reject`; `0` discrepancies)
- **Scope:** Read-only inventory. No compiler edits, no production freeze, no
  generated dumps, no parity or execution claims.
- **Path convention:** Repo-relative paths at `3a46992891900a471f843ea20212d8cf8df988e2`,
  matching B4.
- **Evidence distinction:**
  - *Unobserved* means a Rust behavior, refusal, fallback, or unit test has no
    matching case in the immutable A6 `corpus/reference` denominator (even if a
    Rust unit test or post-A `corpus/behavior` / `corpus/device` fixture exists).
  - *Unsupported* means a language form or target route is explicitly refused
    by the compiler or outside the `faber` authored-form frontend scope (for
    example, retired intrinsic rows or target-bound backend refusals).
  - All post-A fixtures (`b1b97ed8c..3a4699289`) live in `corpus/behavior/` or
    `corpus/device/` and remain **supplemental**, never merged into A6's
    `2,344` denominator.

---

## 1. Tracked File Accounting (`130` / `130`, `0` Omissions)

From `git ls-files -- crates/radix-semantic-typecheck crates/radix-intrinsics`
at `3a46992891900a471f843ea20212d8cf8df988e2`:

| Crate | Manifest / Config | Production Source | Test Modules (`*_test.rs`) | Total |
| --- | ---: | ---: | ---: | ---: |
| `crates/radix-intrinsics` | `2` | `2` | `5` | `9` |
| `crates/radix-semantic-typecheck` | `2` | `100` (`src/lib.rs` + `99` in `src/typecheck/`) | `19` | `121` |
| **Total** | **`4`** | **`102`** | **`24`** | **`130`** |

*(Inline `#[test]` count in production files: `0` in both crates; enforced by
`inline_test_modules = 0` and `test_attr_in_production = 0` in both
`hygiene.toml` files.)*

### Exclusions & Non-Behavior Files (with Reasons)

| Path | Category | Reason Excluded from Behavioral Groups |
| --- | --- | --- |
| `crates/radix-intrinsics/Cargo.toml` | Crate manifest | Package metadata, pedantic clippy lints, dependencies (`radix-diagnostics`, `radix-lexer`, `radix-types`). |
| `crates/radix-intrinsics/hygiene.toml` | Hygiene budget | Zero-budget policy (`unwrap = 0`, `expect = 0`, `panic = 0`, `unreachable = 0`, `let_underscore = 0`). |
| `crates/radix-semantic-typecheck/Cargo.toml` | Crate manifest | Package metadata (`publish = false`), workspace lints, semantic/HIR/target/intrinsic dependencies. |
| `crates/radix-semantic-typecheck/hygiene.toml` | Hygiene budget | Ratchet budgets inherited from `radix-semantic` split (`expect = 5`, `unreachable = 4`, `let_underscore = 18`, zero `unwrap`/`panic`). |

All remaining `126` source and test files are assigned to named behavioral
groups in Sections 4–7 and reconciled individually in Section 10.

---

## 2. Production Callers & Shared Retirement Blockers

### `crates/radix-semantic-typecheck`

- **Single production entry point:** `crates/radix-semantic/src/lib.rs` calls
  `passes::typecheck::typecheck_with_config` (after
  `passes::typecheck::intern_place_temporaries` and
  `passes::typecheck::intern_conversion_policies`), re-exported via
  `crates/radix-semantic/src/passes/mod.rs` (`pub use radix_semantic_typecheck::typecheck;`).
- **Crate-boundary re-export wrapper:** `crates/radix-semantic-typecheck/src/lib.rs`
  re-exports `radix_semantic_core::*` and shim submodules (`lower`, `passes::statics`,
  `passes::resolve`, `passes::callable_discipline`, `passes::thread_independence`,
  `passes::kernel_legality`) used by sibling semantic crates.
- **Test-only / `#[doc(hidden)]` entry points:**
  - `typecheck` and `typecheck_with_interner` in `crates/radix-semantic-typecheck/src/typecheck/mod.rs`
    are `#[doc(hidden)]` test wrappers (note: `typecheck` passes `interner: None`,
    disabling spelling-dependent probes such as numeric twins and locale messages).
  - Direct test callers of `typecheck_with_config`:
    `crates/radix-semantic/src/passes/targeted_control_test.rs` and
    `crates/radix-semantic/src/passes/typecheck/for_indexed_test.rs`.
- **Cross-crate type/helper callers preventing crate-level retirement:**
  - `crates/radix-hir/src/shape_obligations.rs`
  - `crates/radix-semantic-core/src/` (`builtins/frame_types.rs`, `builtins/trapped.rs`,
    `numeric_width.rs`, `passes/visibility_annotation.rs`, `radix_contract.rs`,
    `tensor_bracket.rs`, `tensor_edge_policy.rs`, `tensor_type_directed.rs`)
  - `crates/radix-semantic-kernel/src/passes/` (`mod.rs`, `air_specialize.rs`)
  - `crates/radix-semantic-lower/src/` (`passes/mod.rs`, `lower/decl.rs`,
    `passes/resolve/named_types.rs`)
  - `crates/radix-semantic-passes/src/passes/` (`mod.rs`, `numeric_specialize.rs`)
  - `crates/radix-module/src/semantic/passes/typecheck/scalar_numeric_width_test.rs`
  - `crates/radix-semantic/src/` (`lib.rs`, `assoc_size_projection_test.rs`,
    `builtins/trapped_test.rs`, `scope/payload_binding_test.rs`, and
    `passes/typecheck/*_test.rs`)
- **Smallest switchable unit:** The single `typecheck_with_config` pass inside
  `crates/radix-semantic/src/lib.rs` cannot be retired piecemeal until all six
  leaves `#5029–#5034` produce equivalent HIR node types, rewrites, diagnostics,
  `ShapeObligationTable`, `TensorEdgePolicyTable`, `TypeTable::absence_aware_predicates`,
  `TypeTable` policy solutions, and `HirPresentation` sidecar facts.

### `crates/radix-intrinsics`

`crates/radix-intrinsics` is a **pure, shared static catalog** consumed across
frontend, semantic analysis, MIR lowering, locale tables, and **all 6 Rust
source-emitter backends** (`emitters-rs/`). Because it owns canonical names and
`IntrinsicMirKind` tags rather than diagnostics or I/O, **it cannot be retired
by switching typechecking alone**.

| Consumer Layer | Files | Purpose / Retirement Blocker |
| --- | ---: | --- |
| `crates/radix-semantic-typecheck` | `19` | Method/namespace/sermo lookup, overload dispatch, mutability, lifecycle checks. |
| `crates/radix-semantic-kernel` | `13` | `air_closure_lift`, `air_purity`, `air_unroll`, `callable_discipline`, `callable_purity`, `device_region`, `float_widen`, `kernel_legality*`, `kernel_requirements/*`, `thread_independence`. |
| `crates/radix-semantic` | `10` | `NAMESPACE_INTRINSICS` registration in `crates/radix-semantic/src/lib.rs` and typecheck tests. |
| `crates/radix-mir-lower` | `8` | `checked_runtime`, `checked_access`, `float_contract`, `place`, `runtime`, `collection_methods`, `linalg`, `numeric`. |
| `crates/radix-semantic-core` | `5` | `air_tensor_intrinsics`, `method_receiver_mutation`, `shared`, `tensor_window`, `view_qualification`. |
| `crates/radix-module` | `5` | `air/lower.rs`, `intrinsics/mod.rs` re-export, `intrinsic_pack_completeness_test.rs`, `intrinsics/registry_test.rs`, `bounded_ops_test.rs`. |
| `crates/radix-semantic-facts` | `4` | `artifact_expr_facts`, `dependency_facts/closures`, `borrow_origins`, `borrow_region`. |
| `crates/radix-semantic-passes` | `4` | Post-typecheck semantic passes. |
| `crates/radix-semantic-borrow` | `3` | `alias`, `calls`, `views`. |
| `crates/radix-codegen-shared` | `2` | `decimal.rs`, `host_lane.rs`. |
| `crates/radix-locale` | `2` | Locale method maps (`SERMO_VIEW_METHODS`, `INTRINSICS`) and numeric twins. |
| `crates/radix-air-nodes` | `1` | `nodes.rs`. |
| `crates/radix-hir-faber` | `1` | `crates/radix-hir-faber/src/expr/calls.rs` (`SERMO_VIEW_METHODS` check). |
| `emitters-rs/` (`c`, `go`, `python`, `rust`, `swift`, `ts`) | `75` | `c` (`11`), `go` (`10`), `python` (`7`), `rust` (`20`, incl. `TENSOR_CONSTRUCTOR_ENTRY`), `swift` (`13`), `ts` (`14`). |

---

## 3. Destination Leaf Map (`#5029–#5034`)

| Leaf | Title | Primary B9 Groups |
| --- | --- | --- |
| `#5029` (E8) | Implement scalar typing, destinations and numeric operators | Coordinator/state shell (shared), numeric/bits/words/pages/rational/complex/char/enum/scalar-text scalars, store & `inf` widening, explicit conversions & ascription, scalar/lifted operators & absence-aware predicates, numeric twins |
| `#5030` (E9) | Type calls, generics, member lookup and intrinsics | Call dispatch, generic instantiation & policy holes, contracts/ordering/sinking/closing/JSON/privacy, `radix-intrinsics` catalog & lookup, receiver/routed/scaled/attention/topk/word-bit intrinsics, projection lookup & inverse projection inference, channel routes |
| `#5031` (E10) | Check aggregates, pattern binding and error channels | Aggregates/closures/tuples/literals, pattern matching & `discerne`, control flow/error sinks/`⊥` channels/statements, field walk & field map unrolling, `for_element`, embeds, deprecated I/O split, format `¶` |
| `#5032` (E11) | Carry flow facts through indexing, guards and assignments | Symbolic `flow_range` algebra, interval producers, access/index proofs, `flow_expr_range`, `flow_range_probe` (test-only), `flow_range_warn` (`W0074`/`W0075`), loop-shape mutation refusals, `integer_range` folding, path/assignment access refinement |
| `#5033` (E12) | Check shape witnesses, tensor access and reductions | Index/shape inference (`index_infer`), tensor index & type-directed tensor construction, `expanded_axis`, `tensor_edge_policy_generic`, reductions (`reduction`, `reduction_lockstep`), named axis key validation (`#5254`), `sort_expr` (`#5252`, `#5274`, `#5276`), `scan`, `lockstep*`, `empty_dense` |
| `#5034` (E13) | Check finite domains, space members and field access | Computational spaces (`space`), dependent space bounds (`space_dependent`, `#5256`), space families (`space_family`), Cartesian `range`, space membership normalization, domain-indexed field conversion (`convert/field.rs`), `projection_lookup` axis domains |

*(Cross-phase handoffs outside `#5029–#5034`: `#5022` type tables/facts, `#5035`/`#5036` post-typecheck semantic facts/kernel lowering, `#5040` printer/presentation, `#5043` space optimization, `#5047` backend/device execution controls.)*

---

## 4. `radix-intrinsics` Catalog, Overloads & Negative Paths

### Group I1 · Static Intrinsic Catalog (`crates/radix-intrinsics/src/registry.rs`)
- **Destination:** `#5030` (shared read-only contract with `#5029`, `#5033`, `#5034`, and all emitters)
- **Production files:** `crates/radix-intrinsics/src/registry.rs`
- **Test files:**
  - `crates/radix-intrinsics/src/catalog_invariants_test.rs` (`61` tests)
  - `crates/radix-intrinsics/src/tensor_math_test.rs` (`4` tests)
  - `crates/radix-intrinsics/src/text_bytes_view_test.rs` (`2` tests)
  - `crates/radix-intrinsics/src/vector_math_test.rs` (`3` tests)
  - `crates/radix-intrinsics/src/word_bit_test.rs` (`1` test)
- **Catalog inventory (exact counts at `3a4699289`):**
  - **`INTRINSICS`:** **`447` top-level rows** (`391` plain `intrinsic!(...)` + `52` inline `MethodIntrinsic { ... }` literals [wrapping `41` `intrinsic!(...)`, `2` `intrinsic_row!(...)`, and `9` standalone `Tensor` rows] + `4` `const` refs: `INDEXED_GATHER_ROW`, `INDEXED_SCATTER_ROW`, `ATTENTION_UNCACHED`, `ATTENTION_CACHED`).
    - Macro `intrinsic!` counts across **24 receiver families** (`432` total): `Tensor` (`86`), `Matrix` (`54`), `Vector` (`50`), `List` (`42`), `Float` (`40`), `Numeric` (`33`), `String` (`18`), `Set` (`16`), `Point` (`11`), `Map` (`9`), `Range` (`9`), `Complex` (`8`), `ScalarText` (`7`), `WordBits` (`7`), `Space` (`6`), `Sparse` (`6`), `Heap` (`5`), `Match` (`5`), `Regex` (`5`), `Ascii` (`4`), `Atomic` (`4`), `Queue` (`3`), `Stack` (`3`), `Decimal` (`1`).
    - Additional non-`intrinsic!` rows inside `INTRINSICS` (`15` total): `9` standalone `Tensor` `MethodIntrinsic` structs + `2` `intrinsic_row!` (`List::"sectio"` `ByteSliceView`, `Tensor::"sectio"` `TensorSliceView`) + `4` `const` refs (`INDEXED_GATHER_ROW`, `INDEXED_SCATTER_ROW`, `ATTENTION_UNCACHED`, `ATTENTION_CACHED`).
    - **Retired rows (unsupported / hard-error negative paths):** **`2`** rows marked `IntrinsicLifecycle::Retired`:
      - `rope_half` → `DiagnosticId::RopeHalfRetired` (`E1242`)
      - `softmax_causal` → `DiagnosticId::SoftmaxCausalRetired` (`E1257`)
  - **`NAMESPACE_INTRINSICS`:** **`5` rows** — `sermo.meus`, `sermo.tuus`, `tensor.creata`, `tensor.structa`, `tensor.concat` (all `Active`).
  - **`SERMO_VIEW_METHODS`:** **`5` rows** — `Send`: `fini`; `Receive`: `accipe`, `cursor`, `exhauri`, `fini`.
  - **Standalone public row (NOT in `INTRINSICS`):** `TENSOR_CONSTRUCTOR_ENTRY` (consumed only by `emitters-rs/rust/src/expr/call/intrinsics.rs` and `emitters-rs/rust/src/intrinsics/mod.rs`).
- **Observable invariant:** Every row carries canonical (locale-independent) name, receiver family, generic declarations/defaults, value arity (excluding receiver and generics), param/return recipes, `IntrinsicMirKind`, issue keys (`missing_generic_issue`, `excess_generic_issue`, `value_arity_issue`), `failable`, `range_checked_arg`, `axis_arg`, and `lifecycle`.
- **Evidence:** `71` Rust-only tests in `crates/radix-intrinsics/src/*_test.rs` verify catalog uniqueness, pack completeness, generic arities, and math/view/word-bit contracts; subset exercised by `corpus/reference/method/tensor/` and operator-group cases.
- **Missing evidence:** Individual A6 coverage of all `447` rows is *unobserved* at the per-row level pending B4 join; `rope_half` and `softmax_causal` are *unsupported* (retired).
- **Callers / retirement:** See Section 2 (`19` crates / `6` Rust emitters). Not independently switchable.

### Group I2 · Intrinsic Lookup, Precedence, Overloads & Classification (`crates/radix-intrinsics/src/lib.rs`)
- **Destination:** `#5030`
- **Symbols:** `lookup_method`, `lookup_method_named`, `lookup_method_generic`, `lookup_namespace_method`, `lookup_namespace_method_by_name`, `same_width_unsigned`, `receivers_for_type`, `receivers_for_type_id`, `lookup_method_for_type`, `lookup_method_for_type_id`, `bounded_cord_appende`, `is_modular_word_method`, `mir_collection_op`, `cross_entropy_mir_op`, `mir_atomic_op`, `mir_complex_op`, `mir_is_higher_order_lista`, `is_mutating_receiver`, `is_allocating_intrinsic`, `is_numeric_imperativus_operator`, `is_numeric_bitwise_operator`, `is_atomic_operator_method`
- **Observable decisions / overloads / negative paths:**
  - **Lazy `OnceLock` indexes** preserve catalog order and retain duplicates.
  - **Unique vs first-match policy:** `lookup_method`, `lookup_method_named`, `lookup_namespace_method`, and `lookup_namespace_method_by_name` return `None` for *both* absence and ambiguity (`unique_bucket_row`); `lookup_method_generic` uses `first_bucket_row` for exact `(generic_count, arg_count)` keys.
  - **Ordered receiver precedence:** `Float`/`PolicyFloat`/`RangedFloat` → `[Float, Numeric]`; `Decimal`/`D64` → `[Decimal, Numeric]`; `1..=64`-bit non-`SignedBits(1)` ints → `[WordBits, Numeric]`; `Ascii`/`BoundedAscii` → `[Ascii, String]`; capacity-1 `BoundedString` → `[ScalarText, String]`; capacity-1 `BoundedAscii` → `[ScalarText, Ascii, String]`; `Bytes`/`BoundedBytes`/`Array`/`BoundedArray`/`RangedArray` → `[List]`.
  - **Fallback path:** `bounded_cord_appende` reuses `List::"appende"` (arity `1`) solely for `BoundedString`/`BoundedAscii`; unbounded text deliberately gets no grow method.
  - **Negative gate:** `is_modular_word_method` restricts `Type::ModularWord(_)` to an explicit allowlist of unsigned-word arithmetic/bitwise/shift/min/max names even though it shares `IntrinsicReceiver::Numeric`.
  - **Classification:** `cross_entropy_mir_op` distinguishes integer-ID targets (arity `1|2`) from dense peer targets (arity `1`); `is_mutating_receiver` treats all `Void` returns plus `Delete`/`RemoveFirst`/`RemoveLast`/`HeapPop`/`Exchange`/`CompareExchange` as mutating; `is_allocating_intrinsic` feeds `callable_discipline`.
  - **Uncalled/fallback note:** `receivers_for_type_id` / `lookup_method_for_type_id` do not detect alias/ref wrapper cycles (documented precondition); lookup emits zero diagnostics and performs zero locale translation.
- **Evidence:** Exercised via `crates/radix-intrinsics/src/catalog_invariants_test.rs` and `crates/radix-module/src/intrinsics/registry_test.rs`; *unobserved* directly in A6 for duplicate-bucket ambiguity refusal.
- **Smallest switchable unit:** Pure functions inside `radix-intrinsics`; share with `#5030` intrinsic checking first, leaving emitter/MIR consumers on Rust until Phase F/G.

---

## 5. `radix-semantic-typecheck` Groups by Dispatch & Destination

### Group T0 · Pass Coordinator, Re-export Facade & Checker State (`#5029` shared shell)
- **Files:** `crates/radix-semantic-typecheck/src/lib.rs`, `crates/radix-semantic-typecheck/src/typecheck/mod.rs`, `crates/radix-semantic-typecheck/src/typecheck/state.rs`, `crates/radix-semantic-typecheck/src/typecheck/collect.rs`, `crates/radix-semantic-typecheck/src/typecheck/item.rs`, `crates/radix-semantic-typecheck/src/typecheck/finalize.rs`, `crates/radix-semantic-typecheck/src/typecheck/lookup.rs`, `crates/radix-semantic-typecheck/src/typecheck/expr.rs`, `crates/radix-semantic-typecheck/src/typecheck/expr_dispatch.rs`
- **Test files:** `crates/radix-semantic-typecheck/src/typecheck/state_proof_test.rs` (`12` tests)
- **Symbols:** `typecheck_with_config`, `typecheck` (`#[doc(hidden)]`), `typecheck_with_interner` (`#[doc(hidden)]`), `TypeChecker`, `BindingInfo`, `StructInfo`, `InterfaceMethodInfo`, `intern_conversion_policies`, `finalize_authored_forms`, `finalize_applied_nullable_fields`, `finalize_call_shape_obligations`
- **Observable decisions:** Seeds synthetic `HirId`/`DefId` allocators; registers imported structs/enum variants/interfaces and companion signatures before local `collect_items`; defers `comptime` sites; reads `HirPresentation` marks pre-rewrite; runs `check_program`, `finalize_applied_nullable_fields`, `discharge_tensor_edge_policy_obligations`, `finalize_authored_forms`, `finalize_call_shape_obligations`; returns `Err` for *any* non-empty diagnostic list (including warning-only lists) without rolling back mutations; records `policy_solutions` only on `Ok(())`. `expr_dispatch.rs` routes membership/reverse-membership/coalesce-each/binary (updated in `#5253` to pass `expr.id`).
- **Evidence:** All `2,344` A6 cases traverse `typecheck_with_config`; `state_proof_test.rs` (`12` Rust-only tests) covers scoped state-frame invariants.
- **Missing evidence:** Warning-only `Err` return path and `interner: None` degraded mode are *unobserved* in A6 (`corpus/reference` runs with `Some(interner)`).
- **Smallest switchable unit:** Whole `typecheck_with_config` pass in `crates/radix-semantic/src/lib.rs`.

### Group T1 · Scalar Families, Widening, Conversions & Stores (`#5029`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/bits.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/words.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/pages.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/rational.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/complex.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/char_conversion.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/enum_conversion.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/scalar_text.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/inf.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/store.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert.rs` (incl. `#[doc(hidden)]` helper at `:1243`)
  - `crates/radix-semantic-typecheck/src/typecheck/convert/ascribe.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/bytes.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/channel.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/numeric_twin.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/convert/facts_test.rs` (`3` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/width_param_test.rs` (`1` test)
- **Observable decisions / negative paths:**
  - `bits.rs` / `words.rs` / `pages.rs`: raw-bit widths (`bits[W]`, `b8`–`b512`), word-aligned `words[N]` (`w1`–`w32`), 4 KiB page-aligned `pages[N]` (`p1`–`p32`).
  - `rational.rs`: host-only exact rational typing; refuses device/non-host contexts.
  - `complex.rs`: `complex<T>` (`cf32`, `cf64`) typing and operator/member rules.
  - `char_conversion.rs` / `scalar_text.rs`: single-scalar text evidence and `littera` `Code` hint.
  - `enum_conversion.rs`: ordered `ordo` discriminant routes (guarded from `↤` collapse in Phase A `#5118`).
  - `inf.rs`: bounded-to-unbounded `inf` widening insertion.
  - `store.rs`: landing-slot policies (`trapping`, `saturating`, `wrapping`, ranged floats; Phase A `#5114` skips redundant `RangedFloat` store wrap on `ConversionAssign`).
  - `convert.rs` + `convert/{ascribe,bytes,channel}.rs`: explicit `↥` conversions, `∷`/`verte` static ascription, `octeti`/bytes conversions, failure-channel propagation.
  - `numeric_twin.rs`: scalar numeric method twins (`binary_twin_name`, `in_place_binary_twin_name`, `in_place_unary_twin_name`, `unary_twin_name`, `intern_place_temporaries`) — rewrites method spellings to ordinary operators/stores and records `numeric_twin_ids` for presentation.
- **Evidence:** A6 covers `corpus/reference/operator-group/d64-range-trap/range-trap.fab`, `corpus/reference/operator-group/conversion-assign/conversio-assign.fab`, and the 4 `#5114` ranged-float cases (`ranged-float-saturating.fab`, `ranged-float-trapping.fab`, `ranged-float-conversion-trap.fab`, `ranged-float-text-conversion-trap.fab`). Note: 5 `bits-param`/`signed-param`/`conversion-policy-param` reject cases are `[case.targets.faber] accepts = true` (deferred to `numeric_specialize` on compiling targets).
- **Missing evidence:** `convert/facts_test.rs` and `width_param_test.rs` contain Rust-only assertions *unobserved* directly in A6; `21` `E1069` `post-eval-*.fab` cases are *accepted* in `faber` authored-form mode and refused only post-HIR.
- **Smallest switchable unit:** Scalar/store/conversion handlers dispatched from `expr_dispatch.rs` and `stmt.rs`; `numeric_twin` naming helpers are shared with presentation (`#5040`).

### Group T2 · Operators, Lifted Ops, Equality, Inclusion & Membership (`#5029`, cross-cutting `#5032`/`#5033`/`#5034`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/ops.rs` (incl. `#[doc(hidden)]` helpers)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/numeric.rs` (incl. `#[doc(hidden)]` helpers)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/operands.rs` (incl. `#[doc(hidden)]` helpers)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/compare.rs` (**`#5253`**)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/aggregate_compare.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/shaped_compare.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/glyphs.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/inclusion.rs` (incl. `#[doc(hidden)]` helpers)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/membership.rs` (**`#5253`**)
  - `crates/radix-semantic-typecheck/src/typecheck/ops/assign.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/list_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/queue_stack_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/tensor_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/equality_comparability.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/equality_comparability_test.rs` (`11` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/ops_integer_policy_shape_test.rs` (`1` test)
- **Observable decisions / negative paths:**
  - Scalar arithmetic/bitwise/shift/logical joins (`ops/numeric.rs`, `ops/operands.rs`), product glyphs `⋅`/`×`/`⊗`/`⊙`/`⊘` (`ops/glyphs.rs`), whole-aggregate `⊏`/`⊑`/`⊐`/`⊒` (`ops/shaped_compare.rs`, `E1726`–`E1730`), set/range inclusion `⊂`/`⊆`/`⊃`/`⊇` (`ops/inclusion.rs`, `E1773`/`E1774`/`E0907`).
  - Elementwise lifts for lists (`list_lift.rs`), queues/stacks (`queue_stack_lift.rs`), and tensors/vectors/matrices (`tensor_lift.rs`).
  - Assignments (`←`, `↤`, `↑`/`↓`) in `ops/assign.rs`.
  - **Absence-aware predicates (`#5253`):** `ops.rs::check_binary` and `ops/membership.rs::{check_membership, check_reverse_membership}` clear `types.absence_aware_predicates.remove(&expr_id.0)` first. `ops/compare.rs` uses `is_none_carrier` (peeling inference, access markers, and aliases up to 64 hops to `Primitive::None`) and **skips** absence-aware unwrapping when either side is `none` or `op` is `Is`/`IsNot`. When a direct index read on `field<D, T ∪ none>` appears inside a query predicate context, `record_absence_aware_field_predicate_pair` / `check_membership` / `check_reverse_membership` insert `AbsenceAwarePredicate { lhs, rhs }` keyed by `expr_id.0`.
  - **Membership (`∈`/`∉` vs `∋`/`∌`) & evaluation order (`#5259`):** Typechecking checks operands in written order (LHS then RHS) for `check_reverse_membership` (`∋`/`∌`) and `check_membership` (`∈`/`∉`); neither swaps operands in HIR. **Note on runtime evaluation order (`#5259`):** `skills/faber/references/operators.md` documents the live CLIF host contract — forward nontext collection membership (`∈`/`∉` on `list`, `set`, `map`, `ledger`) evaluates RHS before LHS once each (legacy host path `#4958`), while forward text (`∈`/`∉`), forward range, and all reverse containment (`∋`/`∌`) evaluate LHS then RHS once each. This is a *lowering/runtime* divergence, not a typecheck difference.
- **Evidence:** A6 covers `corpus/reference/operator-group/element-of/membership-collection.fab`, `corpus/reference/operator-group/element-of/reverse-membership-pending.fab`, and sibling `operator-group/` cases. Post-A supplemental: `corpus/behavior/query-absence-predicates/accept-none-context-en/main.fab` (`#5253`), `corpus/behavior/membership-glyph/eval-order-en/main.fab` (`#5259`).
- **Missing evidence:** `equality_comparability_test.rs` (`11` tests) and `ops_integer_policy_shape_test.rs` (`1` test) are Rust-only assertions *unobserved* individually in A6. `absence_aware_predicates` side-table entries are only *indirectly* observable via downstream `radix-semantic-facts`/`radix-mir-lower` (`#5022`/`#5035`/`#5036`).
- **Smallest switchable unit:** `ops.rs` dispatch tree; `absence_aware_predicates` is a shared `TypeTable` contract with `radix-semantic-facts` and `radix-mir-lower` (`#5253` touched `17` files across 5 crates).

### Group T3 · Calls, Generics, Contracts, Privacy & Intrinsic Checking (`#5030`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/call.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/generic.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/contract_bound.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ordering.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/sinking.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/closing.rs` (incl. `#[doc(hidden)]` helper at `:282`)
  - `crates/radix-semantic-typecheck/src/typecheck/json_class.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/member_privacy.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/duplicability.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/hashable.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/channel_route.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsic_arg_markers.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics.rs` (incl. `#[doc(hidden)]` `tensor_policy_invalid_issue` at `:658`)
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_attention.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_routed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_scaled.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_tensor_topk.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_word_bit.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/scaled_contraction_test.rs` (`9` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/size_default_unify_test.rs` (`8` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/size_lift_negative_test.rs` (`2` tests)
- **Symbols / dispatch:** `check_intrinsic_method_call`, `check_registered_intrinsic`, `check_ldexp_intrinsic`, `check_shaped_lerp_intrinsic`, `evaluate_intrinsic_lifecycle`, `check_intrinsic_lifecycle`, `check_tensor_attention`, `check_tensor_routed`, `check_tensor_scaled`, `check_scaled_dot`, `check_tensor_topk`, `is_word_bit_rejected_receiver`, `diagnose_word_bit_receiver_rejection`, `check_word_bit_intrinsic`, `normalize_intrinsic_call_arg_markers`, `SERMO_VIEW_METHODS` check in `call.rs:2395`.
- **Observable decisions / negative paths:**
  - Overload & arity diagnostics: `lookup_intrinsic_row` / `lookup_intrinsic_row_for_id` recover generic rows via `lookup_method_named` after arity misses so `reject_catalog_arity` reports specific generic/value arity diagnostics instead of unknown method.
  - Lifecycle refusal: `evaluate_intrinsic_lifecycle` turns `IntrinsicLifecycle::Retired` rows (`rope_half` `E1242`, `softmax_causal` `E1257`) into hard errors.
  - Receiver writability (`check_mutating_receiver_writability`, `check_sink_target_writability`), `copy` deep duplicability (`duplicability.rs`), map/set key hashability (`hashable.rs`), member visibility (`member_privacy.rs`), `via _` deferred policy hole draining (`pending_policy_calls` in `generic.rs`).
  - Specialized tensor/word-bit families: `attention` (uncached/cached, `full`/`causal` mask, f32 GQA), `routed` contraction, lazy block-scaled `w.scaled(...) ⋅ x`, `.topk<size K[, via asc|desc]>([axis k])`, single-word bit methods (`word_bit` rejects disallowed receivers explicitly).
  - Uncalled/diagnostic fallback: `intrinsics_routed.rs` returns `error_type` if operands don't destructure to `[ids, gates, x]` or any operand is `error_type`.
- **Evidence:** Covered across `corpus/reference/method/tensor/` and `call` fixtures; `scaled_contraction_test.rs` (`9`), `size_default_unify_test.rs` (`8`), and `size_lift_negative_test.rs` (`2`) are Rust-only unit tests (*unobserved* individually in A6).
- **Missing evidence:** Negative/overload matrices for `attention`, `routed`, `scaled`, `topk`, and `word_bit` need B4 per-row join before claiming full A6 coverage.
- **Smallest switchable unit:** Call & intrinsic checking cluster (coupled to `radix-intrinsics` catalog and `generic.rs` policy inference).

### Group T4 · Projection Lookup & Inverse Projection Inference (`#5030`, `#5033`, `#5034`, **`#5245`**, **`#5255`**)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/projection_lookup.rs` (**`#5245`**, **`#5255`**)
  - `crates/radix-semantic-typecheck/src/typecheck/projection_inference.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/projection_lookup_test.rs` (**`10` Rust-only `#[test]` functions!**)
- **Symbols:** `lookup_named_projection`, `effective_projection_read_type` (`#5255`), `projection_struct_receiver` (`#5255`), `peel_source_type_readonly`, `lookup_struct_projection` (`#5245`), `applied_field_type_readonly` (`#5245`), `applied_bindings_readonly` (`#5245`), `resolve_infer_only_readonly`, `resolve_index_infer_only_readonly`, `lookup_existing_type`, `lookup_existing_index`, `substitute_type_params_readonly`, `substitute_unary_readonly`, `substitute_binary_readonly`, `substitute_elem_index_readonly`, `substitute_index_only_readonly`, `substitute_symbolic_int_readonly`, `substitute_func_sig_readonly`, `substitute_field_domain_readonly`, `substitute_index_params_readonly`, `ReadonlySubstBindings` (`#5245`), `ProjectionEvidence` (`projection_inference.rs`).
- **Observable invariants:**
  - **Strict side-effect-free lookup (`#5245`):** `lookup_named_projection` substitutes applied generic type, size, and policy args into struct projections using immutable arena lookups (`lookup_existing_type` / `lookup_existing_index`) without mutating `TypeTable` or compressing inference vars.
  - **Effective read-type interning (`#5255`):** `effective_projection_read_type(&mut self, source_ty, &ResolvedProjection)` mirrors `access.rs` — instantiates `StructMember` via `applied_field_type` so compound substituted types (e.g., `option<i32>`, `list<i32>`) intern cleanly even when absent during read-only lookup, wraps `optional` fields in `Option<T>` **at most once** (guarded by `TypeTable::nullable_inner`), leaves space/field axes and record members unchanged, and preserves `AccessMarker::Ref` on non-scalar projected values when `source_ty` is a ref view.
  - **Privacy & const exclusion:** Applied generic structs still exclude unreachable private/internal/`const` fields; union sources with colliding axes or distinct declarations return `Ambiguous`.
  - **Inverse extent inference (`projection_inference.rs`):** Call-local solver compares only closed/rigid types (`projection_rigid_type`) to avoid treating symbolic sizes or unresolved types as evidence.
- **All `10` Rust-only tests in `projection_lookup_test.rs` (zero direct A6 corpus equivalent):**
  1. `ruled_example_year_keeps_name_semantic_value_position_and_element_distinct`
  2. `nonzero_start_int_range_maps_semantic_values_to_zero_based_positions`
  3. `hole_keeps_axis_position_distinct_from_compact_ordinal_and_masked_layout`
  4. `imported_alias_matches_by_member_origin_while_unrelated_equal_shapes_stay_distinct`
  5. `privacy_excludes_unreachable_private_internal_and_const_struct_members`
  6. `unnamed_tensors_have_no_labels_and_record_members_never_create_axes`
  7. `colliding_axes_and_distinct_union_declarations_report_ambiguous`
  8. `applied_generic_struct_projection_substitutes_simple_compound_and_size_members` (**`#5245`**)
  9. `applied_generic_struct_still_enforces_privacy_and_const_exclusions` (**`#5245`**)
  10. `effective_projection_read_type_wraps_optional_once_and_interns_compound_substitutions` (**`#5255`**)
- **Evidence:** **`#5245` has NO `.fab` corpus fixture at all** (Rust-only proof via tests 8–9). `#5255` adds 6 supplemental `corpus/behavior/` cases plus Rust test 10.
- **Smallest switchable unit:** `projection_lookup.rs` is cleanly decoupled from mutation; consumed by `reduction.rs` and `sort_expr.rs` (`#5033`) and space/field lookups (`#5034`).

### Group T5 · Aggregates, Patterns, Control Flow, Statements & Field Walks (`#5031`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/aggregate.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/pattern.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/control.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/stmt.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/for_element.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/for_fields.rs` (incl. `#[doc(hidden)]` helpers at `:467`, `:489`)
  - `crates/radix-semantic-typecheck/src/typecheck/field_walk_specialize.rs` (`#[doc(hidden)]` at `:22`, `:28`)
  - `crates/radix-semantic-typecheck/src/typecheck/map_fields.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/embed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/deprecated_io.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/format.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/cfa_join_driver_test.rs` (`1` test)
  - `crates/radix-semantic-typecheck/src/typecheck/control_error_slot_test.rs` (`3` tests)
- **Observable decisions / negative paths:**
  - Struct/closure/tuple/array literal typing (`aggregate.rs`, marks `inferred_constructor_ids` for printer guard `#5118`).
  - `discerne` pattern compatibility, type-test target selection, and arm-local bindings (`pattern.rs`).
  - Control-expression result joins, error-sink channels, `⊥` tracking (`control.rs`, `cfa_join_driver_test.rs`, `control_error_slot_test.rs`: closed error slots flatten late-solved unions and keep empty holes open).
  - Statement/local acquisition, `const` deep immutability, entry exit-code constant check (`0..=255` in `mod.rs`), `stmt.rs`.
  - Concrete field walk/map unrolling (`for_fields.rs`, `field_walk_specialize.rs`, `map_fields.rs`; `radix-semantic/src/lib.rs` re-names mangled `field_walk_instance` functions after typecheck).
  - Build-time `embed.rs` selects representation type only (`passes::embed_fold` consumes file contents only on `Ok(())`); `deprecated_io.rs` splits compiler-generated legacy debug output (`FABER-2-SUNSET`) without altering authored console imports; `format.rs` validates literal-spec `¶` expressions and recovers with `textus`.
- **Evidence:** A6 covers `corpus/reference/operator-group/question-paren/chain-call.fab`, `chain-call-order.fab`, `corpus/reference/annotation/cli/cli.fab`, `corpus/reference/existing-home/copia/filter-map.fab`, and `discerne`/control cases.
- **Missing evidence:** `cfa_join_driver_test.rs` (`1`) and `control_error_slot_test.rs` (`3`) are Rust-only assertions (*unobserved* in A6). `deprecated_io.rs` split path is legacy-compatibility-only.
- **Smallest switchable unit:** Aggregate/pattern/control handlers; `field_walk_specialize` couples directly to `radix-semantic/src/lib.rs` post-typecheck name mangling.

### Group T6 · Flow Range Proofs, Access Refinement, Integer Folding & Loop-Shape Guards (`#5032`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/access.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range.rs` (`#[doc(hidden)]`)
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_produce.rs` (`#[doc(hidden)]` helpers at `:125`, `:2097`, `:2240`)
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_access.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_index.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_probe.rs` (`#[doc(hidden)]`, test-only hook)
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_warn.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_expr_range.rs` (`#[doc(hidden)]` at `:19`)
  - `crates/radix-semantic-typecheck/src/typecheck/integer_range.rs` (`#[doc(hidden)]` at `:41`)
  - `crates/radix-semantic-typecheck/src/typecheck/loop_shape.rs`
- **Test files:** *(no crate-local `*_test.rs`; tested via `crates/radix-semantic/src/passes/typecheck/*_test.rs` and corpus)*
- **Observable decisions / negative paths:**
  - Path/member/index/null-chain access checks and assignment-place mutability (`access.rs`).
  - Symbolic integer intervals and mutation-versioned length facts (`flow_range.rs`, `flow_range_produce.rs`).
  - Discharging list/text intrinsic error-sink requirements (`flow_range_access.rs`) and whole-access bracket proofs (`flow_range_index.rs`).
  - Performance warnings `W0074` / `W0075` when kernels or `thread lane` bodies discard static range or symbolic axis bounds (`flow_range_warn.rs`).
  - Exact integer folding and range-based arithmetic result typing (`integer_range.rs`, `flow_expr_range.rs`).
  - Local refusal of shape/order-changing methods on actively iterated collection bindings (`loop_shape.rs`, e.g., `corpus/reference/reject/itera-loop-shape-reject-list-sort`).
  - **Test-only path:** `flow_range_probe.rs` records interval state observations at binding reads; no production semantics depend on its output.
- **Evidence:** Covered across `corpus/reference/reject/itera-loop-shape-reject-list-sort`, range/index/null-chain reference cases.
- **Missing evidence:** `W0074`/`W0075` warning emission and `flow_range_probe.rs` observations are *unobserved* in A6 (`emitted`/`expected_reject` judge focuses on hard errors and canonical output).
- **Smallest switchable unit:** `flow_range*` subsystem is cleanly separable behind `FlowRefinementTables`, except `flow_range_access.rs` gates error-sink admission in `intrinsics.rs` (`#5030`).

### Group T7 · Type/Index Inference, Tensor Shapes, Reductions, Sort & Scan (`#5033`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/infer.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/index_infer.rs` (incl. `#[doc(hidden)]` helper at `:527`)
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_index.rs` (incl. `#[doc(hidden)]` helpers at `:1024`, `:1044`, `:1072`)
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_type_directed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_edge_policy_generic.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/expanded_axis.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/empty_dense.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/reduction.rs` (**`#5254`**, **`#5255`**; incl. `#[doc(hidden)]` helpers at `:909`, `:2410`, `:3311`, `:3393`, `:3519`)
  - `crates/radix-semantic-typecheck/src/typecheck/reduction_lockstep.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/sort_expr.rs` (**`#5252`**, **`#5255`**, **`#5274`**, **`#5276`**)
  - `crates/radix-semantic-typecheck/src/typecheck/scan.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep.rs` (incl. `#[doc(hidden)]` helpers at `:55`, `:514`)
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_independence.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_shape.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/infer_test.rs` (`12` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/index_infer_recursive_test.rs` (`2` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_length_test.rs` (`1` test)
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_shape_test.rs` (`9` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/observed_group_test.rs` (`3` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/reduction_proof_test.rs` (`9` tests)
  - `crates/radix-semantic-typecheck/src/typecheck/register_shape_finalize_test.rs` (`2` tests)
- **Observable decisions / negative paths:**
  - Structural unification, occurs checks, inference substitution (`infer.rs`); shape constraints and bounded recursive reapplication (`index_infer.rs`, `index_infer_recursive_test.rs`); register-family solved-hole canonicalization (`register_shape_finalize_test.rs`).
  - Tensor bracket/shape typing (`tensor_index.rs`), type-directed tensor construction (`tensor_type_directed.rs`), `expande([...], axis n)` probe (`expanded_axis.rs`), deferred generic tensor edge-policy discharge (`tensor_edge_policy_generic.rs`), `empty`/`vacua` dense-zero construction (`empty_dense.rs`).
  - Reductions & lockstep (`reduction.rs`, `reduction_lockstep.rs`, `scan.rs`, `lockstep*.rs`):
    - **`#5254` named axis key validation:** `validate_named_group_slot_keys` validates every named grouped-reduction key against the bounded non-null integer subset (`observed_grouped_result_cell`), widening positional `at` coordinates (`is_pos_coord = true`) to plain `signed` in the public map key type while rejecting float, Boolean, nullable, or unbounded named axes with `DiagnosticId::ReductionGroupKeyNotInteger` (`E1008`) at each offending key's span.
    - **`#5255` effective projection type:** `reduction.rs` calls `effective_projection_read_type(effective_source_ty, &proj)` so optional/generic struct members resolve and intern cleanly.
  - Sort expressions (`sort_expr.rs`):
    - **`#5252` decimal sort bounds:** `is_whole_integer` switches from `is_integer` to `is_integer_step_carrier`, rejecting decimal widths (`d64`, `decimal[...]`) alongside non-integers and stepped ranges with `DiagnosticId::SortRangeInvalid` (`E2070`) for both `range` endpoints and `exclusive`/`inclusive` counts.
    - **`#5255` effective projection type:** Calls `effective_projection_read_type(element, &proj)` for triangle sort keys.
    - **`#5274` union sort key refusal:** `element_peels_to_union` rejects `Type::Union` element sources (even when a named field resolves across members) with `DiagnosticId::SortKeyAmbiguous` (`E2069`), because `radix-mir-lower` has no structural-record union dispatch.
    - **`#5276` tuple-valued triangle keys:** `is_triangle_sort_key_orderable` delegates to `is_sort_key_orderable` (scalars + nonempty orderable tuples, optionally wrapped in one `T?`).
- **Evidence:** A6 covers `corpus/reference/method/tensor/axis-int-mean.fab`, `corpus/reference/concept/sort-via-policy-en/sort-via-policy-en.fab`, `corpus/reference/concept/space-opt-3-4/space-opt-3-4.fab`, `corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab`, `corpus/reference/reject/itera-reduce-source-reject`, `corpus/reference/reject/itera-sort-source-reject`, `corpus/reference/operator-group/conversion/octeti-tensor-size-param.fab`.
- **Missing evidence:** All `38` Rust-only tests across the 7 test files above are *unobserved* individually in A6 (incl. `observed_group_test.rs` consuming `projection_lookup` values and refusing nullable/union/non-integer keys). Post-A `#5252`/`#5254`/`#5255`/`#5274`/`#5276` are all supplemental `corpus/behavior/` and `corpus/device/` cases (zero A6 fixtures).
- **Smallest switchable unit:** `sort_expr.rs` is nearly standalone (calls `projection_lookup` + `is_integer_step_carrier`); `infer.rs`/`index_infer.rs` are shared across `#5029–#5034` and cannot switch independently.

### Group T8 · Finite Domains, Spaces, Dependent Bounds, Ranges & Domain Fields (`#5034`)
- **Files:**
  - `crates/radix-semantic-typecheck/src/typecheck/space.rs` (**`#5256`**)
  - `crates/radix-semantic-typecheck/src/typecheck/space_dependent.rs` (**`#5256`**)
  - `crates/radix-semantic-typecheck/src/typecheck/space_family.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/interval.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/range.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/collection.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/field.rs`
- **Test files:**
  - `crates/radix-semantic-typecheck/src/typecheck/space_predicate_block_test.rs` (`1` test)
- **Symbols:** `classify_membership_binop` (`space.rs`), `normalize_space_predicate_membership_carrier` (`space.rs`), `normalize_bound_membership_carrier` (`space_dependent.rs`), `collect_authored_space_exprs` (`space_family.rs`).
- **Observable decisions / negative paths:**
  - **`#5256` reverse membership in space predicates & dependent bounds:** `classify_membership_binop` unifies `InRange`/`NotInRange` (`RangeOnly`), `Between`/`NotBetween` (`ArrayOnly`), and `Contains`/`NotContains` (`RangeOrArray`, `is_reverse = true`, swapping `(probe, carrier)` to `(rhs, lhs)` for normalization only). Both `space.rs` (`with`/`without`/predicate bodies) and `space_dependent.rs` (dependent axis/member bounds) now normalize `∋`/`∌` over literal lists, half-open ranges (`‥`), and inclusive ranges (`…`) symmetrically with `∈`/`∉`, rejecting runtime carriers, unsupported carriers, and element-type mismatches.
  - Scoped space-family witness registration, compatibility, and escape checks (`space_family.rs`).
  - Interval construction/step validation (`interval.rs`, rejects stepped/decimal range errors), Cartesian `IteraRange` products (`range.rs`), collection/tensor/field explicit conversions (`convert/collection.rs`, `convert/field.rs`).
- **Evidence:** A6 covers `corpus/reference/concept/function-space`, `corpus/reference/reject/function-space-closure`, `function-space-key`, `function-space-narrowing`, `corpus/reference/reject/decimal-range-step`. Post-A supplemental: 7 cases in `corpus/behavior/membership-glyph/` (`#5256`).
- **Missing evidence:** `space_predicate_block_test.rs::block_predicate_leaf_diagnostics_and_fallback` is a Rust-only test (*unobserved* in A6). Reverse membership inside space predicates and dependent bounds (`#5256`) is *unobserved* in A6 (covered only in supplemental `corpus/behavior/`).
- **Smallest switchable unit:** `space.rs` / `space_dependent.rs` / `space_family.rs` cluster; `classify_membership_binop` is shared between `space.rs` and `space_dependent.rs`.

---

## 6. Post-A Reconciliation (`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..3a46992891900a471f843ea20212d8cf8df988e2`)

From `git log --oneline b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..HEAD -- crates/radix-semantic-typecheck crates/radix-intrinsics` (`8` commits, `0` touching `crates/radix-intrinsics`) plus `#5259` (docs + behavior regression):

| Commit | PR | Typecheck / Doc Files Changed | Supplemental Cases Added (Separate from A6!) | Owner Leaf & Disposition |
| --- | --- | --- | --- | --- |
| `79a4abaaa` | `#5245` | `projection_lookup.rs`, `projection_lookup_test.rs` | **`0` `.fab` fixtures** (2 new Rust-only tests) | `#5030` — side-effect-free generic arg substitution in struct projection lookup. Port must include tests 8–9. |
| `985f69731` | `#5252` | `sort_expr.rs` | `6` `corpus/behavior/` (`sort-triangle-decimal-{count,endpoint,range}-reject-{en,la}/main.fab`, `E2070`) | `#5033` — `is_integer_step_carrier` rejects decimal sort counts and range endpoints. |
| `dd9c57d64` | `#5253` | `expr_dispatch.rs`, `ops.rs`, `ops/compare.rs`, `ops/membership.rs` (+ `radix-types`, `radix-semantic-facts`, `radix-mir-lower`) | `1` `corpus/behavior/` (`query-absence-predicates/accept-none-context-en/main.fab`) | `#5029` (with `#5022`/`#5035`/`#5036`) — `absence_aware_predicates` populated only for checked query predicates; `is_none_carrier` skips unwrapping for typed `none` and `Is`/`IsNot`. *(Note: MIR cleanup `#5261` is separate, outside B9.)* |
| `0351ab39c` | `#5254` | `reduction.rs` | `5` `corpus/behavior/` (`query-named-axis-group/{positional-float-bool,reject-bool-key,reject-float-key,reject-labeled-float-key,reject-second-float-key}/main.fab`) + `7` `corpus/device/` (`virtual-grouped-{bad-key-bool,bad-key-duplicate,bad-key-float,bad-key-labeled,bad-key-second,bad-rank,positional-key}/src/main.fab`) | `#5033` (device controls tracked with `#5047`) — `validate_named_group_slot_keys` emits `E1008` for non-integer/nullable/unbounded named axes; preserves positional `at` coords as `signed`. |
| `d56dcae8d` | `#5255` | `projection_lookup.rs`, `projection_lookup_test.rs`, `reduction.rs`, `sort_expr.rs` | `6` `corpus/behavior/` (`query-named-record-group/{generic,reject-generic-float-key,reject-generic-string-key,reject-optional-generic-key,reject-optional-key}/main.fab`, `sort-triangle-order-optional-en/main.fab`) + `1` new Rust-only test | `#5030` / `#5033` — `effective_projection_read_type` interns compound substituted types and wraps `optional` fields once. |
| `512aa320c` | `#5256` | `space.rs`, `space_dependent.rs` | `7` `corpus/behavior/` (`membership-glyph/{space-dependent-en,space-predicates-en,space-predicates-la,space-reject-runtime-carrier-en,space-reject-unsupported-carrier-en,space-reject-wrong-element-list-en,space-reject-wrong-element-range-en}/main.fab`) | `#5034` — `classify_membership_binop` normalizes `∋`/`∌` symmetrically with `∈`/`∉` over lists and ranges in space predicates and dependent bounds. |
| `7bc19c357` | `#5259` | `skills/faber/references/operators.md` *(no Rust typecheck diff)* | `1` `corpus/behavior/` (`membership-glyph/eval-order-en/main.fab`) | `#5029` / `#5040` / runtime lowering — documents CLIF host eval order divergence (forward nontext `∈`/`∉` evaluates RHS then LHS once each; forward text, forward range, and all `∋`/`∌` evaluate LHS then RHS once each). |
| `230637892` | `#5274` | `sort_expr.rs` (+ `radix-mir-lower/src/lower/sort_keys.rs`) | `4` `corpus/behavior/` (`sort-triangle-union-{class-same-field,record-incompatible-key,record-missing-key,record-shared-key}-reject/main.fab`, `E2069`) | `#5033` — `element_peels_to_union` refuses union sort keys before invalid `MirProjection::Field` lowering. |
| `3a4699289` | `#5276` | `sort_expr.rs` (+ `radix-mir-lower/src/lower/sort_keys.rs`) | `6` `corpus/behavior/` (`sort-triangle-order-tuple-{en,la}/main.fab`, `sort-triangle-tuple-{inner-optional,record}-reject-en/main.fab`, `sort-triangle-tuple-unordered-reject-{en,la}/main.fab`) | `#5033` — `is_triangle_sort_key_orderable` reuses `is_sort_key_orderable` (scalars + nonempty orderable tuples, optionally `T?`). *(New delta after `#4989`'s `230637892` review SHA; recorded here.)* |

**Totals for post-A supplemental delta:** `8` Rust typecheck commits + `1` doc/regression commit = `36` supplemental `corpus/behavior/` `.fab` files + `7` supplemental `corpus/device/` `.fab` files + `3` new Rust-only tests in `projection_lookup_test.rs`. **Zero** changes to A6's `2,344` `corpus/reference` denominator.

*Note on `#4989` items outside `radix-semantic-typecheck` / `radix-intrinsics`:* `#5217` (superscript syntax), `#5244` (`ObservedGroupField` bounds in `radix-types`), `#5250` (`space-opt-7-3`), `#5261` (MIR cleanup), and device/backend PRs (`#5196`, `#5211`, `#5257`, `#5212`, `#5213`, `#5215`, `#5249`, `#5251`, `#5262`, `#5270`) belong to sibling inventories (`B6–B8`, `B10`, `B11`) and `#5047`.

---

## 7. Accepted Type Facts vs. Printer / Presentation Output

Native frontend ports must keep semantic admission/type facts strictly separate
from sidecar data emitted solely for canonical HIR printing (`#5040` / B11):

| Accepted Type / Semantic Facts (Required by `#5029–#5034` & Lowering) | Printer / Presentation Sidecar (`HirPresentation`, Owned by `#5040`) |
| --- | --- |
| `HirExpression.ty` / `HirLocal.ty` / resolved `TypeTable` entries | `finalize_authored_forms(presentation)` canonicalized authored type witnesses |
| `ShapeObligationTable` (`finalize_call_shape_obligations`) | `presentation.exprs` mark `NumericTwin` (`numeric_twin_ids`) |
| `TensorEdgePolicyTable` (`discharge_tensor_edge_policy_obligations`) | `presentation.exprs` mark `EmptyDense` (`empty_dense_ids`) |
| `TypeTable::absence_aware_predicates` (`#5253`) | `presentation.exprs` mark `InferredConstructor` (`inferred_constructor_ids`, guards `↤` collapse `#5118`) |
| `TypeTable` recorded `policy_solutions` (on `Ok(())` only) | `presentation.exprs` mark `Glyph` (`direct_route_call_ids`) and `DeprecatedDebugOutput` (`split_deprecated_debug_ids`) |
| `implicit_throw_sites`, `dead_call_defaults`, `callable_coercions` | `presentation.loops`: `control_destinations`, `axis_sugar`, `range_coordinates`, `labeled_coordinates`, `group_key_candidates` |
| Diagnostic list (`SemanticError` with `DiagnosticId`, severity, span) | Pre-rewrite read-only marks consumed during checking (`CompileTimeLocal`, `Glyph`, `CoalesceEach`, `FieldConversionAssign`, `FieldEquals`, `ParenthesizedCall`, `destructures`, `discards`) |

**Key boundary rule:** Returning `Ok(())` from `typecheck_with_config` certifies
*only* that no typecheck diagnostics were emitted; it does **not** prove that
later semantic passes or a backend accept the module. Conversely, `PresentationOutputs`
must never change whether a program is accepted or rejected.

---

## 8. Traced Decisions (Covered vs. Unobserved / Negative)

### Covered Decision Trace · Reverse Text Membership (`∋` / `∌`) → `#5029`
- **Source form:** `assert text ∋ "bird"` / `assert text ∌ "Bird"`
- **A6 reference case:** `corpus/reference/operator-group/element-of/reverse-membership-pending.fab` (`emitted`, `en`)
- **Dispatch chain:**
  1. `crates/radix-semantic-typecheck/src/typecheck/expr_dispatch.rs:173-176` intercepts `HirBinOp::Contains | HirBinOp::NotContains` and calls `check_reverse_membership(expr.id, *op, lhs, rhs, expr.span)`.
  2. `crates/radix-semantic-typecheck/src/typecheck/ops/membership.rs:26-73` clears `types.absence_aware_predicates.remove(&expr_id.0)`, checks `lhs` then `rhs` in written order, skips `Type::Space` and `intervallum_bound_type` branches, optionally records `AbsenceAwarePredicate { lhs: true, rhs: false }` if inside a query predicate over a nullable field (`#5253`), validates literal contiguous substring containment via `check_membership_carrier`, and returns `self.bool_type()`.
  3. Evaluation-order contract (`#5259`): LHS then RHS once each (`corpus/behavior/membership-glyph/eval-order-en/main.fab`, supplemental).
- **Owning leaf:** `#5029` (shared predicate-flag handoff to `#5022`/`#5035`/`#5036`).

### Covered Decision Trace (Post-A Supplemental) · Named Axis Integer Key Gate → `#5033`
- **Source form:** Named grouped reduction over float/bool/nullable/unbounded axis vs positional `at` coordinate
- **Evidence:** Supplemental `corpus/behavior/query-named-axis-group/reject-float-key/main.fab` and `corpus/device/virtual-grouped-bad-key-float/src/main.fab` (post-A `#5254`; *unobserved* in A6)
- **Dispatch chain:**
  1. `crates/radix-semantic-typecheck/src/typecheck/reduction.rs::check_reduction_expr` resolves candidate projection type via `effective_projection_read_type` (`#5255`).
  2. `validate_named_group_slot_keys` (`crates/radix-semantic-typecheck/src/typecheck/reduction.rs:2044-2088`) coerces positional `at` coords to `signed`, checks every named key through `observed_grouped_result_cell`, and emits `DiagnosticId::ReductionGroupKeyNotInteger` (`E1008`) at `key_span` on failure.
- **Owning leaf:** `#5033` (device differential controls owned by `#5047`).

### Unobserved (Zero `.fab` Corpus Cases) Trace · Applied Generic Struct Projection Substitution → `#5030`
- **Behavior:** Side-effect-free lookup of a member on an applied generic struct (including compound and size-parameterized fields) must substitute type/size/policy arguments without interning into `TypeTable`, while preserving privacy and `const` exclusions.
- **Dispatch chain:** `crates/radix-semantic-typecheck/src/typecheck/projection_lookup.rs::lookup_named_projection` → `lookup_struct_projection` → `applied_field_type_readonly` / `applied_bindings_readonly` / `substitute_type_params_readonly` / `lookup_existing_type` / `lookup_existing_index` (`#5245`).
- **Evidence:** **Zero** `.fab` cases in A6 or `corpus/behavior/`. Covered exclusively by Rust tests in `crates/radix-semantic-typecheck/src/typecheck/projection_lookup_test.rs`:
  - `applied_generic_struct_projection_substitutes_simple_compound_and_size_members`
  - `applied_generic_struct_still_enforces_privacy_and_const_exclusions`
- **Gap status:** *Unobserved* in corpus. `#5030` must add focused native tests matching both Rust assertions (plus `#5255`'s `effective_projection_read_type_wraps_optional_once_and_interns_compound_substitutions`).

### Negative / Unsupported Decision Trace · Retired Tensor Intrinsics & Decimal Sort Bounds → `#5030` / `#5033`
- **Retired intrinsics (`#5030`, *unsupported*):** `rope_half` and `softmax_causal` remain registered in `crates/radix-intrinsics/src/registry.rs:2196` and `:2348` with `IntrinsicLifecycle::Retired`, routed through `crates/radix-semantic-typecheck/src/typecheck/intrinsics.rs::evaluate_intrinsic_lifecycle` to hard errors `RopeHalfRetired` (`E1242`) and `SoftmaxCausalRetired` (`E1257`).
- **Decimal sort bounds (`#5033`, *negative*, post-A `#5252`):** `crates/radix-semantic-typecheck/src/typecheck/sort_expr.rs::check_sort_keys_expr` gates both `range` endpoints and `exclusive`/`inclusive` counts with `is_integer_step_carrier` (rejecting `d64` and `decimal[...]`, even whole values like `2.0`, with `SortRangeInvalid` / `E2070`). Verified by 6 supplemental `corpus/behavior/sort-triangle-decimal-*-reject-{en,la}/main.fab` cases; *unobserved* in A6.

---

## 9. Unresolved Gaps & Owning Leaves

| Gap | Classification | Owning Leaf / Follow-up | Required Proof Plan |
| --- | --- | --- | --- |
| Per-row A6 coverage map for all `447` `INTRINSICS` rows + `5` `NAMESPACE_INTRINSICS` + `5` `SERMO_VIEW_METHODS` | Unobserved (partial) | `#5030` (join with B4 `#5004`) | Join B4 observed case map against `INTRINSICS` rows; add focused tests for any uncovered row or overload miss. |
| Duplicate-bucket ambiguity refusal in `unique_bucket_row` (`radix-intrinsics/src/lib.rs`) | Unobserved in A6 | `#5030` | Unit test verifying `None` on ambiguous buckets vs first-match on `lookup_method_generic`. |
| Applied generic struct projection substitution (`#5245`) & privacy/const exclusions | Unobserved in corpus (Rust-only) | `#5030` | Port all `10` `projection_lookup_test.rs` cases (esp. `#5245` tests 8–9 and `#5255` test 10) as native unit tests. |
| `effective_projection_read_type` single-`Option` wrapping & compound interning (`#5255`) | Unobserved in A6 (supplemental only) | `#5030`, `#5033` | Replay 6 `#5255` `corpus/behavior/` cases + native unit test. |
| Decimal sort page counts/endpoints (`#5252`), union sort keys (`#5274`), tuple triangle keys (`#5276`) | Unobserved in A6 (supplemental only) | `#5033` | Replay 16 supplemental `corpus/behavior/sort-triangle-*` cases (`E2070`, `E2069`, tuple en/la). |
| Named axis integer key validation (`#5254`, `E1008`) | Unobserved in A6 (supplemental only) | `#5033` (device: `#5047`) | Replay 5 `corpus/behavior/query-named-axis-group/` + 7 `corpus/device/virtual-grouped-*` cases. |
| Absence-aware predicate side table & typed `none` (`#5253`) | Unobserved in A6 (supplemental only) | `#5029` (facts: `#5022`/`#5035`/`#5036`) | Replay `accept-none-context-en` + verify `absence_aware_predicates` parity with `radix-semantic-facts`. |
| Reverse membership `∋`/`∌` in space predicates & dependent bounds (`#5256`) | Unobserved in A6 (supplemental only) | `#5034` | Replay all 7 `#5256` `corpus/behavior/membership-glyph/` cases. |
| Legacy CLIF host membership evaluation order (`#5259`) | Runtime divergence (not typecheck) | `#5029` / `#5040` / `#5047` | Preserve written LHS-then-RHS typing; track legacy RHS-first nontext collection eval order separately via `eval-order-en`. |
| `flow_range_warn.rs` (`W0074`/`W0075`), warning-only `Err` return from `typecheck_with_config`, `interner: None` mode | Unobserved in A6 | `#5032` / `#5029` | Dedicated diagnostic-level unit tests; do not rely on A6 hard-error comparisons. |
| `21` `E1069` `post-eval-*.fab`, `5` numeric-specialize, `10` target-bound, `2` `E1438` cases | Deferred / target-bound (accepted on `faber`) | `#5047` / post-HIR passes (not `#5029–#5034`) | Preserve `[case.targets.faber] accepts = true` authored-form acceptance; keep backend refusal oracles on compiling targets. |
| Retired intrinsics `rope_half` (`E1242`) and `softmax_causal` (`E1257`) | Unsupported (hard error) | `#5030` | Keep lifecycle error emission; verify with retired-intrinsic negative tests. |
| `71` `radix-intrinsics` + `100` `radix-semantic-typecheck` Rust-only `#[test]` functions | Unobserved individually in A6 | Owning leaves `#5029–#5034` | Port or verify equivalent assertions under each leaf at freeze. |
| `radix-intrinsics` shared across `19` crates / `6` Rust emitters | Retirement blocker | Phase F/G / emitter switches | Keep `radix-intrinsics` catalog intact until all MIR/kernel/locale/emitter consumers switch. |

---

## 10. Complete 130-File Reconciliation Index

Every tracked file under `crates/radix-intrinsics` (`9`) and
`crates/radix-semantic-typecheck` (`121`) mapped to its group:

- **Exclusions (`4`):**
  - `crates/radix-intrinsics/Cargo.toml`
  - `crates/radix-intrinsics/hygiene.toml`
  - `crates/radix-semantic-typecheck/Cargo.toml`
  - `crates/radix-semantic-typecheck/hygiene.toml`
- **I1 · Static Intrinsic Catalog (`6`):**
  - `crates/radix-intrinsics/src/registry.rs`
  - `crates/radix-intrinsics/src/catalog_invariants_test.rs`
  - `crates/radix-intrinsics/src/tensor_math_test.rs`
  - `crates/radix-intrinsics/src/text_bytes_view_test.rs`
  - `crates/radix-intrinsics/src/vector_math_test.rs`
  - `crates/radix-intrinsics/src/word_bit_test.rs`
- **I2 · Intrinsic Lookup & Classification (`1`):**
  - `crates/radix-intrinsics/src/lib.rs`
- **T0 · Coordinator, Re-export Facade & State (`10`):**
  - `crates/radix-semantic-typecheck/src/lib.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/mod.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/state.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/state_proof_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/collect.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/item.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/finalize.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lookup.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/expr.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/expr_dispatch.rs`
- **T1 · Scalar Families, Widening, Conversions & Stores (`17`):**
  - `crates/radix-semantic-typecheck/src/typecheck/bits.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/words.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/pages.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/rational.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/complex.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/char_conversion.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/enum_conversion.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/scalar_text.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/inf.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/store.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/ascribe.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/bytes.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/channel.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/facts_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/numeric_twin.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/width_param_test.rs`
- **T2 · Operators, Lifted Ops, Equality, Inclusion & Membership (`16`):**
  - `crates/radix-semantic-typecheck/src/typecheck/ops.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/numeric.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/operands.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/compare.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/aggregate_compare.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/shaped_compare.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/glyphs.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/inclusion.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/membership.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/assign.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/list_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/queue_stack_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops/tensor_lift.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ops_integer_policy_shape_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/equality_comparability.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/equality_comparability_test.rs`
- **T3 · Calls, Generics, Contracts, Privacy & Intrinsic Checking (`21`):**
  - `crates/radix-semantic-typecheck/src/typecheck/call.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/generic.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/contract_bound.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/ordering.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/sinking.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/closing.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/json_class.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/member_privacy.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/duplicability.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/hashable.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/channel_route.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsic_arg_markers.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_attention.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_routed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_scaled.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_tensor_topk.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/intrinsics_word_bit.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/scaled_contraction_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/size_default_unify_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/size_lift_negative_test.rs`
- **T4 · Projection Lookup & Inverse Projection Inference (`3`):**
  - `crates/radix-semantic-typecheck/src/typecheck/projection_lookup.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/projection_lookup_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/projection_inference.rs`
- **T5 · Aggregates, Patterns, Control Flow, Statements & Field Walks (`13`):**
  - `crates/radix-semantic-typecheck/src/typecheck/aggregate.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/pattern.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/control.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/cfa_join_driver_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/control_error_slot_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/stmt.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/for_element.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/for_fields.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/field_walk_specialize.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/map_fields.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/embed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/deprecated_io.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/format.rs`
- **T6 · Flow Range Proofs, Access Refinement, Integer Folding & Loop-Shape Guards (`10`):**
  - `crates/radix-semantic-typecheck/src/typecheck/access.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_produce.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_access.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_index.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_probe.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_range_warn.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/flow_expr_range.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/integer_range.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/loop_shape.rs`
- **T7 · Type/Index Inference, Tensor Shapes, Reductions, Sort & Scan (`21`):**
  - `crates/radix-semantic-typecheck/src/typecheck/infer.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/infer_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/index_infer.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/index_infer_recursive_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_index.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_type_directed.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/tensor_edge_policy_generic.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/expanded_axis.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/empty_dense.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/reduction.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/reduction_lockstep.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/reduction_proof_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/observed_group_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/register_shape_finalize_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/sort_expr.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/scan.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_length_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_independence.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_shape.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/lockstep_shape_test.rs`
- **T8 · Finite Domains, Spaces, Dependent Bounds, Ranges & Domain Fields (`8`):**
  - `crates/radix-semantic-typecheck/src/typecheck/space.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/space_dependent.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/space_family.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/space_predicate_block_test.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/interval.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/range.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/collection.rs`
  - `crates/radix-semantic-typecheck/src/typecheck/convert/field.rs`

*(Sum: `4 + 6 + 1 + 10 + 17 + 16 + 21 + 3 + 13 + 10 + 21 + 8 = 130` tracked files.)*
