//! Semantic pass entry points and navigation, not an execution scheduler.
//!
//! `crate::analyze_with_cli` owns sequencing and `PassConfig` policy. These
//! modules supply AST checks, HIR rewrites, analyses, and diagnostic helpers;
//! calling one directly does not establish the prerequisites of later passes.
//! Parsing lives in `radix-parser`, AST-to-HIR construction in `crate::lower`,
//! analyzed-module packaging in `radix-module`, and HIR-to-MIR lowering in
//! `radix-mir-lower`. HIR alone is not proof of completed semantic analysis.
//!
//! # Pipeline boundaries
//!
//! - Collection, companion predeclaration, import checks, and resolution prepare
//!   definition identities and types on the AST. Imported interfaces are
//!   caller-supplied resolver state, not files loaded by this registry.
//! - Lowering builds HIR and its presentation sidecar. Default-tier rewriting
//!   happens here when requested, before typed kernel consumers inspect tiers.
//!   Companion signatures are attached before HIR typechecking.
//! - Typechecking fills types and may normalize expressions. On its successful
//!   path, embed/decimal and optional float folds repair or fold literals.
//!   The ledger gate also runs on the recovery path and replaces contained
//!   diagnostic cascades with named refusals.
//! - With no preceding hard errors, eligibility/independence, module and local
//!   constants, build-time-initializer eligibility, kernel legality, and kernel
//!   requirements establish their respective facts. Kernel roles inferred for
//!   helper proofs use a separate HIR view rather than changing authored roles.
//! - Eligible routes specialize concrete AIR calls before loop expansion and
//!   purity admission. The Faber source route probes disposable clones for AIR
//!   diagnostics so authored structure and presentation remain together.
//! - Access facts are built from the retained tree before borrow-region
//!   inference. Fragment, borrow/mode, initialization and failable-promise flow, coverage, return-path,
//!   and cursor checks then accumulate findings. Coverage and the combined
//!   borrow path are configurable; declared-mode checks still run without the
//!   latter. Route validation is independent of lint, while AST style/visibility,
//!   HIR lint, and complexity diagnostics share the lint switch.
//!
//! Pass arguments must carry coherent module-local `DefId`/`HirId` identities,
//! type/index arenas, symbols, and any required side tables from the same
//! analysis. Rewrites must preserve or update those companion facts. Individual
//! modules document their mutation and recovery contracts; this registry itself
//! performs no I/O, mutation, scheduling, or diagnostic emission.
//!
//! # Failure policy
//!
//! The coordinator stops before lowering on definition-coherence errors, but
//! permits use-site-only resolution misses to reach lowering for more findings.
//! Any hard error remaining after lowering stops before typecheck. Later passes
//! can run on retained partial HIR and accumulate diagnostics; selected transforms
//! and proof-producing checks require a clean diagnostic state first. Pass
//! completion or a nonempty HIR is not admission. Consumers must use
//! `SemanticResult::success` and the driver's warning/target qualification policy
//! before source emission or MIR lowering; warning-only findings are not semantic
//! failure unless an outer policy promotes them.

/// Lift admitted capture-free AIR callbacks into synthetic HIR functions.
pub mod air_closure_lift;
/// Admit concrete AIR functions to the pure HIR subset after AIR rewrites.
pub mod air_purity;
/// Materialize concrete generic AIR instances from typed call witnesses.
pub mod air_specialize;
/// Share canonical method-name admission for the AIR tensor subset.
pub mod air_tensor_intrinsics;
/// Expand eligible bounded AIR iterations while updating presentation and lane facts.
pub mod air_unroll;
/// Enforce Phase 1 boundary and body soundness for `arena` functions and methods.
pub mod arena;
#[cfg(test)]
#[path = "arena_test.rs"]
mod arena_test;
/// Warn when a batch block reads a tensor an earlier launch wrote.
mod batch_sync;
/// Check declared access modes, ownership transfers, and approximate storage borrows.
pub mod borrow;
/// Infer HIR borrow regions from shared access facts for borrow checking.
pub mod borrow_region;
/// Construct HIR control-flow locations and edges for region inference, not MIR.
pub mod borrow_region_cfg;
mod space_axis_bounds;

/// Warn when a generic type parameter is a bare numeric-family keyword.
pub mod bare_numeric_family_param;
/// Infer and verify callable discipline marks (`generis` / `static`).
pub mod callable_discipline;
#[cfg(test)]
mod callable_discipline_test;
/// Enforce default capture-freedom (`captura` opt-in), `purus` (`pure`), and `immutata` (`readonly`).
pub mod callable_purity;
#[cfg(test)]
mod callable_purity_test;
#[cfg(test)]
mod carried_reduce_test;
/// Register top-level AST declarations in the resolver before body resolution.
pub mod collect;
/// Reserve generated backward-companion names and identities before resolution.
pub mod companion_predeclare;
/// Attach typed backward-companion signatures after HIR lowering.
pub mod companion_signature;
/// Check `future-incompat` behavioral transitions targeting `edition.next()`.
pub mod compat;
/// Measure structural HIR complexity against advisory per-function budgets.
pub mod complexity;
/// Check build-time-initializer eligibility and dependencies without executing bodies.
pub mod comptime;
/// Warn when distinct same-scope identifiers share a UTS #39 confusable skeleton.
pub mod confusable_ident;
/// Compute shared typed pattern-matrix coverage without emitting diagnostics.
pub(crate) mod coverage;
/// Respell decimal-typed integer literals after successful typechecking.
pub mod decimal_integer_literal;
/// Enforce binding initialization and write discipline on retained HIR.
pub mod definite_assignment;
/// Report consumer use sites of `@ faber deprecated` declarations and members.
pub mod deprecation_use;
/// Specialize dual-called helpers so host callers keep `f64` widening while device callers keep declared-width rounding.
pub mod device_helper_specialize;
/// Share device-value and method classification across semantic checks.
pub mod device_helpers;
/// Discover and validate device regions and summarize their boundary requirements.
pub mod device_region;
/// Replace typed embeds with driver-supplied contents rather than reading files.
pub mod embed_fold;
/// Check typed match coverage and provide coverage queries for return analysis.
pub mod exhaustive;
/// Fold literal-only float trees with one exact rounding at the selected width.
pub mod float_literal_fold;
/// Compute narrow-float host arithmetic in `f64` and round once at the store.
pub mod float_widen;
/// Check top-of-file header comments for length budgets (`W0070`) and license notices (`W0071`).
pub mod header_comment;
/// Report ordinary functions a device body may execute, from HIR reachability alone.
pub mod helper_demand;
/// Reject malformed parsed import specifiers using caller-supplied path templates.
pub mod import_path;
/// Classify declaration importability across caller-described package boundaries.
pub mod import_seam;
/// Qualify target-native HIR imports against a selected compilation target.
pub mod import_target;
/// Infer device-eligibility evidence for helpers without changing authored kernel roles.
pub mod kernel_eligibility;
mod kernel_eligibility_pure_static;
/// Check host-free kernel bodies and kernel/host calls, independently of target support.
pub mod kernel_legality;
/// Implement the shared recursive host-free body checks used by kernel admission.
mod kernel_legality_body;
/// Implement type classification for the shared host-free kernel checks.
mod kernel_legality_types;
/// Reject unsupported parsed kernel-namespace imports before name resolution.
pub mod kernel_namespace;
/// Infer typed kernel/device-region requirements and per-target capability verdicts.
pub mod kernel_requirements;
/// Apply default-tier policy to lowered function and method annotations.
pub mod kernel_tier;
/// Warn at source declaration spellings rather than synthesized HIR names.
pub mod leading_underscore;
/// Refuse unsupported ledger operations and replace contained diagnostic cascades.
pub mod ledger_gate;
/// Diagnose HIR uses, mutation, lexical shadowing, reachability, and style heuristics.
pub mod lint;
/// Restrict context-sensitive uses of directly recognized live cursors.
pub mod live_receive_cursor_escape;
/// Validate marked local constant initializers through a disposable module fold.
pub mod local_constants;
/// Infer local receiver-writing methods for initialization checks and lint advice.
mod method_receiver_mutation;
mod tensor_window;

pub use method_receiver_mutation::{
    MutatingMethods, collect as collect_receiver_mutations,
    collect_with_seed as collect_receiver_mutations_with_seed, proves_no_receiver_mutation,
};
mod normal_exit;
/// Materialize concrete instances of float-generic host functions before qualification.
pub mod numeric_specialize;
/// Resolve and validate specialized `<via V>` policy bindings on reduce, scan, and sort heads.
mod operator_policy_validate;
/// Warn when repeated equality/inequality comparisons against the same value can use `∈`/`∉`.
pub mod prefer_membership;
/// Materialize lockstep tensor reductions as indexed single-source reductions at qualification.
pub mod reduction_lockstep_desugar;
/// Resolve AST names, scopes, transfer placement, and declaration types before lowering.
pub mod resolve;
/// Reject fallthrough in value-returning HIR functions, methods, and typed closures.
pub mod return_path;
/// Validate parsed route handlers and extract portable HIR route exports.
pub mod routes;
/// Validate and fold module constants with optional imported constant values.
pub mod statics;
/// Require storage/coordinate evidence for independent iteration lanes.
pub(crate) mod thread_independence;
/// Infer and verify HIR types, normalize eligible forms, and record typed obligations.
pub(crate) mod typecheck;
/// Integer-constant probes from `typecheck::integer_range`, exposed without the
/// private checker module. `const_int_exact` returns an owned exact fold,
/// `const_int_value` additionally requires an `i128` result, and `is_const_int`
/// performs that exact-fold query as a boolean. Unsupported/declined folds are
/// `None` or `false`, not diagnostics or proof of a runtime-dependent value.
pub use typecheck::integer_range::{const_int_exact, const_int_value, is_const_int};
/// Canonical numeric-twin spellings from `typecheck::numeric_twin` for source
/// re-emission. Results are static Latin method names, or `None` when the
/// operator has no corresponding row. These lookups do not check receiver types
/// or prove authored method syntax; re-emission also needs presentation evidence.
pub use typecheck::{
    binary_twin_name, in_place_binary_twin_name, in_place_unary_twin_name, unary_twin_name,
};
/// Warn when a `for ∞` loop is a bounded unit-step counter walk.
pub(crate) mod unit_step_loop;
/// Validate source visibility annotations and extract declaration visibility tiers.
pub mod visibility_annotation;

/// Shared semantic vocabulary for this module's tests; contracts live at the crate root.
#[cfg(test)]
pub use crate::{
    DefId, Primitive, Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeId,
    TypeTable, WarningKind,
};

#[cfg(test)]
#[path = "air_closure_lift_test.rs"]
mod air_closure_lift_test;

#[cfg(test)]
#[path = "air_tensor_intrinsics_test.rs"]
mod air_tensor_intrinsics_test;

#[cfg(test)]
#[path = "air_purity_test.rs"]
mod air_purity_test;

#[cfg(test)]
#[path = "rational_capability_test.rs"]
mod rational_capability_test;

#[cfg(test)]
#[path = "inf_type_test.rs"]
mod inf_type_test;

#[cfg(test)]
#[path = "air_unroll_test.rs"]
mod air_unroll_test;

#[cfg(test)]
#[path = "borrow_proof_test.rs"]
mod borrow_proof_test;
#[cfg(test)]
#[path = "borrow_test.rs"]
mod borrow_test;

#[cfg(test)]
#[path = "reduction_lockstep_desugar_test.rs"]
mod reduction_lockstep_desugar_test;

#[cfg(test)]
#[path = "borrow_alias_test.rs"]
mod borrow_alias_test;

#[cfg(test)]
#[path = "borrow_imported_mut_forward_test.rs"]
mod borrow_imported_mut_forward_test;

#[cfg(test)]
#[path = "borrow_nonmut_tensor_write_test.rs"]
mod borrow_nonmut_tensor_write_test;

#[cfg(test)]
#[path = "borrow_unmarked_alias_test.rs"]
mod borrow_unmarked_alias_test;

#[cfg(test)]
#[path = "borrow_mut_argument_test.rs"]
mod borrow_mut_argument_test;

#[cfg(test)]
#[path = "borrow_mut_arg_sibling_test.rs"]
mod borrow_mut_arg_sibling_test;

#[cfg(test)]
#[path = "borrow_receiver_write_test.rs"]
mod borrow_receiver_write_test;

#[cfg(test)]
#[path = "lint_mut_arg_test.rs"]
mod lint_mut_arg_test;

#[cfg(test)]
#[path = "lint_tensor_use_test.rs"]
mod lint_tensor_use_test;

#[cfg(test)]
#[path = "borrow_non_null_receiver_test.rs"]
mod borrow_non_null_receiver_test;

#[cfg(test)]
#[path = "kernel_arg_exclusivity_test.rs"]
mod kernel_arg_exclusivity_test;

#[cfg(test)]
#[path = "borrow_alias_call_test.rs"]
mod borrow_alias_call_test;

#[cfg(test)]
#[path = "borrow_alias_call_types_test.rs"]
mod borrow_alias_call_types_test;

#[cfg(test)]
#[path = "borrow_alias_container_test.rs"]
mod borrow_alias_container_test;

#[cfg(test)]
#[path = "borrow_alias_record_field_test.rs"]
mod borrow_alias_record_field_test;

#[cfg(test)]
#[path = "borrow_alias_symmetry_test.rs"]
mod borrow_alias_symmetry_test;

#[cfg(test)]
#[path = "borrow_alias_register_option_test.rs"]
mod borrow_alias_register_option_test;

#[cfg(test)]
#[path = "borrow_region_lockstep_test.rs"]
mod borrow_region_lockstep_test;
#[cfg(test)]
#[path = "borrow_region_test.rs"]
mod borrow_region_test;

#[cfg(test)]
#[path = "borrow_region_stress_test.rs"]
mod borrow_region_stress_test;

#[cfg(test)]
#[path = "borrow_region_parity_test.rs"]
mod borrow_region_parity_test;

#[cfg(test)]
#[path = "borrow_region_coverage_test.rs"]
mod borrow_region_coverage_test;

#[cfg(test)]
#[path = "collect_test.rs"]
mod collect_test;

#[cfg(test)]
#[path = "companion_predeclare_test.rs"]
mod companion_predeclare_test;

#[cfg(test)]
#[path = "companion_signature_test.rs"]
mod companion_signature_test;

#[cfg(test)]
#[path = "complexity_test.rs"]
mod complexity_test;

#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;
#[cfg(test)]
#[path = "into_pair_test.rs"]
mod into_pair_test;

#[cfg(test)]
#[path = "direct_byte_sink_test.rs"]
mod direct_byte_sink_test;
#[cfg(test)]
#[path = "sink_into_test.rs"]
mod sink_into_test;

#[cfg(test)]
#[path = "definite_assignment_lockstep_test.rs"]
mod definite_assignment_lockstep_test;
#[cfg(test)]
#[path = "definite_assignment_test.rs"]
mod definite_assignment_test;
#[cfg(test)]
#[path = "method_receiver_mutation_test.rs"]
mod method_receiver_mutation_test;

#[cfg(test)]
#[path = "exhaustive_coverage_test.rs"]
mod exhaustive_coverage_test;
#[cfg(test)]
#[path = "exhaustive_test.rs"]
mod exhaustive_test;

#[cfg(test)]
#[path = "device_helpers_test.rs"]
mod device_helpers_test;

#[cfg(test)]
#[path = "import_path_test.rs"]
mod import_path_test;

#[cfg(test)]
#[path = "for_binder_test.rs"]
mod for_binder_test;

#[cfg(test)]
#[path = "for_binder_mutability_test.rs"]
mod for_binder_mutability_test;

#[cfg(test)]
#[path = "typecheck/tuple_hole_test.rs"]
mod tuple_hole_test;

#[cfg(test)]
#[path = "kernel_eligibility_test.rs"]
mod kernel_eligibility_test;

#[cfg(test)]
#[path = "kernel_legality_test.rs"]
mod kernel_legality_test;

#[cfg(test)]
#[path = "device_region_test.rs"]
mod device_region_test;

#[cfg(test)]
#[path = "batch_sync_test.rs"]
mod batch_sync_test;

#[cfg(test)]
#[path = "kernel_requirements_test.rs"]
mod kernel_requirements_test;

#[cfg(test)]
#[path = "kernel_narrowing_warning_test.rs"]
mod kernel_narrowing_warning_test;

#[cfg(test)]
#[path = "perf_family_scope_test.rs"]
mod perf_family_scope_test;

#[cfg(test)]
#[path = "kernel_tier_test.rs"]
mod kernel_tier_test;

#[cfg(test)]
#[path = "kernel_head_test.rs"]
mod kernel_head_test;

#[cfg(test)]
#[path = "kernel_namespace_test.rs"]
mod kernel_namespace_test;

#[cfg(test)]
#[path = "lint_test.rs"]
mod lint_test;

#[cfg(test)]
#[path = "unit_step_loop_test.rs"]
mod unit_step_loop_test;

#[cfg(test)]
#[path = "mutability_baseline_test.rs"]
mod mutability_baseline_test;

#[cfg(test)]
#[path = "mutability_markers_test.rs"]
mod mutability_markers_test;

#[cfg(test)]
#[path = "value_marker_test.rs"]
mod value_marker_test;

#[cfg(test)]
#[path = "mutability_ref_test.rs"]
mod mutability_ref_test;

#[cfg(test)]
#[path = "mutability_own_test.rs"]
mod mutability_own_test;

#[cfg(test)]
#[path = "mutability_copy_test.rs"]
mod mutability_copy_test;

#[cfg(test)]
#[path = "mutability_mut_test.rs"]
mod mutability_mut_test;

#[cfg(test)]
#[path = "own_param_writable_test.rs"]
mod own_param_writable_test;
#[cfg(test)]
#[path = "ref_local_test.rs"]
mod ref_local_test;

#[cfg(test)]
#[path = "call_marker_test.rs"]
mod call_marker_test;
#[cfg(test)]
#[path = "param_mode_test.rs"]
mod param_mode_test;

#[cfg(test)]
#[path = "resolve_test.rs"]
mod resolve_test;

#[cfg(test)]
#[path = "return_path_test.rs"]
mod return_path_test;

#[cfg(test)]
#[path = "schema_resolve_test.rs"]
mod schema_resolve_test;

#[cfg(test)]
#[path = "space_resolve_test.rs"]
mod space_resolve_test;

#[cfg(test)]
#[path = "typecheck_test.rs"]
mod typecheck_test;

#[cfg(test)]
#[path = "typecheck/tuple_label_test.rs"]
mod tuple_label_test;

#[cfg(test)]
#[path = "typecheck/record_test.rs"]
mod record_test;

#[cfg(test)]
#[path = "typecheck/record_hole_test.rs"]
mod record_hole_test;

#[cfg(test)]
#[path = "ledger_gate_test.rs"]
mod ledger_gate_test;

#[cfg(test)]
#[path = "bits_witness_test.rs"]
mod bits_witness_test;

#[cfg(test)]
#[path = "local_constants_test.rs"]
mod local_constants_test;

#[cfg(test)]
#[path = "width_constant_locals_test.rs"]
mod width_constant_locals_test;

#[cfg(test)]
#[path = "module_constant_test.rs"]
mod module_constant_test;

#[cfg(test)]
#[path = "comptime_local_test.rs"]
mod praefixum_local_test;
#[cfg(test)]
#[path = "comptime_test.rs"]
mod praefixum_test;
#[cfg(test)]
#[path = "statics_test.rs"]
mod statica_test;
#[cfg(test)]
#[path = "sum_disambiguation_test.rs"]
mod sum_disambiguation_test;

#[cfg(test)]
#[path = "visibility_annotation_test.rs"]
mod visibility_annotation_test;

#[cfg(test)]
#[path = "k8_thread_calls_test.rs"]
mod k8_thread_calls_test;

#[cfg(test)]
mod k8_thread_import_test;

#[cfg(test)]
#[path = "k8_lockstep_lane_test.rs"]
mod k8_lockstep_lane_test;

#[cfg(test)]
#[path = "k8_thread_foreign_test.rs"]
mod k8_thread_foreign_test;

#[cfg(test)]
#[path = "k8_thread_independence_test.rs"]
mod k8_thread_independence_test;

#[cfg(test)]
#[path = "k8_thread_methods_test.rs"]
mod k8_thread_methods_test;

#[cfg(test)]
#[path = "thread_typed_zero_scratch_test.rs"]
mod thread_typed_zero_scratch_test;

#[cfg(test)]
#[path = "thread_ends_test.rs"]
mod thread_ends_test;

#[cfg(test)]
#[path = "k8_thread_nested_test.rs"]
mod k8_thread_nested_test;

#[cfg(test)]
#[path = "k_for_range_test.rs"]
mod k_for_range_test;

#[cfg(test)]
#[path = "k8_thread_storage_test.rs"]
mod k8_thread_storage_test;

#[cfg(test)]
#[path = "k8_thread_invariant_test.rs"]
mod k8_thread_invariant_test;

#[cfg(test)]
#[path = "borrow_own_arg_test.rs"]
mod borrow_own_arg_test;

#[cfg(test)]
#[path = "borrow_move_provenance_locale_test.rs"]
mod borrow_move_provenance_locale_test;

#[cfg(test)]
#[path = "borrow_ref_bounded_view_test.rs"]
mod borrow_ref_bounded_view_test;

#[cfg(test)]
#[path = "typecheck/byte_slice_view_test.rs"]
mod byte_slice_view_test;

#[cfg(test)]
#[path = "borrow_bounded_capture_test.rs"]
mod borrow_bounded_capture_test;

#[cfg(test)]
#[path = "cascade_suppression_test.rs"]
mod cascade_suppression_test;

#[cfg(test)]
#[path = "bounded_value_inventory_test.rs"]
mod bounded_value_inventory_test;

#[cfg(test)]
mod promise_flow_test;

#[cfg(test)]
mod contiguous_window_test;

#[cfg(test)]
#[path = "text_bytes_view_test.rs"]
mod text_bytes_view_test;

#[cfg(test)]
mod targeted_control_test;

#[cfg(test)]
mod kernel_requirements_narrow_test;

#[cfg(test)]
mod kernel_requirements_ascribed_bounds_test;
