//! Semantic pass entry points and navigation, not an execution scheduler.

pub use method_receiver_mutation::{
    MutatingMethods, collect as collect_receiver_mutations,
    collect_with_seed as collect_receiver_mutations_with_seed, proves_no_receiver_mutation,
};
pub use radix_semantic_borrow::passes::borrow;
pub use radix_semantic_core::passes::{
    air_tensor_intrinsics, binary_twin_name, companion_predeclare, companion_signature, comptime,
    const_int, const_int_exact, const_int_value, coverage, device_helpers, device_region_types,
    exhaustive, float_literal_fold, import_seam, import_target, in_place_binary_twin_name,
    in_place_unary_twin_name, is_const_int, kernel_eligibility_pure_static,
    method_receiver_mutation, normal_exit, policy_domain, return_path, routes, shared,
    space_axis_bounds, tensor_window, unary_twin_name, visibility_annotation,
};
pub use radix_semantic_facts::passes::{borrow_origins, borrow_region, borrow_region_cfg};
pub use radix_semantic_kernel::passes::{
    air_closure_lift, air_purity, air_specialize, air_unroll, batch_sync, callable_discipline,
    callable_purity, device_helper_specialize, device_region, float_widen, helper_demand,
    kernel_eligibility, kernel_legality, kernel_legality_body, kernel_legality_types,
    kernel_namespace, kernel_requirements, kernel_tier, thread_independence,
};
pub use radix_semantic_lower::passes::{collect, resolve};
pub use radix_semantic_passes::passes::{
    arena, bare_numeric_family_param, compat, complexity, confusable_ident,
    decimal_integer_literal, definite_assignment, deprecation_use, embed_fold, header_comment,
    import_path, leading_underscore, ledger_gate, lint, live_receive_cursor_escape,
    local_constants, numeric_specialize, operator_policy_validate, prefer_membership,
    reduction_lockstep_desugar, statics, unit_step_loop,
};

#[cfg(not(test))]
pub use radix_semantic_typecheck::typecheck;
#[cfg(test)]
#[path = "typecheck/passes_typecheck_suite_test.rs"]
pub mod typecheck;

#[cfg(test)]
#[allow(unused_imports)]
use crate::{DefId, Resolver, SemanticErrorKind, SymbolKind, TypeTable, WarningKind};

// Companion unit test modules.
#[cfg(test)]
#[path = "air_closure_lift_test.rs"]
mod air_closure_lift_test;
#[cfg(test)]
#[path = "air_purity_test.rs"]
mod air_purity_test;
#[cfg(test)]
#[path = "air_tensor_intrinsics_test.rs"]
mod air_tensor_intrinsics_test;
#[cfg(test)]
#[path = "air_unroll_test.rs"]
mod air_unroll_test;
#[cfg(test)]
#[path = "arena_test.rs"]
mod arena_test;
#[cfg(test)]
#[path = "batch_sync_test.rs"]
mod batch_sync_test;
#[cfg(test)]
#[path = "bits_witness_test.rs"]
mod bits_witness_test;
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
#[path = "borrow_alias_register_option_test.rs"]
mod borrow_alias_register_option_test;
#[cfg(test)]
#[path = "borrow_alias_symmetry_test.rs"]
mod borrow_alias_symmetry_test;
#[cfg(test)]
#[path = "borrow_alias_test.rs"]
mod borrow_alias_test;
#[cfg(test)]
#[path = "borrow_bounded_capture_test.rs"]
mod borrow_bounded_capture_test;
#[cfg(test)]
#[path = "borrow_imported_mut_forward_test.rs"]
mod borrow_imported_mut_forward_test;
#[cfg(test)]
#[path = "borrow_move_provenance_locale_test.rs"]
mod borrow_move_provenance_locale_test;
#[cfg(test)]
#[path = "borrow_mut_arg_sibling_test.rs"]
mod borrow_mut_arg_sibling_test;
#[cfg(test)]
#[path = "borrow_mut_argument_test.rs"]
mod borrow_mut_argument_test;
#[cfg(test)]
#[path = "borrow_non_null_receiver_test.rs"]
mod borrow_non_null_receiver_test;
#[cfg(test)]
#[path = "borrow_nonmut_tensor_write_test.rs"]
mod borrow_nonmut_tensor_write_test;
#[cfg(test)]
#[path = "borrow_own_arg_test.rs"]
mod borrow_own_arg_test;
#[cfg(test)]
#[path = "borrow_receiver_write_test.rs"]
mod borrow_receiver_write_test;
#[cfg(test)]
#[path = "borrow_ref_bounded_view_test.rs"]
mod borrow_ref_bounded_view_test;
#[cfg(test)]
#[path = "borrow_region_coverage_test.rs"]
mod borrow_region_coverage_test;
#[cfg(test)]
#[path = "borrow_region_lockstep_test.rs"]
mod borrow_region_lockstep_test;
#[cfg(test)]
#[path = "borrow_region_parity_test.rs"]
mod borrow_region_parity_test;
#[cfg(test)]
#[path = "borrow_region_stress_test.rs"]
mod borrow_region_stress_test;
#[cfg(test)]
#[path = "borrow_region_test.rs"]
mod borrow_region_test;
#[cfg(test)]
#[path = "borrow_test.rs"]
mod borrow_test;
#[cfg(test)]
#[path = "borrow_unmarked_alias_test.rs"]
mod borrow_unmarked_alias_test;
#[cfg(test)]
#[path = "bounded_value_inventory_test.rs"]
mod bounded_value_inventory_test;
#[cfg(test)]
#[path = "typecheck/byte_slice_view_test.rs"]
mod byte_slice_view_test;
#[cfg(test)]
#[path = "call_marker_test.rs"]
mod call_marker_test;
#[cfg(test)]
#[path = "callable_discipline_test.rs"]
mod callable_discipline_test;
#[cfg(test)]
#[path = "callable_purity_test.rs"]
mod callable_purity_test;
#[cfg(test)]
#[path = "carried_reduce_test.rs"]
mod carried_reduce_test;
#[cfg(test)]
#[path = "cascade_suppression_test.rs"]
mod cascade_suppression_test;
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
#[path = "contiguous_window_test.rs"]
mod contiguous_window_test;
#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;
#[cfg(test)]
#[path = "definite_assignment_lockstep_test.rs"]
mod definite_assignment_lockstep_test;
#[cfg(test)]
#[path = "definite_assignment_test.rs"]
mod definite_assignment_test;
#[cfg(test)]
#[path = "device_helpers_test.rs"]
mod device_helpers_test;
#[cfg(test)]
#[path = "device_region_test.rs"]
mod device_region_test;
#[cfg(test)]
#[path = "direct_byte_sink_test.rs"]
mod direct_byte_sink_test;
#[cfg(test)]
#[path = "exhaustive_coverage_test.rs"]
mod exhaustive_coverage_test;
#[cfg(test)]
#[path = "exhaustive_test.rs"]
mod exhaustive_test;
#[cfg(test)]
#[path = "for_binder_mutability_test.rs"]
mod for_binder_mutability_test;
#[cfg(test)]
#[path = "for_binder_test.rs"]
mod for_binder_test;
#[cfg(test)]
#[path = "import_path_test.rs"]
mod import_path_test;
#[cfg(test)]
#[path = "inf_type_test.rs"]
mod inf_type_test;
#[cfg(test)]
#[path = "into_pair_test.rs"]
mod into_pair_test;
#[cfg(test)]
#[path = "k8_lockstep_lane_test.rs"]
mod k8_lockstep_lane_test;
#[cfg(test)]
#[path = "k8_thread_calls_test.rs"]
mod k8_thread_calls_test;
#[cfg(test)]
#[path = "k8_thread_foreign_test.rs"]
mod k8_thread_foreign_test;
#[cfg(test)]
#[path = "k8_thread_import_test.rs"]
mod k8_thread_import_test;
#[cfg(test)]
#[path = "k8_thread_independence_test.rs"]
mod k8_thread_independence_test;
#[cfg(test)]
#[path = "k8_thread_invariant_test.rs"]
mod k8_thread_invariant_test;
#[cfg(test)]
#[path = "k8_thread_methods_test.rs"]
mod k8_thread_methods_test;
#[cfg(test)]
#[path = "k8_thread_nested_test.rs"]
mod k8_thread_nested_test;
#[cfg(test)]
#[path = "k8_thread_storage_test.rs"]
mod k8_thread_storage_test;
#[cfg(test)]
#[path = "k_for_range_test.rs"]
mod k_for_range_test;
#[cfg(test)]
#[path = "kernel_arg_exclusivity_test.rs"]
mod kernel_arg_exclusivity_test;
#[cfg(test)]
#[path = "kernel_eligibility_test.rs"]
mod kernel_eligibility_test;
#[cfg(test)]
#[path = "kernel_head_test.rs"]
mod kernel_head_test;
#[cfg(test)]
#[path = "kernel_legality_test.rs"]
mod kernel_legality_test;
#[cfg(test)]
#[path = "kernel_namespace_test.rs"]
mod kernel_namespace_test;
#[cfg(test)]
#[path = "kernel_narrowing_warning_test.rs"]
mod kernel_narrowing_warning_test;
#[cfg(test)]
#[path = "kernel_requirements_ascribed_bounds_test.rs"]
mod kernel_requirements_ascribed_bounds_test;
#[cfg(test)]
#[path = "kernel_requirements_narrow_test.rs"]
mod kernel_requirements_narrow_test;
#[cfg(test)]
#[path = "kernel_requirements_test.rs"]
mod kernel_requirements_test;
#[cfg(test)]
#[path = "kernel_tier_test.rs"]
mod kernel_tier_test;
#[cfg(test)]
#[path = "ledger_gate_test.rs"]
mod ledger_gate_test;
#[cfg(test)]
#[path = "lint_mut_arg_test.rs"]
mod lint_mut_arg_test;
#[cfg(test)]
#[path = "lint_tensor_use_test.rs"]
mod lint_tensor_use_test;
#[cfg(test)]
#[path = "lint_test.rs"]
mod lint_test;
#[cfg(test)]
#[path = "local_constants_test.rs"]
mod local_constants_test;
#[cfg(test)]
#[path = "method_receiver_mutation_test.rs"]
mod method_receiver_mutation_test;
#[cfg(test)]
#[path = "module_constant_test.rs"]
mod module_constant_test;
#[cfg(test)]
#[path = "mutability_baseline_test.rs"]
mod mutability_baseline_test;
#[cfg(test)]
#[path = "mutability_copy_test.rs"]
mod mutability_copy_test;
#[cfg(test)]
#[path = "mutability_markers_test.rs"]
mod mutability_markers_test;
#[cfg(test)]
#[path = "mutability_mut_test.rs"]
mod mutability_mut_test;
#[cfg(test)]
#[path = "mutability_own_test.rs"]
mod mutability_own_test;
#[cfg(test)]
#[path = "mutability_ref_test.rs"]
mod mutability_ref_test;
#[cfg(test)]
#[path = "own_param_writable_test.rs"]
mod own_param_writable_test;
#[cfg(test)]
#[path = "param_mode_test.rs"]
mod param_mode_test;
#[cfg(test)]
#[path = "borrow/passes_borrow_suite_test.rs"]
mod passes_borrow_suite_test;
#[cfg(test)]
#[path = "callable_discipline/passes_callable_discipline_suite_test.rs"]
mod passes_callable_discipline_suite_test;
#[cfg(test)]
#[path = "resolve/passes_resolve_suite_test.rs"]
mod passes_resolve_suite_test;
#[cfg(test)]
#[path = "passes_suite_test.rs"]
mod passes_suite_test;
#[cfg(test)]
#[path = "typecheck/ops/passes_typecheck_ops_suite_test.rs"]
mod passes_typecheck_ops_suite_test;
#[cfg(test)]
#[path = "perf_family_scope_test.rs"]
mod perf_family_scope_test;
#[cfg(test)]
#[path = "comptime_local_test.rs"]
mod praefixum_local_test;
#[cfg(test)]
#[path = "comptime_test.rs"]
mod praefixum_test;
#[cfg(test)]
#[path = "promise_flow_test.rs"]
mod promise_flow_test;
#[cfg(test)]
#[path = "rational_capability_test.rs"]
mod rational_capability_test;
#[cfg(test)]
#[path = "typecheck/record_hole_test.rs"]
mod record_hole_test;
#[cfg(test)]
#[path = "typecheck/record_test.rs"]
mod record_test;
#[cfg(test)]
#[path = "reduction_lockstep_desugar_test.rs"]
mod reduction_lockstep_desugar_test;
#[cfg(test)]
#[path = "ref_local_test.rs"]
mod ref_local_test;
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
#[path = "sink_into_test.rs"]
mod sink_into_test;
#[cfg(test)]
#[path = "space_resolve_test.rs"]
mod space_resolve_test;
#[cfg(test)]
#[path = "statics_test.rs"]
mod statica_test;
#[cfg(test)]
#[path = "sum_disambiguation_test.rs"]
mod sum_disambiguation_test;
#[cfg(test)]
#[path = "targeted_control_test.rs"]
mod targeted_control_test;
#[cfg(test)]
#[path = "text_bytes_view_test.rs"]
mod text_bytes_view_test;
#[cfg(test)]
#[path = "thread_ends_test.rs"]
mod thread_ends_test;
#[cfg(test)]
#[path = "thread_typed_zero_scratch_test.rs"]
mod thread_typed_zero_scratch_test;
#[cfg(test)]
#[path = "typecheck/tuple_hole_test.rs"]
mod tuple_hole_test;
#[cfg(test)]
#[path = "typecheck/tuple_label_test.rs"]
mod tuple_label_test;
#[cfg(test)]
#[path = "typecheck_test.rs"]
mod typecheck_test;
#[cfg(test)]
#[path = "unit_step_loop_test.rs"]
mod unit_step_loop_test;
#[cfg(test)]
#[path = "value_marker_test.rs"]
mod value_marker_test;
#[cfg(test)]
#[path = "visibility_annotation_test.rs"]
mod visibility_annotation_test;
#[cfg(test)]
#[path = "width_constant_locals_test.rs"]
mod width_constant_locals_test;
