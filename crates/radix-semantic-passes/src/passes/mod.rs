//! AST collection/resolution and post-typecheck semantic passes.

pub use method_receiver_mutation::{
    MutatingMethods, collect as collect_receiver_mutations,
    collect_with_seed as collect_receiver_mutations_with_seed, proves_no_receiver_mutation,
};
pub use radix_semantic_core::passes::{
    air_tensor_intrinsics, binary_twin_name, borrow, borrow_region, borrow_region_cfg,
    companion_predeclare, companion_signature, comptime, const_int, const_int_exact,
    const_int_value, coverage, device_helpers, device_region_types, exhaustive, float_literal_fold,
    import_seam, import_target, in_place_binary_twin_name, in_place_unary_twin_name, is_const_int,
    method_receiver_mutation, normal_exit, policy_domain, return_path, routes, shared,
    space_axis_bounds, tensor_window, unary_twin_name, visibility_annotation,
};

pub mod air_closure_lift;
pub mod air_purity;
pub mod air_specialize;
pub mod air_unroll;
pub mod arena;
pub mod bare_numeric_family_param;
pub mod batch_sync;
pub mod callable_discipline;
pub mod callable_purity;
pub mod collect;
pub mod compat;
pub mod complexity;
pub mod confusable_ident;
pub mod decimal_integer_literal;
pub mod definite_assignment;
pub mod deprecation_use;
pub mod device_helper_specialize;
pub mod device_region;
pub mod embed_fold;
pub mod float_widen;
pub mod header_comment;
pub mod helper_demand;
pub mod import_path;
pub mod kernel_eligibility;
pub mod kernel_legality;
pub mod kernel_legality_body;
pub mod kernel_legality_types;
pub mod kernel_namespace;
pub mod kernel_requirements;
pub mod kernel_tier;
pub mod leading_underscore;
pub mod ledger_gate;
pub mod lint;
pub mod live_receive_cursor_escape;
pub mod local_constants;
pub mod numeric_specialize;
pub mod operator_policy_validate;
pub mod prefer_membership;
pub mod reduction_lockstep_desugar;
pub mod resolve;
pub mod statics;
pub mod thread_independence;
pub mod unit_step_loop;

/// Shim exposing pure helpers originally under `passes::typecheck::*` without depending on `radix-semantic-typecheck`.
pub mod typecheck {
    pub mod convert {
        pub use radix_semantic_core::passes::shared::{
            conversion_registry_conflict_error, static_integer_magnitude,
        };
    }
    pub mod complex {
        pub use radix_semantic_core::passes::shared::complex_component_issue_name;
    }
    pub mod integer_range {
        pub use radix_semantic_core::passes::const_int::{
            const_int_exact, const_int_value, const_int_value_resolved, fold_const_binary,
            is_const_int,
        };
    }
    pub mod expr {
        pub use radix_semantic_core::passes::shared::tensor_shape_rank;
    }
    pub mod reduction {
        pub use radix_semantic_core::passes::shared::{
            grouped_arg_reduced_axis, is_numeric_scalar, range_proven_nonempty,
        };
    }
}
