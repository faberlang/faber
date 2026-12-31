//! Post-typecheck host, lint, numeric, constant, and arena semantic passes.

pub(crate) use radix_semantic_core::passes::{
    exhaustive, float_literal_fold, method_receiver_mutation, normal_exit, tensor_window,
};
pub(crate) use radix_semantic_kernel::passes::{air_specialize, float_widen, helper_demand};

pub mod arena;
pub mod bare_numeric_family_param;
pub mod compat;
pub mod complexity;
pub mod confusable_ident;
pub mod decimal_integer_literal;
pub mod definite_assignment;
pub mod deprecation_use;
pub mod embed_fold;
pub mod header_comment;
pub mod import_path;
pub mod leading_underscore;
pub mod ledger_gate;
pub mod lint;
pub mod live_receive_cursor_escape;
pub mod local_constants;
pub mod numeric_specialize;
pub mod operator_policy_validate;
pub mod prefer_membership;
pub mod reduction_lockstep_desugar;
pub mod statics;
pub mod unit_step_loop;

/// Shim exposing pure helpers originally under `passes::typecheck::*` without depending on `radix-semantic-typecheck`.
pub(crate) mod typecheck {
    pub(crate) mod convert {
        pub(crate) use radix_semantic_core::passes::shared::static_integer_magnitude;
    }
    pub(crate) mod integer_range {
        pub(crate) use radix_semantic_core::passes::const_int::{
            const_int_value, fold_const_binary,
        };
    }
    pub(crate) mod expr {
        pub(crate) use radix_semantic_core::passes::shared::tensor_shape_rank;
    }
    pub(crate) mod reduction {
        pub(crate) use radix_semantic_core::passes::shared::{
            grouped_arg_reduced_axis, is_numeric_scalar, range_proven_nonempty,
        };
    }
}
