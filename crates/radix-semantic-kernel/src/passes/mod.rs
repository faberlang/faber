//! Device kernel, AIR, thread-independence, and callable-discipline passes.

pub(crate) use radix_semantic_core::passes::{
    air_tensor_intrinsics, const_int_value, method_receiver_mutation, normal_exit,
    space_axis_bounds, tensor_window,
};

pub mod air_closure_lift;
pub mod air_purity;
pub mod air_specialize;
pub mod air_unroll;
pub mod batch_sync;
pub mod callable_discipline;
pub mod callable_purity;
pub mod device_helper_specialize;
pub mod device_region;
pub mod float_widen;
pub mod helper_demand;
pub mod kernel_eligibility;
pub mod kernel_legality;
pub mod kernel_legality_body;
pub mod kernel_legality_types;
pub mod kernel_namespace;
pub mod kernel_requirements;
pub mod kernel_tier;
pub mod thread_independence;

/// Shim exposing pure helpers originally under `passes::typecheck::*` without depending on `radix-semantic-typecheck`.
pub(crate) mod typecheck {
    pub(crate) mod integer_range {
        pub(crate) use radix_semantic_core::passes::const_int::{const_int_exact, const_int_value};
    }
}
