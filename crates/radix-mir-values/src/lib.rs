//! The runtime value model shared by the MIR interpreter and the native device routes.
//!
//! Runtime carriers ([`value`]), dense tensor storage ([`dense`]), the host capability contract
//! ([`Host`]), kernel-dispatch interfaces, execution statistics and the structured
//! [`RunnerError`] live here, with no execution engine. The MIR interpreter crate executes
//! programs over these types; the Cranelift routes and the device sessions use the same carriers
//! to move tensors and scalars across the device boundary, so they link no interpreter.

/// Ruled `{ T re; T im; }` native interop layout and packed component codec for `complex<T>`.
pub mod complex_abi;
pub mod cursor;
pub mod decimal;
/// Typed dense tensor backing storage and host/device byte representations.
pub mod dense;
pub mod eligibility;
mod error;
pub mod exact_int;
pub mod float_sum;
pub mod host;
/// Exact arbitrary-precision integer carriers, operations, and resource ceilings.
pub mod inf;
/// Device dispatch, deferred-fault delivery, and tensor residency interfaces.
pub mod kernel_dispatch;
/// Kernel-call snapshots and comparison of reference and dispatched results.
pub mod kernel_trace;
/// List construction helpers for runtime value carriers.
pub mod list_build;
pub mod regex_program;
pub mod routes;
/// Conversation routing, stream terminals, and reference-counted resource lifetimes.
pub mod sermo;
/// Per-thread deterministic shuffle configuration and random selection.
pub mod shuffle;
/// Opt-in execution measurements; artifact formatting is left to callers.
pub mod stats;
pub mod tensor_build;
pub mod tensor_concat;
pub mod tensor_edge;
/// Runtime value carriers, sharing/copying rules, rendering, and numeric helpers.
pub mod value;

pub use error::*;
/// Host capability contract and buffered/process implementations, defined in `host.rs`.
pub use host::{BufferHost, Host, StdioHost};
/// Integer resource limits and their stable failure identity, defined in [`inf`].
pub use inf::{
    RUNNER_INF_BIT_CEILING, RUNNER_INF_MUL_WORK_CEILING, RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
};
pub use radix_codegen_shared::hints::EndianHint;
/// Host conversation-route adapter implemented in `routes.rs`.
pub use routes::serve_route;
pub use tensor_build::{
    DenseDecodeError, decode_dense_tensor, decode_packed_tensor,
    recoverable_shape_expression_value, shape_expr_uses_nil_carrier, tensor_value_filled,
    tensor_value_kind,
};
/// Reset shared native-leaf state between independent program executions.
pub fn reset_execution_state() {
    faber_leaf::reset_execution_state();
}
/// Configure this thread's shuffle generator; implementation lives in `shuffle.rs`.
pub use shuffle::configure_shuffle_seed;
/// Execution measurement carriers defined in [`stats`].
pub use stats::{FunctionStats, IntrinsicStats, RunnerStats};
pub use value::{FieldOrder, MapKey, Text, Value};

/// Sum floating-point and integer scalar values with the runner's exact binary64 accumulator.
///
/// # Errors
///
/// Returns an error if any element is nonnumeric or the exact accumulator cannot produce a result.
pub fn exact_float_sum(values: impl IntoIterator<Item = Value>) -> Result<f64, RunnerError> {
    float_sum::sum_float_values(values, radix_lexer::Span::default())
}

/// Sum plain binary64 values with the same exact accumulator and single rounding as
/// [`exact_float_sum`], without building boxed carriers for the terms.
///
/// # Errors
///
/// The same errors as [`exact_float_sum`]: a practically unreachable accumulator overflow
/// reports as `sum element type mismatch`, and the final rounding overflow as
/// `sum float accumulator overflow`.
pub fn exact_f64_sum(values: &[f64]) -> Result<f64, RunnerError> {
    float_sum::sum_f64_values(values, radix_lexer::Span::default())
}

/// Source-origin policy for absent fields during recursive map-to-struct extraction.
///
/// Declared defaults and optional-field metadata take precedence over this policy. It does not
/// select a parser or change how a target's field identities are resolved.
#[derive(Clone, Copy)]
pub enum MissingFieldPolicy {
    /// Supply zero/empty values for the defaultable types listed by `missing_struct_field_default`.
    Zero,
    /// Require a declared default, except that absent nil/nullable fields may become nil.
    Json,
}

#[cfg(test)]
mod rational_test;
