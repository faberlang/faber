//! Reverse-mode automatic differentiation over straight-line AIR blocks.
//!
//! This module implements the core JAX-style `grad(f)` reverse-mode AD
//! transform. It walks a validated `AirBlock` binding DAG, replays forward
//! bindings to make intermediate values available (recompute policy), then
//! walks bindings in reverse order applying per-op VJP rules and accumulating
//! cotangents. The result is a self-contained companion `AirFunction` that
//! computes gradients for all tensor-typed selected inputs.
//!
//! A *selected* transform (`transform_reverse_ad_selected`) is handed an
//! explicit tensor-source set or a [`RecordProjection`]. Tensor-source selections
//! return only those tensor slots in declaration order; a record projection returns
//! its record-shaped leaf slot. An absent selection root fails closed
//! (`reverse_ad_selected_param_absent`) rather than quietly returning a differently
//! shaped tuple. D15's `reverse_ad_record_tied_weight_unsettled` check is scoped to
//! syntactic record-constructor arguments at the call site; it does no alias analysis.
//!
//! # VJP rules (re-derived, independent of the proof layer)
//!
//! One dispatch authority owns every rule-or-decline decision for
//! `(op, operand index)`: the exhaustive `match *op` in
//! `vjp::walk_block_reverse_with_failed_lane` (plus its twin
//! `walk_block_reverse`). It has no wildcard arm, so a new `AirTensorOp`
//! variant fails compilation until it is given an explicit rule or a
//! named decline. Ops with inline emission bodies (Mean, Relu, Sum, Exp,
//! Sqrt, Gelu, Tanh, Div rhs, `MatMul`, Transpose, Forma lhs, Softmax,
//! `CruxEntropia`, `LayerNorm`, `RmsNorm`, Rope, Cumulata) carry their rules in
//! their own dispatch arms; the expr-for-expr rules are:
//!
//! | Op    | Index | VJP                                                    |
//! |-------|-------|--------------------------------------------------------|
//! | Add   | 0,1   | `Copy(upstream)` (identity passthrough)                |
//! | Mul   | 0     | `TensorOp(Mul, [upstream, rhs_replay])`                |
//! | Mul   | 1     | `TensorOp(Mul, [upstream, lhs_replay])`                |
//! | Sub   | 0     | `Copy(upstream)`                                       |
//! | Sub   | 1     | `TensorOp(Neg, [upstream])`                            |
//! | Neg   | 0     | `TensorOp(Neg, [upstream])`                            |
//! | Div   | 0     | `TensorOp(Div, [upstream, rhs_replay])`                |
//! | Log   | 0     | `TensorOp(Div, [upstream, x_input])`                   |
//! | `SumAxis` | 0   | Permute, row-fill and inverse permute                    |
//! | Expand | 0 | Sum stretched axes last-to-first, restore singleton shape |
//! | Gather | 0    | `TensorOp(ScatterAdd, [ids, upstream])`                |
//! | `ScatterAdd` | 1 | `TensorOp(Gather, [upstream, ids])`                    |
//!
//! Beside the tensor-op rules, one scalar `AirExpr::Binary` arm
//! differentiates the float arithmetic that scales a reduced loss
//! (`loss * ((N ↦ f32) / valid_count)`); it admits exactly the ops
//! `vjp::differentiable_scalar_binary` lists (`Add`, `Sub`, `Mul`, `Div`,
//! float scalar type only) and declines the rest by name
//! (`reverse_ad_binary_op_unsupported`). Its partials are scalar arithmetic
//! closed under the binding's own type, accumulated with the scalar twin of
//! the cotangent accumulator:
//!
//! | Op  | ∂/∂lhs         | ∂/∂rhs             |
//! |-----|----------------|--------------------|
//! | Add | `upstream`     | `upstream`         |
//! | Sub | `upstream`     | `Neg(upstream)`    |
//! | Mul | `upstream·rhs` | `upstream·lhs`     |
//! | Div | `upstream/rhs` | `-upstream·lhs/rhs²`|
//!
//! Structural/constant operands (Gather ids, `ScatterAdd` ids, `Fill` shape
//! reference, Forma/Expand shape reference, `CruxEntropia` targets) carry no
//! cotangent. Internal backward-only ops (`LogSumExpVjp`,
//! `CrossEntropyIntegerVjp`) and `IndexedScatter::Overwrite` (whose duplicate
//! write ordering is unestablished across backends) fail closed: the validation
//! gate refuses them first, and the dispatch authority's named decline
//! (`reverse_ad_no_vjp_rule`) is the backstop for a walk that reaches them
//! without the gate. `vjp::reverse_ad_op_supported` is the allowlist derived
//! from this authority — the validation gate reads it, not a second
//! hand-typed list.

mod replay;
mod transform;
mod type_helpers;
mod types;
mod validate;
mod vjp;
mod vjp_attention;
mod vjp_norm;
mod vjp_ops;

// Re-exports preserve the single-module public surface (`crate::reverse_ad::…`).
// The `#[path]` test modules that reach the private helpers now live in
// `radix-air-bridge`, so the helpers they need are re-exported `pub`: a crate
// boundary cannot see `pub(crate)` or a private module. Items declared
// `pub(super)` in their cluster (replay's `build_literal_map`/`resolve_cond`/
// `resolve_scrutinee`) cannot be re-exported here (E0364) — siblings import
// them via `super::replay::{…}`.
pub use radix_types::record_projection::RecordProjection;
pub use replay::replay_forward;
pub use transform::{
    ReverseAdFailedLaneCarrier, ReverseAdSelection, SavedCompanionPair, SavedCompanionSpec,
    refuse_tied_record_argument, transform_reverse_ad, transform_reverse_ad_failable,
    transform_reverse_ad_failable_selected_ordered, transform_reverse_ad_saved_selected_ordered,
    transform_reverse_ad_saved_with_combines_and_record, transform_reverse_ad_selected,
    transform_reverse_ad_selected_ordered, transform_reverse_ad_with_combines,
    transform_reverse_ad_with_combines_and_record,
};
pub use type_helpers::{
    ensure_batched_attention_types, ensure_broadcast_reduction_types,
    ensure_matmul_transpose_types, ensure_relu_mask_types, ensure_vjp_mask_types, is_tensor_type,
    shape_size_expr, tensor_axis_size, tensor_element_count, tensor_element_type,
};
pub use types::{CalleeCompanionInfo, CalleeSavesInfo, ReverseAdError};
pub use validate::validate_primal;
#[cfg(test)]
pub(crate) use vjp::reverse_ad_op_supported;
pub use vjp::walk_block_reverse;

#[cfg(test)]
#[path = "../reverse_ad_test_support.rs"]
mod test_support;

#[cfg(test)]
#[path = "../reverse_ad_core_test.rs"]
mod core_tests;

#[cfg(test)]
#[path = "routed_contraction_test.rs"]
mod routed_contraction_test;

#[cfg(test)]
#[path = "expand_test.rs"]
mod expand;
