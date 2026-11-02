//! Backend-facing classification of gradient-storage calls.
//!
//! [`crate::MirGradientOp`] is the operation stored in [`crate::MirIntrinsic::Gradient`]; this
//! module supplies only matching dispatch tags for code generation, not operands or runtime state.
//! Call recognition and ABI emission belong to consumers, while `validate/intrinsic.rs` owns MIR
//! argument checks and `radix-abi` names the runtime symbols. Selecting a tag neither validates a
//! call nor proves target support. This data-only module has no diagnostics, mutation, or I/O.

/// Operation family for a recognized gradient runtime call during backend dispatch.
///
/// Variants correspond one-for-one to [`crate::MirGradientOp`], but carry no handle, shape,
/// element kind, argument list, or error status. Consumers must validate the original call and
/// select its concrete ABI; this enum does not define handle ownership or a wire encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirGradientCall {
    /// Create zero-filled gradient storage for a requested shape and element kind.
    ///
    /// The call produces an opaque storage handle; the tag itself allocates nothing.
    Create,
    /// Add incoming gradient cells to existing storage with a compatible shape.
    ///
    /// Runtime checks and mutation belong to the selected execution implementation.
    Accumulate,
    /// Obtain access to the accumulated cells and their shape without resetting the storage.
    ///
    /// Whether the result is a view or a copy is a consumer/runtime contract, not part of this tag.
    Read,
    /// Reset existing gradient cells to zero while preserving the handle and shape.
    ///
    /// This is not a release or a new storage allocation.
    Zero,
}
