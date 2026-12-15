//! Backend-facing classification of gradient-storage calls.
//!
//! [`crate::MirGradientOp`] is stored in [`crate::MirIntrinsic::Gradient`]; [`MirGradientCall`]
//! supplies the corresponding dispatch vocabulary without operands, arena IDs, or runtime state.
//! Consumers recognize the intrinsic on a [`crate::MirRuntimeCall`] and retain its arguments and
//! result type, plus the enclosing statement's destination and span. This module provides no
//! recognizer or automatic conversion.
//!
//! A tag neither validates a call nor proves target support. MIR argument checks live in
//! `validate/intrinsic.rs` and are partial, not a complete host ABI or handle-liveness proof.
//! `radix-abi` owns runtime symbol names; consumers own ABI selection and failure handling.
//! `crates/radix-mir-interpreter/src/runtime.rs` implements interpretation separately. No side tables
//! accompany these tags, and constructing or copying one has no allocation, diagnostics, or I/O.

/// Operation family for a recognized gradient runtime call during backend dispatch.
///
/// Variants correspond one-for-one to [`crate::MirGradientOp`], but carry no handle, shape,
/// element kind, argument list, or error status. Choose the variant matching the original intrinsic
/// and keep its `MirRuntimeCall` available for emission. Validation and selection of a supported
/// concrete ABI remain the consumer's responsibility.
///
/// This is an in-memory dispatch tag, not a serialized MIR operation or a stable wire encoding.
/// Copying or dropping a tag does not retain, release, read, or modify gradient storage. There is
/// no absent-operation or failed-operation sentinel; failure is reported outside this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirGradientCall {
    /// Classify creation of zero-filled gradient storage.
    ///
    /// Shape and element-kind information must come from the original call. Interpreting the kind,
    /// allocating storage, returning an opaque handle, and reporting failure belong to the chosen
    /// runtime; selecting this tag does none of them.
    Create,
    /// Classify addition of incoming gradient cells into existing storage.
    ///
    /// The original call must supply a live handle and compatible incoming data under the selected
    /// runtime's contract. Shape checks, mutation, scale interpretation, and failure handling are
    /// not encoded in this tag.
    Accumulate,
    /// Classify reading accumulated cells and their shape without resetting the storage.
    ///
    /// The original call supplies the handle. Whether the result is a view or a copy, and how an
    /// invalid handle is reported, are consumer/runtime contracts rather than properties of this
    /// tag.
    Read,
    /// Classify resetting existing gradient cells to zero, preserving their handle and shape.
    ///
    /// The original call supplies the handle; the runtime checks it and performs the reset. This
    /// operation is not a release or a new storage allocation, and selecting the tag alone does
    /// not mutate storage.
    Zero,
}
