//! Structural and type validation for Faber MIR and the `ValidatedMir` proof token.

pub mod validate;

pub(crate) use radix_mir_abi::{LaneIndexProof, abi};
pub(crate) use radix_mir_core::{
    device, generic, list_tensor_conversion, matrix_shape, tensor_expansion, tensor_type,
    vector_width, visit, *,
};

pub use validate::{
    APPLIED_STRUCT_FIELD_ARGUMENT_COUNT_MISMATCH, DEFERRED_VECTOR_OP_SURVIVED, DetachedMir,
    INTEGER_PAYLOAD_I64_SENTINEL, INTEGER_PAYLOAD_U8_SENTINEL, INTEGER_PAYLOAD_U64_SENTINEL,
    MirEnumRepresentation, MirFunctionIntRanges, MirFunctionSignature, MirIntRange, MirInterner,
    MirParamSignature, MirScalarValueDomain, MirTypeTable, MirValidationContext,
    MirValidationError, TENSOR_PERMUTE_MISMATCH, UNCONSUMED_PERMUTE_STAGING, ValidatedMir,
    validate_program, validate_program_with_device_roles,
};

/// Borrowed device-facing view of a lowered MIR unit (`ValidatedMir`, symbol interner,
/// companion map, and device function metadata), allowing device runtimes to consume
/// lowered MIR without depending on `radix-mir-lower`, `radix-semantic`, or `radix-module`.
#[derive(Clone, Copy)]
pub struct MirDeviceUnitView<'b, 'a: 'b> {
    /// Validated MIR program and its type/symbol validation context.
    pub validated: &'b ValidatedMir<'a>,
    /// Lowering-extended symbol interner matching `validated`.
    pub interner: &'b radix_lexer::Interner,
    /// Primal-to-companion derivative relations for device functions.
    pub companions: &'b radix_mir_core::device::MirCompanionMap,
    /// Explicit per-function device role, visibility, and refusal facts.
    pub device_function_metadata: &'b radix_mir_core::device::MirDeviceFunctionMetadataMap,
}
