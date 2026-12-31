//! Cranelift lane kernels for the CPU device: a chunk executor compiled from
//! device-form MIR behind the frozen native boundary of `radix-device-cpu`.
//!
//! [`compile_lane_kernel`] lowers one admitted lane-grid kernel body (a
//! shape-folded `ValidatedMir` function) into a native entry (with checked
//! native-library bridges for bulk operations): it takes the chunk's
//! lane interval and packed launch arguments, runs the per-lane body with
//! MIR's exact numeric semantics, writes only into each write target's private
//! scratch, and reports one [`abi`]-shaped status record. Publication,
//! commit order, cross-chunk overlap refusal and fault delivery stay in the
//! existing CPU runtime; this module only runs the per-lane body.
//!
//! WHY byte-identity is the contract: narrow floats are computed as operands
//! rounded to binary32, the operation in f64, and the result rounded back;
//! integer arithmetic is exact in i64 with floor division and divisor-sign
//! remainder. These are MIR's numeric laws, first defined by the retired MIR
//! interpreter. The lowering mirrors them statement for statement, so a
//! compiled chunk produces the bytes those laws define, including reduction
//! fold order once `FilumReduce` is admitted. Dense f32 products on macOS use
//! Accelerate's SIMD/parallel reduction instead of the scalar fold; they obey
//! the device contract's magnitude-scaled reduction tolerance, not bit equality.
//!
//! TARGET: this module serves the CPU device engine; GPU lane paths (KIR on
//! Metal and NVPTX) are separate backends with their own fault channels.

mod grouped;
mod lower;

use radix_lexer::{Interner, Symbol};
use radix_mir_core::{MirFunctionId, MirLocalId};
use radix_mir_validate::ValidatedMir;
use radix_types::TypeTable;

pub use radix_clif_shared::abi;
// `matmul` is re-exported for the macOS class printers; the Linux build sees it unused.
#[allow(unused_imports)]
pub(crate) use radix_clif_shared::matmul;
pub use radix_clif_shared::{
    CellCodec, ChunkEntry, GatherSite, LaneKernelJit, define_error, descriptor_flags, host_isa,
    jit_libcall_symbols, libm_symbols,
};
pub use radix_mir_clif_abi::{
    DeviceRoute, device_reachability_edges, device_reachable_from_entries, reachable_from,
    reachable_from_entries_with_device, reachable_from_with_device,
};

/// One scalar field of a by-value genus parameter.
#[derive(Clone, Copy, Debug)]
pub struct GenusField {
    /// The field's interned name, as a field projection names it.
    pub name: Symbol,
    /// Byte offset of the field in the packed record.
    pub offset: u32,
    /// Cell codec of the field's bytes.
    pub codec: CellCodec,
}

/// What one launch binding carries, in launch binding order.
#[derive(Clone, Debug)]
pub enum BindingFact {
    /// Inline scalar parameter bytes.
    Scalar {
        /// Cell codec of the inline bytes.
        codec: CellCodec,
    },
    /// Dense tensor buffer; `extent_args` names the binding index of each
    /// axis's little-endian u32 extent scalar, axis order.
    Tensor {
        /// Element cell codec.
        codec: CellCodec,
        /// Binding index of each axis extent scalar.
        extent_args: Vec<usize>,
    },
    /// Inline by-value genus bytes: each scalar field sits at its byte offset in the packed
    /// record, little-endian, like an inline scalar parameter's bytes.
    Class {
        /// The record's scalar fields in declaration order.
        fields: Vec<GenusField>,
    },
    /// The recoverable fault record binding (written by the runtime wrapper,
    /// never by compiled bodies).
    FaultRecord,
    /// The fresh output buffer of a whole-call kernel that returns its result:
    /// the body stores a returned scalar at element 0, and a grouped reduction
    /// writes its buckets here directly.
    Output {
        /// Element cell codec.
        codec: CellCodec,
    },
    /// A binding the compiled body does not touch (scratch, outputs).
    Opaque,
}

/// How one MIR parameter of the kernel body is fed, in parameter order.
#[derive(Clone, Debug)]
pub enum ParamSeed {
    /// Lane parameter seeded from the chunk's global X lane each iteration.
    Lane { local: MirLocalId },
    /// Lane builtin fixed at zero (global Y/Z); the grid is one-dimensional.
    LaneZero { local: MirLocalId },
    /// Scalar parameter loaded once per chunk from its binding.
    Scalar { local: MirLocalId, binding: usize },
    /// By-value genus parameter: its fields load once per chunk from the binding's bytes.
    Class { local: MirLocalId, binding: usize },
    /// Tensor parameter: its local is a place base resolved to a binding.
    Tensor { local: MirLocalId, binding: usize },
}

/// One lane-kernel compilation request: the body, its parameter wiring, and
/// the launch binding facts. All ids must belong to `validated`'s program.
pub struct LaneKernelRequest<'a> {
    /// Shape-folded program containing the kernel body and any facts.
    pub validated: &'a ValidatedMir<'a>,
    /// Coherent semantic types of the same program.
    pub types: &'a TypeTable,
    /// Interner resolving the program's symbols (recoverable site texts).
    pub interner: &'a Interner,
    /// The kernel body function.
    pub function: MirFunctionId,
    /// Parameter wiring in MIR parameter order.
    pub params: Vec<ParamSeed>,
    /// Launch binding facts in binding order.
    pub bindings: Vec<BindingFact>,
    /// `(word index, thrown text)` recoverable pairs in reflection order.
    pub recoverable: Vec<(u32, String)>,
    /// The fault-record word index of each checked run-time site, in
    /// `radix_mir_core::checked_sites` order.
    pub checked_slots: Vec<u32>,
}

/// Compile one lane-grid kernel into a native chunk executor.
///
/// Returns `Err(reason)` for any body shape this lowering does not admit; a
/// decline leaves the kernel without a compiled executor, which the run route
/// refuses (a decline is a routing fact, not a diagnostic).
///
/// # Errors
///
/// Returns an error when the function body uses an operation the native lane lowering does not
/// support or Cranelift rejects the generated module.
///
/// # Panics
///
/// Dependency panics (JIT finalization) are not caught; incoherent type or
/// function ids can panic in arena lookup, like the host JIT route.
pub fn compile_lane_kernel(request: &LaneKernelRequest<'_>) -> Result<LaneKernelJit, String> {
    lower::compile(request)
}

#[cfg(test)]
#[path = "lower_test.rs"]
mod lower_tests;

#[cfg(test)]
#[path = "entry_lower_test.rs"]
mod entry_lower_tests;

#[cfg(test)]
#[path = "matmul_test.rs"]
mod matmul_tests;

#[cfg(test)]
#[path = "collective_test.rs"]
mod collective_tests;

#[cfg(test)]
#[path = "word_bit_test.rs"]
mod word_bit_tests;
