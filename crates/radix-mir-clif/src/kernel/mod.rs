//! Cranelift lane kernels for the CPU device: a chunk executor compiled from
//! device-form MIR behind the frozen native boundary of `radix-device-cpu`.
//!
//! [`compile_lane_kernel`] lowers one admitted lane-grid kernel body (a
//! shape-folded `ValidatedMir` function) into a native entry (with checked
//! native-library bridges for bulk operations): it takes the chunk's
//! lane interval and packed launch arguments, runs the per-lane body with the
//! interpreter's exact semantics, writes only into each write target's private
//! scratch, and reports one [`abi`]-shaped status record. Publication,
//! commit order, cross-chunk overlap refusal and fault delivery stay in the
//! existing CPU runtime; this module only replaces the per-lane interpreter.
//!
//! WHY byte-identity is the contract: the interpreter computes narrow floats
//! as operands rounded to binary32, the operation in f64, and the result
//! rounded back (`radix-mir-interpreter` `float_binop`); integer arithmetic is
//! exact in i64 with floor division and divisor-sign remainder. The lowering
//! mirrors those laws statement for statement, so a compiled chunk and an
//! interpreted chunk produce identical bytes, including reduction fold order
//! once `FilumReduce` is admitted. Dense f32 products on macOS use Accelerate's
//! SIMD/parallel reduction instead of the scalar interpreter fold; they obey
//! the device contract's magnitude-scaled reduction tolerance, not bit equality.
//!
//! TARGET: this module serves the CPU device engine; GPU lane paths (KIR on
//! Metal and NVPTX) are separate backends with their own fault channels.

pub mod abi;
mod grouped;
mod lower;
pub(crate) mod matmul;

use radix_lexer::{Interner, Symbol};
use radix_mir::{MirFunctionId, MirLocalId, ValidatedMir};
use radix_types::TypeTable;

pub use abi::ChunkEntry;
pub(crate) use lower::{define_error, descriptor_flags, host_isa, libm_symbols};

/// Byte codec of one scalar tensor cell or inline scalar parameter, mirroring
/// the CPU device's `ElementKind` scalar members. Register-vector lanes use
/// the same packed scalar-cell layout and lower through literal `VectorLane`
/// projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellCodec {
    /// Boolean cell: one 0/1 byte at the start of a four-byte cell.
    Bool,
    /// Binary16 (`f16`) cell, widened exactly on load.
    F16,
    /// Bfloat16 cell, widened exactly on load.
    Bf16,
    /// Binary32 cell.
    F32,
    /// Binary64 cell.
    F64,
    /// Signed 8-bit cell.
    I8,
    /// Signed 32-bit cell.
    I32,
    /// Signed 64-bit cell.
    I64,
    /// Unsigned 8-bit cell.
    U8,
    /// Unsigned 32-bit cell.
    U32,
    /// Unsigned 64-bit cell.
    U64,
}

impl CellCodec {
    /// Cell width in bytes.
    #[must_use]
    pub const fn width(self) -> u32 {
        match self {
            Self::Bool | Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::U8 => 1,
        }
    }
}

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
    Genus {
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

/// Where one gather site keeps the bindings a gather-bounds fault names: the
/// ids vector and the table's leading-axis extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherSite {
    /// The launch binding of the gather's ids vector.
    pub ids: usize,
    /// The launch binding of the table's leading-axis (row) extent scalar.
    pub rows: usize,
    /// The cell codec of one id.
    pub id_codec: CellCodec,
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
    Genus { local: MirLocalId, binding: usize },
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
    /// `radix_mir::checked_sites` order.
    pub checked_slots: Vec<u32>,
}

/// A compiled lane-kernel chunk executor. Keep the value alive as long as the
/// entry pointer may be called: dropping it releases the executable mapping.
///
/// The image is frozen at construction (definitions are finalized before the
/// value is returned), so sharing the handle across threads is sound; the
/// owner must still outlive every call of [`LaneKernelJit::entry`].
pub struct LaneKernelJit {
    /// Finalized executable image owning the entry's code.
    #[expect(
        dead_code,
        reason = "keeps the executable mapping behind `entry` alive"
    )]
    image: SyncFrozenImage,
    /// The finalized chunk entry inside `image`.
    entry: ChunkEntry,
    /// The body's gather sites, in lowering order, so a gather-bounds fault can
    /// name the id and row extent.
    gather: Vec<GatherSite>,
}

/// The finalized JIT image, shareable across worker threads.
///
/// # Safety
///
/// `JITModule` is `Send` but not `Sync` because building it uses interior
/// mutability. Construction finalizes all definitions before the wrapper is
/// formed, and nothing touches the module again until drop; concurrent users
/// only call the plain function pointer in generated, immutable code. The
/// owner must drop the wrapper only after every entry call has returned.
struct SyncFrozenImage(
    #[expect(dead_code, reason = "dropped last, releasing the mapping")]
    Box<cranelift_jit::JITModule>,
);

unsafe impl Send for SyncFrozenImage {}
unsafe impl Sync for SyncFrozenImage {}

impl LaneKernelJit {
    /// Wrap a finalized module and the chunk entry inside it (the KIR printer's
    /// compiled stage).
    ///
    /// # Safety
    ///
    /// `entry` must point into `module`'s finalized code and have the
    /// [`ChunkEntry`] signature.
    pub(crate) unsafe fn from_finalized(
        module: cranelift_jit::JITModule,
        entry: ChunkEntry,
    ) -> Self {
        Self {
            image: SyncFrozenImage(Box::new(module)),
            entry,
            gather: Vec::new(),
        }
    }

    /// The body's gather sites, in lowering order.
    #[must_use]
    pub fn gather_sites(&self) -> &[GatherSite] {
        &self.gather
    }

    /// The compiled chunk entry. Calling it is subject to the native-boundary
    /// contract in `radix-device-cpu/src/native.rs`: live descriptor views for
    /// the whole call, writes only through scratch pointers.
    #[must_use]
    pub fn entry(&self) -> ChunkEntry {
        self.entry
    }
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
#[path = "matmul_test.rs"]
mod matmul_tests;

#[cfg(test)]
#[path = "collective_test.rs"]
mod collective_tests;
