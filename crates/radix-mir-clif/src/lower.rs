//! MIR-to-Cranelift instruction selection for host object and JIT emission.
//!
//! `emit.rs` normally supplies validated, capability-classified MIR, matching types/interner,
//! aggregate/closure facts and display tokens. `ProgramInput` carries no proof: coherent IDs,
//! acyclic aliases and legal value/call/CFG shapes are caller obligations. This layer maps mutable
//! slots to frontend SSA variables and defines entry-reachable functions, imports and literal data.
//! No entry means shims only; success proves neither linking nor execution.
//!
//! Unsupported shapes and reported Cranelift errors return `Decline` without module rollback.
//! Builder/arena misuse and dependency panics are not caught. Translation performs no diagnostic,
//! file or process I/O; generated runtime calls may allocate, print or terminate when executed.
//!
//! `abi.rs` owns runtime signatures/tags. This file keeps the module and function state and the
//! dispatchers (`run`, `statement`, `assign`, `value`, `terminator`); children in `lower/` extend
//! `FunctionLower` by concern: `frame`, `slots`, `operand`, `option`, `call` (including
//! `runtime_call`), `runtime`, `device`, `conversation`, `display`, `store`, `arith`, plus closures,
//! collections, conversions, decimal methods, list lifts, places and wide arithmetic.
//! `entry_shims.rs` wraps entries and `jit.rs` finishes objects/images. MIR arrives via
//! `radix-mir-lower`, `radix-mir` and `capability.rs`.

use crate::capability::DeviceRoute;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, FuncRef, InstBuilder, MemFlagsData, Signature, StackSlot,
    StackSlotData, StackSlotKind, TrapCode, Type as ClType, Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Interner;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId,
    MirBuiltinEdgePolicy, MirCallee, MirCaptureMode, MirClosureEnvironment,
    MirClosureEnvironmentId, MirCollectionOp, MirConstant, MirConversion, MirDeviceBlockOp,
    MirDiagnosticKind, MirEdgePolicy, MirFunction, MirFunctionId, MirIntrinsic, MirLiftOp,
    MirLocalId, MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp, MirParamMode,
    MirPlace, MirPlaceBase, MirProgram, MirProjection, MirProviderKind, MirRuntimeCall, MirSermoOp,
    MirShapeCheck, MirStatement, MirStatementKind, MirSwitchCase, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{
    BitsWidth, MirBinaryMathFunction, MirMathFunction, NumericWidth, Primitive, SemanticMutability,
    Type, TypeId, TypeTable,
};

use crate::abi::{self, AbiTy, RuntimeSymbol};
pub(crate) use stepped::{STEPPED_SHAPE_GAP, stepped_producer_refusal, stepped_walk_temps};
pub(crate) use wide::{PatternFacts, bit_pattern_admitted};

mod arith;
mod closure;
mod collections;
pub(crate) mod complex;
pub(crate) mod convert;
mod decimal_methods;
mod device;
mod display;
mod entry_shims;
mod frame;
mod jit;
pub(crate) use jit::jit_libcall_symbols;
mod call;
mod conversation;
mod lift;
pub(crate) mod matrix;
mod operand;
mod option;
mod place;
mod runtime;
mod slots;
mod stepped;
mod store;
mod wide;
/// Shared conversion classification implemented in `lower/convert.rs`.
pub(crate) use convert::{
    MemberTest, byte_element, bytes_tensor_conversion, bytes_u64_read,
    dynamic_collection_conversion, flat_tensor_conversion, is_byte_list, member_tests,
    numeric_conversion, numeric_tensor_retag, optional_numeric_conversion, sequence_conversion,
    tensor_array_conversion, tensor_bytes_conversion, tensor_float_conversion,
    tensor_identity_conversion, tensor_integer_conversion, tensor_integer_store,
    tensor_representation_conversion, tensor_store_kind_code, u64_to_trapping_int,
    wrapping_u64_to_u64,
};
/// Entry-surface selection implemented in `lower/jit.rs`.
pub(crate) use jit::EntryMode;
/// Host assembly and finalized-image APIs implemented in `lower/jit.rs`.
pub use jit::{JitProgram, lower_program, lower_program_jit, lower_program_jit_value};

/// First lowering/dependency refusal; partial output must be discarded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decline {
    /// Unsupported shape or Cranelift error text, not a stable diagnostic code.
    pub shape: String,
    /// Named not-yet construct as `clif_<construct>_not_yet`; `None` for an unnamed late
    /// failure, which the emitter reports under [`crate::capability::SLUG_CLIF_SUBSET`].
    pub slug: Option<&'static str>,
}

/// Build a named not-yet refusal from its construct name.
///
/// The literal construct keeps the slug `&'static str` while the shape stays owned display text.
#[allow(unused_macros)]
macro_rules! decline_not_yet {
    ($construct:literal, $shape:expr $(,)?) => {
        $crate::lower::Decline::not_yet_named(concat!("clif_", $construct, "_not_yet"), $shape)
    };
}
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use decline_not_yet;

impl Decline {
    /// Construct a refusal; do not emit diagnostics.
    pub(crate) fn new(shape: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
            slug: None,
        }
    }

    /// A valid feature this host has not implemented yet, carrying its
    /// `clif_<construct>_not_yet` slug so the emitter reports the construct rather than the
    /// unnamed subset category.
    #[allow(dead_code)]
    pub(crate) fn not_yet_named(slug: &'static str, shape: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
            slug: Some(slug),
        }
    }
}

/// Internal result channel; failures carry no partial artifact.
type Lowered<T> = Result<T, Decline>;

/// Keep dependency error text in the refusal channel.
fn cranelift_error<E: std::fmt::Display>(error: E) -> Decline {
    Decline::new(format!("cranelift: {error}"))
}

/// Aggregate/capture facts for one program and its arenas, copied/adjusted by `emit.rs`.
/// Not validated here; empty maps suffice only where emitted operations need no metadata.
#[derive(Debug, Clone, Default)]
pub struct StructMeta {
    /// Struct/variant field order by definition ID; empty means fieldless, as does absent variant
    /// order during construction.
    pub order: FxHashMap<radix_hir::DefId, Vec<radix_lexer::Symbol>>,
    /// Field types in the matching arena, including adjusted optionals; keys agree with `order`.
    pub fields: FxHashMap<radix_hir::DefId, FxHashMap<radix_lexer::Symbol, MirType>>,
    /// Declaration-ordered generic parameters for applied struct field substitution.
    pub type_params: FxHashMap<radix_hir::DefId, Vec<radix_lexer::Symbol>>,
    /// Declaration-ordered generic parameters for applied enum variant field substitution.
    pub enum_type_params: FxHashMap<radix_hir::DefId, Vec<radix_lexer::Symbol>>,
    /// Display names by definition ID; absent names use `def` plus the numeric ID.
    pub names: FxHashMap<radix_hir::DefId, String>,
    /// JSON field keys by definition ID, including name overrides; a struct with no entry (or a
    /// field with none) keys its fields by their declared names.
    pub json_keys: FxHashMap<radix_hir::DefId, FxHashMap<radix_lexer::Symbol, String>>,
    /// Variant IDs by enum, for shared-field position checks.
    pub enum_variants: FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    /// Optional types by function/zero-based parameter index. Absence retains the declared type;
    /// presence makes the parameter cross and live as that optional box.
    pub optional_params: FxHashMap<(MirFunctionId, usize), MirType>,
    /// MIR handler routes for which a native handler body was resolved.
    pub handler_targets: FxHashMap<String, MirFunctionId>,
    /// MIR handler routes to refuse when no native handler body was resolved.
    pub handler_routes: FxHashSet<String>,
    /// Capture layouts by program-local environment ID; required by closure operations.
    pub environments: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironment>,
}

/// Coherent low-level input, normally prepared by `emit.rs`; construction checks no invariants.
/// Functions/metadata must use these arenas. Invalid IDs can panic during lowering.
pub struct ProgramInput<'a> {
    /// Aggregate/capture side tables matching this program and its arenas.
    pub structs: &'a StructMeta,
    /// Well-formed MIR; function IDs are program-local, first blocks are function entries.
    pub program: &'a MirProgram,
    /// Semantic arena, possibly extended with optionals; aliases must terminate.
    pub types: &'a TypeTable,
    /// Interner for MIR/metadata symbols; foreign symbols can panic on lookup.
    pub interner: &'a Interner,
    /// Root with no explicit parameters; `None` emits shims without MIR bodies.
    pub entry: Option<MirFunctionId>,
    /// True/false/none/tuple display words, installed by the entry shim.
    pub tokens: [String; 4],
    /// The program's generated `--help` text, without a trailing newline. When present the
    /// process-mode entry shim asks the runtime to print it for a help request and returns
    /// status zero without running the entry. `None` leaves the entry unconditional.
    pub cli_help: Option<String>,
    /// Device-session route: dispatch targets lower to the bridge's device-call symbol
    /// and are never emitted as host functions. `None` lowers the program device-free;
    /// the embedder must then have installed the [`crate::abi::device`] symbols for any
    /// tensor value the capability walk admitted, which only a route admits.
    pub device: Option<&'a DeviceRoute>,
}

/// Physical carriers, not semantic types: integers may be wide between stores; handles are `i64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rep {
    /// `i64` storage; selected exact intermediates use `i128`.
    Int,
    /// `f64` carrier; narrow widths round via binary32.
    Float,
    /// Canonical `i8` zero/one.
    Bool,
    /// Zero-extended raw pattern in `i64`.
    Bits(BitsWidth),
    /// Arena-allocated multi-word (`w1`–`w32`) handle.
    Words,
    Pages,
    /// Arena-allocated complex value pair (`complex<T>`, `cf32`, `cf64`).
    Complex,
    /// Tagged list; whole-vector and whole-matrix stores copy this carrier.
    List,
    /// Record/environment handle.
    Record,
    /// Runtime map/ledger handle with tagged keys and values.
    Map,
    /// Map-backed set handle with unused values.
    Set,
    /// Zero for none, otherwise a tagged box; also dynamic/union storage.
    Opt,
    /// List `[code, environment]` built in `closure.rs`.
    Func,
    /// Tagged list used for heterogeneous tuples and integer intervals.
    Tuple,
    /// Pointer to byte-length header plus bytes (`abi::TEXT_HEADER`).
    Text,
    /// Single-letter text handle, quoted differently inside collections.
    Char,
    /// Compiled regex handle.
    Regex,
    /// Regex match-record handle.
    Match,
    /// Exact decimal handle with carrier and scale.
    Dec,
    /// Unbounded integer handle.
    Inf,
    /// Instant handle with nanosecond count and precision.
    Ins,
    /// Device-bridge tensor registry handle; nonzero `i64`, zero only before binding.
    /// Reachable only when the capability walk admitted tensor types through a device
    /// route, so object emission and bridge-less JIT images never carry one.
    Tensor,
    /// No physical value or ABI return.
    Unit,
}

impl Rep {
    /// ABI carrier, or `None` for unit; not semantic layout.
    fn cl_type(self) -> Option<ClType> {
        match self {
            Self::Float => Some(types::F64),
            Self::Bool => Some(types::I8),
            Self::Int
            | Self::Text
            | Self::Char
            | Self::Regex
            | Self::Match
            | Self::Dec
            | Self::Inf
            | Self::Ins
            | Self::Bits(_)
            | Self::Words
            | Self::Pages
            | Self::Complex
            | Self::List
            | Self::Record
            | Self::Opt
            | Self::Map
            | Self::Set
            | Self::Func
            | Self::Tuple
            | Self::Tensor => Some(types::I64),
            Self::Unit => None,
        }
    }
}

/// Strip one reference wrapper for function-value signatures.
fn param_value_type(table: &TypeTable, id: TypeId) -> TypeId {
    match table.get(id) {
        Type::Ref(_, inner) => *inner,
        _ => id,
    }
}

/// Follow aliases; valid IDs and acyclic aliases are required.
fn resolve(table: &TypeTable, mut id: TypeId) -> &Type {
    loop {
        match table.get(id) {
            Type::Alias(_, inner) => id = *inner,
            other => return other,
        }
    }
}

/// Identify the immutable byte-list reference requiring a distinct borrowed carrier.
/// This is intentionally not used for ABI selection until all carrier paths support it.
#[allow(dead_code)]
fn is_immutable_byte_list_ref(table: &TypeTable, id: TypeId) -> bool {
    let Type::Ref(SemanticMutability::Immutable, inner) = resolve(table, id) else {
        return false;
    };
    let Type::Array(element) = resolve(table, *inner) else {
        return false;
    };
    matches!(resolve(table, *element), Type::Bits(BitsWidth::B8))
}

/// Select the physical CLIF type for a valid non-native integer scalar.
///
/// Validation must precede `native_carrier_bits`: that helper also rounds invalid
/// bit counts and does not enforce the signed minimum or maximum.
fn non_native_scalar_carrier(width: NumericWidth) -> Option<ClType> {
    radix_mir::non_native_int_width(width)?;
    match width.native_carrier_bits()? {
        8 => Some(types::I8),
        16 => Some(types::I16),
        32 => Some(types::I32),
        64 => Some(types::I64),
        _ => None,
    }
}

/// Choose a carrier, refusing unsupported nested types; IDs must belong to `table`.
pub(crate) fn rep_of(table: &TypeTable, ty: MirType) -> Lowered<Rep> {
    match resolve(table, ty.semantic_id()) {
        Type::Primitive(Primitive::Numerus) => Ok(Rep::Int),
        Type::Primitive(Primitive::Fractus) => Ok(Rep::Float),
        Type::Primitive(Primitive::Littera) => Ok(Rep::Char),
        Type::Primitive(Primitive::Regex) => Ok(Rep::Regex),
        Type::Primitive(Primitive::Match) => Ok(Rep::Match),
        Type::Primitive(Primitive::Bivalens) => Ok(Rep::Bool),
        Type::Primitive(Primitive::Textus | Primitive::Ascii)
        | Type::BoundedTextus { .. }
        | Type::BoundedAscii { .. } => Ok(Rep::Text),
        Type::Bits(width) => Ok(Rep::Bits(*width)),
        Type::Words { .. } => Ok(Rep::Words),
        Type::Complex(_) => Ok(Rep::Complex),
        Type::Pages { .. } => Ok(Rep::Pages),
        Type::Struct(_) | Type::Enum(_) | Type::Interface(_) => Ok(Rep::Record),
        Type::Applied(base, _)
            if matches!(resolve(table, *base), Type::Struct(_) | Type::Enum(_)) =>
        {
            Ok(Rep::Record)
        }
        Type::Map(key, value) | Type::Ledger(key, value) => {
            rep_of(table, MirType::semantic(*key))?;
            rep_of(table, MirType::semantic(*value))?;
            Ok(Rep::Map)
        }
        Type::Set(element) => {
            rep_of(table, MirType::semantic(*element))?;
            Ok(Rep::Set)
        }
        Type::Tuple(elements) => {
            for element in elements {
                rep_of(table, MirType::semantic(*element))?;
            }
            Ok(Rep::Tuple)
        }
        Type::Record(fields) => {
            for field in fields.values() {
                rep_of(table, MirType::semantic(*field))?;
            }
            Ok(Rep::Record)
        }
        Type::Func(signature) => function_rep(table, signature),
        Type::Union(members) => union_rep(table, members),
        Type::Option(inner) => {
            if matches!(resolve(table, *inner), Type::Option(_)) {
                return Err(crate::lower::decline_not_yet!(
                    "nested_optional_value",
                    "nested optional value"
                ));
            }
            rep_of(table, MirType::semantic(*inner))?;
            Ok(Rep::Opt)
        }
        Type::Matrix(element, _)
        | Type::Vector(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Cursor(element)
        | Type::AsyncCursor(element, _)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => {
            rep_of(table, MirType::semantic(*element))?;
            Ok(Rep::List)
        }
        Type::Intervallum(element, _) => match resolve(table, *element) {
            Type::Primitive(Primitive::Numerus) => Ok(Rep::Tuple),
            _ => Err(crate::lower::decline_not_yet!(
                "interval_of_non_integers",
                "interval of non-integers"
            )),
        },
        Type::BoundedOcteti { .. } | Type::Primitive(Primitive::Octeti) => {
            convert::byte_element(table).ok_or_else(|| Decline::new("byte buffer element"))?;
            Ok(Rep::List)
        }
        // Only mutable handle kinds preserve aliasing without a separate reference carrier.
        Type::Ref(SemanticMutability::Mutable, inner) => {
            match rep_of(table, MirType::semantic(*inner))? {
                rep @ (Rep::List | Rep::Record | Rep::Map | Rep::Set) => Ok(rep),
                _ => Err(crate::lower::decline_not_yet!(
                    "reference_value",
                    "reference value"
                )),
            }
        }
        // Async calls complete eagerly; promises and read-only borrows carry their payload.
        Type::Promissum(inner) | Type::Ref(_, inner) => rep_of(table, MirType::semantic(*inner)),
        Type::Primitive(
            Primitive::Nihil | Primitive::Ignotum | Primitive::Json | Primitive::Valor,
        ) => Ok(Rep::Opt),
        Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Ok(Rep::Ins),
        Type::Primitive(Primitive::Vacuum | Primitive::Numquam) => Ok(Rep::Unit),
        // A witness-ended range stores its width; the run-time check is applied
        // at the store from the lo/hi operands the conversion carries.
        Type::WitnessRangedInt { width, .. } if width.integer_range().is_some() => Ok(Rep::Int),
        Type::WitnessRangedInt { .. } => Err(crate::lower::decline_not_yet!(
            "witness_ended_ranged_integer_store",
            "witness-ended ranged integer store"
        )),
        Type::RangedInt { width, lo, hi, .. }
            if width.integer_range().is_some()
                && i64::try_from(*lo).is_ok()
                && i64::try_from(*hi).is_ok()
                && hi
                    .checked_sub(*lo)
                    .and_then(|span| span.checked_add(1))
                    .and_then(|span| i64::try_from(span).ok())
                    .is_some() =>
        {
            Ok(Rep::Int)
        }
        Type::SizedNumeric(Primitive::Numerus, width) => match width {
            NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64 => Ok(Rep::Int),
            // A non-native width occupies the same whole-word `i64` scalar
            // carrier (`non_native_int_carrier`): the exact K-bit store
            // policy lives at the store sites, never in the carrier.
            NumericWidth::SignedBits(_) | NumericWidth::UnsignedBits(_)
                if non_native_scalar_carrier(*width).is_some() =>
            {
                Ok(Rep::Int)
            }
            NumericWidth::D64 => Ok(Rep::Dec),
            NumericWidth::Inf => Ok(Rep::Inf),
            // A packed element or scalar crosses as its widened integer carrier; the K-bit
            // range ruling lives at the tensor cell stores the bridge and the interpreter
            // both check, not in the carrier.
            width if radix_mir::non_native_int_width(*width).is_some() => Ok(Rep::Int),
            _ => Err(crate::lower::decline_not_yet!(
                "sized_integer_value",
                "sized integer value"
            )),
        },
        Type::ModularWord(NumericWidth::Inf) | Type::SaturatingWord(NumericWidth::Inf) => {
            Ok(Rep::Inf)
        }
        Type::ModularWord(width) | Type::SaturatingWord(width)
            if width.integer_range().is_some() =>
        {
            Ok(Rep::Int)
        }
        Type::SizedNumeric(Primitive::Fractus, width) if width.is_float() => Ok(Rep::Float),
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } if width.is_float() => {
            Ok(Rep::Float)
        }
        Type::SizedNumeric(Primitive::Fractus, _) => Err(crate::lower::decline_not_yet!(
            "narrow_float_value",
            "narrow float value"
        )),
        // A scalar tensor is a bridge registry handle; the element selects the storage
        // kind both the creation call and the bridge agree on (F16 and BF16 stay boxed). A vector element whose lanes
        // are one dense scalar is also a bridge handle: the storage keeps boxed vectors, as
        // the interpreter's construction does. Sparse tensors use the same scalar-cell
        // carrier as the runner; atomic values keep falling through.
        Type::Tensor(element, _)
            if tensor_kind_code(table, *element).is_some()
                || dense_vector_lanes(table, *element).is_some()
                || optional_tensor_kind_code(table, *element).is_some()
                || record_tensor_kind_code(table, *element).is_some()
                || packed_tensor_kind_code(table, *element).is_some() =>
        {
            Ok(Rep::Tensor)
        }
        Type::Sparsa(element, _) if tensor_kind_code(table, *element).is_some() => Ok(Rep::Tensor),
        _ => Err(crate::lower::decline_not_yet!(
            "non_scalar_value",
            "non-scalar value"
        )),
    }
}

/// Lane element kind code and lane count for a vector tensor element whose every lane is one
/// dense scalar, or `None` for any other element. The lane count must be a literal index
/// expression; a vector of vectors or a runtime width has no bridge carrier. The kind names the
/// lane scalar only — the tensor's storage keeps boxed vector values, so host element reads of
/// vector cells stay declined while creation and kernel binding work.
pub(crate) fn dense_vector_lanes(table: &TypeTable, element: TypeId) -> Option<(i64, u32)> {
    match table.get(element) {
        Type::Alias(_, inner) => dense_vector_lanes(table, *inner),
        Type::Vector(lane, width) => {
            let code = dense_kind_code(table, *lane)?;
            match table.get_index(*width) {
                radix_types::IndexExpr::Literal(count) => {
                    let lanes = u32::try_from(*count).ok()?;
                    Some((code, lanes))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Bridge storage code for a scalar tensor element. F16 and BF16 have no typed dense backing:
/// their already-rounded float cells stay boxed and the device codec supplies two-byte cells.
/// Text cells also stay boxed, preserving their owned strings across the bridge.
/// Keep this separate from `dense_kind_code`, particularly for byte decoding, where pretending
/// F16 or BF16 is F32 or F64 would silently consume the wrong number of bytes.
pub(crate) fn tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve(table, element) {
        Type::Primitive(Primitive::Textus) => Some(abi::device::TENSOR_KIND_TEXT),
        // Signed narrow cells are range-checked at MIR stores; keep the sign-extended
        // integer carrier so reductions can widen every term before accumulating.
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I8 | NumericWidth::I16) => {
            Some(abi::device::DENSE_KIND_I64)
        }
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U16) => {
            Some(abi::device::TENSOR_KIND_U16)
        }
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F16) => {
            Some(abi::device::TENSOR_KIND_F16)
        }
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::BF16) => {
            Some(abi::device::TENSOR_KIND_BF16)
        }
        _ => dense_kind_code(table, element),
    }
}

pub(crate) fn record_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    matches!(resolve(table, element), Type::Struct(_)).then_some(abi::device::TENSOR_KIND_RECORD)
}

/// Packed element-kind code for a bare non-native bit-packed integer tensor element
/// (`tensor<uK|iK, …>`), or `None` for any other element. The code carries the K-bit width
/// and signedness (`abi::device::packed_kind_code`) outside the sparse kind space, so the
/// wire stays collision-free without adding sparse members; host storage is the runner's
/// packed word backing, and the widened `i64` carrier crosses the bridge as a `TAG_INT` cell.
pub(crate) fn packed_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match table.get(element) {
        Type::Alias(_, inner) => packed_tensor_kind_code(table, *inner),
        Type::SizedNumeric(Primitive::Numerus, width) => {
            let (bits, signed) = radix_mir::non_native_int_width(*width)?;
            abi::device::packed_kind_code(bits, signed)
        }
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::FloatBits(format)) => {
            abi::device::packed_float_kind_code(
                format.sign_bits(),
                format.exp_bits(),
                format.mant_bits(),
            )
        }
        _ => None,
    }
}

/// Bridge storage code for an optional tensor element (`T ∪ none` whose inner carrier
/// is dense): boxed cells under the optional kind. An absent element crosses as the
/// none optional and a present one as its inner carrier, so cell-exchange sites that
/// cannot encode an optional keep refusing by name.
pub(crate) fn optional_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve(table, element) {
        Type::Option(inner) if dense_kind_code(table, *inner).is_some() => {
            Some(abi::device::TENSOR_KIND_OPT)
        }
        _ => None,
    }
}

/// Dense backing-kind code for a tensor element, or `None` when the element has no dense
/// carrier. Mirrors the runner's dense-kind derivation (aliases peel; booleans, floats by
/// width, and the integer widths with a dense cell participate; everything else does not)
/// over the wire codes documented in [`crate::abi::device`], with one deliberate
/// divergence: a `d64` element participates under the signed-64 kind, because a stored
/// decimal cell is its `i64` mantissa (the same identification the device transport
/// makes) and the element read/write sites apply the decimal store policy and rebuild
/// the decimal handle around the raw carrier.
pub(crate) fn dense_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    use crate::abi::device as device_abi;
    match table.get(element) {
        Type::Alias(_, inner) => dense_kind_code(table, *inner),
        Type::Primitive(Primitive::Bivalens) => Some(device_abi::DENSE_KIND_BOOL),
        Type::Primitive(Primitive::Fractus) => Some(device_abi::DENSE_KIND_F64),
        Type::Primitive(Primitive::Numerus) => Some(device_abi::DENSE_KIND_I64),
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => {
            Some(device_abi::DENSE_KIND_F32)
        }
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => {
            Some(device_abi::DENSE_KIND_F64)
        }
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I32) => {
            Some(device_abi::DENSE_KIND_I32)
        }
        // A stored `d64` cell is its `i64` mantissa: the same kind, with the
        // decimal store policy and handle rebuild living at the cell sites.
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64 | NumericWidth::D64) => {
            Some(device_abi::DENSE_KIND_I64)
        }
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U8)
        | Type::Bits(radix_types::BitsWidth::B8) => Some(device_abi::DENSE_KIND_U8),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32)
        | Type::Bits(radix_types::BitsWidth::B32) => Some(device_abi::DENSE_KIND_U32),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
        | Type::Bits(radix_types::BitsWidth::B64) => Some(device_abi::DENSE_KIND_U64),
        // A wrapping cell carries its own bits: the host value rep is already
        // the signed/unsigned integer carrier, so no conversion wraps the cell.
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => match width {
            NumericWidth::I32 => Some(device_abi::DENSE_KIND_I32),
            NumericWidth::I64 => Some(device_abi::DENSE_KIND_I64),
            NumericWidth::U8 => Some(device_abi::DENSE_KIND_U8),
            NumericWidth::U32 => Some(device_abi::DENSE_KIND_U32),
            NumericWidth::U64 => Some(device_abi::DENSE_KIND_U64),
            _ => None,
        },
        _ => None,
    }
}

/// Narrow declared floats round through binary32, not their `f64` carrier.
fn rounds_f32(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(table, ty.semantic_id()),
        Type::SizedNumeric(Primitive::Fractus, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
            if *width != NumericWidth::F64
    )
}

/// A scalar union lowers as its tagged box. `T ∪ nihil` lowers exactly like `Option(T)`: the
/// none member is the box's null, with the optional's nested-optional refusal and payload
/// rules. Every other none/dynamic/optional/bits/nested-union member mix is refused.
fn union_rep(table: &TypeTable, members: &[TypeId]) -> Lowered<Rep> {
    let others: Vec<TypeId> = members
        .iter()
        .copied()
        .filter(|member| !matches!(resolve(table, *member), Type::Primitive(Primitive::Nihil)))
        .collect();
    if others.len() == 1 && members.len() == 2 {
        let member = others[0];
        if matches!(resolve(table, member), Type::Option(_)) {
            return Err(crate::lower::decline_not_yet!(
                "nested_optional_value",
                "nested optional value"
            ));
        }
        rep_of(table, MirType::semantic(member))?;
        return Ok(Rep::Opt);
    }
    for member in members {
        if matches!(
            resolve(table, *member),
            Type::Primitive(
                Primitive::Nihil | Primitive::Ignotum | Primitive::Json | Primitive::Valor
            ) | Type::Option(_)
                | Type::Bits(_)
                | Type::Union(_)
        ) {
            return Err(crate::lower::decline_not_yet!(
                "union_member",
                "union member"
            ));
        }
        rep_of(table, MirType::semantic(*member))?;
    }
    Ok(Rep::Opt)
}

/// Refuse generic/async/generator signatures or unsupported components.
fn function_rep(table: &TypeTable, signature: &radix_types::FuncSig) -> Lowered<Rep> {
    if !signature.type_params.is_empty() || signature.is_async || signature.is_generator {
        return Err(crate::lower::decline_not_yet!(
            "function_value",
            "function value"
        ));
    }
    for param in &signature.params {
        rep_of(table, MirType::semantic(param_value_type(table, param.ty)))?;
    }
    rep_of(table, MirType::semantic(signature.ret))?;
    if let Some(err) = signature.err {
        rep_of(table, MirType::semantic(err))?;
    }
    Ok(Rep::Func)
}

/// A failable call's code target and optional closure environment.
enum TryTarget {
    /// MIR target; `None` environment means an ordinary function.
    Direct(MirFunctionId, Option<Value>),
    /// Code pointer and environment extracted from a function-value object.
    Indirect(Value, Value),
}

/// Target, argument/result/error carriers, indirect signature and address flags.
type TryCallInfo = (TryTarget, Vec<Rep>, Rep, Rep, Option<Signature>, Vec<bool>);

/// Module caches/worklists declare recursive callees once before defining bodies.
struct ModuleState<'a> {
    module: &'a mut (dyn Module + 'static),
    input: &'a ProgramInput<'a>,
    pointer: ClType,
    /// MIR-to-module IDs for declarations already queued or defined.
    functions: FxHashMap<MirFunctionId, FuncId>,
    pending: Vec<MirFunctionId>,
    /// ABI imports interned by static symbol name.
    runtime: FxHashMap<&'static str, FuncId>,
    /// Raw bytes, without text headers.
    strings: FxHashMap<Vec<u8>, DataId>,
    /// Headered texts, separate from raw bytes.
    texts: FxHashMap<Vec<u8>, DataId>,
    shims: FxHashMap<MirFunctionId, FuncId>,
    pending_shims: Vec<MirFunctionId>,
    /// Producer trampolines of generators walked lazily, by generator (see `stepped.rs`).
    producer_bodies: FxHashMap<MirFunctionId, FuncId>,
    pending_producers: Vec<MirFunctionId>,
    /// Functions deliberately exposed as runtime-callable entry points (entry shims, not the
    /// code pointers stored inside Faber function-value objects).
    runtime_addresses: FxHashSet<FuncId>,
    sermo_handles: FxHashSet<TypeId>,
    /// Which functions pass an exact `u64` across a call as its pattern.
    patterns: PatternFacts,
}

/// Define entry-reachable bodies/value shims, then entry wrappers; return the incipit ID. Requires
/// coherent `ProgramInput` and available module symbols. No entry means shims only.
///
/// # Errors
///
/// Returns `Decline` on unsupported shapes, missing/parameterized entry, Cranelift errors or
/// a multi-return ABI crossing a runtime boundary. No rollback or repeated validation.
///
/// # Panics
///
/// Invalid arena IDs or builder invariants can panic; dependency panics are not caught.
pub(super) fn lower_module(
    module: &mut (dyn Module + 'static),
    input: &ProgramInput<'_>,
    mode: EntryMode,
) -> Result<FuncId, Decline> {
    let pointer = module.isa().pointer_type();
    let mut state = ModuleState {
        module,
        input,
        pointer,
        functions: FxHashMap::default(),
        pending: Vec::new(),
        runtime: FxHashMap::default(),
        strings: FxHashMap::default(),
        texts: FxHashMap::default(),
        shims: FxHashMap::default(),
        pending_shims: Vec::new(),
        producer_bodies: FxHashMap::default(),
        pending_producers: Vec::new(),
        runtime_addresses: FxHashSet::default(),
        sermo_handles: conversation::sermo_handle_types(input.program),
        patterns: PatternFacts::of_program(input.types, input.program),
    };

    let entry = match input.entry {
        Some(id) => {
            let entry_function = input
                .program
                .functions
                .iter()
                .find(|function| function.id == id)
                .ok_or_else(|| Decline::new("missing entry function"))?;
            if !entry_function.params.is_empty() {
                return Err(crate::lower::decline_not_yet!(
                    "entry_with_parameters",
                    "entry with parameters"
                ));
            }
            Some(state.function_id(id)?)
        }
        None => None,
    };
    loop {
        if let Some(id) = state.pending.pop() {
            let function = input
                .program
                .functions
                .iter()
                .find(|function| function.id == id)
                .ok_or_else(|| Decline::new("unknown callee"))?;
            lower_function(&mut state, function)?;
        } else if let Some(id) = state.pending_shims.pop() {
            closure::define_value_shim(&mut state, id)?;
        } else if let Some(id) = state.pending_producers.pop() {
            stepped::define_producer_body(&mut state, id)?;
        } else {
            break;
        }
    }
    let incipit = entry_shims::define_entry_shims(&mut state, entry, mode)?;
    check_runtime_boundary(state.module, &state.runtime_addresses)?;
    Ok(incipit)
}

fn check_runtime_boundary(
    module: &dyn Module,
    runtime_addresses: &FxHashSet<FuncId>,
) -> Result<(), Decline> {
    // Imported and exported functions cross a runtime ABI that does not support multiple returns.
    // Local functions are unrestricted unless deliberately exposed as runtime-callable entry
    // points; merely storing their code pointer inside an opaque Faber function value does not
    // make the runtime invoke them.
    for (id, declaration) in module.declarations().get_functions() {
        let crosses_runtime =
            declaration.linkage != Linkage::Local || runtime_addresses.contains(&id);
        if crosses_runtime && declaration.signature.returns.len() > 1 {
            return Err(crate::lower::decline_not_yet!(
                "runtime_boundary_multi_return",
                format!(
                    "runtime boundary multi-return {}",
                    declaration.linkage_name(id)
                )
            ));
        }
    }
    Ok(())
}

/// Mask or sign-extension recipe for modular representatives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reduction {
    /// Keep low unsigned bits.
    Mask(i64),
    /// Sign-extend the declared signed bit width.
    Sign(u32),
    /// The full 64-bit unsigned pattern: no bits to drop, but division, remainder and right
    /// shifts read it unsigned.
    Pattern64,
}

/// Integer policy applied at a typed store, separately from expression arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorePolicy {
    /// Reject values outside the declared range.
    Trapping,
    /// Reduce modulo the declared width.
    Wrapping,
    /// Clamp to the declared range.
    Saturating,
}

/// Disjoint local/temp identities within one MIR function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    /// Declared MIR local.
    Local(MirLocalId),
    /// Declared or lowering-synthesized MIR temporary.
    Temp(MirTempId),
}

/// Whether a scalar return needs the runner's binary32 store rounding.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReturnRounding {
    Preserve,
    F32,
}

/// Function body mode selected by the MIR signature.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FunctionKind {
    Ordinary,
    Generator,
}

/// Open-data versus other alternate-exit semantics.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ErrorChannel {
    OpenData,
    Other,
}

/// Per-function SSA and semantic/physical slots. Value IDs require definition-before-use;
/// unit has no CLIF value.
struct FunctionLower<'f, 'a> {
    builder: FunctionBuilder<'f>,
    state: &'f mut ModuleState<'a>,
    /// MIR block IDs mapped before any edges are translated.
    blocks: FxHashMap<MirBlockId, Block>,
    /// Physical frontend variables; cells/environments may override semantic carriers.
    slots: FxHashMap<Slot, (Variable, Rep)>,
    /// Indices of variables declared for unit slots; they carry no value and are never defined.
    unit_variables: handroll::FxHashSet<u32>,
    /// Semantic slot types for projection and conversion decisions.
    slot_tys: FxHashMap<Slot, MirType>,
    ret_rep: Rep,
    return_rounding: ReturnRounding,
    /// Alternate-exit carrier; `None` means an infallible function.
    error_rep: Option<Rep>,
    /// Whether the alternate exit is `ignotum`, the open-data channel that carries failure text.
    error_channel: Option<ErrorChannel>,
    /// Computed value IDs, recorded before destination-store fitting; unit uses `None`.
    values: FxHashMap<MirValueId, (Option<Value>, Rep)>,
    /// Semantic types of defined MIR value IDs.
    value_tys: FxHashMap<MirValueId, MirType>,
    refs: FxHashMap<&'static str, FuncRef>,
    function_refs: FxHashMap<MirFunctionId, FuncRef>,
    /// Hidden first argument; `None` only before entry binding, never a null-arena default.
    arena: Option<Value>,
    /// A generator's sink: the eager collector list, or 0 when it runs as a producer.
    collector: Option<Value>,
    function_kind: FunctionKind,
    /// Consumer state of the stepped cursor walks this function lowers lazily.
    stepped: FxHashMap<MirTempId, stepped::SteppedCursor>,
    /// Static conversation route → handler function IDs known to this function.
    sermo_handlers: FxHashMap<Slot, MirFunctionId>,
    /// Slots holding a `valor` box whose static source type is a byte list. The
    /// boxed list keeps its cells but not its element type, so the sermo runtime
    /// needs this fact carried from the conversion that built the box.
    byte_list_valors: handroll::FxHashSet<Slot>,
    /// Slots physically holding shared-cell lists rather than their semantic content.
    cells: handroll::FxHashSet<Slot>,
    /// Next scratch temp ID, maintained above declared temps by `closure.rs`.
    scratch_floor: u32,
    pointer_params: Vec<(Slot, Variable)>,
    wide_slots: handroll::FxHashSet<Slot>,
    /// Slots whose exact arithmetic is observed only by a fixed-width wrapping store.
    wrapping_temps: FxHashMap<MirTempId, NumericWidth>,
    /// Whether this function's `b64 ↦ u64` conversions keep an exact flow (see
    /// `wide::bit_pattern_flow`); false declines them.
    bit_pattern_ok: bool,
    /// The exact-value slots of that plan: the only values this function hands out as a pattern.
    pattern_slots: handroll::FxHashSet<Slot>,
    /// Parameters that take an exact `u64` as its pattern and are zero-extended at each read.
    pattern_params: handroll::FxHashSet<MirLocalId>,
    /// Mutable-reference `u64` parameters cannot use a widened local carrier.
    mutable_u64_params: handroll::FxHashSet<MirLocalId>,
    /// Optional-parameter locals (a bare `optional` slot some call passes none), by their
    /// declared plain type. The slot holds an optional box; an ordinary read unwraps it.
    optional_param_locals: FxHashMap<MirLocalId, MirType>,
    /// While set, an optional-parameter read hands over the box itself (option operations).
    raw_optional_read: bool,
    /// Whether this function returns an exact `u64` as its pattern.
    pattern_return: bool,
    /// Unsigned constants beyond `i64`; invalid direct parameter writebacks still refuse.
    huge: handroll::FxHashSet<Value>,
    narrow: handroll::FxHashSet<Value>,
    /// Recovery-temp to detached-root map; conversion failure adds the missing CFG edge.
    recovery_regions: handroll::FxHashMap<MirTempId, MirBlockId>,
    /// Tensor-typed slots in declaration order. A bridged tensor is freed once no frame names it,
    /// so these are the roots the function publishes (see [`TensorRoots`]).
    tensor_slots: Vec<Slot>,
    /// Tensor-bearing tuple slots, including nested list payloads, published as tagged roots.
    tuple_slots: Vec<Variable>,
    /// The root frame of a function that holds tensors or tuple aggregates; `None` otherwise.
    roots: Option<TensorRoots>,
    /// Tensor values computed so far in the current block. A value is block-local and may be the
    /// only name of a tensor between its definition and its store, so it is published as well.
    block_tensors: Vec<Value>,
    /// Error text returned by the latest shape obligation; consumed by an adjacent `TryCall`.
    pending_shape_error: Option<Value>,
    /// Handled-block routing state of a function that opens an omnia device block.
    device_blocks: Option<device::DeviceBlocks>,
}

/// The shadow-stack frame through which generated code publishes the tensors it holds and the
/// tuple aggregates that may contain them.
///
/// A bridged tensor is a registry handle in a variable, which the collector cannot see. A tuple
/// variable is a runtime list whose tensor cells are likewise invisible unless its list pointer is
/// published with the aggregate tag. Functions with either kind of slot open a frame and
/// update tuple roots on assignment and publish tensor roots before collecting calls. The
/// prologue is emitted last because the frame size is known only once the body has been lowered.
struct TensorRoots {
    /// The frame address, defined by the prologue.
    base: Variable,
    /// Base of the assignment-updated tuple region, after the transient tensor words.
    tuples: Variable,
    /// Tuple arguments bound in the entry block, published once by the prologue.
    tuple_params: Vec<(usize, Value)>,
    /// The block that opens the frame and enters the body.
    prologue: Block,
    /// The body's first block.
    body: Block,
    /// The most words any publication needed.
    words: usize,
}

/// Seal all synthetic edges before defining the declared body.
fn lower_function(state: &mut ModuleState<'_>, function: &MirFunction) -> Lowered<()> {
    let signature = state.signature_for(function)?;
    let func_id = *state
        .functions
        .get(&function.id)
        .ok_or_else(|| Decline::new("function not declared"))?;
    let ret_rep = rep_of(state.input.types, function.return_ty)?;
    let return_rounding =
        if ret_rep == Rep::Float && rounds_f32(state.input.types, function.return_ty) {
            ReturnRounding::F32
        } else {
            ReturnRounding::Preserve
        };
    let error_rep = function
        .error_ty
        .map(|error_ty| rep_of(state.input.types, error_ty))
        .transpose()?;
    let error_channel = function.error_ty.map(|error_ty| {
        if matches!(
            resolve(state.input.types, error_ty.semantic_id()),
            Type::Primitive(Primitive::Ignotum)
        ) {
            ErrorChannel::OpenData
        } else {
            ErrorChannel::Other
        }
    });
    let wrapping_temps = radix_mir::wrapping_store_regions(function, state.input.types)
        .into_iter()
        .flat_map(|region| {
            region
                .temps
                .into_iter()
                .map(move |temp| (temp, region.width))
        })
        .collect();
    let mut context = state.module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let mut lower = FunctionLower {
            builder,
            state,
            blocks: FxHashMap::default(),
            slots: FxHashMap::default(),
            unit_variables: handroll::FxHashSet::default(),
            slot_tys: FxHashMap::default(),
            ret_rep,
            return_rounding,
            error_rep,
            error_channel,
            values: FxHashMap::default(),
            value_tys: FxHashMap::default(),
            refs: FxHashMap::default(),
            function_refs: FxHashMap::default(),
            sermo_handlers: FxHashMap::default(),
            byte_list_valors: handroll::FxHashSet::default(),
            collector: None,
            stepped: FxHashMap::default(),
            function_kind: if function.is_generator {
                FunctionKind::Generator
            } else {
                FunctionKind::Ordinary
            },
            cells: handroll::FxHashSet::default(),
            scratch_floor: 0,
            pointer_params: Vec::new(),
            wide_slots: handroll::FxHashSet::default(),
            wrapping_temps,
            bit_pattern_ok: false,
            pattern_slots: handroll::FxHashSet::default(),
            pattern_params: handroll::FxHashSet::default(),
            mutable_u64_params: handroll::FxHashSet::default(),
            optional_param_locals: FxHashMap::default(),
            raw_optional_read: false,
            pattern_return: false,
            narrow: handroll::FxHashSet::default(),
            huge: handroll::FxHashSet::default(),
            arena: None,
            recovery_regions: handroll::FxHashMap::default(),
            tensor_slots: Vec::new(),
            tuple_slots: Vec::new(),
            roots: None,
            block_tensors: Vec::new(),
            pending_shape_error: None,
            device_blocks: None,
        };
        lower.run(function)?;
        lower.builder.seal_all_blocks();
        let config = lower.state.module.isa().frontend_config();
        lower.builder.finalize(config);
    }
    #[cfg(test)]
    lower_test::capture_ir(&context.func);
    state
        .module
        .define_function(func_id, &mut context)
        .map_err(|error| Decline::new(format!("cranelift: {error:?}")))
}

impl FunctionLower<'_, '_> {
    /// Map all blocks, bind slots, then translate live blocks in MIR order.
    fn run(&mut self, function: &MirFunction) -> Lowered<()> {
        for block in &function.blocks {
            let created = self.builder.create_block();
            self.blocks.insert(block.id, created);
        }
        let entry = *self
            .blocks
            .get(
                &function
                    .blocks
                    .first()
                    .ok_or_else(|| Decline::new("empty function"))?
                    .id,
            )
            .ok_or_else(|| Decline::new("missing entry block"))?;
        self.builder.append_block_params_for_function_params(entry);
        self.builder.switch_to_block(entry);
        self.arena = Some(self.builder.block_params(entry)[0]);
        self.call_runtime(&abi::CALL_ENTER, &[])?;
        self.begin_device_blocks(function)?;

        let environment = self.state.closure_environment(function.id);
        self.declare_function_slots(function, environment.as_ref())?;
        self.declare_stepped_cursors(function)?;
        self.bind_function_params(function, entry, environment.as_ref())?;
        self.begin_tensor_roots(function, entry);

        let reachable = self.reachable_blocks(function);
        for (position, block) in function.blocks.iter().enumerate() {
            let created = self.blocks[&block.id];
            // With a root frame the entry block only declares and binds, then jumps to the
            // prologue; the first MIR block's statements start in the body block.
            if position != 0 || self.roots.is_some() {
                self.builder.switch_to_block(created);
            }
            self.block_tensors.clear();
            self.pending_shape_error = None;
            if !reachable.contains(&block.id) {
                self.builder.ins().trap(TrapCode::unwrap_user(1));
                continue;
            }
            for (index, statement) in block.statements.iter().enumerate() {
                // MIR inserts result temps even for fill statements. Use the same exhaustive
                // result-use query as the interpreter before choosing mutation versus copy.
                if radix_mir::result_use::tensor_fill_result_is_dropped(
                    statement, function, block.id, index,
                ) {
                    let mut dropped = statement.clone();
                    if let MirStatementKind::RuntimeCall { destination, .. } = &mut dropped.kind {
                        *destination = None;
                    }
                    self.statement(&dropped)?;
                } else {
                    self.statement(statement)?;
                }
            }
            self.terminator(&block.terminator)?;
        }
        self.finish_tensor_roots()
    }

    /// Record before fitting storage; copy register aggregates, unbox proven union reads.
    fn assign(&mut self, place: &MirPlace, value: &MirValue) -> Lowered<()> {
        let target_ty = self.place_type(place)?;
        let target_rep = rep_of(self.state.input.types, target_ty)?;
        // Typed zero matrix initializers arrive as a retyped nested list operand,
        // not an explicit conversion. Normalize that boundary before storing its carrier.
        if place.projections.is_empty()
            && matches!(
                resolve(self.state.input.types, target_ty.semantic_id()),
                Type::Matrix(..)
            )
            && let MirValueKind::Operand(argument) = &value.kind
            && let Ok(source_ty) = self.operand_type(argument)
            && matrix::matrix_conversion(
                self.state.input.types,
                source_ty.semantic_id(),
                target_ty.semantic_id(),
            )
        {
            let conversion = MirConversion {
                store: None,
                flavor: radix_mir::MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            };
            self.matrix_convert(place, &conversion, argument)?;
            let (variable, rep) = self.place_slot(place)?;
            let computed = self.builder.use_var(variable);
            self.values.insert(value.id, (Some(computed), rep));
            self.value_tys.insert(value.id, value.ty);
            return Ok(());
        }
        let wrapping_reduction = match place.base {
            MirPlaceBase::Temp(id) => self.wrapping_temps.get(&id).copied(),
            MirPlaceBase::Local(_) => None,
        };
        let (computed, rep) = match (&value.kind, target_rep) {
            (MirValueKind::Operand(MirOperand::Constant(constant)), Rep::Bits(width)) => {
                (Some(self.bits_constant(constant)?), Rep::Bits(width))
            }
            _ => self.value(value, wrapping_reduction)?,
        };
        self.values.insert(value.id, (computed, rep));
        self.value_tys.insert(value.id, value.ty);
        if rep == Rep::Tensor
            && let Some(handle) = computed
        {
            self.block_tensors.push(handle);
        }
        let computed = match computed {
            Some(computed) if rep == Rep::Int && target_rep != Rep::Inf => {
                let wide = place.projections.is_empty()
                    && self.wide_slots.contains(&Self::base_slot(place));
                let target_type = self.place_type(place)?;
                let pattern = !wide
                    && self.is_wide(computed)
                    && matches!(
                        resolve(self.state.input.types, target_type.semantic_id()),
                        Type::ModularWord(NumericWidth::U64)
                    );
                let saturating_u64 = !wide
                    && self.is_wide(computed)
                    && matches!(
                        resolve(self.state.input.types, target_type.semantic_id()),
                        Type::SaturatingWord(NumericWidth::U64)
                    );
                let unsigned_u64 = !wide
                    && self.is_wide(computed)
                    && matches!(
                        resolve(self.state.input.types, target_type.semantic_id()),
                        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
                    );
                let mutable_u64_parameter = unsigned_u64
                    && matches!(
                        &place.base,
                        MirPlaceBase::Local(id) if self.mutable_u64_params.contains(id)
                    );
                if pattern {
                    Some(self.builder.ins().ireduce(types::I64, computed))
                } else if mutable_u64_parameter {
                    Some(self.fit_int(computed, wide)?)
                } else if saturating_u64 {
                    let low = self.wide_const(0);
                    let high = self.wide_const(i128::from(u64::MAX));
                    let clamped = self.clamp_signed(computed, low, high);
                    Some(self.builder.ins().ireduce(types::I64, clamped))
                } else if unsigned_u64 {
                    let low = self.wide_const(0);
                    let high = self.wide_const(i128::from(u64::MAX));
                    let below = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, computed, low);
                    let above = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, computed, high);
                    let outside = self.builder.ins().bor(below, above);
                    self.trap_if(outside, trap_text::NUMERUS_OVERFLOW)?;
                    Some(self.builder.ins().ireduce(types::I64, computed))
                } else {
                    Some(self.fit_int(computed, wide)?)
                }
            }
            other => other,
        };
        // A register-class vector or matrix is stored by copy into any place of its type
        // (a local, a list element, a genus field), so two slots never share lanes.
        let computed = if matches!(
            resolve(
                self.state.input.types,
                self.place_type(place)?.semantic_id()
            ),
            Type::Vector(..) | Type::Matrix(..)
        ) {
            let Some(value) = computed else {
                return Err(Decline::new("unit vector assignment"));
            };
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
            self.call_runtime(&abi::DUPLICATE, &[tag, value])?
        } else {
            computed
        };
        if !place.projections.is_empty() {
            let Some(computed) = computed else {
                return Err(Decline::new("unit element store"));
            };
            let computed = self.coerce(computed, rep, target_rep)?;
            return self.write_projected(place, computed, target_rep);
        }
        let (variable, slot_rep) = self.place_slot(place)?;
        if let Some(computed) = computed {
            let computed = if rep == Rep::Opt && slot_rep != Rep::Opt && self.reads_union(value) {
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[computed])?
                    .ok_or_else(|| Decline::new("narrowing result"))?;
                self.element_value(bits, slot_rep)
            } else if let (Rep::Bits(width), Rep::Int) = (rep, slot_rep) {
                let source_ty = match &value.kind {
                    MirValueKind::Operand(operand) => self.operand_type(operand)?,
                    _ => value.ty,
                };
                let target_ty = self.place_type(place)?;
                if numeric_conversion(
                    self.state.input.types,
                    source_ty.semantic_id(),
                    target_ty.semantic_id(),
                )
                .is_some()
                {
                    let signed = matches!(
                        resolve(self.state.input.types, target_ty.semantic_id()),
                        Type::SizedNumeric(
                            Primitive::Numerus,
                            NumericWidth::I8
                                | NumericWidth::I16
                                | NumericWidth::I32
                                | NumericWidth::I64
                        )
                    );
                    self.extend_pattern(computed, width, signed)
                } else {
                    self.coerce(computed, rep, slot_rep)?
                }
            } else {
                self.coerce(computed, rep, slot_rep)?
            };
            self.define_slot(variable, computed);
        }
        Ok(())
    }

    /// Projected call results use scratch slots; unsupported aggregates decline.
    fn statement(&mut self, statement: &MirStatement) -> Lowered<()> {
        // A shape obligation is recoverable only when it immediately guards a failable call.
        // Any intervening statement preserves the interpreter's fatal-check behavior.
        if self.pending_shape_error.is_some() {
            self.trap_pending_shape_error()?;
        }
        match &statement.kind {
            MirStatementKind::Assign { place, value } => self.assign(place, value),
            MirStatementKind::Call {
                destination: Some(destination),
                ..
            }
            | MirStatementKind::RuntimeCall {
                destination: Some(destination),
                ..
            } if !destination.projections.is_empty() => {
                self.statement_into_projection(statement, destination)
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => self.call(destination.as_ref(), callee, args),
            MirStatementKind::RuntimeCall { destination, call } => {
                self.runtime_call(destination.as_ref(), call)
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => match aggregate.kind {
                MirAggregateKind::Array | MirAggregateKind::Vector | MirAggregateKind::Matrix => {
                    self.construct_array(destination, aggregate)
                }
                MirAggregateKind::Map | MirAggregateKind::Set => {
                    self.construct_map(destination, aggregate)
                }
                MirAggregateKind::Struct(_)
                | MirAggregateKind::EnumVariant(_)
                | MirAggregateKind::Record => self.construct_struct(destination, aggregate),
                MirAggregateKind::Tuple => self.construct_tuple(destination, aggregate),
                MirAggregateKind::Interval { .. } => {
                    self.construct_interval(destination, aggregate)
                }
                MirAggregateKind::SharedCell => self.construct_cell(destination, aggregate),
                MirAggregateKind::ClosureEnvironment(id) => {
                    self.construct_environment(destination, id, aggregate)
                }
                MirAggregateKind::Tensor => self.construct_empty_tensor(destination, aggregate),
                MirAggregateKind::SparseTensor => {
                    self.construct_sparse_tensor(destination, aggregate)
                }
                MirAggregateKind::Words => self.construct_words(destination, aggregate),
                MirAggregateKind::Pages => self.construct_pages(destination, aggregate),
                MirAggregateKind::Complex => self.construct_complex(destination, aggregate),
            },
        }
    }

    fn construct_pages(&mut self, destination: &MirPlace, aggregate: &MirAggregate) -> Lowered<()> {
        let Type::Pages { count } = resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(Decline::new("pages aggregate type"));
        };
        let radix_types::IndexExpr::Literal(n) = self.state.input.types.get_index(*count) else {
            return Err(Decline::new("pages aggregate non-literal count"));
        };
        let count_val = self.builder.ins().iconst(types::I64, *n as i64);
        let value = self
            .call_runtime(&abi::PAGES_ZERO, &[count_val])?
            .ok_or_else(|| Decline::new("pages zero result"))?;
        let (variable, _) = self.place_slot(destination)?;
        self.builder.def_var(variable, value);
        Ok(())
    }

    fn construct_complex(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let format = self
            .state
            .input
            .types
            .complex_float_format(aggregate.ty.semantic_id())
            .unwrap_or(radix_types::FloatFormat::F64);
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("complex aggregate fields"));
        };
        let [
            MirAggregateItem::Operand(re_op),
            MirAggregateItem::Operand(im_op),
        ] = items.as_slice()
        else {
            return Err(Decline::new("complex aggregate arity"));
        };
        let re = self.float_operand(re_op)?;
        let im = self.float_operand(im_op)?;
        let fmt = self
            .builder
            .ins()
            .iconst(types::I32, Self::pack_float_format(format));
        let value = self
            .call_runtime(&abi::COMPLEX_NEW, &[re, im, fmt])?
            .ok_or_else(|| Decline::new("complex new result"))?;
        let (variable, _) = self.place_slot(destination)?;
        self.builder.def_var(variable, value);
        Ok(())
    }

    fn construct_words(&mut self, destination: &MirPlace, aggregate: &MirAggregate) -> Lowered<()> {
        let Type::Words { count } = resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(Decline::new("words aggregate type"));
        };
        let radix_types::IndexExpr::Literal(n) = self.state.input.types.get_index(*count) else {
            return Err(Decline::new("words aggregate non-literal count"));
        };
        let count_val = self.builder.ins().iconst(types::I64, *n as i64);
        let value = self
            .call_runtime(&abi::WORDS_ZERO, &[count_val])?
            .ok_or_else(|| Decline::new("words zero result"))?;
        let (variable, _) = self.place_slot(destination)?;
        self.builder.def_var(variable, value);
        Ok(())
    }

    /// Select computation and round typed floats; unit has no value, tensor extents decline.
    fn value(
        &mut self,
        value: &MirValue,
        wrapping_reduction: Option<NumericWidth>,
    ) -> Lowered<(Option<Value>, Rep)> {
        if let Some(reduction) = self.word_reduction(value.ty)
            && let Some((computed, rep)) = self.word_value(value, reduction)?
        {
            return Ok((Some(computed), rep));
        }
        // A full-width product can exceed signed i128 when both inputs are u64 patterns. Reduce
        // only the temporaries proven by MIR to flow exclusively into a wrapping store; a plain
        // observation must take the exact wide-multiply path and its range trap.
        if wrapping_reduction == Some(NumericWidth::U64)
            && let Some((computed, rep)) =
                self.wrapping_store_word_value(value, Reduction::Pattern64)?
        {
            let exact_pattern = self.builder.ins().uextend(types::I128, computed);
            return Ok((Some(exact_pattern), rep));
        }
        let (computed, rep) = match &value.kind {
            MirValueKind::Operand(operand) => self.operand(operand),
            MirValueKind::Unary { op, operand } => {
                let cap = wide::cap_int(self.state.input.types, value.ty);
                if *op == MirUnOp::Neg && rep_of(self.state.input.types, value.ty)? == Rep::Dec {
                    let (carrier, rep) = self.scalar_wide(operand)?;
                    let handle = self.decimal_operand(carrier, rep, true)?;
                    let negated = self.call_runtime(&abi::DEC_NEG, &[handle])?;
                    let negated = negated.ok_or_else(|| Decline::new("decimal result"))?;
                    return Ok((Some(negated), Rep::Dec));
                }
                if *op == MirUnOp::Neg && rep_of(self.state.input.types, value.ty)? == Rep::Inf {
                    let (integer, rep) = self.scalar_wide(operand)?;
                    let handle = self.inf_operand(integer, rep)?;
                    let negated = self.call_runtime(&abi::INF_NEG, &[handle])?;
                    let negated = negated.ok_or_else(|| Decline::new("inf result"))?;
                    return Ok((Some(negated), Rep::Inf));
                }
                let (computed, rep) = self.unary(*op, operand, cap)?;
                Ok((Some(computed), rep))
            }
            MirValueKind::Option(op) => {
                let (computed, rep) = self.option_op(op, value.ty)?;
                Ok((Some(computed), rep))
            }
            MirValueKind::Binary { op, lhs, rhs } => {
                let result = rep_of(self.state.input.types, value.ty)?;
                // Store-rooted wrapping regions are handled above, where the destination's
                // policy is known. A plain result with a wrapping operand must remain exact.
                let cap = wide::cap_int(self.state.input.types, value.ty);
                let narrow = result == Rep::Float && rounds_f32(self.state.input.types, value.ty);
                let (computed, rep) = self.binary(*op, lhs, rhs, result, cap, narrow)?;
                Ok((Some(computed), rep))
            }
            MirValueKind::Closure(closure) => Ok((Some(self.closure_value(closure)?), Rep::Func)),
            MirValueKind::TensorExtent { tensor, axis } => {
                let (handle, rep) = self.scalar(tensor)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("extent of a non-tensor"));
                }
                let axis = self.builder.ins().iconst(types::I32, i64::from(*axis));
                let extent = self
                    .call_runtime(&abi::device::TENSOR_EXTENT, &[handle, axis])?
                    .expect("tensor extent returns a value");
                Ok((Some(extent), Rep::Int))
            }
        }?;
        let (computed, rep) = match (computed, rep) {
            (Some(computed), Rep::Float) => (Some(self.round_float_cell(computed, value.ty)?), rep),
            other => other,
        };
        Ok((computed, rep))
    }

    /// Emit CFG exits/status tuples/writeback; failable generators return status and error bits. `ReturnThread` declines;
    /// unreachable traps.
    fn terminator(&mut self, terminator: &MirTerminator) -> Lowered<()> {
        if self.pending_shape_error.is_some()
            && !matches!(terminator.kind, MirTerminatorKind::TryCall { .. })
        {
            self.trap_pending_shape_error()?;
        }
        match &terminator.kind {
            MirTerminatorKind::Return(_) if self.function_kind == FunctionKind::Generator => {
                self.leave_function_frame()?;
                if self.error_rep.is_some() {
                    let ok = self.builder.ins().iconst(types::I8, 0);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    self.builder.ins().return_(&[ok, zero]);
                } else {
                    self.builder.ins().return_(&[]);
                }
                Ok(())
            }
            MirTerminatorKind::Return(value) => {
                self.write_back_pointer_params()?;
                let mut results = Vec::new();
                if self.error_rep.is_some() {
                    results.push(self.builder.ins().iconst(types::I8, 0));
                }
                if let Some(operand) = value
                    && let (Some(value), have) = self.returned_value(operand)?
                {
                    let value = self.coerce(value, have, self.ret_rep)?;
                    let value = if self.return_rounding == ReturnRounding::F32 {
                        self.round_f32(value)
                    } else {
                        value
                    };
                    results.push(value);
                }
                if self.error_rep.is_some() {
                    results.push(self.builder.ins().iconst(types::I64, 0));
                }
                self.leave_function_frame()?;
                self.builder.ins().return_(&results);
                Ok(())
            }
            MirTerminatorKind::ReturnThread => Err(crate::lower::decline_not_yet!(
                "return_thread_lowering_is_pending",
                "return_thread lowering is pending"
            )),
            MirTerminatorKind::ReturnError(operand) => {
                let Some(error_rep) = self.error_rep else {
                    return Err(Decline::new("error return outside a failable function"));
                };
                let (value, have) = self.scalar(operand)?;
                let value = self.coerce(value, have, error_rep)?;
                let payload = self.element_bits(value, error_rep);
                self.error_return_bits(payload)
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                ok_block,
                error_place,
                error_block,
            } => self.try_call(
                destination.as_ref(),
                callee,
                args,
                *ok_block,
                error_place,
                *error_block,
            ),
            MirTerminatorKind::Goto(target) => {
                let block = self.block(*target)?;
                self.builder.ins().jump(block, &[]);
                Ok(())
            }
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => {
                let (condition, _) = self.scalar(condition)?;
                let then_block = self.block(*then_block)?;
                let else_block = self.block(*else_block)?;
                self.builder
                    .ins()
                    .brif(condition, then_block, &[], else_block, &[]);
                Ok(())
            }
            MirTerminatorKind::Switch {
                value,
                cases,
                default,
            } => self.switch(value, cases, *default),
            MirTerminatorKind::Unreachable => {
                self.builder.ins().trap(TrapCode::unwrap_user(2));
                Ok(())
            }
        }
    }

    /// Ordered equality tests then default; unsupported case/carrier pairs decline.
    fn switch(
        &mut self,
        value: &MirOperand,
        cases: &[MirSwitchCase],
        default: MirBlockId,
    ) -> Lowered<()> {
        let (value, rep) = self.scalar_wide(value)?;
        for case in cases {
            let (literal, literal_rep) = self.constant(&case.value)?;
            let literal = literal.ok_or_else(|| Decline::new("unit switch case"))?;
            let hit = match (rep, literal_rep) {
                (Rep::Int, Rep::Int) => {
                    let (value, literal) = self.wide_integer_pair(value, literal);
                    self.builder.ins().icmp(IntCC::Equal, value, literal)
                }
                (Rep::Float, Rep::Float) => self.builder.ins().fcmp(FloatCC::Equal, value, literal),
                (Rep::Bool, Rep::Bool) => self.builder.ins().icmp(IntCC::Equal, value, literal),
                (Rep::Text | Rep::Char, Rep::Text | Rep::Char) => self
                    .call_runtime(&abi::TEXT_EQ, &[value, literal])?
                    .ok_or_else(|| Decline::new("text equality result"))?,
                (Rep::Inf, Rep::Inf | Rep::Int) => {
                    let literal = self.inf_operand(literal, literal_rep)?;
                    let order = self
                        .call_runtime(&abi::INF_COMPARE, &[value, literal])?
                        .ok_or_else(|| Decline::new("inf comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Dec, Rep::Dec) => {
                    let order = self
                        .call_runtime(&abi::DEC_COMPARE, &[value, literal])?
                        .ok_or_else(|| Decline::new("decimal comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Dec, Rep::Int) => {
                    let decimal = self
                        .call_runtime(&abi::DEC_STORED, &[literal])?
                        .ok_or_else(|| Decline::new("decimal carrier result"))?;
                    let order = self
                        .call_runtime(&abi::DEC_COMPARE, &[value, decimal])?
                        .ok_or_else(|| Decline::new("decimal comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Dec, Rep::Float) => {
                    let decimal = self
                        .call_runtime(&abi::DEC_FROM_FLOAT, &[literal])?
                        .ok_or_else(|| Decline::new("decimal literal result"))?;
                    let order = self
                        .call_runtime(&abi::DEC_COMPARE, &[value, decimal])?
                        .ok_or_else(|| Decline::new("decimal comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Opt, Rep::Opt) => self
                    .call_runtime(&abi::OPT_EQ, &[value, literal])?
                    .ok_or_else(|| Decline::new("optional equality result"))?,
                (Rep::Opt, case_rep) if case_rep != Rep::Unit => {
                    let literal = self.wrap_some(literal, case_rep)?;
                    self.call_runtime(&abi::OPT_EQ, &[value, literal])?
                        .ok_or_else(|| Decline::new("optional equality result"))?
                }
                (Rep::Tuple | Rep::List, Rep::Tuple | Rep::List) => self
                    .call_runtime(&abi::LIST_EQ, &[value, literal])?
                    .ok_or_else(|| Decline::new("list equality result"))?,
                (Rep::Record, Rep::Record) => self
                    .call_runtime(&abi::RECORD_EQ, &[value, literal])?
                    .ok_or_else(|| Decline::new("record equality result"))?,
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "switch_case_constant",
                        "switch case constant"
                    ));
                }
            };
            let target = self.block(case.target)?;
            let next = self.builder.create_block();
            self.builder.ins().brif(hit, target, &[], next, &[]);
            self.builder.switch_to_block(next);
        }
        let default = self.block(default)?;
        self.builder.ins().jump(default, &[]);
        Ok(())
    }

    /// Promote an integer pair to the wide carrier if either is already wide.
    fn wide_integer_pair(&mut self, left: Value, right: Value) -> (Value, Value) {
        let left_wide = self.is_wide(left);
        let right_wide = self.is_wide(right);
        match (left_wide, right_wide) {
            (true, true) | (false, false) => (left, right),
            (true, false) => (left, self.builder.ins().sextend(types::I128, right)),
            (false, true) => (self.builder.ins().sextend(types::I128, left), right),
        }
    }

    /// Require a mapped function-local block ID.
    fn block(&self, id: MirBlockId) -> Lowered<Block> {
        self.blocks
            .get(&id)
            .copied()
            .ok_or_else(|| Decline::new("unknown block"))
    }
}

#[cfg(test)]
#[path = "lower_test.rs"]
mod lower_test;

#[cfg(test)]
#[path = "lower/char_classification_dispatch_test.rs"]
mod char_classification_dispatch_test;
