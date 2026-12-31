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
//! dispatchers (`run`, `statement`, `assign`, `value`, `terminator`); `lower/state.rs` holds the
//! pure per-function state machines and children in `lower/` extend `FunctionLower` by concern:
//! `frame`, `slots`, `operand`, `option`, `call` (including `runtime_call`), `runtime`, `device`,
//! `conversation`, `display`, `store`, `arith`, plus closures, collections, conversions, decimal
//! methods, list lifts, places and wide arithmetic.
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
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlockId,
    MirBuiltinEdgePolicy, MirCallee, MirCaptureMode, MirClosureEnvironment,
    MirClosureEnvironmentId, MirCollectionOp, MirConstant, MirConversion, MirDeviceBlockOp,
    MirEdgePolicy, MirFunction, MirFunctionId, MirFunctionIndex, MirHostLaneCaptureMode,
    MirHostLaneLaunch, MirIntrinsic, MirLiftOp, MirLocalId, MirNamedOperand, MirOperand,
    MirOptionChainLink, MirOptionOp, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
    MirProjection, MirProviderKind, MirRuntimeCall, MirSermoOp, MirShapeCheck, MirStatement,
    MirStatementKind, MirSwitchCase, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirUnOp,
    MirValue, MirValueId, MirValueKind,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{
    BitsWidth, MirBinaryMathFunction, MirMathFunction, NumericWidth, Primitive, SemanticMutability,
    SpaceRef, Type, TypeId, TypeTable,
};

/// Mapping points carry an internal tag and arbitrary-precision ordinal, not axes.
pub(crate) fn is_mapping_space_ref(types: &TypeTable, space: &SpaceRef) -> bool {
    match space {
        SpaceRef::Mapping { .. } => true,
        SpaceRef::Named(id) => types.space_mapping(*id).is_some(),
        SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
            is_mapping_space_ref(types, base)
        }
        SpaceRef::Binary { .. }
        | SpaceRef::Relation { .. }
        | SpaceRef::Apply { .. }
        | SpaceRef::Binder { .. } => false,
    }
}

/// Mapping, binary relation, and dependent product section points carry an internal tag and arbitrary-precision ordinal, not axes.
pub(crate) fn is_compact_point_space_ref(types: &TypeTable, space: &SpaceRef) -> bool {
    is_mapping_space_ref(types, space)
        || radix_types::space_mapping::is_direct_relation_ref(space, types)
        || radix_types::space_mapping::is_product_binder_ref(space, types)
}

pub(crate) fn mapping_point_fields(types: &TypeTable) -> Option<[TypeId; 2]> {
    Some([
        types.primitive(Primitive::Int),
        types.find_sized_numeric(Primitive::Int, NumericWidth::Inf)?,
    ])
}

pub(crate) fn dependent_sum_point_fields(
    types: &TypeTable,
    space: &SpaceRef,
) -> Option<[TypeId; 2]> {
    types.dependent_sum_point_fields(space)
}

fn mapping_point_index(index: &MirOperand) -> Option<usize> {
    match index {
        MirOperand::Constant(MirConstant::Int(0) | MirConstant::UInt(0)) => Some(0),
        MirOperand::Constant(MirConstant::Int(1) | MirConstant::UInt(1)) => Some(1),
        _ => None,
    }
}

use crate::abi::{self, AbiTy, RuntimeSymbol};
pub(crate) use stepped::{STEPPED_SHAPE_GAP, stepped_producer_refusal, stepped_walk_temps};
pub(crate) use wide::{PatternFacts, bit_pattern_admitted};

mod arith;
mod byte_ref;
mod closure;
mod collections;
pub(crate) use collections::scaled_contraction_supported;
mod call;
pub(crate) mod complex;
mod continuation_plan;
#[cfg(test)]
#[path = "lower/continuation_plan_test.rs"]
mod continuation_plan_test;
mod conversation;
mod conversion_payload;
pub(crate) mod convert;
pub(crate) mod convert_bytes;
#[cfg(test)]
#[path = "lower/convert_bytes_test.rs"]
mod convert_bytes_test;
pub(crate) mod convert_words;
mod decimal_methods;
mod dense_loop;
mod dense_rmw;
mod device;
mod display;
mod entry_shims;
mod exact_store;
pub(crate) mod fast_store;
mod frame;
mod jit;
mod lift;
#[cfg(test)]
#[path = "lower/mapping_point_test.rs"]
mod mapping_point_test;
pub(crate) mod matrix;
mod operand;
mod option;
mod packed_byte_list;
mod pair_scalar;
#[cfg(test)]
#[path = "lower/pair_scalar_test.rs"]
mod pair_scalar_test;
mod place;
mod point_scalar;
#[cfg(test)]
#[path = "lower/point_scalar_test.rs"]
mod point_scalar_test;
mod policy_store;
mod resume;
mod runtime;
mod scalar_wide;
pub(crate) mod shaped_conversion;
mod slots;
mod state;
mod static_routes;
mod stepped;
mod store;
mod wide;
mod wide_limbs;
pub(crate) mod word_bit;
/// Shared conversion classification implemented in `lower/convert.rs`.
pub(crate) use convert::{
    MemberTest, byte_element, bytes_tensor_conversion, bytes_u64_read,
    bytes_view_tensor_conversion, dynamic_collection_conversion, flat_tensor_conversion,
    is_byte_list, is_tensor_float_to_int, member_tests, numeric_conversion, numeric_tensor_retag,
    optional_numeric_conversion, sequence_conversion, tensor_array_conversion,
    tensor_bytes_conversion, tensor_float_conversion, tensor_float_to_int_conversion,
    tensor_identity_conversion, tensor_integer_conversion, tensor_integer_store,
    tensor_representation_conversion, tensor_store_kind_code, tensor_word_list_conversion,
    u64_to_trapping_int, words_tensor_conversion, wrapping_u64_to_u64,
};
/// Entry-surface selection implemented in `lower/jit.rs`.
pub(crate) use jit::EntryMode;
/// Host assembly and finalized-image APIs implemented in `lower/jit.rs`.
pub use jit::{
    JitBundle, JitProgram, lower_program, lower_program_jit, lower_program_jit_entries,
    lower_program_jit_value,
};
use state::{
    BodyMode, CallRefCache, DeviceLowerState, ErrorChannel, ErrorExit, FunctionAbi, FunctionCfg,
    IntCarrierState, OptionalReadState, ProtocolState, ReturnRounding, SlotStorage,
};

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
    /// Explicit native symbols for independently compiled functions.
    pub clif_bindings: FxHashMap<MirFunctionId, ClifBinding>,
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
    /// Canonical identities from the resolver, including remapped imports.
    pub conversion_faults: FxHashSet<radix_hir::DefId>,
    /// Variant IDs by enum, for shared-field position checks.
    pub enum_variants: FxHashMap<radix_hir::DefId, Vec<radix_hir::DefId>>,
    /// Optional types by function/zero-based parameter index. Absence retains the declared type;
    /// presence makes the parameter cross and live as that optional box.
    pub optional_params: FxHashMap<(MirFunctionId, usize), MirType>,
    /// MIR handler routes for which a native handler body was resolved.
    pub handler_targets: FxHashMap<String, MirFunctionId>,
    /// MIR handler routes to refuse when no native handler body was resolved.
    pub handler_routes: FxHashSet<String>,
    /// Uncalled handler bodies declined by capability classification; skipped when emitting
    /// startup static-route trampolines so unrelated programs stay unaffected.
    pub excluded_static_routes: FxHashSet<MirFunctionId>,
    /// Capture layouts by program-local environment ID; required by closure operations.
    pub environments: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironment>,
}

/// Linkage for a function crossing a separately compiled CLIF object boundary.
#[derive(Debug, Clone)]
pub enum ClifBinding {
    /// Resolve the function from another object without lowering its body.
    Import(String),
    /// Candidate from the linked archive, checked against this program's ABI.
    Archive { symbol: String, signature: String },
    /// Define the function under this externally visible symbol.
    Export(String),
}

impl StructMeta {
    /// Match the validator's built-in fault family check, without trusting one variant name.
    fn is_builtin_fault_enum(&self, def: radix_hir::DefId) -> bool {
        let Some(variants) = self.enum_variants.get(&def) else {
            return false;
        };
        let mut family = None;
        for variant in variants {
            let Some((name, _)) = self.names.get(variant).and_then(|s| s.split_once('.')) else {
                return false;
            };
            if !radix_runtime_contract::fault_codes::is_builtin_family(name)
                || family.is_some_and(|previous| previous != name)
            {
                return false;
            }
            family = Some(name);
        }
        family.is_some()
    }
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
    /// Zero-extended raw pattern in `i64` (<= 64 bits) or stack-slot pointer (> 64 bits).
    Bits(BitsWidth),
    Pages,
    /// Arena-allocated complex value pair (`complex<T>`, `cf32`, `cf64`).
    Complex,
    /// Tagged list; whole-vector stores copy this carrier.
    List,
    /// Arena-backed 1 B/byte packed byte-list handle (`FaberClifPackedByteListHeader`).
    PackedBytes,
    /// Arena-backed unboxed register matrix handle (`FaberClifMatrixHeader` + row-major cells).
    Matrix,
    /// Arena-backed checked byte-view descriptor for `ref list<b8, size N>`; the static
    /// length stays in the type, so the carrier is one word.
    ByteView,
    /// Non-owning two-word `(kind, handle)` carrier for an immutable unbounded
    /// `ref list<b8>`; `kind` distinguishes list (`0`), text (`1`) and window (`2`)
    /// backings. Neither word alone represents the value: reads, assignments and
    /// call ABI sites always move both words.
    ByteRef,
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
    /// Compiled regex handle.
    Regex,
    /// Regex match-record handle.
    Match,
    /// Exact decimal handle with carrier and scale.
    Dec,
    /// Unbounded integer handle.
    Inf,
    /// Fixed-width wide integer handle (`signed[65..=65535]` / `unsigned[65..=65535]`).
    WideInt(NumericWidth),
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
            | Self::Regex
            | Self::Match
            | Self::Dec
            | Self::Inf
            | Self::WideInt(_)
            | Self::Ins
            | Self::Bits(_)
            | Self::Pages
            | Self::Complex
            | Self::List
            | Self::PackedBytes
            | Self::Matrix
            | Self::ByteView
            | Self::ByteRef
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

/// Classify a bare host integer primitive (`int`/`signed` → `I64`, `unsigned` → `U64`).
fn bare_integer(primitive: Primitive) -> Option<(radix_types::IntPolicy, NumericWidth)> {
    let width = match primitive {
        Primitive::Int | Primitive::Signed => NumericWidth::I64,
        Primitive::Unsigned => NumericWidth::U64,
        _ => return None,
    };
    Some((radix_types::IntPolicy::Trapping, width))
}

/// Extract the trapping integer width for bare host integers and sized integer types.
fn trapping_int_width(ty: &Type) -> Option<NumericWidth> {
    match ty {
        Type::Primitive(primitive) => bare_integer(*primitive).map(|(_, width)| width),
        Type::SizedNumeric(Primitive::Int, width) => Some(*width),
        _ => None,
    }
}

/// Whether `ty` is a trapping 64-bit unsigned integer (`unsigned` or `u64`).
fn is_trapping_u64(ty: &Type) -> bool {
    trapping_int_width(ty) == Some(NumericWidth::U64)
}

/// Whether this explicit conversion boxes a full-width unsigned scalar as open data.
pub(crate) fn u64_value_conversion(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    is_trapping_u64(resolve(table, source))
        && matches!(resolve(table, target), Type::Primitive(Primitive::Value))
}

/// Whether `ty` is a trapping 64-bit signed integer (`int`, `signed`, or `i64`).
fn is_trapping_i64(ty: &Type) -> bool {
    trapping_int_width(ty) == Some(NumericWidth::I64)
}

/// Identify a read-only sized byte view (`ref list<b8, size N>`).
///
/// The bounded byte array in the reference wrapper is the view's declared window; its
/// capacity is the static `N` the carrier does not repeat at run time.
fn is_byte_view_ref(table: &TypeTable, id: TypeId) -> bool {
    let Type::Ref(SemanticMutability::Immutable, inner) = resolve(table, id) else {
        return false;
    };
    match resolve(table, *inner) {
        Type::BoundedBytes { .. } => true,
        Type::BoundedArray { element, .. } => {
            matches!(resolve(table, *element), Type::Bits(BitsWidth::B8))
        }
        _ => false,
    }
}

/// Static byte-view length from a read-only `ref list<b8, size N>` type.
fn byte_view_size(table: &TypeTable, id: TypeId) -> Option<u64> {
    let Type::Ref(SemanticMutability::Immutable, inner) = resolve(table, id) else {
        return None;
    };
    let capacity = match resolve(table, *inner) {
        Type::BoundedBytes { capacity } => *capacity,
        Type::BoundedArray { element, capacity }
            if matches!(resolve(table, *element), Type::Bits(BitsWidth::B8)) =>
        {
            *capacity
        }
        _ => return None,
    };
    match table.get_index(capacity) {
        radix_types::IndexExpr::Literal(size) => u64::try_from(*size).ok(),
        _ => None,
    }
}

/// Strip one reference wrapper for function-value signatures, but keep the reference
/// itself when it is an immutable byte-list reference: the carrier ABI for a function
/// value must see the borrowed `(kind, handle)` parameter instead of its referent.
fn param_value_type(table: &TypeTable, id: TypeId) -> TypeId {
    if is_immutable_byte_list_ref(table, id) {
        return id;
    }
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

/// Whether `id` is an unbounded or bounded byte-list storage type (`list<b8>`,
/// `list<b8, size N>`, or `bytes<size N>`).
fn is_byte_list_referent(table: &TypeTable, id: TypeId) -> bool {
    match resolve(table, id) {
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            matches!(resolve(table, *element), Type::Bits(BitsWidth::B8))
        }
        Type::BoundedBytes { .. } => true,
        _ => false,
    }
}

/// Identify an immutable byte-list reference (unbounded or bounded) requiring the
/// two-word `(kind, handle)` borrowed carrier. Selected by formal type and mode
/// through [`carrier_param_rep`]; never inferred from an actual argument.
#[doc(hidden)]
pub fn is_immutable_byte_list_ref(table: &TypeTable, id: TypeId) -> bool {
    let Type::Ref(SemanticMutability::Immutable, inner) = resolve(table, id) else {
        return false;
    };
    is_byte_list_referent(table, *inner)
}

/// Select the representation for one MIR parameter from its formal type and mode.
///
/// `MirParamMode::Ref` over an unbounded or bounded byte-list referent selects the
/// two-word non-owning [`Rep::ByteRef`] carrier: the callee borrows the backing in O(1)
/// without copying or acquiring ownership, carrying `LIST` for ordinary storage, `TEXT`
/// for text-backed bytes, `WINDOW` for checked slice descriptors, and `PACKED` for
/// owned packed byte lists. Owned byte lists keep [`Rep::PackedBytes`]; other owned lists
/// and mutable references keep their container carrier.
pub(crate) fn carrier_param_rep(
    table: &TypeTable,
    mode: MirParamMode,
    ty: MirType,
) -> Lowered<Rep> {
    if mode == MirParamMode::Ref {
        let id = ty.semantic_id();
        let referent = match resolve(table, id) {
            Type::Ref(SemanticMutability::Immutable, inner) => Some(*inner),
            Type::Ref(SemanticMutability::Mutable, _) => None,
            _ => Some(id),
        };
        if let Some(id) = referent
            && is_byte_list_referent(table, id)
        {
            return Ok(Rep::ByteRef);
        }
    }
    rep_of(table, ty)
}

/// Select the physical CLIF type for a valid non-native integer scalar.
///
/// Validation must precede `native_carrier_bits`: that helper also rounds invalid
/// bit counts and does not enforce the signed minimum or maximum.
#[doc(hidden)]
pub fn non_native_scalar_carrier(width: NumericWidth) -> Option<ClType> {
    radix_mir_core::non_native_int_width(width)?;
    match width.native_carrier_bits()? {
        8 => Some(types::I8),
        16 => Some(types::I16),
        32 => Some(types::I32),
        64 => Some(types::I64),
        _ => None,
    }
}

// The u64 carrier stores its unsigned bit pattern; other ranges retain the
// existing signed-carrier and span restriction.
pub(crate) fn supported_static_int_range(width: NumericWidth, lo: i128, hi: i128) -> bool {
    if width == NumericWidth::U64 && 0 <= lo && lo <= hi && hi <= i128::from(u64::MAX) {
        return true;
    }
    width.integer_range().is_some()
        && i64::try_from(lo).is_ok()
        && i64::try_from(hi).is_ok()
        && hi
            .checked_sub(lo)
            .and_then(|span| span.checked_add(1))
            .and_then(|span| i64::try_from(span).ok())
            .is_some()
}

/// A direct slot or direct-call parameter may carry the opaque map handle only after the
/// whole-program use proof. Recursive representations and projected fields stay strict.
pub(crate) fn direct_slot_rep(
    table: &TypeTable,
    ty: MirType,
    opaque_maps_safe: bool,
) -> Lowered<Rep> {
    if opaque_maps_safe
        && let Some(map) = crate::capability::opaque_map::opaque_map(table, ty)
        && let Type::Map(key, _) = table.get(map)
    {
        rep_of(table, MirType::semantic(*key))?;
        Ok(Rep::Map)
    } else {
        rep_of(table, ty)
    }
}

/// Select the carrier from a function-value formal, including its passing mode.
fn function_param_rep(table: &TypeTable, param: &radix_types::ParamType) -> Lowered<Rep> {
    let mode = match param.mode {
        radix_types::SemanticParamMode::Ref => MirParamMode::Ref,
        radix_types::SemanticParamMode::MutRef => MirParamMode::MutRef,
        radix_types::SemanticParamMode::Move => MirParamMode::Move,
        radix_types::SemanticParamMode::Owned => MirParamMode::Owned,
    };
    // Keep reference identity when stripping it would change the formal ABI: bounded byte
    // views and mutable references passed in ref mode must agree with direct calls.
    let ty = if is_byte_view_ref(table, param.ty)
        || (mode == MirParamMode::Ref
            && matches!(
                resolve(table, param.ty),
                Type::Ref(SemanticMutability::Mutable, _)
            )) {
        param.ty
    } else {
        param_value_type(table, param.ty)
    };
    carrier_param_rep(table, mode, MirType::semantic(ty))
}

/// Select an ABI parameter while retaining the proven opaque-map slot exception.
fn direct_param_rep(
    table: &TypeTable,
    mode: MirParamMode,
    ty: MirType,
    opaque_maps_safe: bool,
) -> Lowered<Rep> {
    match carrier_param_rep(table, mode, ty) {
        Ok(Rep::ByteRef) => Ok(Rep::ByteRef),
        _ => direct_slot_rep(table, ty, opaque_maps_safe),
    }
}

/// Choose a carrier, refusing unsupported nested types; IDs must belong to `table`.
/// The `inf` locals whose handle the lowering can release on overwrite: every
/// read of the local in the function is an operand of a `Binary` value (a pure
/// read by the arithmetic) or a copy into another whole `inf` local (retained).
/// Any other read, and any statement or terminator shape this does not
/// enumerate, keeps every `inf` local on the root-arena path.
fn inf_tracked_locals(
    function: &MirFunction,
    types: &TypeTable,
) -> (FxHashSet<MirLocalId>, FxHashSet<MirTempId>) {
    let mut tracked: FxHashSet<MirLocalId> = function
        .locals
        .iter()
        .filter(|local| {
            rep_of(types, local.ty) == Ok(Rep::Inf)
                && !function.params.iter().any(|param| param.local == local.id)
        })
        .map(|local| local.id)
        .collect();
    if tracked.is_empty() {
        return (tracked, FxHashSet::default());
    }
    let plain_inf_local = |operand: &MirOperand| match operand {
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Local(id) if place.projections.is_empty() => Some(id),
            _ => None,
        },
        MirOperand::Temp(_) | MirOperand::Constant(_) => None,
        // An earlier statement's value may carry a tracked handle without a retain.
        MirOperand::Value(_) => None,
    };
    // Temps holding one arithmetic result that exactly one statement reads: a
    // copy from one hands its reference over, so the destination needs no retain.
    let mut temp_reads: FxHashMap<MirTempId, (usize, MirBlockId)> = FxHashMap::default();
    let mut result_temps: FxHashMap<MirTempId, MirBlockId> = FxHashMap::default();
    let reads = |block_id: MirBlockId,
                 operands: &[&MirOperand],
                 allowed: bool,
                 tracked: &mut FxHashSet<MirLocalId>,
                 temp_reads: &mut FxHashMap<MirTempId, (usize, MirBlockId)>| {
        for operand in operands {
            if let MirOperand::Temp(id) = operand {
                temp_reads
                    .entry(*id)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, block_id));
            }
            if !allowed && let Some(id) = plain_inf_local(operand) {
                tracked.remove(&id);
            }
        }
    };
    let statement_reads = |block_id: MirBlockId,
                           statement: &MirStatement,
                           tracked: &mut FxHashSet<MirLocalId>,
                           result_temps: &mut FxHashMap<MirTempId, MirBlockId>,
                           temp_reads: &mut FxHashMap<MirTempId, (usize, MirBlockId)>|
     -> bool {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let whole = place.projections.is_empty();
                match &value.kind {
                    MirValueKind::Binary { lhs, rhs, .. } => {
                        if matches!(lhs, MirOperand::Value(_))
                            || matches!(rhs, MirOperand::Value(_))
                        {
                            return false;
                        }
                        reads(block_id, &[lhs, rhs], true, tracked, temp_reads);
                        if whole && let MirPlaceBase::Temp(id) = place.base {
                            result_temps.insert(id, block_id);
                        }
                        true
                    }
                    MirValueKind::Operand(
                        operand @ (MirOperand::Place(_) | MirOperand::Temp(_)),
                    ) => {
                        // A copy into a tracked whole inf local retains the handle it reads.
                        let retained = whole
                            && matches!(place.base, MirPlaceBase::Local(id) if tracked.contains(&id));
                        reads(block_id, &[operand], retained, tracked, temp_reads);
                        true
                    }
                    MirValueKind::Operand(MirOperand::Constant(_)) => true,
                    MirValueKind::Operand(MirOperand::Value(_)) => false,
                    _ => false,
                }
            }
            MirStatementKind::Call { args, .. } => {
                reads(
                    block_id,
                    &args.iter().collect::<Vec<_>>(),
                    false,
                    tracked,
                    temp_reads,
                );
                // The destination and result shapes are not enumerated here.
                false
            }
            _ => false,
        }
    };
    let terminator_reads = |tracked: &mut FxHashSet<MirLocalId>,
                            temp_reads: &mut FxHashMap<MirTempId, (usize, MirBlockId)>|
     -> bool {
        for block in &function.blocks {
            match &block.terminator.kind {
                MirTerminatorKind::Goto(_) => {}
                MirTerminatorKind::Branch { condition, .. } => {
                    reads(block.id, &[condition], false, tracked, temp_reads);
                }
                MirTerminatorKind::Return(value) => {
                    reads(
                        block.id,
                        &value.iter().collect::<Vec<_>>(),
                        false,
                        tracked,
                        temp_reads,
                    );
                }
                _ => return false,
            }
        }
        true
    };
    // A local that loses tracking no longer retains its copies, so its sources
    // must be reconsidered: repeat until the set stops shrinking.
    loop {
        let before = tracked.len();
        temp_reads.clear();
        result_temps.clear();
        for block in &function.blocks {
            for statement in &block.statements {
                if !statement_reads(
                    block.id,
                    statement,
                    &mut tracked,
                    &mut result_temps,
                    &mut temp_reads,
                ) {
                    return (FxHashSet::default(), FxHashSet::default());
                }
            }
        }
        if !terminator_reads(&mut tracked, &mut temp_reads) {
            return (FxHashSet::default(), FxHashSet::default());
        }
        let owned = result_temps
            .iter()
            .filter(|(id, def_block)| temp_reads.get(*id) == Some(&(1, **def_block)))
            .map(|(id, _)| *id)
            .collect();
        if tracked.len() == before {
            return (tracked, owned);
        }
    }
}

pub(crate) fn rep_of(table: &TypeTable, ty: MirType) -> Lowered<Rep> {
    if is_immutable_byte_list_ref(table, ty.semantic_id()) {
        return Ok(Rep::ByteRef);
    }
    match resolve(table, ty.semantic_id()) {
        Type::Primitive(primitive) if bare_integer(*primitive).is_some() => Ok(Rep::Int),
        Type::Primitive(Primitive::Float) => Ok(Rep::Float),
        Type::Primitive(Primitive::Decimal) => Ok(Rep::Dec),
        Type::Primitive(Primitive::Regex) => Ok(Rep::Regex),
        Type::Primitive(Primitive::Match) => Ok(Rep::Match),
        Type::Primitive(Primitive::Bool) => Ok(Rep::Bool),
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Ok(Rep::Text),
        Type::Bits(width) => Ok(Rep::Bits(*width)),
        Type::Rational => Err(crate::lower::decline_not_yet!(
            "rational_type",
            "rational type"
        )),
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
        Type::Point(space_ref) => {
            if is_compact_point_space_ref(table, space_ref) {
                mapping_point_fields(table)
                    .ok_or_else(|| Decline::new("mapping point payload type"))?;
            } else if let Some([base_ty, member_ty]) = dependent_sum_point_fields(table, space_ref)
            {
                rep_of(table, MirType::semantic(base_ty))?;
                rep_of(table, MirType::semantic(member_ty))?;
            } else if let Some(axes) = table.space_ref_axes(space_ref) {
                for (_, axis_ty) in axes {
                    rep_of(table, MirType::semantic(axis_ty))?;
                }
            } else {
                return Err(Decline::new("point space domain"));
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
        Type::Matrix(element, _) => {
            rep_of(table, MirType::semantic(*element))?;
            Ok(Rep::Matrix)
        }
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
            if matches!(resolve(table, *element), Type::Bits(BitsWidth::B8)) =>
        {
            Ok(Rep::PackedBytes)
        }
        Type::Vector(element, _)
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
        Type::Range(element, _) => match resolve(table, *element) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => Ok(Rep::Tuple),
            _ => Err(crate::lower::decline_not_yet!(
                "interval_of_non_integers",
                "interval of non-integers"
            )),
        },
        Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
            convert::byte_element(table).ok_or_else(|| Decline::new("byte buffer element"))?;
            Ok(Rep::PackedBytes)
        }
        // Only mutable handle kinds preserve aliasing without a separate reference carrier.
        Type::Ref(SemanticMutability::Mutable, inner) => {
            match rep_of(table, MirType::semantic(*inner))? {
                rep @ (Rep::List
                | Rep::PackedBytes
                | Rep::Matrix
                | Rep::Record
                | Rep::Map
                | Rep::Set) => Ok(rep),
                _ => Err(crate::lower::decline_not_yet!(
                    "reference_value",
                    "reference value"
                )),
            }
        }
        // Async calls complete eagerly; promises and read-only borrows carry their payload.
        Type::Promise(inner) => rep_of(table, MirType::semantic(*inner)),
        Type::Ref(SemanticMutability::Immutable, _)
            if is_byte_view_ref(table, ty.semantic_id()) =>
        {
            Ok(Rep::ByteView)
        }
        Type::Ref(_, inner) => rep_of(table, MirType::semantic(*inner)),
        Type::Primitive(
            Primitive::None | Primitive::Unknown | Primitive::Json | Primitive::Value,
        ) => Ok(Rep::Opt),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => Ok(Rep::Ins),
        Type::Primitive(Primitive::Void | Primitive::Never) => Ok(Rep::Unit),
        // A witness-ended range stores its width; the run-time check is applied
        // at the store from the lo/hi operands the conversion carries.
        Type::WitnessRangedInt { width, .. } if width.integer_range().is_some() => Ok(Rep::Int),
        Type::WitnessRangedInt { .. } => Err(crate::lower::decline_not_yet!(
            "witness_ended_ranged_integer_store",
            "witness-ended ranged integer store"
        )),
        Type::RangedInt { width, lo, hi, .. } if supported_static_int_range(*width, *lo, *hi) => {
            Ok(Rep::Int)
        }
        Type::SizedNumeric(Primitive::Int, width) => match width {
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
            NumericWidth::D64 | NumericWidth::DecimalBits(_) => Ok(Rep::Dec),
            NumericWidth::Inf => Ok(Rep::Inf),
            width if width.is_wide_int() => Ok(Rep::WideInt(*width)),
            // A packed element or scalar crosses as its widened integer carrier; the K-bit
            // range ruling lives at the tensor cell stores the bridge and the interpreter
            // both check, not in the carrier.
            width if radix_mir_core::non_native_int_width(*width).is_some() => Ok(Rep::Int),
            _ => Err(crate::lower::decline_not_yet!(
                "sized_integer_value",
                "sized integer value"
            )),
        },
        Type::ModularWord(NumericWidth::Inf) | Type::SaturatingWord(NumericWidth::Inf) => {
            Ok(Rep::Inf)
        }
        Type::ModularWord(width) | Type::SaturatingWord(width) if width.is_wide_int() => {
            Ok(Rep::WideInt(*width))
        }
        Type::ModularWord(width) | Type::SaturatingWord(width)
            if width.integer_range().is_some() =>
        {
            Ok(Rep::Int)
        }
        Type::SizedNumeric(Primitive::Float, width) if width.is_float() => Ok(Rep::Float),
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } if width.is_float() => {
            Ok(Rep::Float)
        }
        Type::SizedNumeric(Primitive::Float, _) => Err(crate::lower::decline_not_yet!(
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
                || is_wide_tensor_element(table, *element)
                || table.complex_float_format(*element).is_some()
                || dense_vector_lanes(table, *element).is_some()
                || optional_tensor_kind_code(table, *element).is_some()
                || record_tensor_kind_code(table, *element).is_some()
                || packed_tensor_kind_code(table, *element).is_some() =>
        {
            Ok(Rep::Tensor)
        }
        Type::Sparse(element, _) if tensor_kind_code(table, *element).is_some() => Ok(Rep::Tensor),
        Type::Field {
            domain,
            element,
            layout: radix_types::FieldLayout::Compact,
        } if radix_types::compact_field_element_kind(table, *element).is_some()
            && !radix_types::space_mapping::is_mapping_ref(domain, table) =>
        {
            Ok(Rep::Tensor)
        }
        Type::Field {
            domain,
            element,
            layout: radix_types::FieldLayout::Masked,
        } if radix_types::compact_scalar_field_kind(table, *element).is_some()
            && !radix_types::space_mapping::is_mapping_ref(domain, table) =>
        {
            Ok(Rep::Record)
        }
        _ => Err(crate::lower::decline_not_yet!(
            "non_scalar_value",
            "non-scalar value"
        )),
    }
}

mod tensor_kind;
pub(crate) use tensor_kind::{
    complex_tensor_flat_kind, dense_kind_code, dense_vector_lanes, is_wide_tensor_element,
    optional_tensor_kind_code, packed_tensor_kind_code, record_tensor_kind_code, tensor_kind_code,
};

/// Narrow declared floats round through binary32, not their `f64` carrier.
fn rounds_f32(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(table, ty.semantic_id()),
        Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
            if *width != NumericWidth::F64
    )
}

/// A scalar union lowers as its tagged box. `T ∪ nihil` lowers exactly like `Option(T)`: the
/// none member is the box's null, with the optional's nested-optional refusal and payload
/// rules. Every other none/dynamic/optional/bits/nested-union member mix is refused.
fn union_rep(table: &TypeTable, members: &[TypeId]) -> Lowered<Rep> {
    let mut others = members
        .iter()
        .copied()
        .filter(|member| !matches!(resolve(table, *member), Type::Primitive(Primitive::None)));
    if let (2, Some(member), None) = (members.len(), others.next(), others.next()) {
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
                Primitive::None | Primitive::Unknown | Primitive::Json | Primitive::Value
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
    inline_call_depth: bool,
    /// MIR-to-module IDs for declarations already queued or defined.
    functions: FxHashMap<MirFunctionId, FuncId>,
    function_index: MirFunctionIndex,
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
    resume_bodies: FxHashMap<MirFunctionId, FuncId>,
    pending_resumes: Vec<MirFunctionId>,
    /// Functions deliberately exposed as runtime-callable entry points (entry shims, not the
    /// code pointers stored inside Faber function-value objects).
    runtime_addresses: FxHashSet<FuncId>,
    sermo_handles: FxHashSet<TypeId>,
    /// Which functions pass an exact `u64` across a call as its pattern.
    patterns: PatternFacts,
    /// The same proof gates lowering, including the low-level unclassified entry point.
    opaque_maps_safe: bool,
    /// Shared lazily built lookup index for read-only generic type instantiation against `input.types`.
    existing_type_index: std::cell::OnceCell<radix_mir_core::generic::ExistingTypeIndex>,
}

/// Define entry-reachable bodies/value shims, then entry wrappers; return the incipit ID. Requires
/// coherent `ProgramInput` and available module symbols. No entry means shims only.
///
/// # Errors
///
/// Returns `Decline` on unsupported shapes, missing/parameterized entry, Cranelift errors or
/// a multi-return ABI crossing a runtime boundary. No rollback or repeated validation.
///
fn build_module_state<'a>(
    module: &'a mut (dyn Module + 'static),
    input: &'a ProgramInput<'a>,
    mode: EntryMode,
) -> ModuleState<'a> {
    let pointer = module.isa().pointer_type();
    ModuleState {
        module,
        input,
        pointer,
        inline_call_depth: mode == EntryMode::Process,
        functions: FxHashMap::default(),
        function_index: input.program.function_index(),
        pending: Vec::new(),
        runtime: FxHashMap::default(),
        strings: FxHashMap::default(),
        texts: FxHashMap::default(),
        shims: FxHashMap::default(),
        pending_shims: Vec::new(),
        producer_bodies: FxHashMap::default(),
        pending_producers: Vec::new(),
        resume_bodies: FxHashMap::default(),
        pending_resumes: Vec::new(),
        runtime_addresses: FxHashSet::default(),
        sermo_handles: conversation::sermo_handle_types(input.program),
        patterns: PatternFacts::of_program(input.types, input.program),
        opaque_maps_safe: crate::capability::opaque_map::safe_program(
            input.types,
            input.program,
            input.device,
        ) && !input.program.functions.iter().any(|function| {
            function.params.iter().enumerate().any(|(index, param)| {
                crate::capability::opaque_map::opaque_map(input.types, param.ty).is_some()
                    && input
                        .structs
                        .optional_params
                        .contains_key(&(function.id, index))
            })
        }),
        existing_type_index: std::cell::OnceCell::new(),
    }
}

fn drain_pending_lowering(state: &mut ModuleState<'_>) -> Result<(), Decline> {
    loop {
        if let Some(id) = state.pending.pop() {
            let function = state
                .input
                .program
                .indexed_function(&state.function_index, id)
                .ok_or_else(|| Decline::new("unknown callee"))?;
            lower_function(state, function)?;
        } else if let Some(id) = state.pending_shims.pop() {
            closure::define_value_shim(state, id)?;
        } else if let Some(id) = state.pending_producers.pop() {
            stepped::define_producer_body(state, id)?;
        } else if let Some(id) = state.pending_resumes.pop() {
            resume::define_resume_body(state, id)?;
        } else {
            break;
        }
    }
    Ok(())
}

/// # Panics
///
/// Invalid arena IDs or builder invariants can panic; dependency panics are not caught.
pub(super) fn lower_module(
    module: &mut (dyn Module + 'static),
    input: &ProgramInput<'_>,
    mode: EntryMode,
) -> Result<FuncId, Decline> {
    let mut state = build_module_state(module, input, mode);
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
    drain_pending_lowering(&mut state)?;
    let static_routes = static_routes::compile_static_route_trampolines(&mut state)?;
    let incipit = entry_shims::define_entry_shims(&mut state, entry, mode, &static_routes)?;
    check_runtime_boundary_with_bindings(
        state.module,
        &state.runtime_addresses,
        &input.structs.clif_bindings,
    )?;
    Ok(incipit)
}

/// Lower all reachable functions for `entries` into one shared module and define one in-process
/// entry shim per unique `MirFunctionId`.
pub(super) fn lower_module_entries(
    module: &mut (dyn Module + 'static),
    input: &ProgramInput<'_>,
    entries: &[(MirFunctionId, [String; 4])],
) -> Result<FxHashMap<MirFunctionId, FuncId>, Decline> {
    let mut state = build_module_state(module, input, EntryMode::InProcess);
    let mut declared = Vec::with_capacity(entries.len());
    let mut seen = FxHashSet::default();
    for (id, tokens) in entries {
        if !seen.insert(*id) {
            continue;
        }
        let entry_function = input
            .program
            .functions
            .iter()
            .find(|function| function.id == *id)
            .ok_or_else(|| Decline::new("missing entry function"))?;
        if !entry_function.params.is_empty() {
            return Err(crate::lower::decline_not_yet!(
                "entry_with_parameters",
                "entry with parameters"
            ));
        }
        let func_id = state.function_id(*id)?;
        declared.push((*id, func_id, tokens.clone()));
    }
    drain_pending_lowering(&mut state)?;
    let static_routes = static_routes::compile_static_route_trampolines(&mut state)?;
    let shims = entry_shims::define_bundle_entry_shims(&mut state, &declared, &static_routes)?;
    check_runtime_boundary_with_bindings(
        state.module,
        &state.runtime_addresses,
        &input.structs.clif_bindings,
    )?;
    Ok(shims)
}

#[cfg(test)]
fn check_runtime_boundary(
    module: &dyn Module,
    runtime_addresses: &FxHashSet<FuncId>,
) -> Result<(), Decline> {
    check_runtime_boundary_with_bindings(module, runtime_addresses, &FxHashMap::default())
}

fn check_runtime_boundary_with_bindings(
    module: &dyn Module,
    runtime_addresses: &FxHashSet<FuncId>,
    bindings: &FxHashMap<MirFunctionId, ClifBinding>,
) -> Result<(), Decline> {
    // Imported and exported functions cross a runtime ABI that does not support multiple returns.
    // Local functions are unrestricted unless deliberately exposed as runtime-callable entry
    // points; merely storing their code pointer inside an opaque Faber function value does not
    // make the runtime invoke them.
    for (id, declaration) in module.declarations().get_functions() {
        let crosses_runtime =
            declaration.linkage != Linkage::Local || runtime_addresses.contains(&id);
        let clif_function = declaration.name.as_deref().is_some_and(|name| {
            bindings.values().any(|binding| match binding {
                ClifBinding::Import(symbol) | ClifBinding::Export(symbol) => symbol == name,
                ClifBinding::Archive { symbol, .. } => symbol == name,
            })
        });
        if crosses_runtime && !clif_function && declaration.signature.returns.len() > 1 {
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

/// Per-function SSA and semantic/physical lowering state. Value IDs require definition-before-use;
/// unit has no CLIF value. Sub-states live in `lower/state.rs` so coupled invariants are enforced
/// by enum variants and verified by bounded model checks.
struct FunctionLower<'f, 'a> {
    builder: FunctionBuilder<'f>,
    state: &'f mut ModuleState<'a>,
    /// Immutable function-level ABI contract and entry bindings (arena, generator sink, exit types).
    abi: FunctionAbi<Value>,
    /// Semantic return type selects the payload tag when boxing a plain return value.
    return_ty: MirType,
    /// Semantic error type selects the payload tag when promoting an error-channel exit.
    error_ty: Option<MirType>,
    /// Saved previous `root.active` pointer for `MirFunction::is_arena` frames.
    arena_prev: Option<Value>,
    /// Mapped MIR blocks, detached recovery regions, and defined MIR SSA values.
    cfg: FunctionCfg<Block, Value>,
    /// Physical frontend variables, semantic slot types, unit sentinels, and by-address writebacks.
    slots: SlotStorage<Variable>,
    /// Integer widening, wrapping-store regions, and `u64` bit-pattern carrier state.
    int_carriers: IntCarrierState<Value>,
    /// `inf` locals whose handle copies the lowering accounts for, so an
    /// overwrite releases the old handle: every read is an operand of an
    /// arithmetic value or a copy into another tracked local.
    inf_tracked: FxHashSet<MirLocalId>,
    /// Temps whose single arithmetic result one statement copies into a local,
    /// handing over its reference.
    inf_owned_temps: FxHashSet<MirTempId>,
    /// Optional-parameter locals and scoped raw-box read mode.
    optional_reads: OptionalReadState,
    /// Device-execution state: tensor/tuple root frame, pending shape error, and omnia block routing.
    device: DeviceLowerState<Variable, Value, Block, MirPlace>,
    /// Cached Cranelift `FuncRef`s for runtime imports and direct MIR callees.
    call_refs: CallRefCache<FuncRef>,
    /// Lazy stepped-cursor walks and static conversation (`sermo`) protocol facts.
    protocol: ProtocolState,
    /// Dedicated stack slots holding fixed-width wide integer / wide bits values by slot.
    wide_stack_slots: FxHashMap<Slot, (StackSlot, u16)>,
    /// Forwarded scalar field values for proven nonescaping local two-integer records.
    /// Populated in `StructMeta::order` at `construct_stmt_idx` to preserve evaluation order
    /// and snapshot semantics; read directly by `read_projected`.
    scalar_pairs: FxHashMap<(Slot, radix_lexer::Symbol), (Value, Rep)>,
    /// Predeclared per-axis Cranelift variables for scalar-replaced `Point` carriers.
    /// Populated at construct time with snapshot semantics; read directly by `read_projected`.
    point_scalars: FxHashMap<(Slot, radix_lexer::Symbol), (Variable, Rep)>,
    /// Snapshotted words for nonescaping fixed-arity tensor coordinates.
    tensor_coordinate_words: FxHashMap<MirTempId, Vec<Value>>,
    resume: Option<resume::ResumeState>,
}

/// Seal all synthetic edges before defining the declared body.
fn lower_function(state: &mut ModuleState<'_>, function: &MirFunction) -> Lowered<()> {
    lower_function_body(state, function, None)
}

fn lower_function_body(
    state: &mut ModuleState<'_>,
    function: &MirFunction,
    resumable: Option<(FuncId, continuation_plan::ContinuationPlan)>,
) -> Lowered<()> {
    let signature = state.signature_for(function)?;
    let func_id = if let Some((id, _)) = &resumable {
        *id
    } else {
        *state
            .functions
            .get(&function.id)
            .ok_or_else(|| Decline::new("function not declared"))?
    };
    let ret_rep = rep_of(state.input.types, function.return_ty)?;
    let return_rounding =
        if ret_rep == Rep::Float && rounds_f32(state.input.types, function.return_ty) {
            ReturnRounding::F32
        } else {
            ReturnRounding::Preserve
        };
    let error_exit = match function.error_ty {
        Some(error_ty) => {
            let rep = rep_of(state.input.types, error_ty)?;
            let channel = match resolve(state.input.types, error_ty.semantic_id()) {
                Type::Primitive(Primitive::Unknown) => ErrorChannel::OpenData,
                Type::Enum(def) if state.input.structs.conversion_faults.contains(def) => {
                    ErrorChannel::Conversion(*def)
                }
                _ => ErrorChannel::Other,
            };
            ErrorExit::Failable { rep, channel }
        }
        None => ErrorExit::Infallible,
    };
    let wrapping_temps = radix_mir_core::wrapping_store_regions(function, state.input.types)
        .into_iter()
        .flat_map(|region| {
            region
                .temps
                .into_iter()
                .map(move |temp| (temp, region.width))
        })
        .collect();
    let mut context = state.module.make_context();
    context.func.signature = if resumable.is_some() {
        resume::callback_signature(state)
    } else {
        signature.clone()
    };
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let mut cfg = FunctionCfg::default();
        for block in &function.blocks {
            let created = builder.create_block();
            cfg.insert_block(block.id, created);
        }
        let entry = cfg
            .block(
                function
                    .blocks
                    .first()
                    .ok_or_else(|| Decline::new("empty function"))?
                    .id,
            )
            .ok_or_else(|| Decline::new("missing entry block"))?;
        let resume_setup = if let Some((_, plan)) = resumable {
            Some(resume::prepare(
                &mut builder,
                state,
                entry,
                &signature,
                plan,
            )?)
        } else {
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            None
        };
        let entry_params = builder.block_params(entry);
        let arena = resume_setup
            .as_ref()
            .map_or(entry_params[0], |resume| resume.arena);
        let body_mode = if function.is_generator {
            BodyMode::Generator {
                collector: resume_setup
                    .as_ref()
                    .map_or(entry_params[1], |resume| resume.sink),
            }
        } else {
            BodyMode::Ordinary
        };
        let wide_sret = if !function.is_generator && wide_limbs::is_wide_rep(ret_rep) {
            entry_params.last().copied()
        } else {
            None
        };
        let abi = FunctionAbi::new(arena, body_mode, ret_rep, return_rounding, error_exit)
            .with_wide_sret(wide_sret);
        let (inf_tracked, inf_owned_temps) = inf_tracked_locals(function, state.input.types);
        let mut protocol = ProtocolState::default();
        protocol.one_shot_sermo = conversation::one_shot_sermo_handles(function);
        protocol.async_timer_sermo = conversation::async_timer_handles(
            function,
            state.input.interner,
            &protocol.one_shot_sermo,
        );
        let mut lower = FunctionLower {
            builder,
            state,
            abi,
            return_ty: function.return_ty,
            error_ty: function.error_ty,
            arena_prev: None,
            cfg,
            slots: SlotStorage::default(),
            int_carriers: IntCarrierState::new(wrapping_temps),
            inf_tracked,
            inf_owned_temps,
            optional_reads: OptionalReadState::default(),
            device: DeviceLowerState::default(),
            call_refs: CallRefCache::default(),
            protocol,
            wide_stack_slots: FxHashMap::default(),
            scalar_pairs: FxHashMap::default(),
            point_scalars: FxHashMap::default(),
            tensor_coordinate_words: FxHashMap::default(),
            resume: resume_setup,
        };
        if lower.resume.is_some() {
            lower.initialize_resume_dispatch()?;
        }
        lower.run(function, entry)?;
        lower.builder.seal_all_blocks();
        let config = lower.state.module.isa().frontend_config();
        lower.builder.finalize(config);
    }
    #[cfg(test)]
    lower_test::capture_ir(&context.func);
    state
        .module
        .define_function(func_id, &mut context)
        .map_err(|error| {
            let name = match function.name {
                Some(name) => format!(
                    "{} (f{})",
                    state.input.interner.resolve(name),
                    function.id.0
                ),
                None => format!("f{}", function.id.0),
            };
            Decline::new(format!("cranelift: {error:?} in {name}"))
        })
}

impl FunctionLower<'_, '_> {
    /// Bind slots and parameters on the already-entered `entry` block, then translate live blocks
    /// in MIR order.
    fn run(&mut self, function: &MirFunction, entry: Block) -> Lowered<()> {
        if self.resume.is_none() {
            self.enter_function_frame()?;
        }
        if function.is_arena {
            self.enter_arena_child()?;
        }
        if self
            .state
            .input
            .device
            .is_some_and(|route| route.counted_functions.contains(&function.id))
        {
            let id = self
                .builder
                .ins()
                .iconst(types::I64, i64::from(function.id.0));
            self.call_runtime(&abi::device::STEP_ENTRY, &[id])?;
        }
        self.begin_device_blocks(function)?;

        let environment = self.state.closure_environment(function.id);
        self.declare_function_slots(function, environment.as_ref())?;
        self.declare_stepped_cursors(function)?;
        self.bind_function_params(function, entry, environment.as_ref())?;
        self.begin_tensor_roots(function, entry);

        let reachable = self.reachable_blocks(function);
        let temp_uses = fast_store::TempUses::collect(function);
        let dense_loops = if self.resume.is_some() {
            dense_loop::DenseLoops::default()
        } else {
            self.dense_loops(function, &temp_uses, &reachable)
        };
        let scalar_pair_plan = pair_scalar::ScalarPairPlan::for_function(
            function,
            self.state.input.types,
            self.state.input.structs,
        );
        let point_scalar_plan = if self.resume.is_some() {
            point_scalar::PointScalarPlan::default()
        } else {
            point_scalar::PointScalarPlan::for_function(function, self.state.input.types)
        };
        self.declare_point_scalars(&point_scalar_plan);
        for (position, block) in function.blocks.iter().enumerate() {
            let created = self.block(block.id)?;
            // With a root frame the entry block only declares and binds, then jumps to the
            // prologue; the first MIR block's statements start in the body block.
            if position != 0 || self.device.roots.is_active() {
                self.builder.switch_to_block(created);
            }
            self.device.on_block_start();
            if !reachable.contains(&block.id) {
                self.builder.ins().trap(TrapCode::unwrap_user(1));
                continue;
            }
            let coordinate_temps =
                self.fixed_tensor_coordinate_temps(&block.statements, &temp_uses);
            let mut index = 0;
            while index < block.statements.len() {
                if self.resume.is_some() {
                    self.set_resume_location(block.id, index);
                    self.statement(&block.statements[index])?;
                    index += 1;
                    continue;
                }
                if position == 0 {
                    if let Some(pair) = scalar_pair_plan.construct_at(index) {
                        self.lower_scalar_pair_construct(pair)?;
                        index += 1;
                        continue;
                    }
                    if scalar_pair_plan.is_move_stmt(index) {
                        if self.device.shape_error.is_pending() {
                            self.trap_pending_shape_error()?;
                        }
                        index += 1;
                        continue;
                    }
                }
                if let Some(point) = point_scalar_plan.construct_at(block.id, index) {
                    self.lower_point_scalar_construct(point)?;
                    index += 1;
                    continue;
                }
                if point_scalar_plan.is_move_stmt(block.id, index) {
                    if self.device.shape_error.is_pending() {
                        self.trap_pending_shape_error()?;
                    }
                    index += 1;
                    continue;
                }
                if !self.device.shape_error.is_pending()
                    && let Some(next_index) =
                        self.try_lower_trapping_exact_store(&block.statements, index, &temp_uses)?
                {
                    index = next_index;
                    continue;
                }
                if let Some(next_index) =
                    self.try_lower_policy_exact_store(&block.statements, index, &temp_uses)?
                {
                    index = next_index;
                    continue;
                }
                if let Some(next_index) =
                    self.try_lower_fast_i64_store_chain(&block.statements, index, &temp_uses)?
                {
                    index = next_index;
                    continue;
                }
                let statement = &block.statements[index];
                if let Some(plan) = dense_loops.bodies.get(&block.id)
                    && self.dense_loop_access(plan, statement)?
                {
                    index += 1;
                    continue;
                }
                if !self.device.shape_error.is_pending()
                    && let Some(consumed) =
                        self.try_dense_f64_add(&block.statements[index..], &temp_uses)?
                {
                    index += consumed;
                    continue;
                }
                if let MirStatementKind::Construct {
                    destination,
                    aggregate,
                } = &statement.kind
                    && let MirPlaceBase::Temp(temp) = destination.base
                    && coordinate_temps.contains(&temp)
                    && destination.projections.is_empty()
                {
                    if self.device.shape_error.is_pending() {
                        self.trap_pending_shape_error()?;
                    }
                    self.construct_tensor_coordinate_words(temp, aggregate)?;
                    index += 1;
                    continue;
                }
                if !self.device.shape_error.is_pending()
                    && self.scalar_wide_eligible(statement, &temp_uses)
                    && let MirStatementKind::Assign { place, value } = &statement.kind
                {
                    self.assign(place, value, true)?;
                    index += 1;
                    continue;
                }
                // MIR inserts result temps even for fill statements. Use the same exhaustive
                // result-use query as the interpreter before choosing mutation versus copy.
                if radix_mir_core::result_use::tensor_fill_result_is_dropped(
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
                index += 1;
            }
            if let Some(plan) = dense_loops.bodies.get(&block.id) {
                self.finish_dense_iteration(plan)?;
            }
            if let Some(plan) = dense_loops
                .entries
                .get(&block.id)
                .and_then(|id| dense_loops.bodies.get(id))
            {
                self.start_dense_loop(plan);
            }
            self.terminator(&block.terminator)?;
        }
        self.finish_tensor_roots()
    }

    /// Evaluate both fields of a proven local integer pair in schema order and snapshot them
    /// as SSA values, eliminating runtime record allocation and initialization.
    fn lower_scalar_pair_construct(&mut self, pair: &pair_scalar::EligiblePair) -> Lowered<()> {
        if self.device.shape_error.is_pending() {
            self.trap_pending_shape_error()?;
        }
        let carrier = match pair.carrier {
            pair_scalar::SlotId::Local(id) => Slot::Local(id),
            pair_scalar::SlotId::Temp(id) => Slot::Temp(id),
        };
        // WHY: Evaluate both field operands strictly in `StructMeta::order` at
        // `construct_stmt_idx` (never lazily at read sites) so fallible initializers
        // trap in the exact same order and subsequent mutations of source locals do
        // not affect the snapshotted field values.
        for field in &pair.fields {
            let (value, rep) = self.element_operand(&field.operand, field.ty)?;
            self.scalar_pairs
                .insert((carrier, field.name), (value, rep));
        }
        Ok(())
    }

    /// Forward a direct field read on a scalar-replaced local integer pair.
    pub(super) fn scalar_pair_field_read(&self, place: &MirPlace) -> Option<(Value, Rep)> {
        let [MirProjection::Field(field)] = place.projections.as_slice() else {
            return None;
        };
        self.scalar_pairs
            .get(&(Self::base_slot(place), *field))
            .copied()
    }

    /// Predeclare one Cranelift variable per `(carrier, axis)` for every eligible `Point`.
    fn declare_point_scalars(&mut self, plan: &point_scalar::PointScalarPlan) {
        for point in plan.constructs() {
            let carrier = match point.carrier {
                pair_scalar::SlotId::Local(id) => Slot::Local(id),
                pair_scalar::SlotId::Temp(id) => Slot::Temp(id),
            };
            for axis in &point.axes {
                if let Some(cl) = axis.rep.cl_type() {
                    let var = self.builder.declare_var(cl);
                    self.point_scalars
                        .insert((carrier, axis.name), (var, axis.rep));
                }
            }
        }
    }

    /// Snapshot each axis operand of an eligible `Point` in declaration order into its
    /// predeclared Cranelift variable, avoiding `LIST_NEW` and per-axis `LIST_PUSH` calls.
    fn lower_point_scalar_construct(&mut self, point: &point_scalar::EligiblePoint) -> Lowered<()> {
        if self.device.shape_error.is_pending() {
            self.trap_pending_shape_error()?;
        }
        let carrier = match point.carrier {
            pair_scalar::SlotId::Local(id) => Slot::Local(id),
            pair_scalar::SlotId::Temp(id) => Slot::Temp(id),
        };
        for axis in &point.axes {
            let (value, _rep) = self.element_operand(&axis.operand, axis.ty)?;
            let &(var, _declared_rep) = self
                .point_scalars
                .get(&(carrier, axis.name))
                .ok_or_else(|| Decline::new("missing scalar point axis variable"))?;
            self.builder.def_var(var, value);
        }
        Ok(())
    }

    /// Forward a direct `[Field(axis)]` read on a scalar-replaced `Point` carrier.
    pub(super) fn point_scalar_field_read(&mut self, place: &MirPlace) -> Option<(Value, Rep)> {
        let [MirProjection::Field(field)] = place.projections.as_slice() else {
            return None;
        };
        let &(var, rep) = self.point_scalars.get(&(Self::base_slot(place), *field))?;
        Some((self.builder.use_var(var), rep))
    }

    /// Record before fitting storage; copy register aggregates, unbox proven union reads.
    fn assign(&mut self, place: &MirPlace, value: &MirValue, scalar_wide: bool) -> Lowered<()> {
        let target_ty = self.place_type(place)?;
        let target_rep = if place.projections.is_empty() {
            self.place_slot(place)?.1
        } else {
            rep_of(self.state.input.types, target_ty)?
        };
        if target_rep == Rep::ByteRef {
            let MirValueKind::Operand(operand) = &value.kind else {
                return Err(Decline::new("byte-list carrier assignment"));
            };
            let (kind, handle) = self.byte_ref_operand(operand)?;
            let (kind_var, handle_var, _) = self
                .slots
                .pair(Self::base_slot(place))
                .ok_or_else(|| Decline::new("byte-list carrier slot"))?;
            self.builder.def_var(kind_var, kind);
            self.builder.def_var(handle_var, handle);
            self.cfg
                .define_value_pair(value.id, Some(kind), Some(handle), Rep::ByteRef, value.ty);
            return Ok(());
        }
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
                flavor: radix_mir_core::MirConversionFlavor::Runtime,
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
            self.cfg
                .define_value(value.id, Some(computed), rep, value.ty);
            return Ok(());
        }
        let (computed, rep) = match (&value.kind, target_rep) {
            (MirValueKind::Operand(MirOperand::Constant(constant)), Rep::Bits(width))
                if width.is_wide() =>
            {
                (
                    Some(self.wide_limbs_constant(constant, width.bits_u16(), false, true)?),
                    Rep::Bits(width),
                )
            }
            (MirValueKind::Operand(MirOperand::Constant(constant)), Rep::Bits(width)) => {
                (Some(self.bits_constant(constant)?), Rep::Bits(width))
            }
            (MirValueKind::Operand(MirOperand::Constant(constant)), Rep::WideInt(width)) => {
                let bits = width
                    .int_bit_width()
                    .ok_or_else(|| Decline::new("wide constant width missing"))?;
                (
                    Some(self.wide_limbs_constant(constant, bits, width.is_signed_int(), false)?),
                    Rep::WideInt(width),
                )
            }
            (MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))), Rep::Complex) => {
                let format = self
                    .state
                    .input
                    .types
                    .complex_float_format(target_ty.semantic_id())
                    .unwrap_or(radix_types::FloatFormat::F64);
                let zero = self.builder.ins().f64const(0.0);
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                let pair = self
                    .call_runtime(&abi::COMPLEX_NEW, &[zero, zero, fmt])?
                    .ok_or_else(|| Decline::new("complex zero fill result"))?;
                (Some(pair), Rep::Complex)
            }
            (MirValueKind::Operand(MirOperand::Constant(_)), Rep::Complex) => {
                // Other constants are not valid complex fill values.
                return Err(crate::lower::decline_not_yet!(
                    "complex_constant_fill",
                    "constant fill into a complex cell"
                ));
            }
            (MirValueKind::Binary { op, lhs, rhs }, Rep::WideInt(width)) if scalar_wide => (
                Some(self.scalar_wide_into(place, *op, lhs, rhs, width)?),
                target_rep,
            ),
            _ => match self.checked_wrapping_product(place, value, target_rep)? {
                Some((computed, rep)) => (Some(computed), rep),
                None => self.value(value)?,
            },
        };
        self.cfg.define_value(value.id, computed, rep, value.ty);
        if rep == Rep::Tensor
            && let Some(handle) = computed
        {
            self.device.roots.record_block_tensor(handle);
        }
        // A stack-carried wide-integer handle assigned node-free into an integer slot must
        // first pass the runtime narrow store (destination bounds, wrapping/saturating policy,
        // trapping overflow): the handle is a limbs address, so the integer fit arms below
        // would otherwise store the address itself, and coercion declines the mismatch.
        // Projected destinations use their own target type and store path; wide destinations
        // keep coercion.
        let (computed, rep) = if let (Some(handle), Rep::WideInt(_)) = (computed, rep)
            && target_rep == Rep::Int
        {
            let converted = self.wide_limbs_siteless_narrow_store(place, target_ty, handle)?;
            self.cfg
                .define_value(value.id, Some(converted), Rep::Int, value.ty);
            (Some(converted), Rep::Int)
        } else {
            (computed, rep)
        };
        let computed = match computed {
            Some(computed)
                if rep == Rep::Int && !matches!(target_rep, Rep::Inf | Rep::WideInt(_)) =>
            {
                let wide = place.projections.is_empty()
                    && self.int_carriers.is_wide_slot(Self::base_slot(place));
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
                    && is_trapping_u64(resolve(self.state.input.types, target_type.semantic_id()));
                // Folded ranged stores arrive as already-policy-fitted constants. Preserve
                // their unsigned pattern when placing them in a narrow typed temporary.
                let ranged_u64 = !wide
                    && self.is_wide(computed)
                    && matches!(
                        resolve(self.state.input.types, target_type.semantic_id()),
                        Type::RangedInt {
                            width: NumericWidth::U64,
                            ..
                        } | Type::WitnessRangedInt {
                            width: NumericWidth::U64,
                            ..
                        }
                    );
                let mutable_u64_parameter = unsigned_u64
                    && matches!(
                        &place.base,
                        MirPlaceBase::Local(id) if self.int_carriers.is_mutable_u64_param(*id)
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
                } else if ranged_u64 {
                    Some(self.u64_pattern(computed)?)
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
        let computed = match resolve(
            self.state.input.types,
            self.place_type(place)?.semantic_id(),
        ) {
            Type::Vector(..) => {
                let Some(value) = computed else {
                    return Err(Decline::new("unit vector assignment"));
                };
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
                self.call_runtime(&abi::DUPLICATE, &[tag, value])?
            }
            Type::Matrix(..) => {
                let Some(value) = computed else {
                    return Err(Decline::new("unit matrix assignment"));
                };
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_MATRIX);
                self.call_runtime(&abi::DUPLICATE, &[tag, value])?
            }
            _ => computed,
        };
        if !place.projections.is_empty() {
            let Some(computed) = computed else {
                return Err(Decline::new("unit element store"));
            };
            let computed = if rep == Rep::Opt
                && matches!(&value.kind, MirValueKind::Operand(operand) if self.json_transfer_type(operand).is_ok_and(|source| self.json_to_optional(target_ty, source)))
            {
                self.narrowed_optional_json(computed)?
            } else if rep == Rep::Opt
                && matches!(&value.kind, MirValueKind::Operand(operand) if self.json_transfer_type(operand).is_ok_and(|source| self.json_to_optional(source, target_ty)))
            {
                self.wrap_optional_json(computed)?
            } else if target_rep == Rep::Opt && rep != Rep::Opt && rep != Rep::Unit {
                match &value.kind {
                    MirValueKind::Operand(operand) => self.wrap_some_operand(
                        operand,
                        computed,
                        rep,
                        Some(value.ty),
                        Some(target_ty),
                    )?,
                    _ => self.wrap_some_typed(computed, rep, value.ty)?,
                }
            } else {
                self.coerce(computed, rep, target_rep)?
            };
            return self.write_projected(place, computed, target_rep);
        }
        let (variable, slot_rep) = self.place_slot(place)?;
        if let Some(computed) = computed {
            let computed = if rep == Rep::Opt
                && matches!(&value.kind, MirValueKind::Operand(operand) if self.json_transfer_type(operand).is_ok_and(|source| self.json_to_optional(target_ty, source)))
            {
                self.narrowed_optional_json(computed)?
            } else if rep == Rep::Opt
                && matches!(&value.kind, MirValueKind::Operand(operand) if self.json_transfer_type(operand).is_ok_and(|source| self.json_to_optional(source, target_ty)))
            {
                self.wrap_optional_json(computed)?
            } else if rep == Rep::Opt && slot_rep != Rep::Opt && self.reads_union(value) {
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
                            Primitive::Int,
                            NumericWidth::I8
                                | NumericWidth::I16
                                | NumericWidth::I32
                                | NumericWidth::I64
                                | NumericWidth::SignedBits(_)
                        )
                    );
                    self.extend_pattern(computed, width, signed)
                } else {
                    self.coerce(computed, rep, slot_rep)?
                }
            } else if slot_rep == Rep::Opt && rep != Rep::Opt && rep != Rep::Unit {
                let target_ty = self.place_type(place).ok();
                match &value.kind {
                    MirValueKind::Operand(operand) => {
                        self.wrap_some_operand(operand, computed, rep, Some(value.ty), target_ty)?
                    }
                    _ => self.wrap_some_typed(computed, rep, value.ty)?,
                }
            } else {
                self.coerce(computed, rep, slot_rep)?
            };
            let computed = if scalar_wide {
                computed
            } else {
                self.copy_wide_into_place(place, computed, slot_rep)?
            };
            if let Some(local_id) = self.inf_release_on_overwrite(place, value) {
                // The right-hand side is in `computed`: release the old handle only
                // now, after every read of it, then store the new handle and retain
                // a copy for the destination.
                let previous = self.builder.use_var(variable);
                self.call_runtime(&abi::INF_RELEASE, &[previous])?;
                self.define_slot(variable, computed);
                let copy = match &value.kind {
                    MirValueKind::Operand(MirOperand::Place(source)) => Some(matches!(
                        source.base,
                        MirPlaceBase::Local(id) if id == local_id
                    )),
                    MirValueKind::Operand(MirOperand::Temp(id)) => {
                        Some(self.inf_owned_temps.contains(id))
                    }
                    _ => None,
                };
                // A copy retains the handle it reads, unless it is the local's own
                // handle or a single-use result temp handing over its reference.
                if copy == Some(false) {
                    self.call_runtime(&abi::INF_RETAIN, &[computed])?;
                }
                return Ok(());
            }
            self.define_slot(variable, computed);
        }
        Ok(())
    }

    /// Whether `place` is a tracked `inf` local this assignment overwrites, and
    /// the value is a shape whose reads the tracking accounts for.
    fn inf_release_on_overwrite(&self, place: &MirPlace, value: &MirValue) -> Option<MirLocalId> {
        let MirPlaceBase::Local(id) = place.base else {
            return None;
        };
        if !self.inf_tracked.contains(&id) {
            return None;
        }
        match &value.kind {
            MirValueKind::Binary { .. } => Some(id),
            MirValueKind::Operand(MirOperand::Place(source))
                if source.projections.is_empty()
                    && matches!(source.base, MirPlaceBase::Local(src) if src == id) =>
            {
                None
            }
            MirValueKind::Operand(
                MirOperand::Place(_) | MirOperand::Temp(_) | MirOperand::Constant(_),
            ) => Some(id),
            _ => None,
        }
    }

    /// Projected call results use scratch slots; unsupported aggregates decline.
    fn statement(&mut self, statement: &MirStatement) -> Lowered<()> {
        // A shape obligation is recoverable only when it immediately guards a failable call.
        // Any intervening statement preserves the interpreter's fatal-check behavior.
        if self.device.shape_error.is_pending() {
            self.trap_pending_shape_error()?;
        }
        match &statement.kind {
            MirStatementKind::Assign { place, value } => self.assign(place, value, false),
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
                MirAggregateKind::Point => self.construct_point(destination, aggregate),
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

    /// Preserve bounded exact multiplication when an inferred wide product feeds a
    /// narrow wrapping store. Explicitly wide operands keep the wide-limb route.
    fn checked_wrapping_product(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
        target_rep: Rep,
    ) -> Lowered<Option<(Value, Rep)>> {
        if place.projections.is_empty()
            && let MirPlaceBase::Temp(temp) = place.base
            && self
                .int_carriers
                .wrapping_width(temp)
                .is_some_and(|width| width.int_bit_width().is_some_and(|bits| bits <= 64))
            && let Rep::WideInt(width) = target_rep
            && rep_of(self.state.input.types, value.ty)? == target_rep
            && let MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs,
                rhs,
            } = &value.kind
            && self.bounded_product_operand(lhs)
            && self.bounded_product_operand(rhs)
        {
            let (a, _) = self.scalar_wide(lhs)?;
            let (b, _) = self.scalar_wide(rhs)?;
            let product = self.wide_arithmetic(MirBinOp::Mul, a, b)?;
            let bits = width
                .int_bit_width()
                .ok_or_else(|| Decline::new("wide integer result width missing"))?;
            let handle =
                self.wide_limbs_operand(product, Rep::Int, bits, width.is_signed_int(), false)?;
            return Ok(Some((handle, target_rep)));
        }
        Ok(None)
    }

    /// Admit fixed-width operands and checked exact temporaries; wider leaves retain
    /// their normal route rather than being narrowed before multiplication.
    fn bounded_product_operand(&self, operand: &MirOperand) -> bool {
        if matches!(
            operand,
            MirOperand::Constant(MirConstant::Int(_) | MirConstant::UInt(_))
        ) {
            return true;
        }
        self.operand_type(operand).is_ok_and(|ty| {
            let width = match resolve(self.state.input.types, ty.semantic_id()) {
                // A claimed bare-integer temporary was computed on the checked
                // exact path; it can include values up to u64::MAX.
                Type::Primitive(Primitive::Int | Primitive::Signed) => {
                    let temp = match operand {
                        MirOperand::Temp(temp) => Some(*temp),
                        MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Temp(temp),
                            projections,
                        }) if projections.is_empty() => Some(*temp),
                        _ => None,
                    };
                    return temp
                        .is_some_and(|temp| self.int_carriers.wrapping_width(temp).is_some());
                }
                Type::SizedNumeric(Primitive::Int, width)
                | Type::ModularWord(width)
                | Type::SaturatingWord(width)
                | Type::RangedInt { width, .. }
                | Type::WitnessRangedInt { width, .. } => *width,
                _ => return false,
            };
            width.int_bit_width().is_some_and(|bits| bits <= 64)
        })
    }

    /// Select computation and round typed floats; unit has no value, tensor extents decline.
    fn value(&mut self, value: &MirValue) -> Lowered<(Option<Value>, Rep)> {
        if let Some(reduction) = self.word_reduction(value.ty)
            && let Some((computed, rep)) = self.word_value(value, reduction)?
        {
            return Ok((Some(computed), rep));
        }
        // A wrapping destination does not permit reducing exact intermediates: each must
        // satisfy the exact interval before the final store applies its word policy.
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
                if *op == MirUnOp::BitNot && rep_of(self.state.input.types, value.ty)? == Rep::Inf {
                    let (integer, rep) = self.scalar_wide(operand)?;
                    let (inverted, rep) = self.inf_bitnot(integer, rep)?;
                    return Ok((Some(inverted), rep));
                }
                if let Rep::WideInt(width) = rep_of(self.state.input.types, value.ty)? {
                    let (computed, rep) = self.wide_limbs_unary(*op, operand, width)?;
                    return Ok((Some(computed), rep));
                }
                if let Rep::Bits(width) = rep_of(self.state.input.types, value.ty)?
                    && width.is_wide()
                {
                    let (computed, rep) = self.wide_bits_unary(*op, operand, width)?;
                    return Ok((Some(computed), rep));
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

    /// Emit CFG exits/status tuples/writeback; failable generators return status and error bits.
    /// Unreachable traps.
    fn terminator(&mut self, terminator: &MirTerminator) -> Lowered<()> {
        if self.device.shape_error.is_pending()
            && !matches!(terminator.kind, MirTerminatorKind::TryCall { .. })
        {
            self.trap_pending_shape_error()?;
        }
        match &terminator.kind {
            MirTerminatorKind::Return(_) if self.abi.is_generator() => self.return_from_generator(),
            MirTerminatorKind::Return(value) => {
                let mut results = Vec::new();
                if self.abi.is_failable() {
                    results.push(self.builder.ins().iconst(types::I8, 0));
                }
                let mut child = None;
                if self.abi.ret_rep() == Rep::ByteRef {
                    if self.arena_prev.is_some() {
                        return Err(Decline::new("arena function returning borrowed byte ref"));
                    }
                    let operand = value
                        .as_ref()
                        .ok_or_else(|| Decline::new("byte-list carrier return"))?;
                    let (kind, handle) = self.byte_ref_operand(operand)?;
                    results.extend([kind, handle]);
                } else if let Some(operand) = value
                    && let (Some(value), have) = self.returned_value(operand)?
                {
                    let value = if have == Rep::Opt
                        && self
                            .json_transfer_type(operand)
                            .is_ok_and(|source| self.json_to_optional(self.return_ty, source))
                    {
                        self.narrowed_optional_json(value)?
                    } else if have == Rep::Opt
                        && self
                            .json_transfer_type(operand)
                            .is_ok_and(|source| self.json_to_optional(source, self.return_ty))
                    {
                        self.wrap_optional_json(value)?
                    } else if self.abi.ret_rep() == Rep::Opt
                        && have != Rep::Opt
                        && have != Rep::Unit
                    {
                        self.wrap_some_operand(operand, value, have, None, Some(self.return_ty))?
                    } else {
                        self.coerce(value, have, self.abi.ret_rep())?
                    };
                    if let Some(sret) = self.abi.wide_sret() {
                        let bits = wide_limbs::wide_rep_bits(self.abi.ret_rep()).unwrap_or(128);
                        self.copy_wide_to_addr(sret, value, bits)?;
                        child = self.detach_arena_child()?;
                    } else {
                        let value = if self.abi.return_rounding() == ReturnRounding::F32 {
                            self.round_f32_keeping_nan(value)
                        } else {
                            value
                        };
                        child = self.detach_arena_child()?;
                        let value = match child {
                            Some(child) => self.promote_value_for_arena(
                                child,
                                value,
                                self.abi.ret_rep(),
                                Some(self.return_ty),
                            )?,
                            None => value,
                        };
                        results.push(value);
                    }
                } else {
                    child = self.detach_arena_child()?;
                }
                if self.abi.is_failable() {
                    results.push(self.builder.ins().iconst(types::I64, 0));
                }
                self.finish_stepped_cursors()?;
                self.leave_tensor_roots()?;
                self.write_back_pointer_params()?;
                if let Some(child) = child {
                    self.release_arena_child(child)?;
                }
                self.leave_call_depth()?;
                self.builder.ins().return_(&results);
                Ok(())
            }
            MirTerminatorKind::ReturnError(operand) => {
                let Some(error_rep) = self.abi.error_rep() else {
                    return Err(Decline::new("error return outside a failable function"));
                };
                let (value, have) = self.scalar(operand)?;
                let value = self.coerce(value, have, error_rep)?;
                let payload = self.element_bits(value, error_rep)?;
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
                (Rep::Text, Rep::Text) => self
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
                (Rep::WideInt(_), Rep::Inf) => {
                    let value = self.inf_operand(value, rep)?;
                    let order = self
                        .call_runtime(&abi::INF_COMPARE, &[value, literal])?
                        .ok_or_else(|| Decline::new("inf comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::WideInt(w), Rep::Int | Rep::WideInt(_)) => {
                    let bits = w
                        .int_bit_width()
                        .ok_or_else(|| Decline::new("wide switch width missing"))?;
                    let literal = self.wide_limbs_operand(
                        literal,
                        literal_rep,
                        bits,
                        w.is_signed_int(),
                        false,
                    )?;
                    let order = self
                        .call_runtime(&abi::WIDE_LIMBS_CMP, &[value, literal])?
                        .ok_or_else(|| Decline::new("wide comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Bits(w), Rep::Int | Rep::Inf | Rep::Bits(_)) if w.is_wide() => {
                    let literal =
                        self.wide_limbs_operand(literal, literal_rep, w.bits_u16(), false, true)?;
                    let order = self
                        .call_runtime(&abi::WIDE_LIMBS_CMP, &[value, literal])?
                        .ok_or_else(|| Decline::new("wide bits comparison result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    self.builder.ins().icmp(IntCC::Equal, order, zero)
                }
                (Rep::Bits(w), Rep::Int) => {
                    let value = self.mask_pattern(value, w);
                    let value = self.builder.ins().uextend(types::I128, value);
                    let literal = if self.is_wide(literal) {
                        literal
                    } else {
                        self.builder.ins().sextend(types::I128, literal)
                    };
                    self.builder.ins().icmp(IntCC::Equal, value, literal)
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
                (Rep::PackedBytes, Rep::PackedBytes) => self
                    .call_runtime(&abi::PACKED_BYTE_LIST_EQ, &[value, literal])?
                    .ok_or_else(|| Decline::new("packed byte list equality result"))?,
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
        self.cfg
            .block(id)
            .ok_or_else(|| Decline::new("unknown block"))
    }
}

#[cfg(test)]
#[path = "lower_test.rs"]
pub(super) mod lower_test;

#[cfg(test)]
#[path = "lower/char_classification_dispatch_test.rs"]
mod char_classification_dispatch_test;

#[cfg(test)]
#[path = "lower/set_relation_dispatch_test.rs"]
mod set_relation_dispatch_test;

#[cfg(test)]
#[path = "lower/union_rep_test.rs"]
mod union_rep_test;

#[cfg(test)]
#[path = "lower/byte_list_carrier_test.rs"]
mod byte_list_carrier_test;

#[cfg(test)]
#[path = "lower/inf_loop_reclaim_test.rs"]
mod inf_loop_reclaim_test;

#[cfg(test)]
#[path = "lower_test/answer_routes_test.rs"]
mod answer_routes_test;

#[cfg(test)]
#[path = "lower/bits_switch_test.rs"]
mod bits_switch_test;

#[cfg(test)]
#[path = "lower/text_bytes_view_test.rs"]
mod text_bytes_view_test;

#[cfg(test)]
#[path = "lower/pair_scalar_lowering_test.rs"]
mod pair_scalar_lowering_test;
#[cfg(test)]
#[path = "lower/point_scalar_lowering_test.rs"]
mod point_scalar_lowering_test;

pub(crate) use jit::lower_library_for_target;

#[cfg(test)]
#[path = "lower/function_index_test.rs"]
mod function_index_test;
