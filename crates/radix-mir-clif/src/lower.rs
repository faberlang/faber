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
//! `abi.rs` owns runtime signatures/tags. Concern modules handle function frames, calls,
//! operands, options, runtime effects, conversations, display, stores, devices and arithmetic;
//! sibling modules cover closures, collections, conversions, decimal methods, lifts and wide
//! arithmetic. `entry_shims.rs` wraps entries and `jit.rs` finishes objects/images.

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
    MirCallee, MirCaptureMode, MirClosureEnvironment, MirClosureEnvironmentId, MirCollectionOp,
    MirConstant, MirConversion, MirDiagnosticKind, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocalId, MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp, MirParamMode,
    MirPlace, MirPlaceBase, MirProgram, MirProjection, MirProviderKind, MirRuntimeCall, MirSermoOp,
    MirShapeCheck, MirStatement, MirStatementKind, MirSwitchCase, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{
    BitsWidth, MirMathFunction, NumericWidth, Primitive, SemanticMutability, Type, TypeId,
    TypeTable,
};

use crate::abi::{self, AbiTy, RuntimeSymbol};
pub(crate) use wide::PatternFacts;

mod arith;
mod call;
mod closure;
mod collections;
mod conversation;
mod convert;
mod decimal_methods;
mod device;
mod display;
mod entry_shims;
mod frame;
mod jit;
mod operand;
mod option;
mod runtime;
mod slots;
mod store;
pub(crate) use jit::jit_libcall_symbols;
mod lift;
mod place;
mod wide;
/// Shared conversion classification implemented in `lower/convert.rs`.
pub(crate) use convert::{
    byte_element, bytes_tensor_conversion, bytes_u64_read, flat_tensor_conversion, member_tests,
    numeric_conversion, sequence_conversion, tensor_array_conversion, u64_to_trapping_int,
};
/// Entry-surface selection implemented in `lower/jit.rs`.
pub(crate) use jit::EntryMode;
/// Host assembly and finalized-image APIs implemented in `lower/jit.rs`.
pub use jit::{JitProgram, lower_program, lower_program_jit};

/// The exact-value plan for a function's `b64 ↦ u64` conversions, with the temporaries that stay
/// `I128` (`wide_temps`) and, when every conversion's flow stays exact, the slots of the plan.
///
/// A raw 64-bit pattern read as `u64` can exceed `i64::MAX`, so the conversion is admitted only
/// where `wide::bit_pattern_flow` shows the value reaches nothing that would narrow it. The plan
/// is void if one of its slots is a parameter, a closure cell or an environment slot, none of
/// which can be declared `I128`. A function with no such conversion has an empty plan.
fn bit_pattern_plan(
    table: &TypeTable,
    function: &MirFunction,
    cells: &FxHashSet<Slot>,
    environments: &FxHashSet<Slot>,
    environment_local: Option<MirLocalId>,
    facts: &PatternFacts,
    may_return: bool,
) -> (FxHashSet<MirTempId>, Option<FxHashSet<Slot>>) {
    let destinations = wide::bit_pattern_destinations(table, function, facts);
    let wide_temps = wide::wide_temps(table, function, &destinations.clone().unwrap_or_default());
    let plan = destinations
        .and_then(|destinations| {
            wide::bit_pattern_flow(
                table,
                function,
                &destinations,
                &wide_temps,
                facts,
                may_return,
            )
        })
        .filter(|plan| {
            plan.iter().all(|slot| {
                !cells.contains(slot)
                    && !environments.contains(slot)
                    && match slot {
                        Slot::Local(id) => {
                            !function.params.iter().any(|param| param.local == *id)
                                && environment_local != Some(*id)
                        }
                        Slot::Temp(_) => true,
                    }
            })
        });
    (wide_temps, plan)
}

/// Whether every `b64 ↦ u64` conversion in `function` keeps an exact flow, as lowering will plan
/// it; the capability pass uses this to name the conversion a gap only where lowering declines it.
pub(crate) fn bit_pattern_admitted(
    table: &TypeTable,
    function: &MirFunction,
    facts: &PatternFacts,
) -> bool {
    if wide::bit_pattern_destinations(table, function, facts).is_some_and(|found| found.is_empty())
    {
        return true;
    }
    let (cells, environments) = closure::construction_slots(function);
    bit_pattern_plan(
        table,
        function,
        &cells,
        &environments,
        None,
        facts,
        facts.returns(function.id),
    )
    .1
    .is_some()
}

impl PatternFacts {
    /// Collect the functions of `program` that pass an exact `u64` as its pattern.
    ///
    /// A parameter qualifies when it is read only by range-checked conversions to an integer; a
    /// function returns a pattern when its result is an exact flow of a `b64 ↦ u64` conversion
    /// or a byte-list read. Both are properties of the callee body alone, so the facts need no
    /// fixed point; a caller that cannot keep the value exact declines instead.
    pub(crate) fn of_program(table: &TypeTable, program: &MirProgram) -> Self {
        let mut facts = Self::default();
        for function in &program.functions {
            let (cells, environments) = closure::construction_slots(function);
            for index in 0..function.params.len() {
                if wide::u64_pattern_param(table, function, index, &cells) {
                    facts.params.insert((function.id, index));
                }
            }
            if function.is_generator || !wide::is_u64_sized(table, function.return_ty) {
                continue;
            }
            let none = Self::default();
            let (_, plan) =
                bit_pattern_plan(table, function, &cells, &environments, None, &none, true);
            if plan.is_some_and(|plan| wide::returns_tracked(function, &plan)) {
                facts.returns.insert(function.id);
            }
        }
        facts
    }
}

/// First lowering/dependency refusal; partial output must be discarded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decline {
    /// Unsupported shape or Cranelift error text, not a stable diagnostic code.
    pub shape: String,
}

impl Decline {
    /// Construct a refusal; do not emit diagnostics.
    pub(crate) fn new(shape: impl Into<String>) -> Self {
        Self {
            shape: shape.into(),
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
    /// MIR handler routes to refuse: native conversations cannot dispatch them.
    pub handler_routes: FxHashSet<String>,
    /// Capture layouts by program-local environment ID; required by closure operations.
    pub environments: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironment>,
}

/// Mutable address passing requires a supported non-unit carrier.
fn pointer_rep(table: &TypeTable, ty: MirType) -> bool {
    rep_of(table, ty).is_ok_and(|rep| rep != Rep::Unit)
}

/// Non-generator mutable parameters use copy-in/copy-out addresses.
fn pointer_param(table: &TypeTable, function: &MirFunction, index: usize) -> bool {
    !function.is_generator
        && function
            .params
            .get(index)
            .is_some_and(|param| param.mode == MirParamMode::MutRef && pointer_rep(table, param.ty))
}

/// Whole-local writes cannot use handle-only reference passing.
fn rebinds_local(function: &MirFunction, id: MirLocalId) -> bool {
    let whole = |place: &MirPlace| {
        place.projections.is_empty()
            && matches!(place.base, MirPlaceBase::Local(found) if found == id)
    };
    function.blocks.iter().any(|block| {
        block
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                MirStatementKind::Assign { place, .. } => whole(place),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => {
                    destination.as_ref().is_some_and(whole)
                }
                MirStatementKind::Construct { destination, .. } => whole(destination),
            })
            || match &block.terminator.kind {
                MirTerminatorKind::TryCall {
                    destination,
                    error_place,
                    ..
                } => destination.as_ref().is_some_and(whole) || whole(error_place),
                _ => false,
            }
    })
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
    /// Tagged list; whole-vector stores copy this carrier.
    List,
    /// Record/environment handle.
    Record,
    /// Runtime map handle with tagged keys and values.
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
        Type::Struct(_) | Type::Enum(_) | Type::Interface(_) => Ok(Rep::Record),
        Type::Map(key, value) => {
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
                return Err(Decline::new("nested optional value"));
            }
            rep_of(table, MirType::semantic(*inner))?;
            Ok(Rep::Opt)
        }
        Type::Vector(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Cursor(element) => {
            rep_of(table, MirType::semantic(*element))?;
            Ok(Rep::List)
        }
        Type::Intervallum(element, _) => match resolve(table, *element) {
            Type::Primitive(Primitive::Numerus) => Ok(Rep::Tuple),
            _ => Err(Decline::new("interval of non-integers")),
        },
        Type::BoundedOcteti { .. } | Type::Primitive(Primitive::Octeti) => {
            convert::byte_element(table).ok_or_else(|| Decline::new("byte buffer element"))?;
            Ok(Rep::List)
        }
        // Only mutable handle kinds preserve aliasing without a separate reference carrier.
        Type::Ref(SemanticMutability::Mutable, inner) => {
            match rep_of(table, MirType::semantic(*inner))? {
                rep @ (Rep::List | Rep::Record | Rep::Map | Rep::Set) => Ok(rep),
                _ => Err(Decline::new("reference value")),
            }
        }
        // Async calls complete eagerly; promises and read-only borrows carry their payload.
        Type::Promissum(inner) | Type::Ref(_, inner) => rep_of(table, MirType::semantic(*inner)),
        Type::Primitive(
            Primitive::Nihil | Primitive::Ignotum | Primitive::Json | Primitive::Valor,
        ) => Ok(Rep::Opt),
        Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Ok(Rep::Ins),
        Type::Primitive(Primitive::Vacuum | Primitive::Numquam) => Ok(Rep::Unit),
        Type::SizedNumeric(Primitive::Numerus, width) => match width {
            NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64 => Ok(Rep::Int),
            NumericWidth::D64 => Ok(Rep::Dec),
            NumericWidth::Inf => Ok(Rep::Inf),
            _ => Err(Decline::new("sized integer value")),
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
        Type::SizedNumeric(Primitive::Fractus, _) => Err(Decline::new("narrow float value")),
        // A dense tensor is a bridge registry handle; the element selects the dense cell
        // kind both the creation call and the bridge agree on. Matrix, sparse and atomic
        // device values have no bridge carrier and keep falling through.
        Type::Tensor(element, _) if dense_kind_code(table, *element).is_some() => Ok(Rep::Tensor),
        _ => Err(Decline::new("non-scalar value")),
    }
}

/// Dense backing-kind code for a tensor element, or `None` when the element has no dense
/// carrier. Mirrors the runner's dense-kind derivation (aliases peel; booleans, floats by
/// width, and the integer widths with a dense cell participate; everything else does not)
/// over the wire codes documented in [`crate::abi::device`].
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
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64) => {
            Some(device_abi::DENSE_KIND_I64)
        }
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U8) => Some(device_abi::DENSE_KIND_U8),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32) => {
            Some(device_abi::DENSE_KIND_U32)
        }
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64) => {
            Some(device_abi::DENSE_KIND_U64)
        }
        _ => None,
    }
}

/// Narrow declared floats round through binary32, not their `f64` carrier.
fn rounds_f32(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(table, ty.semantic_id()),
        Type::SizedNumeric(Primitive::Fractus, width) if *width != NumericWidth::F64
    )
}

/// Refuse none/dynamic/optional/bits/nested-union members.
fn union_rep(table: &TypeTable, members: &[TypeId]) -> Lowered<Rep> {
    for member in members {
        if matches!(
            resolve(table, *member),
            Type::Primitive(
                Primitive::Nihil | Primitive::Ignotum | Primitive::Json | Primitive::Valor
            ) | Type::Option(_)
                | Type::Bits(_)
                | Type::Union(_)
        ) {
            return Err(Decline::new("union member"));
        }
        rep_of(table, MirType::semantic(*member))?;
    }
    Ok(Rep::Opt)
}

/// Refuse generic/async/generator signatures or unsupported components.
fn function_rep(table: &TypeTable, signature: &radix_types::FuncSig) -> Lowered<Rep> {
    if !signature.type_params.is_empty() || signature.is_async || signature.is_generator {
        return Err(Decline::new("function value"));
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

/// Use the ISA pointer type for runtime pointer parameters.
fn abi_ty(ty: AbiTy, pointer: ClType) -> ClType {
    match ty {
        AbiTy::I8 => types::I8,
        AbiTy::I32 => types::I32,
        AbiTy::I64 => types::I64,
        AbiTy::F64 => types::F64,
        AbiTy::Ptr => pointer,
    }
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
    sermo_handles: FxHashSet<TypeId>,
    /// Which functions pass an exact `u64` across a call as its pattern.
    patterns: PatternFacts,
}

impl ModuleState<'_> {
    /// Whether `function` is a device dispatch target: never emitted, always routed
    /// through the bridge's device-call symbol. No device route means no targets.
    fn device_target(&self, function: MirFunctionId) -> bool {
        self.input
            .device
            .is_some_and(|device| device.dispatch_targets.contains(&function))
    }
}

/// Use `SermoOpen` result types as conversation identities.
fn sermo_handle_types(program: &MirProgram) -> FxHashSet<TypeId> {
    let mut handles = FxHashSet::default();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && matches!(call.intrinsic, MirIntrinsic::SermoOpen)
                {
                    handles.insert(call.return_ty.semantic_id());
                }
            }
        }
    }
    handles
}

impl ModuleState<'_> {
    /// Resolve aliases before testing collected conversation identities.
    fn is_sermo_handle(&self, ty: MirType) -> bool {
        let mut id = ty.semantic_id();
        while let Type::Alias(_, inner) = self.input.types.get(id) {
            id = *inner;
        }
        self.sermo_handles.contains(&id)
    }

    /// Optional metadata overrides the declared parameter type.
    fn param_type(&self, function: MirFunctionId, index: usize, declared: MirType) -> MirType {
        self.input
            .structs
            .optional_params
            .get(&(function, index))
            .copied()
            .unwrap_or(declared)
    }

    /// Arena/collector/environment precede parameters; failable returns are status/result/error
    /// bits. Refuse unsupported modes/omissions.
    fn signature_for(&self, function: &MirFunction) -> Lowered<Signature> {
        let mut signature = self.module.make_signature();
        signature.params.push(AbiParam::new(self.pointer));
        if function.is_generator {
            signature.params.push(AbiParam::new(types::I64));
        }
        if self.closure_environment(function.id).is_some() {
            signature.params.push(AbiParam::new(types::I64));
        }
        for (index, param) in function.params.iter().enumerate() {
            if crate::capability::is_mut_union(self.input.types, param) {
                return Err(Decline::new("mutable union parameter"));
            }
            // An optional parameter crosses as its box (the override type); a by-address slot
            // would need the caller's place to hold a box too, which no caller provides.
            if self
                .input
                .structs
                .optional_params
                .contains_key(&(function.id, index))
                && pointer_param(self.input.types, function, index)
            {
                return Err(Decline::new("optional parameter omission"));
            }
            if !matches!(
                param.mode,
                MirParamMode::Owned | MirParamMode::Ref | MirParamMode::MutRef | MirParamMode::Move
            ) || (matches!(param.mode, MirParamMode::Ref | MirParamMode::MutRef)
                && !pointer_param(self.input.types, function, index)
                && rebinds_local(function, param.local))
            {
                return Err(Decline::new(format!(
                    "reference parameter {index} mode {:?} of f{}",
                    param.mode, function.id.0
                )));
            }
            let rep = rep_of(
                self.input.types,
                self.param_type(function.id, index, param.ty),
            )?;
            let Some(cl) = rep.cl_type() else {
                return Err(Decline::new("unit parameter"));
            };
            if pointer_param(self.input.types, function, index) {
                signature.params.push(AbiParam::new(types::I64));
            } else {
                signature.params.push(AbiParam::new(cl));
            }
        }
        let rep = rep_of(self.input.types, function.return_ty)?;
        if function.is_generator {
            return Ok(signature);
        }
        if function.error_ty.is_some() {
            signature.returns.push(AbiParam::new(types::I8));
        }
        if let Some(cl) = rep.cl_type() {
            signature.returns.push(AbiParam::new(cl));
        }
        if let Some(error_ty) = function.error_ty {
            rep_of(self.input.types, error_ty)?;
            signature.returns.push(AbiParam::new(types::I64));
        }
        Ok(signature)
    }

    /// Declare/queue once so recursive calls resolve before definitions.
    fn function_id(&mut self, id: MirFunctionId) -> Lowered<FuncId> {
        if let Some(found) = self.functions.get(&id) {
            return Ok(*found);
        }
        // A dispatch target has no host body to declare; calls to it route through the
        // bridge before ever reaching here, so arriving means a non-call reference
        // (a function constant or the entry) tried to make the device body a host value.
        if self.device_target(id) {
            return Err(Decline::new("device function as host value"));
        }
        let function = self
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        let signature = self.signature_for(function)?;
        let func_id = self
            .module
            .declare_function(
                &format!("faber_clif_fn_{}", id.0),
                Linkage::Local,
                &signature,
            )
            .map_err(cranelift_error)?;
        self.functions.insert(id, func_id);
        self.pending.push(id);
        Ok(func_id)
    }

    /// Cache imports; only process `MAIN` omits the arena.
    fn runtime_id(&mut self, symbol: &RuntimeSymbol) -> Lowered<FuncId> {
        if let Some(found) = self.runtime.get(symbol.name) {
            return Ok(*found);
        }
        let mut signature = self.module.make_signature();
        if symbol.name != abi::MAIN.name {
            signature.params.push(AbiParam::new(self.pointer));
        }
        for param in symbol.params {
            signature
                .params
                .push(AbiParam::new(abi_ty(*param, self.pointer)));
        }
        if let Some(ret) = symbol.ret {
            signature
                .returns
                .push(AbiParam::new(abi_ty(ret, self.pointer)));
        }
        let id = self
            .module
            .declare_function(symbol.name, Linkage::Import, &signature)
            .map_err(cranelift_error)?;
        self.runtime.insert(symbol.name, id);
        Ok(id)
    }

    /// Deduplicate text: native-endian `i64` byte length, then bytes, aligned to eight.
    fn text_data(&mut self, bytes: &[u8]) -> Lowered<DataId> {
        if let Some(found) = self.texts.get(bytes) {
            return Ok(*found);
        }
        let id = self
            .module
            .declare_anonymous_data(false, false)
            .map_err(cranelift_error)?;
        let mut body = Vec::with_capacity(abi::TEXT_HEADER + bytes.len());
        body.extend_from_slice(&i64::try_from(bytes.len()).unwrap_or(0).to_ne_bytes());
        body.extend_from_slice(bytes);
        let mut description = DataDescription::new();
        description.define(body.into_boxed_slice());
        description.set_align(8);
        self.module
            .define_data(id, &description)
            .map_err(cranelift_error)?;
        self.texts.insert(bytes.to_vec(), id);
        Ok(id)
    }

    /// Deduplicate raw pointer/length bytes, without header or terminator.
    fn string_data(&mut self, bytes: &[u8]) -> Lowered<DataId> {
        if let Some(found) = self.strings.get(bytes) {
            return Ok(*found);
        }
        let id = self
            .module
            .declare_anonymous_data(false, false)
            .map_err(cranelift_error)?;
        let mut description = DataDescription::new();
        description.define(bytes.to_vec().into_boxed_slice());
        self.module
            .define_data(id, &description)
            .map_err(cranelift_error)?;
        self.strings.insert(bytes.to_vec(), id);
        Ok(id)
    }
}

/// Define entry-reachable bodies/value shims, then entry wrappers; return the incipit ID. Requires
/// coherent `ProgramInput` and available module symbols. No entry means shims only.
///
/// # Errors
///
/// Returns `Decline` on unsupported shapes, missing/parameterized entry, Cranelift errors or
/// non-local multi-return ABI. No rollback or repeated validation.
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
        sermo_handles: sermo_handle_types(input.program),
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
                return Err(Decline::new("entry with parameters"));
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
        } else {
            break;
        }
    }
    let incipit = entry_shims::define_entry_shims(&mut state, entry, mode)?;
    check_runtime_boundary(state.module)?;
    Ok(incipit)
}

fn check_runtime_boundary(module: &dyn Module) -> Result<(), Decline> {
    // Imported and exported functions cross a runtime ABI that does not support multiple returns.
    for (id, declaration) in module.declarations().get_functions() {
        if declaration.linkage != Linkage::Local && declaration.signature.returns.len() > 1 {
            return Err(Decline::new(format!(
                "runtime boundary multi-return {}",
                declaration.linkage_name(id)
            )));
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

/// Per-function SSA and semantic/physical slots. Value IDs require definition-before-use;
/// unit has no CLIF value.
struct FunctionLower<'f, 'a> {
    builder: FunctionBuilder<'f>,
    state: &'f mut ModuleState<'a>,
    /// MIR block IDs mapped before any edges are translated.
    blocks: FxHashMap<MirBlockId, Block>,
    /// Physical frontend variables; cells/environments may override semantic carriers.
    slots: FxHashMap<Slot, (Variable, Rep)>,
    /// Semantic slot types for projection and conversion decisions.
    slot_tys: FxHashMap<Slot, MirType>,
    ret_rep: Rep,
    ret_narrow: bool,
    /// Alternate-exit carrier; `None` means an infallible function.
    error_rep: Option<Rep>,
    /// Whether the alternate exit is `ignotum`, the open-data channel that carries failure text.
    error_ignotum: bool,
    /// Computed value IDs, recorded before destination-store fitting; unit uses `None`.
    values: FxHashMap<MirValueId, (Option<Value>, Rep)>,
    refs: FxHashMap<&'static str, FuncRef>,
    function_refs: FxHashMap<MirFunctionId, FuncRef>,
    /// Hidden first argument; `None` only before entry binding, never a null-arena default.
    arena: Option<Value>,
    collector: Option<Value>,
    generator: bool,
    /// Slots physically holding shared-cell lists rather than their semantic content.
    cells: handroll::FxHashSet<Slot>,
    /// Next scratch temp ID, maintained above declared temps by `closure.rs`.
    scratch_floor: u32,
    pointer_params: Vec<(Slot, Variable)>,
    wide_slots: handroll::FxHashSet<Slot>,
    /// Whether this function's `b64 ↦ u64` conversions keep an exact flow (see
    /// `wide::bit_pattern_flow`); false declines them.
    bit_pattern_ok: bool,
    /// The exact-value slots of that plan: the only values this function hands out as a pattern.
    pattern_slots: handroll::FxHashSet<Slot>,
    /// Parameters that take an exact `u64` as its pattern and are zero-extended at each read.
    pattern_params: handroll::FxHashSet<MirLocalId>,
    /// Optional-parameter locals (a bare `optional` slot some call passes none), by their
    /// declared plain type. The slot holds an optional box; an ordinary read unwraps it.
    optional_param_locals: FxHashMap<MirLocalId, MirType>,
    /// While set, an optional-parameter read hands over the box itself (option operations).
    raw_optional_read: bool,
    /// Whether this function returns an exact `u64` as its pattern.
    pattern_return: bool,
    narrow: handroll::FxHashSet<Value>,
    /// Unsigned constants beyond `i64`; narrowing declines rather than emitting a trap.
    huge: handroll::FxHashSet<Value>,
    /// Recovery-temp to detached-root map; conversion failure adds the missing CFG edge.
    recovery_regions: handroll::FxHashMap<MirTempId, MirBlockId>,
    /// Tensor-typed slots in declaration order. A bridged tensor is freed once no frame names it,
    /// so these are the roots the function publishes (see [`TensorRoots`]).
    tensor_slots: Vec<Slot>,
    /// The root frame of a function that holds tensor slots; `None` for every other function.
    roots: Option<TensorRoots>,
    /// Tensor values computed so far in the current block. A value is block-local and may be the
    /// only name of a tensor between its definition and its store, so it is published as well.
    block_tensors: Vec<Value>,
}

/// The shadow-stack frame through which generated code publishes the tensors it holds.
///
/// A bridged tensor is a registry handle in a variable, which the collector cannot see. A function
/// with tensor slots opens a frame of words on entry, stores each tensor handle there before any
/// call that can collect (a tensor creation, a device call, or any call into generated code, which
/// may reach one), and closes the frame on every return. The prologue is emitted last, because the
/// frame size is known only once the body has been lowered.
struct TensorRoots {
    /// The frame address, defined by the prologue.
    base: Variable,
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
    if function.is_generator && function.error_ty.is_some() {
        return Err(Decline::new("failable generator function"));
    }
    let ret_rep = rep_of(state.input.types, function.return_ty)?;
    let ret_narrow = ret_rep == Rep::Float && rounds_f32(state.input.types, function.return_ty);
    let error_rep = function
        .error_ty
        .map(|error_ty| rep_of(state.input.types, error_ty))
        .transpose()?;
    let error_ignotum = function.error_ty.is_some_and(|error_ty| {
        matches!(
            resolve(state.input.types, error_ty.semantic_id()),
            Type::Primitive(Primitive::Ignotum)
        )
    });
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
            slot_tys: FxHashMap::default(),
            ret_rep,
            ret_narrow,
            error_rep,
            error_ignotum,
            values: FxHashMap::default(),
            refs: FxHashMap::default(),
            function_refs: FxHashMap::default(),
            collector: None,
            generator: function.is_generator,
            cells: handroll::FxHashSet::default(),
            scratch_floor: 0,
            pointer_params: Vec::new(),
            wide_slots: handroll::FxHashSet::default(),
            bit_pattern_ok: false,
            pattern_slots: handroll::FxHashSet::default(),
            pattern_params: handroll::FxHashSet::default(),
            optional_param_locals: FxHashMap::default(),
            raw_optional_read: false,
            pattern_return: false,
            narrow: handroll::FxHashSet::default(),
            huge: handroll::FxHashSet::default(),
            arena: None,
            recovery_regions: handroll::FxHashMap::default(),
            tensor_slots: Vec::new(),
            roots: None,
            block_tensors: Vec::new(),
        };
        lower.run(function)?;
        lower.builder.seal_all_blocks();
        let config = lower.state.module.isa().frontend_config();
        lower.builder.finalize(config);
    }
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

        let environment = self.state.closure_environment(function.id);
        self.declare_function_slots(function, environment.as_ref())?;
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
            if !reachable.contains(&block.id) {
                self.builder.ins().trap(TrapCode::unwrap_user(1));
                continue;
            }
            for statement in &block.statements {
                self.statement(statement)?;
            }
            self.terminator(&block.terminator)?;
        }
        self.finish_tensor_roots()
    }

    /// Record before fitting storage; copy vectors, unbox proven union reads.
    fn assign(&mut self, place: &MirPlace, value: &MirValue) -> Lowered<()> {
        let target_rep = rep_of(self.state.input.types, self.place_type(place)?)?;
        let (computed, rep) = match (&value.kind, target_rep) {
            (MirValueKind::Operand(MirOperand::Constant(constant)), Rep::Bits(width)) => {
                (Some(self.bits_constant(constant)?), Rep::Bits(width))
            }
            _ => self.value(value)?,
        };
        self.values.insert(value.id, (computed, rep));
        if rep == Rep::Tensor
            && let Some(handle) = computed
        {
            self.block_tensors.push(handle);
        }
        let computed = match computed {
            Some(computed) if rep == Rep::Int && target_rep != Rep::Inf => {
                let wide = place.projections.is_empty()
                    && self.wide_slots.contains(&Self::base_slot(place));
                // A `wrapping<u64>` slot holds the low 64 bits of an exact wide value: the
                // store's wrap, which the checked narrowing would refuse.
                let pattern = !wide
                    && self.is_wide(computed)
                    && matches!(
                        resolve(
                            self.state.input.types,
                            self.place_type(place)?.semantic_id()
                        ),
                        Type::ModularWord(NumericWidth::U64)
                    );
                if pattern {
                    Some(self.builder.ins().ireduce(types::I64, computed))
                } else {
                    Some(self.fit_int(computed, wide)?)
                }
            }
            other => other,
        };
        let computed = if place.projections.is_empty()
            && matches!(
                resolve(
                    self.state.input.types,
                    self.place_type(place)?.semantic_id()
                ),
                Type::Vector(..)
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
            } else {
                self.coerce(computed, rep, slot_rep)?
            };
            self.builder.def_var(variable, computed);
        }
        Ok(())
    }

    /// Projected call results use scratch slots; unsupported aggregates decline.
    fn statement(&mut self, statement: &MirStatement) -> Lowered<()> {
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
                MirAggregateKind::Array | MirAggregateKind::Vector => {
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
                MirAggregateKind::SparseTensor | MirAggregateKind::Matrix => {
                    Err(Decline::new("aggregate construction"))
                }
            },
        }
    }

    /// Select intrinsics; erase bookkeeping and refuse unknown operations.
    fn runtime_call(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        match &call.intrinsic {
            // Eligibility markers are interpreter bookkeeping, not native instructions.
            MirIntrinsic::EligibilityScope(_) => Ok(()),
            MirIntrinsic::Diagnostic(kind) => {
                let [argument] = call.args.as_slice() else {
                    return Err(Decline::new("diagnostic arity"));
                };
                self.print(*kind, argument)
            }
            MirIntrinsic::Convert(conversion) => self.convert(destination, conversion, &call.args),
            MirIntrinsic::FormatString { template } => {
                let Some(destination) = destination else {
                    return Err(Decline::new("format without destination"));
                };
                self.format_string(destination, *template, &call.args)
            }
            MirIntrinsic::FormatValue { spec } => {
                let ([operand], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("format value shape"));
                };
                let rendered = self.format_value(*spec, operand)?;
                self.define_result(destination, Some(rendered), Rep::Text)
            }
            MirIntrinsic::Collection(MirCollectionOp::CordCursor) => {
                let ([text], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("cord cursor shape"));
                };
                let (text, rep) = self.scalar(text)?;
                if !matches!(rep, Rep::Text | Rep::Char) {
                    return Err(Decline::new("cord cursor over a non-text"));
                }
                let letters = self.call_runtime(&abi::TEXT_CHARS, &[text])?;
                self.define_result(destination, letters, Rep::List)
            }
            MirIntrinsic::Sermo(MirSermoOp::DrainCursor) => {
                let ([cursor], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("cursor drain shape"));
                };
                let (cursor, rep) = self.scalar(cursor)?;
                if rep != Rep::List {
                    return Err(Decline::new("cursor drain of a non-list"));
                }
                let start = self.builder.ins().iconst(types::I64, 0);
                let end = self.builder.ins().iconst(types::I64, i64::MAX);
                let copied = self.call_runtime(&abi::LIST_SLICE, &[cursor, start, end])?;
                self.define_result(destination, copied, Rep::List)
            }
            // Storage markers do not release process-global conversations or implement resource
            // cleanup.
            MirIntrinsic::Sermo(MirSermoOp::ReleaseStorage) => {
                if destination.is_some() || call.args.len() != 1 {
                    return Err(Decline::new("release storage marker shape"));
                }
                Ok(())
            }
            MirIntrinsic::SermoOpen => self.runtime_sermo_open(destination, call),
            MirIntrinsic::SermoSetOpener => self.runtime_sermo_set_opener(call),
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::TensorCreate
                | MirCollectionOp::TensorFlatten
                | MirCollectionOp::TensorFromFlat
                | MirCollectionOp::TensorGet
                | MirCollectionOp::TensorSet
                | MirCollectionOp::TensorShape),
            ) => self.tensor_collection(destination, *op, call, &call.args),
            MirIntrinsic::TensorShapeCheck(check) => self.tensor_shape_check(check, &call.args),
            MirIntrinsic::TensorShapeSize(expression) => {
                self.tensor_shape_size(destination, expression, &call.args)
            }
            MirIntrinsic::Provider(provider)
                if provider.kind == MirProviderKind::Kernel(radix_mir::KernelModule::Processus)
                    && self.state.input.interner.resolve(provider.name) == "argv" =>
            {
                let Some(destination) = destination else {
                    return Err(Decline::new("entry args without destination"));
                };
                let list = self
                    .call_runtime(&abi::device::ENTRY_ARGS, &[])?
                    .expect("entry args returns a list");
                self.define_result(destination, Some(list), Rep::List)
            }
            MirIntrinsic::Collection(op) => self.collection_op(destination, *op, &call.args),
            MirIntrinsic::TypeCheck(op) => {
                let ([operand], Some(destination)) = (call.args.as_slice(), destination) else {
                    return Err(Decline::new("type check shape"));
                };
                let result = self.type_check(op, operand)?;
                self.define_result(destination, Some(result), Rep::Bool)
            }
            MirIntrinsic::Duplicate => self.runtime_duplicate(destination, call),
            MirIntrinsic::Cede => self.runtime_cede(destination, call),
            MirIntrinsic::CursorStream(stream) => {
                if stream.stepped {
                    return Err(Decline::new("stepped cursor stream"));
                }
                let Some(destination) = destination else {
                    return Err(Decline::new("cursor stream without destination"));
                };
                self.cursor_stream(destination, stream.callee, &call.args)
            }
            MirIntrinsic::Assert => self.runtime_assert(call),
            MirIntrinsic::Panic => {
                let [argument] = call.args.as_slice() else {
                    return Err(Decline::new("panic arity"));
                };
                let (value, rep) = self.scalar(argument)?;
                let message = self.render_text(value, rep)?;
                // The abort message is observable output: a pending device fault comes first.
                self.device_barrier()?;
                self.abort_with(message)?;
                // Continue in a dead block because MIR still supplies a terminator after panic.
                let dead = self.builder.create_block();
                self.builder.switch_to_block(dead);
                Ok(())
            }
            _ => Err(Decline::new("runtime call")),
        }
    }

    /// Select computation and round typed floats; unit has no value, tensor extents decline.
    fn value(&mut self, value: &MirValue) -> Lowered<(Option<Value>, Rep)> {
        if let Some(reduction) = self.word_reduction(value.ty)
            && let Some((computed, rep)) = self.word_value(value, reduction)?
        {
            return Ok((Some(computed), rep));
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
                // A product with a `wrapping<u64>` operand is the word's modular product even
                // where range typing gave the expression a plain `u64` type: it must not trap
                // before the wrapping store that reduces it.
                if *op == MirBinOp::Mul
                    && result == Rep::Int
                    && [lhs, rhs]
                        .into_iter()
                        .find_map(|operand| self.operand_word_width(operand))
                        == Some(NumericWidth::U64)
                {
                    let (a, _) = self.word_operand(lhs, true)?;
                    let (b, _) = self.word_operand(rhs, true)?;
                    let product = self.builder.ins().imul(a, b);
                    let exact = self.builder.ins().uextend(types::I128, product);
                    return Ok((Some(exact), Rep::Int));
                }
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
            (Some(computed), Rep::Float) => (Some(self.round_float_cell(computed, value.ty)), rep),
            other => other,
        };
        Ok((computed, rep))
    }

    /// Emit CFG exits/status tuples/writeback; generators return void. `ReturnThread` declines;
    /// unreachable traps.
    fn terminator(&mut self, terminator: &MirTerminator) -> Lowered<()> {
        match &terminator.kind {
            MirTerminatorKind::Return(_) if self.generator => {
                self.leave_tensor_roots()?;
                self.builder.ins().return_(&[]);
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
                    let value = if self.ret_narrow {
                        self.round_f32(value)
                    } else {
                        value
                    };
                    results.push(value);
                }
                if self.error_rep.is_some() {
                    results.push(self.builder.ins().iconst(types::I64, 0));
                }
                self.leave_tensor_roots()?;
                self.builder.ins().return_(&results);
                Ok(())
            }
            MirTerminatorKind::ReturnThread => {
                Err(Decline::new("return_thread lowering is pending"))
            }
            MirTerminatorKind::ReturnError(operand) => {
                let Some(error_rep) = self.error_rep else {
                    return Err(Decline::new("error return outside a failable function"));
                };
                let (value, have) = self.scalar(operand)?;
                let value = self.coerce(value, have, error_rep)?;
                let payload = self.element_bits(value, error_rep);
                self.write_back_pointer_params()?;
                let mut results = vec![self.builder.ins().iconst(types::I8, 1)];
                let ret_rep = self.ret_rep;
                if let Some(zero) = self.zero(ret_rep) {
                    results.push(zero);
                }
                results.push(payload);
                self.leave_tensor_roots()?;
                self.builder.ins().return_(&results);
                Ok(())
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
        let (value, rep) = self.scalar(value)?;
        for case in cases {
            let hit = match (&case.value, rep) {
                (MirConstant::Int(literal), Rep::Int) => {
                    let literal = self.builder.ins().iconst(types::I64, *literal);
                    self.builder.ins().icmp(IntCC::Equal, value, literal)
                }
                (MirConstant::UInt(literal), Rep::Int) => {
                    let literal = i64::try_from(*literal)
                        .map_err(|_| Decline::new("switch case constant"))?;
                    let literal = self.builder.ins().iconst(types::I64, literal);
                    self.builder.ins().icmp(IntCC::Equal, value, literal)
                }
                (MirConstant::Bool(literal), Rep::Bool) => {
                    let literal = self.builder.ins().iconst(types::I8, i64::from(*literal));
                    self.builder.ins().icmp(IntCC::Equal, value, literal)
                }
                (MirConstant::Float(literal), Rep::Float) => {
                    let literal = self.builder.ins().f64const(*literal);
                    self.builder.ins().fcmp(FloatCC::Equal, value, literal)
                }
                (MirConstant::String(symbol), Rep::Text) => {
                    let text = radix_lexer::textus_literal::decode_textus_literal(
                        self.state.input.interner.resolve(*symbol),
                    );
                    let literal = self.text_literal(text.as_bytes())?;
                    self.call_runtime(&abi::TEXT_EQ, &[value, literal])?
                        .ok_or_else(|| Decline::new("text equality result"))?
                }
                _ => return Err(Decline::new("switch case constant")),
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
