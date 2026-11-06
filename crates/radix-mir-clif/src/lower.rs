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
//! `abi.rs` owns runtime signatures/tags. Children in `lower/` handle closures, conversions,
//! decimal methods, list lifts and wide arithmetic; `entry_shims.rs` wraps entries and `jit.rs`
//! finishes objects/images. MIR arrives via `radix-mir-lower`, `radix-mir` and `capability.rs`.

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

mod closure;
mod convert;
mod decimal_methods;
mod entry_shims;
mod jit;
pub(crate) use jit::jit_libcall_symbols;
mod lift;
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
    /// presence currently makes signature lowering decline.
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
            // Omitted-argument defaults and none-tolerant reads have no lowering here.
            if self
                .input
                .structs
                .optional_params
                .contains_key(&(function.id, index))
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
    // Implicit-sret uses a Cranelift-only hidden pointer; a multi-return runtime ABI would
    // misinterpret it. Keep every non-local signature within the ordinary C convention.
    for (id, declaration) in module.declarations().get_functions() {
        if declaration.linkage != Linkage::Local && declaration.signature.returns.len() > 1 {
            return Err(Decline::new(format!(
                "runtime boundary multi-return {}",
                declaration.linkage_name(id)
            )));
        }
    }
    Ok(incipit)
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

    /// Give a function that declares tensor slots a root frame (see [`TensorRoots`]).
    ///
    /// The entry block jumps to a prologue that is filled in last; the first MIR block moves to a
    /// fresh body block so the prologue runs once, before any statement.
    fn begin_tensor_roots(&mut self, function: &MirFunction, entry: Block) {
        if self.tensor_slots.is_empty() {
            return;
        }
        let base = self.builder.declare_var(types::I64);
        let prologue = self.builder.create_block();
        let body = self.builder.create_block();
        self.builder.ins().jump(prologue, &[]);
        if let Some(first) = function.blocks.first() {
            debug_assert_eq!(self.blocks.get(&first.id), Some(&entry));
            self.blocks.insert(first.id, body);
        }
        self.roots = Some(TensorRoots {
            base,
            prologue,
            body,
            words: 0,
        });
    }

    /// Emit the prologue: open the frame at its final size and enter the body.
    fn finish_tensor_roots(&mut self) -> Lowered<()> {
        let Some(roots) = self.roots.as_ref() else {
            return Ok(());
        };
        let (base, prologue, body, words) = (roots.base, roots.prologue, roots.body, roots.words);
        self.builder.switch_to_block(prologue);
        let count = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(words).unwrap_or(i64::MAX));
        let frame = self
            .call_unrooted(&abi::device::FRAME_ENTER, &[count])?
            .ok_or_else(|| Decline::new("frame address"))?;
        self.builder.def_var(base, frame);
        self.builder.ins().jump(body, &[]);
        Ok(())
    }

    /// Store the handle of every tensor this function holds into its root frame.
    ///
    /// Slots keep one word each for the whole function; the tensor values of the current block
    /// follow them. Emitted before each call that can collect, so a handle the collector must keep
    /// is in the frame whenever it runs.
    fn publish_tensors(&mut self) {
        let Some(roots) = self.roots.as_ref() else {
            return;
        };
        let base = self.builder.use_var(roots.base);
        let mut word = 0i32;
        for slot in self.tensor_slots.clone() {
            if let Some(&(variable, Rep::Tensor)) = self.slots.get(&slot) {
                let handle = self.builder.use_var(variable);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), handle, base, word * 8);
            }
            word += 1;
        }
        for handle in self.block_tensors.clone() {
            self.builder
                .ins()
                .store(MemFlagsData::new(), handle, base, word * 8);
            word += 1;
        }
        if let Some(roots) = self.roots.as_mut() {
            roots.words = roots.words.max(usize::try_from(word).unwrap_or(usize::MAX));
        }
    }

    /// Close this function's root frame; emitted before every return.
    fn leave_tensor_roots(&mut self) -> Lowered<()> {
        let Some(roots) = self.roots.as_ref() else {
            return Ok(());
        };
        let base = self.builder.use_var(roots.base);
        self.call_unrooted(&abi::device::FRAME_LEAVE, &[base])?;
        Ok(())
    }

    /// Cells/environments override carriers; exact integer temps use `i128`.
    fn declare_function_slots(
        &mut self,
        function: &MirFunction,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let (cells, environments) = closure::construction_slots(function);
        self.cells = cells;
        // The exact-value plan for `b64 ↦ u64` conversions: its slots stay `I128`, so a pattern
        // above `i64::MAX` is never narrowed. A slot that cannot be declared wide voids the plan,
        // and the conversion declines.
        let environment_local = environment
            .as_ref()
            .map(|environment| environment.environment_local);
        self.pattern_return = self.state.patterns.returns(function.id);
        let (wide_temps, bit_plan) = bit_pattern_plan(
            table,
            function,
            &self.cells,
            &environments,
            environment_local,
            &self.state.patterns,
            self.pattern_return,
        );
        self.bit_pattern_ok = bit_plan.is_some();
        let bit_plan = bit_plan.unwrap_or_default();
        self.pattern_slots = bit_plan.clone();
        for (index, param) in function.params.iter().enumerate() {
            if self.state.patterns.param(function.id, index) {
                self.pattern_params.insert(param.local);
            }
        }
        for local in &function.locals {
            let env_slot = environments.contains(&Slot::Local(local.id))
                || environment
                    .as_ref()
                    .is_some_and(|environment| environment.environment_local == local.id);
            let declared = function
                .params
                .iter()
                .position(|param| param.local == local.id)
                .map_or(local.ty, |index| {
                    self.state.param_type(function.id, index, local.ty)
                });
            let slot = Slot::Local(local.id);
            if bit_plan.contains(&slot) {
                let variable = self.builder.declare_var(types::I128);
                self.slots.insert(slot, (variable, Rep::Int));
                self.slot_tys.insert(slot, declared);
                self.wide_slots.insert(slot);
                continue;
            }
            let rep = if self.cells.contains(&slot) {
                Rep::List
            } else if env_slot {
                Rep::Record
            } else {
                rep_of(table, declared)?
            };
            self.declare(slot, rep);
            self.slot_tys.insert(slot, declared);
        }
        for temp in &function.temps {
            let slot = Slot::Temp(temp.id);
            if wide_temps.contains(&temp.id)
                && !self.cells.contains(&slot)
                && !environments.contains(&slot)
            {
                let variable = self.builder.declare_var(types::I128);
                self.slots.insert(slot, (variable, Rep::Int));
                self.slot_tys.insert(slot, temp.ty);
                self.wide_slots.insert(slot);
                continue;
            }
            let rep = if self.cells.contains(&slot) {
                Rep::List
            } else if environments.contains(&slot) {
                Rep::Record
            } else {
                rep_of(table, temp.ty)?
            };
            self.declare(slot, rep);
            self.slot_tys.insert(slot, temp.ty);
        }
        Ok(())
    }

    /// Bind hidden/explicit parameters; save mutable addresses, zero other slots.
    fn bind_function_params(
        &mut self,
        function: &MirFunction,
        entry: Block,
        environment: Option<&MirClosureEnvironment>,
    ) -> Lowered<()> {
        let table = self.state.input.types;
        let mut offset = 1 + usize::from(function.is_generator);
        if function.is_generator {
            self.collector = Some(self.builder.block_params(entry)[1]);
        }
        if let Some(environment) = &environment {
            let value = self.builder.block_params(entry)[offset];
            let (variable, _) = self.slot(Slot::Local(environment.environment_local))?;
            self.builder.def_var(variable, value);
            offset += 1;
        }
        for (index, param) in function.params.iter().enumerate() {
            let rep = rep_of(table, self.state.param_type(function.id, index, param.ty))?;
            let value = self.builder.block_params(entry)[index + offset];
            let (variable, _) = self.slot(Slot::Local(param.local))?;
            if pointer_param(self.state.input.types, function, index) {
                let cl = rep
                    .cl_type()
                    .ok_or_else(|| Decline::new("unit parameter"))?;
                let address = self.builder.declare_var(types::I64);
                self.builder.def_var(address, value);
                let loaded = self.builder.ins().load(cl, MemFlagsData::new(), value, 0);
                self.builder.def_var(variable, loaded);
                self.pointer_params
                    .push((Slot::Local(param.local), address));
            } else {
                self.builder.def_var(variable, value);
            }
        }
        for (slot, (variable, rep)) in &self.slots.clone() {
            let is_param = matches!(slot, Slot::Local(id) if function.params.iter().any(|param| param.local == *id)
                || environment.as_ref().is_some_and(|environment| environment.environment_local == *id));
            if is_param {
                continue;
            }
            let zero = if self.wide_slots.contains(slot) {
                Some(self.wide_zero())
            } else {
                self.zero(*rep)
            };
            if let Some(zero) = zero {
                self.builder.def_var(*variable, zero);
            }
        }

        Ok(())
    }

    /// Close CFG/recovery reachability to a fixed point and record recovery roots.
    fn reachable_blocks(&mut self, function: &MirFunction) -> FxHashSet<MirBlockId> {
        // Trap dead blocks without visiting unsupported code. Detached recoveries become live
        // only when a conversion adds the missing failure edge.
        let successors_of = |id: MirBlockId| -> Vec<MirBlockId> {
            function
                .blocks
                .iter()
                .find(|block| block.id == id)
                .map(|block| radix_mir::visit::terminator_successors(&block.terminator.kind))
                .unwrap_or_default()
        };
        let closure_from = |roots: Vec<MirBlockId>,
                            stop: &handroll::FxHashSet<MirBlockId>|
         -> handroll::FxHashSet<MirBlockId> {
            let mut seen: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
            let mut pending = roots;
            while let Some(id) = pending.pop() {
                if stop.contains(&id) || !seen.insert(id) {
                    continue;
                }
                pending.extend(successors_of(id));
            }
            seen
        };
        let none: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
        let mut reachable = closure_from(vec![function.blocks[0].id], &none);
        let mut has_predecessor: handroll::FxHashSet<MirBlockId> = handroll::FxHashSet::default();
        for block in &function.blocks {
            has_predecessor.extend(radix_mir::visit::terminator_successors(
                &block.terminator.kind,
            ));
        }
        let main = reachable.clone();
        for block in &function.blocks {
            if main.contains(&block.id) || has_predecessor.contains(&block.id) {
                continue;
            }
            let region = closure_from(vec![block.id], &main);
            for member in function.blocks.iter().filter(|b| region.contains(&b.id)) {
                for statement in &member.statements {
                    let defined = match &statement.kind {
                        MirStatementKind::Assign { place, .. } => Some(place),
                        MirStatementKind::Call { destination, .. }
                        | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                        MirStatementKind::Construct { destination, .. } => Some(destination),
                    };
                    if let Some(place) = defined
                        && place.projections.is_empty()
                        && let MirPlaceBase::Temp(id) = place.base
                    {
                        self.recovery_regions.entry(id).or_insert(block.id);
                    }
                }
            }
        }
        loop {
            let mut grew = false;
            let live = reachable.clone();
            for block in function.blocks.iter().filter(|b| live.contains(&b.id)) {
                for statement in &block.statements {
                    let MirStatementKind::RuntimeCall {
                        call:
                            MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(conversion),
                                ..
                            },
                        ..
                    } = &statement.kind
                    else {
                        continue;
                    };
                    let Some(MirOperand::Temp(id)) = &conversion.recovery else {
                        continue;
                    };
                    let Some(entry) = self.recovery_regions.get(id).copied() else {
                        continue;
                    };
                    for member in closure_from(vec![entry], &main) {
                        grew |= reachable.insert(member);
                    }
                }
            }
            if !grew {
                break;
            }
        }
        reachable
    }

    /// Read container/capture payload bits; unsupported projections decline.
    fn read_projection_bits(
        &mut self,
        projection: &MirProjection,
        current: Value,
        current_rep: Rep,
        ty: MirType,
    ) -> Lowered<Value> {
        let bits = match projection {
            MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("capture of a non-environment"));
                }
                let (position, _, _) = self.capture_slot(*environment, *source)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("capture index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::SharedCell => {
                if current_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::LIST_GET, &[current, zero])?
            }
            MirProjection::VectorLane(lane) => {
                if current_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.call_runtime(&abi::LIST_GET, &[current, lane])?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Map =>
            {
                let (key_ty, _) = self.map_types(ty)?;
                let (key, key_rep) = self.element_operand(index, key_ty)?;
                let tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                self.call_runtime(&abi::MAP_GET, &[current, tag, key])?
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                if current_rep != Rep::List && current_rep != Rep::Tuple {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("list index representation"));
                }
                self.call_runtime(&abi::LIST_GET, &[current, index])?
            }
            MirProjection::Field(name) => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(ty, *name)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::VariantField { variant, field } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot(*variant, *field)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::MatrixCell { .. } => {
                return Err(Decline::new(format!(
                    "place projection {projection:?} read"
                )));
            }
        }
        .ok_or_else(|| Decline::new("projection result"))?;
        Ok(bits)
    }

    /// Use a dummy `i8` for unit so slot lookups remain total.
    fn declare(&mut self, slot: Slot, rep: Rep) {
        if let Some(cl) = rep.cl_type() {
            let variable = self.builder.declare_var(cl);
            self.slots.insert(slot, (variable, rep));
            if rep == Rep::Tensor {
                self.tensor_slots.push(slot);
            }
        } else {
            let variable = self.builder.declare_var(types::I8);
            self.slots.insert(slot, (variable, Rep::Unit));
        }
    }

    /// Unit gives `None`; handles give placeholder zero for inactive slots.
    fn zero(&mut self, rep: Rep) -> Option<Value> {
        match rep {
            Rep::Float => Some(self.builder.ins().f64const(0.0)),
            Rep::Bool => Some(self.builder.ins().iconst(types::I8, 0)),
            Rep::Int
            | Rep::Text
            | Rep::Char
            | Rep::Regex
            | Rep::Match
            | Rep::Dec
            | Rep::Inf
            | Rep::Ins
            | Rep::Bits(_)
            | Rep::List
            | Rep::Record
            | Rep::Opt
            | Rep::Map
            | Rep::Set
            | Rep::Func
            | Rep::Tuple
            | Rep::Tensor => Some(self.builder.ins().iconst(types::I64, 0)),
            Rep::Unit => None,
        }
    }

    /// Require declared function-local storage; missing slots decline.
    fn slot(&self, slot: Slot) -> Lowered<(Variable, Rep)> {
        self.slots
            .get(&slot)
            .copied()
            .ok_or_else(|| Decline::new(format!("undeclared storage slot {slot:?}")))
    }

    /// Require a whole place; projections need container operations.
    fn place_slot(&self, place: &MirPlace) -> Lowered<(Variable, Rep)> {
        if !place.projections.is_empty() {
            return Err(Decline::new(format!(
                "place projection {:?} in a slot",
                place.projections.first()
            )));
        }
        match place.base {
            MirPlaceBase::Local(id) => self.slot(Slot::Local(id)),
            MirPlaceBase::Temp(id) => self.slot(Slot::Temp(id)),
        }
    }

    /// Cache a function-local import reference, not a module declaration ID.
    fn runtime_ref(&mut self, symbol: &RuntimeSymbol) -> Lowered<FuncRef> {
        if let Some(found) = self.refs.get(symbol.name) {
            return Ok(*found);
        }
        let id = self.state.runtime_id(symbol)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(id, self.builder.func);
        self.refs.insert(symbol.name, reference);
        Ok(reference)
    }

    /// Cache a reference, queuing newly discovered callees.
    fn function_ref(&mut self, id: MirFunctionId) -> Lowered<FuncRef> {
        if let Some(found) = self.function_refs.get(&id) {
            return Ok(*found);
        }
        let func_id = self.state.function_id(id)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(func_id, self.builder.func);
        self.function_refs.insert(id, reference);
        Ok(reference)
    }

    /// Unit gives no value; nil gives zero; large unsigned literals stay wide.
    fn constant(&mut self, constant: &MirConstant) -> Lowered<(Option<Value>, Rep)> {
        Ok(match constant {
            MirConstant::Int(value) => (
                Some(self.builder.ins().iconst(types::I64, *value)),
                Rep::Int,
            ),
            MirConstant::UInt(value) => {
                if let Ok(value) = i64::try_from(*value) {
                    (Some(self.builder.ins().iconst(types::I64, value)), Rep::Int)
                } else {
                    let constant = self.wide_const(i128::from(*value));
                    self.huge.insert(constant);
                    (Some(constant), Rep::Int)
                }
            }
            MirConstant::Magnus(digits) => {
                let text = self.text_literal(digits.as_bytes())?;
                let big = self.call_runtime(&abi::INF_DIGITS, &[text])?;
                (big, Rep::Inf)
            }
            MirConstant::Float(value) => (Some(self.builder.ins().f64const(*value)), Rep::Float),
            MirConstant::Bool(value) => (
                Some(self.builder.ins().iconst(types::I8, i64::from(*value))),
                Rep::Bool,
            ),
            MirConstant::Unit => (None, Rep::Unit),
            MirConstant::Nil => (Some(self.builder.ins().iconst(types::I64, 0)), Rep::Opt),
            MirConstant::Function(id) => (Some(self.plain_function_value(*id)?), Rep::Func),
            MirConstant::Regex { pattern, flags } => {
                // Regex flags form an inline group; the pattern body is not string-decoded.
                let pattern = self.state.input.interner.resolve(*pattern).to_owned();
                let flags = flags.map(|flags| self.state.input.interner.resolve(flags).to_owned());
                let mapped: String = flags
                    .iter()
                    .flat_map(|flags| flags.chars())
                    .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'u' | 'U' | 'x'))
                    .collect();
                let text = if mapped.is_empty() {
                    pattern
                } else {
                    format!("(?{mapped}){pattern}")
                };
                let literal = self.text_literal(text.as_bytes())?;
                let program = self.call_runtime(&abi::REGEX_LITERAL, &[literal])?;
                (program, Rep::Regex)
            }
            MirConstant::String(symbol) | MirConstant::Ascii(symbol) => {
                let text = radix_lexer::textus_literal::decode_textus_literal(
                    self.state.input.interner.resolve(*symbol),
                );
                (Some(self.text_literal(text.as_bytes())?), Rep::Text)
            }
            _ => return Err(Decline::new("constant")),
        })
    }

    /// Integer literals supply raw bits; other constants decline.
    fn bits_constant(&mut self, constant: &MirConstant) -> Lowered<Value> {
        let pattern = match constant {
            MirConstant::Int(literal) => *literal,
            MirConstant::UInt(literal) => i64::from_ne_bytes(literal.to_ne_bytes()),
            _ => return Err(Decline::new("bits constant")),
        };
        Ok(self.builder.ins().iconst(types::I64, pattern))
    }

    /// Headered text address, not raw pointer/length bytes.
    fn text_literal(&mut self, bytes: &[u8]) -> Lowered<Value> {
        let data = self.state.text_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        Ok(self.builder.ins().symbol_value(self.state.pointer, global))
    }

    /// Prepend arena; void gives `None`. Panics before arena binding.
    ///
    /// The calls that can collect tensors publish this function's tensors first.
    fn call_runtime(&mut self, symbol: &RuntimeSymbol, args: &[Value]) -> Lowered<Option<Value>> {
        if abi::device::collects_tensors(symbol) {
            self.publish_tensors();
        }
        self.call_unrooted(symbol, args)
    }

    /// A runtime call that never collects, so it needs no publication.
    fn call_unrooted(&mut self, symbol: &RuntimeSymbol, args: &[Value]) -> Lowered<Option<Value>> {
        let reference = self.runtime_ref(symbol)?;
        let mut values = Vec::with_capacity(args.len() + 1);
        values.push(self.arena.expect("arena entry parameter"));
        values.extend_from_slice(args);
        let call = self.builder.ins().call(reference, &values);
        Ok(self.builder.inst_results(call).first().copied())
    }

    /// Identify base storage independently of projections.
    fn base_slot(place: &MirPlace) -> Slot {
        match place.base {
            MirPlaceBase::Local(id) => Slot::Local(id),
            MirPlaceBase::Temp(id) => Slot::Temp(id),
        }
    }

    /// List/vector/octet element type; unsupported types decline.
    fn element_type(&self, list: MirType) -> Lowered<MirType> {
        match resolve(self.state.input.types, list.semantic_id()) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Vector(element, _) => Ok(MirType::semantic(*element)),
            Type::BoundedOcteti { .. } | Type::Primitive(Primitive::Octeti) => {
                convert::byte_element(self.state.input.types)
                    .map(MirType::semantic)
                    .ok_or_else(|| Decline::new("byte buffer element"))
            }
            _ => Err(Decline::new("index of a non-list")),
        }
    }

    /// Require a map and recover semantic key/value types.
    fn map_types(&self, ty: MirType) -> Lowered<(MirType, MirType)> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::Map(key, value) => Ok((MirType::semantic(*key), MirType::semantic(*value))),
            _ => Err(Decline::new("key access of a non-map")),
        }
    }

    /// Require nominal struct identity for metadata lookup.
    fn struct_def(&self, ty: MirType) -> Lowered<radix_hir::DefId> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::Struct(def) => Ok(*def),
            _ => Err(Decline::new("field of a non-genus")),
        }
    }

    /// Sort field spellings for stable anonymous layout; non-records give `None`.
    fn anonymous_fields(&self, ty: MirType) -> Option<Vec<(String, TypeId)>> {
        let Type::Record(fields) = resolve(self.state.input.types, ty.semantic_id()) else {
            return None;
        };
        let mut named: Vec<(String, TypeId)> = fields
            .iter()
            .map(|(name, ty)| (self.state.input.interner.resolve(*name).to_owned(), *ty))
            .collect();
        named.sort_by(|a, b| a.0.cmp(&b.0));
        Some(named)
    }
    /// Find field position/type for anonymous, nominal or shared-enum fields.
    fn field_slot(&self, ty: MirType, name: radix_lexer::Symbol) -> Lowered<(usize, MirType)> {
        if let Some(fields) = self.anonymous_fields(ty) {
            let wanted = self.state.input.interner.resolve(name);
            let index = fields
                .iter()
                .position(|(field, _)| field == wanted)
                .ok_or_else(|| Decline::new("unknown field"))?;
            return Ok((index, MirType::semantic(fields[index].1)));
        }
        if let Type::Enum(def) = resolve(self.state.input.types, ty.semantic_id()) {
            return self.shared_field_slot(*def, name);
        }
        let def = self.struct_def(ty)?;
        let meta = self.state.input.structs;
        let index = meta
            .order
            .get(&def)
            .and_then(|order| order.iter().position(|field| *field == name))
            .ok_or_else(|| Decline::new("unknown field"))?;
        let field_ty = meta
            .fields
            .get(&def)
            .and_then(|fields| fields.get(&name))
            .copied()
            .ok_or_else(|| Decline::new("unknown field"))?;
        Ok((index, field_ty))
    }

    /// Require matching variant positions; skip missing orders, use first type.
    fn shared_field_slot(
        &self,
        enum_def: radix_hir::DefId,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        let meta = self.state.input.structs;
        let variants = meta
            .enum_variants
            .get(&enum_def)
            .ok_or_else(|| Decline::new("field of a non-genus"))?;
        let mut found: Option<(usize, MirType)> = None;
        for variant in variants {
            let Some(order) = meta.order.get(variant) else {
                continue;
            };
            let Some(position) = order.iter().position(|field| *field == name) else {
                return Err(Decline::new("field absent from a variant"));
            };
            let field_ty = self.variant_slot(*variant, name)?.1;
            match found {
                None => found = Some((position, field_ty)),
                Some((seen, _)) if seen == position => {}
                Some(_) => return Err(Decline::new("shared field at differing positions")),
            }
        }
        found.ok_or_else(|| Decline::new("unknown field"))
    }

    /// Require both field order/type maps; return zero-based index/type.
    fn variant_slot(
        &self,
        variant: radix_hir::DefId,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        let meta = self.state.input.structs;
        let index = meta
            .order
            .get(&variant)
            .and_then(|order| order.iter().position(|field| *field == name))
            .ok_or_else(|| Decline::new("unknown variant field"))?;
        let field_ty = meta
            .fields
            .get(&variant)
            .and_then(|fields| fields.get(&name))
            .copied()
            .ok_or_else(|| Decline::new("unknown variant field"))?;
        Ok((index, field_ty))
    }

    /// Recover projected type; tuple indices must be constant.
    fn projected_type(&self, ty: MirType, projection: &MirProjection) -> Lowered<MirType> {
        match projection {
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                match resolve(self.state.input.types, ty.semantic_id()) {
                    Type::Map(_, value) => Ok(MirType::semantic(*value)),
                    Type::Tuple(elements) => match index {
                        MirOperand::Constant(MirConstant::Int(position)) => {
                            usize::try_from(*position)
                                .ok()
                                .and_then(|position| elements.get(position))
                                .map(|element| MirType::semantic(*element))
                                .ok_or_else(|| Decline::new("tuple index"))
                        }
                        _ => Err(Decline::new("tuple index")),
                    },
                    _ => self.element_type(ty),
                }
            }
            MirProjection::VectorLane(_) => self.element_type(ty),
            MirProjection::Field(name) => Ok(self.field_slot(ty, *name)?.1),
            MirProjection::VariantField { variant, field } => {
                Ok(self.variant_slot(*variant, *field)?.1)
            }
            MirProjection::ClosureCapture {
                environment,
                source,
            } => Ok(self.capture_slot(*environment, *source)?.1),
            MirProjection::SharedCell => Ok(ty),
            MirProjection::MatrixCell { .. } => Err(Decline::new(format!(
                "place projection {projection:?} type"
            ))),
        }
    }

    /// Apply projections to semantic types, not overridden carriers.
    fn place_type(&self, place: &MirPlace) -> Lowered<MirType> {
        let mut ty = *self
            .slot_tys
            .get(&Self::base_slot(place))
            .ok_or_else(|| Decline::new("undeclared storage slot"))?;
        for projection in &place.projections {
            ty = self.projected_type(ty, projection)?;
        }
        Ok(ty)
    }

    /// Only places/temps provide types here; other operands decline.
    fn operand_type(&self, operand: &MirOperand) -> Lowered<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_type(place),
            MirOperand::Temp(id) => self
                .slot_tys
                .get(&Slot::Temp(*id))
                .copied()
                .ok_or_else(|| Decline::new("undeclared storage slot")),
            _ => Err(Decline::new("operand type unknown")),
        }
    }

    /// Runtime tag; tuples/functions share the list tag, unit declines.
    fn element_tag(rep: Rep) -> Lowered<i64> {
        Ok(match rep {
            Rep::Int => abi::TAG_INT,
            Rep::Float => abi::TAG_FLOAT,
            Rep::Bool => abi::TAG_BOOL,
            Rep::Text => abi::TAG_TEXT,
            Rep::Char => abi::TAG_CHAR,
            Rep::Regex => abi::TAG_REGEX,
            Rep::Match => abi::TAG_MATCH,
            Rep::Dec => abi::TAG_DEC,
            Rep::Inf => abi::TAG_INF,
            Rep::Ins => abi::TAG_INS,
            Rep::Bits(width) => abi::TAG_BITS + i64::from(width.bits().trailing_zeros() - 3),
            Rep::List | Rep::Func | Rep::Tuple => abi::TAG_LIST,
            Rep::Record => abi::TAG_STRUCT,
            Rep::Opt => abi::TAG_OPT,
            Rep::Map | Rep::Set => abi::TAG_MAP,
            Rep::Tensor => abi::TAG_TENSOR,
            Rep::Unit => return Err(Decline::new("unit list element")),
        })
    }

    /// Narrow float tags preserve runtime display/ordering width.
    fn cell_tag(table: &TypeTable, rep: Rep, ty: MirType) -> Lowered<i64> {
        Ok(match rep {
            Rep::Float if rounds_f32(table, ty) => abi::TAG_FLOAT32,
            rep => Self::element_tag(rep)?,
        })
    }

    /// Materialize the width-aware tag as ABI `i32`.
    fn cell_tag_value(&mut self, rep: Rep, ty: MirType) -> Lowered<Value> {
        let tag = Self::cell_tag(self.state.input.types, rep, ty)?;
        Ok(self.builder.ins().iconst(types::I32, tag))
    }

    /// Encode float/bool payloads as 64 bits.
    ///
    /// A tensor handle encoded as an aggregate payload is pinned: the aggregate lives in the
    /// arena, which nothing frees during a run, and the collector does not scan it. A transient
    /// argument list uses [`Self::element_bits_unpinned`].
    fn element_bits(&mut self, value: Value, rep: Rep) -> Value {
        if rep == Rep::Tensor {
            self.call_unrooted(&abi::device::TENSOR_PIN, &[value])
                .expect("tensor pin symbol");
        }
        self.element_bits_unpinned(value, rep)
    }

    /// Encode a payload that is not stored in a long-lived aggregate.
    fn element_bits_unpinned(&mut self, value: Value, rep: Rep) -> Value {
        match rep {
            Rep::Float => self
                .builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), value),
            Rep::Bool => self.builder.ins().uextend(types::I64, value),
            _ => value,
        }
    }

    /// Decode payload bits using the static carrier.
    fn element_value(&mut self, bits: Value, rep: Rep) -> Value {
        match rep {
            Rep::Float => self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), bits),
            Rep::Bool => self.builder.ins().ireduce(types::I8, bits),
            _ => bits,
        }
    }

    /// Allocate a tagged present box; unit payloads decline.
    fn wrap_some(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        let bits = self.element_bits(value, rep);
        self.call_runtime(&abi::OPT_SOME, &[tag, bits])?
            .ok_or_else(|| Decline::new("optional box result"))
    }

    /// Bridge carriers/numeric handles/optional boxes; none unwrapping traps.
    fn coerce(&mut self, value: Value, have: Rep, want: Rep) -> Lowered<Value> {
        if have == want
            || matches!(
                (have, want),
                (Rep::Text, Rep::Char) | (Rep::Char, Rep::Text)
            )
        {
            Ok(value)
        } else if have == Rep::Int && want == Rep::Dec {
            self.decimal_operand(value, have, true)
        } else if have == Rep::Int && want == Rep::Inf {
            self.inf_operand(value, have)
        } else if want == Rep::Opt && have != Rep::Unit {
            self.wrap_some(value, have)
        } else if have == Rep::Opt && want != Rep::Unit {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
            self.trap_if(absent, "none where a value is required")?;
            let bits = self
                .call_runtime(&abi::OPT_BITS, &[value])?
                .ok_or_else(|| Decline::new("unwrap result"))?;
            Ok(self.element_value(bits, want))
        } else {
            Err(Decline::new(format!(
                "representation mismatch {have:?} to {want:?}"
            )))
        }
    }

    /// Choose an already-computed fallback on none, unboxing as needed.
    fn coalesce(
        &mut self,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
        result: Rep,
    ) -> Lowered<(Value, Rep)> {
        if lhs.1 != Rep::Opt {
            let value = self.coerce(lhs.0, lhs.1, result)?;
            return Ok((value, result));
        }
        if result == Rep::Opt {
            let fallback = self.coerce(rhs.0, rhs.1, Rep::Opt)?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let none = self.builder.ins().icmp(IntCC::Equal, lhs.0, zero);
            let picked = self.builder.ins().select(none, fallback, lhs.0);
            return Ok((picked, Rep::Opt));
        }
        if rhs.1 != result {
            return Err(Decline::new("coalesce fallback representation"));
        }
        let fallback = self.element_bits(rhs.0, rhs.1);
        let bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[lhs.0, fallback])?
            .ok_or_else(|| Decline::new("coalesce result"))?;
        Ok((self.element_value(bits, result), result))
    }

    /// Select optional boxing/tests/reads at the declared carrier.
    fn option_op(&mut self, op: &MirOptionOp, ty: MirType) -> Lowered<(Value, Rep)> {
        let result = rep_of(self.state.input.types, ty)?;
        match op {
            MirOptionOp::None => Ok((self.builder.ins().iconst(types::I64, 0), Rep::Opt)),
            MirOptionOp::Some(operand) => {
                let (value, rep) = self.scalar(operand)?;
                Ok((self.wrap_some(value, rep)?, Rep::Opt))
            }
            MirOptionOp::IsNil(operand) | MirOptionOp::IsNotNil(operand) => {
                let (value, rep) = self.scalar(operand)?;
                if rep != Rep::Opt {
                    let never = matches!(op, MirOptionOp::IsNil(_));
                    let _ = value;
                    return Ok((
                        self.builder.ins().iconst(types::I8, i64::from(!never)),
                        Rep::Bool,
                    ));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                let cc = if matches!(op, MirOptionOp::IsNil(_)) {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                Ok((self.builder.ins().icmp(cc, value, zero), Rep::Bool))
            }
            MirOptionOp::Unwrap { value, .. } => {
                let (handle, rep) = self.scalar(value)?;
                if rep != Rep::Opt {
                    return Err(Decline::new("unwrap of a non-optional"));
                }
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[handle])?
                    .ok_or_else(|| Decline::new("unwrap result"))?;
                Ok((self.element_value(bits, result), result))
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let lhs = self.scalar(value)?;
                let rhs = self.scalar(fallback)?;
                self.coalesce(lhs, rhs, result)
            }
            MirOptionOp::Chain { base, link } => self.option_chain(base, link),
        }
    }

    /// Skip links on none; flatten optional results.
    fn option_chain(
        &mut self,
        base: &MirOperand,
        link: &MirOptionChainLink,
    ) -> Lowered<(Value, Rep)> {
        if !matches!(
            link,
            MirOptionChainLink::Field(_)
                | MirOptionChainLink::Index(_)
                | MirOptionChainLink::Call {
                    callee: MirCallee::Value(_),
                    ..
                }
        ) {
            return Err(Decline::new("optional chain link"));
        }
        let (handle, rep) = self.scalar(base)?;
        let base_ty = self.operand_type(base)?;
        if rep != Rep::Opt {
            let wrapped = self.chain_step(handle, base_ty, link)?;
            return Ok((wrapped, Rep::Opt));
        }
        if matches!(
            resolve(self.state.input.types, base_ty.semantic_id()),
            Type::Primitive(Primitive::Nihil)
        ) {
            return Ok((self.builder.ins().iconst(types::I64, 0), Rep::Opt));
        }
        let Type::Option(inner) = resolve(self.state.input.types, base_ty.semantic_id()) else {
            return Err(Decline::new("chain of a non-optional"));
        };
        let inner = MirType::semantic(*inner);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        let present = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_none = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        self.builder
            .ins()
            .brif(is_none, done, &[BlockArg::Value(zero)], present, &[]);
        self.builder.switch_to_block(present);
        let payload = self
            .call_runtime(&abi::OPT_BITS, &[handle])?
            .ok_or_else(|| Decline::new("chain base result"))?;
        let wrapped = self.chain_step(payload, inner, link)?;
        self.builder.ins().jump(done, &[BlockArg::Value(wrapped)]);
        self.builder.switch_to_block(done);
        Ok((self.builder.block_params(done)[0], Rep::Opt))
    }

    /// Apply a present-base link; optional list/map elements decline.
    fn chain_step(
        &mut self,
        payload: Value,
        inner: MirType,
        link: &MirOptionChainLink,
    ) -> Lowered<Value> {
        let inner_rep = rep_of(self.state.input.types, inner)?;
        Ok(match link {
            MirOptionChainLink::Field(name) => {
                if inner_rep != Rep::Record {
                    return Err(Decline::new("chain field of a non-genus"));
                }
                let (position, field_ty) = self.field_slot(inner, *name)?;
                let field_rep = rep_of(self.state.input.types, field_ty)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let bits = self
                    .call_runtime(&abi::RECORD_GET, &[payload, position])?
                    .ok_or_else(|| Decline::new("chain field result"))?;
                let value = self.element_value(bits, field_rep);
                self.coerce(value, field_rep, Rep::Opt)?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::Map => {
                let (key_ty, value_ty) = self.map_types(inner)?;
                if rep_of(self.state.input.types, value_ty)? == Rep::Opt {
                    return Err(Decline::new("chain index of an optional value"));
                }
                let (key, key_rep) = self.element_operand(index, key_ty)?;
                let tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                self.call_runtime(&abi::MAP_GET_OPT, &[payload, tag, key])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::List => {
                let element = self.element_type(inner)?;
                if rep_of(self.state.input.types, element)? == Rep::Opt {
                    return Err(Decline::new("chain index of an optional element"));
                }
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("list index representation"));
                }
                self.call_runtime(&abi::LIST_GET_OPT, &[payload, index])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            // Keep argument reads/calls on the present edge; do not evaluate them on none.
            MirOptionChainLink::Call {
                callee: MirCallee::Value(_),
                args,
            } if inner_rep == Rep::Func => {
                let (result, result_rep) = self
                    .indirect_call_value(payload, inner, args)?
                    .ok_or_else(|| Decline::new("chain call result"))?;
                self.coerce(result, result_rep, Rep::Opt)?
            }
            _ => return Err(Decline::new("optional chain link")),
        })
    }

    /// Fit typed elements, retaining bits patterns and float rounding.
    fn element_operand(&mut self, operand: &MirOperand, element: MirType) -> Lowered<(Value, Rep)> {
        let rep = rep_of(self.state.input.types, element)?;
        if let (Rep::Bits(_), MirOperand::Constant(constant)) = (rep, operand) {
            return Ok((self.bits_constant(constant)?, rep));
        }
        let (value, have) = self.scalar(operand)?;
        let value = self.coerce(value, have, rep)?;
        if rep == Rep::Float {
            let value = self.round_float_cell(value, element);
            return Ok((value, rep));
        }
        Ok((value, rep))
    }

    /// Decode projections; text indices/windows use text ABIs.
    fn read_projected(&mut self, place: &MirPlace) -> Lowered<(Value, Rep)> {
        let slot = Self::base_slot(place);
        let (variable, rep) = self.slot(slot)?;
        let mut ty = self.place_type(&MirPlace {
            base: place.base.clone(),
            projections: Vec::new(),
        })?;
        let mut current = self.builder.use_var(variable);
        let mut current_rep = rep;
        for projection in &place.projections {
            if let (MirProjection::Index(index) | MirProjection::ProvenIndex(index), Rep::Text) =
                (projection, current_rep)
            {
                let (index, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    current = self
                        .call_runtime(&abi::TEXT_RANGE, &[current, index])?
                        .ok_or_else(|| Decline::new("text window result"))?;
                    continue;
                }
                if index_rep != Rep::Int {
                    return Err(Decline::new("text index representation"));
                }
                current = self
                    .call_runtime(&abi::TEXT_INDEX, &[current, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                continue;
            }
            let next = self.projected_type(ty, projection)?;
            let next_rep = match projection {
                // A shared capture remains a cell handle until the SharedCell projection.
                MirProjection::ClosureCapture {
                    environment,
                    source,
                } if self.capture_slot(*environment, *source)?.2 == MirCaptureMode::Shared => {
                    Rep::List
                }
                _ => rep_of(self.state.input.types, next)?,
            };
            let bits = self.read_projection_bits(projection, current, current_rep, ty)?;
            current = self.element_value(bits, next_rep);
            current_rep = next_rep;
            ty = next;
        }
        Ok((current, current_rep))
    }

    /// Mutate the final cell after reading its container prefix.
    fn write_projected(&mut self, place: &MirPlace, value: Value, rep: Rep) -> Lowered<()> {
        let Some((last, prefix)) = place.projections.split_last() else {
            return Err(Decline::new("place projection write without projections"));
        };
        let container = MirPlace {
            base: place.base.clone(),
            projections: prefix.to_vec(),
        };
        let container_ty = self.place_type(&container)?;
        let cell_ty = self.place_type(place)?;
        let (handle, handle_rep) = if prefix.is_empty() {
            let (variable, rep) = self.place_slot(&container)?;
            (self.builder.use_var(variable), rep)
        } else {
            self.read_projected(&container)?
        };
        let value = if rep == Rep::Float {
            self.round_float_cell(value, cell_ty)
        } else {
            value
        };
        let tag = self.cell_tag_value(rep, cell_ty)?;
        let bits = self.element_bits(value, rep);
        match last {
            MirProjection::VectorLane(lane) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.call_runtime(&abi::LIST_SET, &[handle, lane, tag, bits])?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index)
                if handle_rep == Rep::Map =>
            {
                let (key_ty, _) = self.map_types(container_ty)?;
                let (key, key_rep) = self.element_operand(last_index, key_ty)?;
                let key_tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                self.call_runtime(&abi::MAP_SET, &[handle, key_tag, key, tag, bits])?;
            }
            MirProjection::Index(last_index) | MirProjection::ProvenIndex(last_index) => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index, index_rep) = self.scalar(last_index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("list index representation"));
                }
                self.call_runtime(&abi::LIST_SET, &[handle, index, tag, bits])?;
            }
            MirProjection::Field(name) => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(container_ty, *name)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let field = self.state.input.interner.resolve(*name).to_owned();
                let field = self.text_literal(field.as_bytes())?;
                self.call_runtime(&abi::RECORD_SET, &[handle, position, field, tag, bits])?;
            }
            MirProjection::SharedCell => {
                if handle_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::LIST_SET, &[handle, zero, tag, bits])?;
            }
            MirProjection::VariantField { variant, field } => {
                if handle_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot(*variant, *field)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let name = self.state.input.interner.resolve(*field).to_owned();
                let name = self.text_literal(name.as_bytes())?;
                self.call_runtime(&abi::RECORD_SET, &[handle, position, name, tag, bits])?;
            }
            _ => return Err(Decline::new(format!("place projection {last:?} write"))),
        }
        Ok(())
    }

    /// Preserve item order; spread requires lists, destination a whole slot.
    fn construct_array(&mut self, destination: &MirPlace, aggregate: &MirAggregate) -> Lowered<()> {
        let element = self.element_type(aggregate.ty)?;
        let element_rep = rep_of(self.state.input.types, element)?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("list fields"));
        };
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => {
                    let (value, rep) = self.element_operand(operand, element)?;
                    let tag = self.cell_tag_value(element_rep, element)?;
                    let bits = self.element_bits(value, rep);
                    self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
                }
                MirAggregateItem::Spread(operand) => {
                    let (source, rep) = self.scalar(operand)?;
                    if rep != Rep::List {
                        return Err(Decline::new("spread of a non-list"));
                    }
                    self.call_runtime(&abi::LIST_EXTEND, &[list, source])?;
                }
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::List {
            return Err(Decline::new("list destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Require exact heterogeneous arity; tuple spreads decline.
    fn construct_tuple(&mut self, destination: &MirPlace, aggregate: &MirAggregate) -> Lowered<()> {
        let Type::Tuple(elements) = resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(Decline::new("tuple type"));
        };
        let elements = elements.clone();
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("tuple fields"));
        };
        if items.len() != elements.len() {
            return Err(Decline::new("tuple arity"));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for (item, element) in items.iter().zip(elements) {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(Decline::new("tuple spread"));
            };
            let element_ty = MirType::semantic(element);
            let (value, rep) = self.element_operand(operand, element_ty)?;
            let tag = self.cell_tag_value(rep, element_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("tuple destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Integer `[start, end, inclusive]`; reversed bounds trap.
    fn construct_interval(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateKind::Interval { inclusive } = aggregate.kind else {
            return Err(Decline::new("interval kind"));
        };
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("interval fields"));
        };
        let [
            MirAggregateItem::Operand(start),
            MirAggregateItem::Operand(end),
        ] = items.as_slice()
        else {
            return Err(Decline::new("stepped interval"));
        };
        let (start, start_rep) = self.scalar(start)?;
        let (end, end_rep) = self.scalar(end)?;
        if start_rep != Rep::Int || end_rep != Rep::Int {
            return Err(Decline::new("interval bound representation"));
        }
        let reversed = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, start, end);
        self.trap_if(reversed, "interval bounds must be monotonic (start ≤ end)")?;
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let flag = self.builder.ins().iconst(types::I64, i64::from(inclusive));
        for (rep, bits) in [(Rep::Int, start), (Rep::Int, end), (Rep::Bool, flag)] {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("interval destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Build maps/sets/open objects; set values are dummy zeros.
    fn construct_map(&mut self, destination: &MirPlace, aggregate: &MirAggregate) -> Lowered<()> {
        let is_set = aggregate.kind == MirAggregateKind::Set;
        let dynamic = matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Primitive(Primitive::Json | Primitive::Valor)
        );
        let flag = self.builder.ins().iconst(types::I32, i64::from(is_set));
        let map = self
            .call_runtime(&abi::MAP_NEW, &[flag])?
            .ok_or_else(|| Decline::new("map new result"))?;
        if is_set {
            let element = match resolve(self.state.input.types, aggregate.ty.semantic_id()) {
                Type::Set(element) => MirType::semantic(*element),
                _ => return Err(Decline::new("set type")),
            };
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return Err(Decline::new("set fields"));
            };
            for item in items {
                let MirAggregateItem::Operand(operand) = item else {
                    return Err(Decline::new("set spread"));
                };
                let (value, rep) = self.element_operand(operand, element)?;
                let tag = self.cell_tag_value(rep, element)?;
                let bits = self.element_bits(value, rep);
                let zero_tag = self.builder.ins().iconst(types::I32, 0);
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::MAP_SET, &[map, tag, bits, zero_tag, zero])?;
            }
        } else {
            let (key_ty, value_ty) = if dynamic {
                (
                    MirType::semantic(self.state.input.types.primitive(Primitive::Textus)),
                    aggregate.ty,
                )
            } else {
                self.map_types(aggregate.ty)?
            };
            let MirAggregateFields::Keyed(entries) = &aggregate.fields else {
                return Err(Decline::new("map fields"));
            };
            for entry in entries {
                let (key, key_rep) = self.element_operand(&entry.key, key_ty)?;
                let (value, value_rep) = self.element_operand(&entry.value, value_ty)?;
                let key_tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                let value_tag = self.cell_tag_value(value_rep, value_ty)?;
                let value = self.element_bits(value, value_rep);
                self.call_runtime(&abi::MAP_SET, &[map, key_tag, key, value_tag, value])?;
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if dynamic && slot_rep == Rep::Opt && !is_set {
            let boxed = self.wrap_some(map, Rep::Map)?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        if slot_rep != (if is_set { Rep::Set } else { Rep::Map }) {
            return Err(Decline::new("map destination representation"));
        }
        self.builder.def_var(variable, map);
        Ok(())
    }

    /// Use sorted-name layout; every field needs a value.
    fn construct_anonymous(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateFields::Named(supplied) = &aggregate.fields else {
            return Err(Decline::new("record fields"));
        };
        let fields = self
            .anonymous_fields(aggregate.ty)
            .ok_or_else(|| Decline::new("record type"))?;
        let name = self.text_literal(b"")?;
        let variant_flag = self.builder.ins().iconst(types::I32, 0);
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
            .ok_or_else(|| Decline::new("record new result"))?;
        for (position, (field, field_ty)) in fields.iter().enumerate() {
            let Some(item) = supplied
                .iter()
                .find(|item| self.state.input.interner.resolve(item.name) == field.as_str())
            else {
                return Err(Decline::new("record field without a value"));
            };
            let field_ty = MirType::semantic(*field_ty);
            let (value, rep) = self.element_operand(&item.value, field_ty)?;
            let position = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let text = self.text_literal(field.as_bytes())?;
            let tag = self.cell_tag_value(rep, field_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::RECORD_SET, &[record, position, text, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("record destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Use metadata field order; omitted optionals become none.
    fn construct_struct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        if aggregate.kind == MirAggregateKind::Record {
            return self.construct_anonymous(destination, aggregate);
        }
        let (def, variant) = match aggregate.kind {
            MirAggregateKind::Struct(def) => (def, false),
            MirAggregateKind::EnumVariant(def) => (def, true),
            _ => return Err(Decline::new("struct kind")),
        };
        let supplied: &[MirNamedOperand] = match &aggregate.fields {
            MirAggregateFields::Named(supplied) => supplied,
            MirAggregateFields::Ordered(items) if items.is_empty() => &[],
            _ => return Err(Decline::new("struct fields")),
        };
        let meta = self.state.input.structs;
        let order = match meta.order.get(&def) {
            Some(order) => order.clone(),
            None if variant => Vec::new(),
            None => return Err(Decline::new("unknown genus")),
        };
        let name = meta
            .names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        let name = self.text_literal(name.as_bytes())?;
        let variant_flag = self.builder.ins().iconst(types::I32, i64::from(variant));
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
            .ok_or_else(|| Decline::new("record new result"))?;
        for (position, field) in order.iter().enumerate() {
            let field_ty = if variant {
                self.variant_slot(def, *field)?.1
            } else {
                self.field_slot(aggregate.ty, *field)?.1
            };
            let (value, rep) = match supplied.iter().find(|item| item.name == *field) {
                Some(item) => self.element_operand(&item.value, field_ty)?,
                None if rep_of(self.state.input.types, field_ty)? == Rep::Opt => {
                    (self.builder.ins().iconst(types::I64, 0), Rep::Opt)
                }
                None => return Err(Decline::new("genus field without a value")),
            };
            let position = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let text = self.state.input.interner.resolve(*field).to_owned();
            let text = self.text_literal(text.as_bytes())?;
            let tag = self.cell_tag_value(rep, field_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::RECORD_SET, &[record, position, text, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("genus destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Dispatch lifts then carrier families. Helpers check arity/carriers; discarding destinations
    /// retains effects, not values.
    fn collection_op(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("collection arity"));
        };
        if let Some(lift) = lift::list_lift(op) {
            return self.list_lift(destination, lift, args);
        }
        let (handle, rep) = self.scalar(receiver)?;
        self.collection_scalar(destination, op, args, receiver, handle, rep)
    }

    /// Numeric methods precede nonnumeric dispatch.
    fn collection_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Tensor) => {
                let count = self.call_runtime(&abi::device::TENSOR_LENGTH, &[handle])?;
                self.finish_collection(destination, (count, Rep::Int))
            }
            (
                MirCollectionOp::Absolute
                | MirCollectionOp::Signum
                | MirCollectionOp::Minimum
                | MirCollectionOp::Maximum,
                Rep::Dec,
            ) => self.collection_decimal(destination, op, args, handle),
            (
                MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate,
                Rep::Float,
            ) => self.collection_floor_scalar(destination, op, handle),
            (MirCollectionOp::Absolute, Rep::Int) => {
                self.collection_absolute_int(destination, handle)
            }
            (MirCollectionOp::Absolute, Rep::Float) => {
                self.collection_absolute_float(destination, handle)
            }
            (MirCollectionOp::Signum, Rep::Int) => self.collection_signum_int(destination, handle),
            (MirCollectionOp::Minimum | MirCollectionOp::Maximum, Rep::Int | Rep::Float) => {
                self.collection_minimum_scalar(destination, op, args, handle, rep)
            }
            (MirCollectionOp::Compare, Rep::Int | Rep::Float | Rep::Text) => {
                self.collection_compare_scalar(destination, args, handle, rep)
            }
            (MirCollectionOp::Signum, Rep::Float) => {
                self.collection_signum_float(destination, handle)
            }
            (MirCollectionOp::ScalarMath(function), Rep::Float | Rep::Int) => {
                self.collection_scalar_math(destination, handle, rep, function)
            }
            (MirCollectionOp::Approximate, Rep::Float | Rep::Int) => {
                self.collection_approximate_scalar(destination, args)
            }
            _ => self.collection_pattern(destination, op, args, receiver, handle, rep),
        }
    }

    /// Regex/match methods precede interval dispatch.
    fn collection_pattern(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (
                MirCollectionOp::RegexMatches
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit,
                Rep::Regex,
            ) => self.collection_query_regex(destination, op, args, handle),
            (MirCollectionOp::RegexReplace | MirCollectionOp::RegexReplaceEach, Rep::Regex) => {
                self.collection_replace_regex(destination, op, args, handle)
            }
            (
                MirCollectionOp::MatchText
                | MirCollectionOp::MatchStart
                | MirCollectionOp::MatchEnd,
                Rep::Match,
            ) => self.collection_query_match(destination, op, handle),
            (MirCollectionOp::MatchGroup | MirCollectionOp::MatchNamed, Rep::Match) => {
                self.collection_select_match(destination, op, args, handle)
            }
            _ => self.collection_interval(destination, op, args, receiver, handle, rep),
        }
    }

    /// Integer/interval methods precede list dispatch.
    fn collection_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IntervalClamp, Rep::Int) => {
                self.collection_clamp_int(destination, args, handle)
            }
            (MirCollectionOp::IntervalClamp, Rep::Tuple) => {
                self.collection_interval_clamp(destination, args, handle)
            }
            (MirCollectionOp::IntervalLength | MirCollectionOp::IntervalContains, Rep::Tuple) => {
                self.collection_query_interval(destination, op, args, handle)
            }
            (MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion, Rep::Tuple) => {
                self.collection_combine_intervals(destination, op, args, handle)
            }
            (MirCollectionOp::IntervalMaterialize, Rep::Tuple) => {
                self.collection_materialize_interval(destination, handle)
            }
            _ => self.collection_list(destination, op, args, receiver, handle, rep),
        }
    }

    /// List methods precede map/set dispatch.
    fn collection_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::List) => {
                self.collection_length_list(destination, handle)
            }
            (MirCollectionOp::Minimum | MirCollectionOp::Maximum, Rep::List) => {
                self.collection_minimum_list(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Index, Rep::List) => {
                self.collection_index_list(destination, args, handle)
            }
            (MirCollectionOp::Append, Rep::List) => {
                self.collection_append_list(args, receiver, handle)
            }
            (MirCollectionOp::Contains, Rep::List) => {
                self.collection_contains_list(destination, args, receiver, handle)
            }
            (MirCollectionOp::Sum, Rep::List) => {
                self.collection_sum_list(destination, receiver, handle)
            }
            (MirCollectionOp::SortByKeys, Rep::List) => {
                self.collection_sort_list_by_keys(destination, args, handle)
            }
            (MirCollectionOp::AppendImmutable, Rep::List) => {
                self.collection_append_list_copy(destination, args, receiver, handle)
            }
            (
                MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst,
                Rep::List,
            ) => self.collection_take_list(destination, op, args, handle),
            (MirCollectionOp::First | MirCollectionOp::Last, Rep::List) => {
                self.collection_first_list(destination, op, handle)
            }
            (MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast, Rep::List) => {
                self.collection_remove_list_end(destination, op, handle)
            }
            (MirCollectionOp::ReverseInPlace, Rep::List) => {
                self.collection_reverse_list_in_place(handle)
            }
            (MirCollectionOp::Compare, Rep::Tuple | Rep::List) => {
                self.collection_compare_list(destination, args, handle, rep)
            }
            (MirCollectionOp::ArgMax | MirCollectionOp::ArgMin, Rep::List) => {
                self.collection_arg_extremum_list(destination, op, handle)
            }
            (MirCollectionOp::Reverse, Rep::List) => {
                self.collection_reverse_list(destination, handle)
            }
            (MirCollectionOp::Sort, Rep::List) => self.collection_sort_list(destination, handle),
            _ => self.collection_map(destination, op, args, receiver, handle, rep),
        }
    }

    /// Map/set methods precede text dispatch.
    fn collection_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Map | Rep::Set) => {
                self.collection_length_map(destination, handle)
            }
            (MirCollectionOp::IsEmpty, Rep::Map | Rep::Set) => {
                self.collection_is_empty_map(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Map) => {
                self.collection_index_map(destination, args, receiver, handle)
            }
            (MirCollectionOp::Contains | MirCollectionOp::Delete, Rep::Map | Rep::Set) => {
                self.collection_contains_map(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Put, Rep::Map) => self.collection_put_map(args, receiver, handle),
            (MirCollectionOp::Append, Rep::Set) => {
                self.collection_append_set(args, receiver, handle)
            }
            (MirCollectionOp::Keys, Rep::Map) => self.collection_keys_map(destination, handle),
            (MirCollectionOp::Values, Rep::Map) => self.collection_values_map(destination, handle),
            (
                MirCollectionOp::Union
                | MirCollectionOp::Intersection
                | MirCollectionOp::Difference
                | MirCollectionOp::SymmetricDifference,
                Rep::Set,
            ) => self.collection_set_algebra(destination, op, args, handle),
            (MirCollectionOp::IsSubset | MirCollectionOp::IsSuperset, Rep::Set) => {
                self.collection_set_relation(destination, op, args, handle)
            }
            _ => self.collection_text(destination, op, args, handle, rep),
        }
    }

    /// Text-only methods precede shared sequence dispatch.
    fn collection_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Text) => {
                self.collection_length_text(destination, handle)
            }
            (MirCollectionOp::TextEscape, Rep::Text) => {
                self.collection_escape_text(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Text) => {
                self.collection_index_text(destination, args, handle)
            }
            (
                MirCollectionOp::Uppercase | MirCollectionOp::Lowercase | MirCollectionOp::Trim,
                Rep::Text,
            ) => self.collection_map_text(destination, op, handle),
            (
                MirCollectionOp::StartsWith | MirCollectionOp::EndsWith | MirCollectionOp::Contains,
                Rep::Text,
            ) => self.collection_test_text(destination, op, args, handle),
            (MirCollectionOp::Split, Rep::Text) => {
                self.collection_split_text(destination, args, handle)
            }
            (MirCollectionOp::Replace, Rep::Text) => {
                self.collection_replace_text(destination, args, handle)
            }
            _ => self.collection_shared(destination, op, args, handle, rep),
        }
    }

    /// Refuse unmatched operation/carrier pairs after shared methods.
    fn collection_shared(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IsEmpty, Rep::Text | Rep::List) => {
                self.collection_is_empty_sequence(destination, handle, rep)
            }
            (MirCollectionOp::Slice, Rep::List | Rep::Text) => {
                self.collection_slice_shared(destination, args, handle, rep)
            }
            _ => Err(Decline::new(format!(
                "collection operation {op:?} on {rep:?}"
            ))),
        }
    }

    /// Store only with both destination and value; effects remain otherwise.
    fn finish_collection(
        &mut self,
        destination: Option<&MirPlace>,
        result: (Option<Value>, Rep),
    ) -> Lowered<()> {
        match (destination, result.0) {
            (Some(destination), value @ Some(_)) => {
                self.define_result(destination, value, result.1)
            }
            _ => Ok(()),
        }
    }

    /// Text length is not the header's byte length.
    fn collection_length_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::TEXT_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Read runtime length even for a discarded result.
    fn collection_length_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::LIST_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Text/list emptiness uses the corresponding length ABI.
    fn collection_is_empty_sequence(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let symbol = if rep == Rep::Text {
                &abi::TEXT_LEN
            } else {
                &abi::LIST_LEN
            };
            let length = self
                .call_runtime(symbol, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            (
                Some(self.builder.ins().icmp(IntCC::Equal, length, zero)),
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Rounded floats use trapping conversion to `i64`.
    fn collection_floor_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let rounded = match op {
                MirCollectionOp::Floor => self.builder.ins().floor(handle),
                MirCollectionOp::Ceiling => self.builder.ins().ceil(handle),
                MirCollectionOp::Round => self.builder.ins().nearest(handle),
                _ => self.builder.ins().trunc(handle),
            };
            (
                Some(self.builder.ins().fcvt_to_sint(types::I64, rounded)),
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Select unchecked negation for a negative integer.
    fn collection_absolute_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
            let flipped = self.builder.ins().ineg(handle);
            (
                Some(self.builder.ins().select(negative, flipped, handle)),
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Clear the sign without integer conversion.
    fn collection_absolute_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (Some(self.builder.ins().fabs(handle)), Rep::Float) };

        self.finish_collection(destination, result)
    }

    /// Signed comparison flags produce -1/0/1.
    fn collection_signum_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let positive = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThan, handle, zero);
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
            let positive = self.builder.ins().uextend(types::I64, positive);
            let negative = self.builder.ins().uextend(types::I64, negative);
            (Some(self.builder.ins().isub(positive, negative)), Rep::Int)
        };

        self.finish_collection(destination, result)
    }

    /// Require matching carriers for integer/float min/max.
    fn collection_minimum_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("minimum arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("minimum operand representation"));
            }
            let smallest = op == MirCollectionOp::Minimum;
            let picked = match (rep, smallest) {
                (Rep::Int, true) => self.builder.ins().smin(handle, other),
                (Rep::Int, false) => self.builder.ins().smax(handle, other),
                (_, true) => self.builder.ins().fmin(handle, other),
                (_, false) => self.builder.ins().fmax(handle, other),
            };
            (Some(picked), rep)
        };

        self.finish_collection(destination, result)
    }

    /// Numeric modes apply min/max bounds elementwise.
    fn collection_minimum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, bound] = args else {
                return Err(Decline::new("list extremum arity"));
            };
            let element = self.element_type(self.operand_type(receiver)?)?;
            let element_rep = rep_of(self.state.input.types, element)?;
            let (bound, bound_rep) = self.scalar(bound)?;
            if bound_rep != element_rep {
                return Err(Decline::new("list extremum bound representation"));
            }
            let mode = match (element_rep, op == MirCollectionOp::Minimum) {
                (Rep::Int, true) => 0,
                (Rep::Int, false) => 1,
                (Rep::Float, true) => 2,
                (Rep::Float, false) => 3,
                _ => return Err(Decline::new("list extremum over a non-number list")),
            };
            let bound = self.element_bits(bound, element_rep);
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::LIST_EXTREMUM, &[handle, bound, mode])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Delegate escaping to the text runtime.
    fn collection_escape_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::TEXT_ESCAPE, &[handle])?, Rep::Text) };

        self.finish_collection(destination, result)
    }

    /// Query kind selects bool/optional/list; require text input.
    fn collection_query_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, text] = args else {
                return Err(Decline::new("regex operation arity"));
            };
            let (text, text_rep) = self.scalar(text)?;
            if !matches!(text_rep, Rep::Text | Rep::Char) {
                return Err(Decline::new("regex operation on a non-text"));
            }
            let (symbol, result) = match op {
                MirCollectionOp::RegexMatches => (&abi::REGEX_MATCHES, Rep::Bool),
                MirCollectionOp::RegexFind => (&abi::REGEX_FIND, Rep::Opt),
                MirCollectionOp::RegexFindAll => (&abi::REGEX_FIND_ALL, Rep::List),
                _ => (&abi::REGEX_SPLIT, Rep::List),
            };
            (self.call_runtime(symbol, &[handle, text])?, result)
        };

        self.finish_collection(destination, result)
    }

    /// Operation selects text or replacement-list input.
    fn collection_replace_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, text, replacement] = args else {
                return Err(Decline::new("regex replace arity"));
            };
            let (text, text_rep) = self.scalar(text)?;
            let (replacement, replacement_rep) = self.scalar(replacement)?;
            let wanted = if op == MirCollectionOp::RegexReplace {
                Rep::Text
            } else {
                Rep::List
            };
            if !matches!(text_rep, Rep::Text | Rep::Char)
                || (replacement_rep != wanted
                    && !(wanted == Rep::Text && replacement_rep == Rep::Char))
            {
                return Err(Decline::new("regex replace operands"));
            }
            let symbol = if op == MirCollectionOp::RegexReplace {
                &abi::REGEX_REPLACE
            } else {
                &abi::REGEX_REPLACE_EACH
            };
            (
                self.call_runtime(symbol, &[handle, text, replacement])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Read stored match text or bounds.
    fn collection_query_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let (symbol, result) = match op {
                MirCollectionOp::MatchText => (&abi::MATCH_TEXT, Rep::Text),
                MirCollectionOp::MatchStart => (&abi::MATCH_START, Rep::Int),
                _ => (&abi::MATCH_END, Rep::Int),
            };
            (self.call_runtime(symbol, &[handle])?, result)
        };

        self.finish_collection(destination, result)
    }

    /// Number/name selection returns optional groups.
    fn collection_select_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, selector] = args else {
                return Err(Decline::new("match group arity"));
            };
            let (selector, selector_rep) = self.scalar(selector)?;
            let symbol = match (op, selector_rep) {
                (MirCollectionOp::MatchGroup, Rep::Int) => &abi::MATCH_GROUP,
                (MirCollectionOp::MatchNamed, Rep::Text | Rep::Char) => &abi::MATCH_NAMED,
                _ => return Err(Decline::new("match group selector")),
            };
            (self.call_runtime(symbol, &[handle, selector])?, Rep::Opt)
        };

        self.finish_collection(destination, result)
    }

    /// Optional destinations select non-trapping lookup.
    fn collection_index_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, index] = args else {
                return Err(Decline::new("index arity"));
            };
            let (index, index_rep) = self.scalar(index)?;
            if index_rep != Rep::Int {
                return Err(Decline::new("text index representation"));
            }
            let optional = match destination {
                Some(destination) => {
                    let ty = self.place_type(destination)?;
                    rep_of(self.state.input.types, ty)? == Rep::Opt
                }
                None => false,
            };
            if optional {
                let found = self
                    .call_runtime(&abi::TEXT_INDEX_OPT, &[handle, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                (Some(found), Rep::Opt)
            } else {
                let character = self
                    .call_runtime(&abi::TEXT_INDEX, &[handle, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                (Some(character), Rep::Text)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Integer clamp uses interval query mode.
    fn collection_clamp_int(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, target] = args else {
                return Err(Decline::new("interval clamp arity"));
            };
            let (target, target_rep) = self.scalar(target)?;
            if target_rep != Rep::Tuple {
                return Err(Decline::new("interval clamp representation"));
            }
            let mode = self.builder.ins().iconst(types::I32, 2);
            (
                self.call_runtime(&abi::INTERVAL_QUERY, &[mode, target, handle])?,
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Empty intersection traps rather than returning none.
    fn collection_interval_clamp(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("interval clamp arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Tuple {
                return Err(Decline::new("interval clamp representation"));
            }
            let mode = self.builder.ins().iconst(types::I32, 0);
            let boxed = self
                .call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?
                .ok_or_else(|| Decline::new("interval clamp result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let empty = self.builder.ins().icmp(IntCC::Equal, boxed, zero);
            self.trap_if(empty, "interval clamp produced an empty interval")?;
            (self.call_runtime(&abi::OPT_BITS, &[boxed])?, Rep::Tuple)
        };

        self.finish_collection(destination, result)
    }

    /// Normalize runtime containment results to `i8` booleans.
    fn collection_query_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let (mode, value) = if op == MirCollectionOp::IntervalLength {
                (0, self.builder.ins().iconst(types::I64, 0))
            } else {
                let [_, value] = args else {
                    return Err(Decline::new("interval query arity"));
                };
                let (value, value_rep) = self.scalar(value)?;
                if value_rep != Rep::Int {
                    return Err(Decline::new("interval query representation"));
                }
                (
                    if op == MirCollectionOp::IntervalContains {
                        1
                    } else {
                        2
                    },
                    value,
                )
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            let answer = self
                .call_runtime(&abi::INTERVAL_QUERY, &[mode, handle, value])?
                .ok_or_else(|| Decline::new("interval query result"))?;
            if op == MirCollectionOp::IntervalContains {
                let zero = self.builder.ins().iconst(types::I64, 0);
                (
                    Some(self.builder.ins().icmp(IntCC::NotEqual, answer, zero)),
                    Rep::Bool,
                )
            } else {
                (Some(answer), Rep::Int)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Return optional intersection/union handles.
    fn collection_combine_intervals(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("interval combine arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Tuple {
                return Err(Decline::new("interval combine representation"));
            }
            let mode = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(op == MirCollectionOp::IntervalUnion));
            (
                self.call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?,
                Rep::Opt,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require a list destination if present.
    fn collection_materialize_interval(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            if let Some(destination) = destination {
                let ty = self.place_type(destination)?;
                if rep_of(self.state.input.types, ty)? != Rep::List {
                    return Err(Decline::new("interval materialized as a non-list"));
                }
            }
            (
                self.call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Windows return lists; scalar indices need a destination for decoding.
    fn collection_index_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, index] = args else {
                return Err(Decline::new("index arity"));
            };
            let (index, index_rep) = self.scalar(index)?;
            if index_rep == Rep::Tuple {
                let window = self
                    .call_runtime(&abi::LIST_RANGE, &[handle, index])?
                    .ok_or_else(|| Decline::new("list window result"))?;
                let Some(destination) = destination else {
                    return Ok(());
                };
                return self.define_result(destination, Some(window), Rep::List);
            }
            if index_rep != Rep::Int {
                return Err(Decline::new("list index representation"));
            }
            let Some(destination) = destination else {
                return Err(Decline::new("index without destination"));
            };
            let element = self.place_type(destination)?;
            let element_rep = rep_of(self.state.input.types, element)?;
            let list_element = self.element_type(self.operand_type(&args[0])?)?;
            if element_rep == Rep::Opt && rep_of(self.state.input.types, list_element)? != Rep::Opt
            {
                let found = self
                    .call_runtime(&abi::LIST_GET_OPT, &[handle, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                (Some(found), Rep::Opt)
            } else {
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[handle, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                (Some(self.element_value(bits, element_rep)), element_rep)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Guard literal capacity before mutation; computed capacities decline.
    fn collection_append_list(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        if let Type::BoundedArray { capacity, .. } = resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            let radix_types::IndexExpr::Literal(bound) =
                self.state.input.types.get_index(*capacity)
            else {
                return Err(Decline::new("append to a list of computed capacity"));
            };
            let bound = i64::try_from(*bound).map_err(|_| Decline::new("bounded list capacity"))?;
            let live = self
                .call_runtime(&abi::LIST_LEN, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let limit = self.builder.ins().iconst(types::I64, bound);
            let full = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, live, limit);
            self.trap_if(full, "bounded collection push at capacity")?;
        }
        let element = self.element_type(self.operand_type(receiver)?)?;
        let (value, item_rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(item_rep, element)?;
        let bits = self.element_bits(value, item_rep);
        self.call_runtime(&abi::LIST_PUSH, &[handle, tag, bits])?;
        Ok(())
    }

    /// Use declared element width for the search tag.
    fn collection_contains_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, item] = args else {
                return Err(Decline::new("contains arity"));
            };
            let element = self.element_type(self.operand_type(receiver)?)?;
            let (value, item_rep) = self.element_operand(item, element)?;
            let tag = self.cell_tag_value(item_rep, element)?;
            let bits = self.element_bits(value, item_rep);
            (
                self.call_runtime(&abi::LIST_CONTAINS, &[handle, tag, bits])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Use the common map/set entry count ABI.
    fn collection_length_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Map/set emptiness shares the count ABI.
    fn collection_is_empty_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let length = self
                .call_runtime(&abi::MAP_LEN, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            (
                Some(self.builder.ins().icmp(IntCC::Equal, length, zero)),
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Destination optionality selects lookup ABI.
    fn collection_index_map(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, key] = args else {
                return Err(Decline::new("index arity"));
            };
            let Some(destination) = destination else {
                return Err(Decline::new("index without destination"));
            };
            let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
            let (key, key_rep) = self.element_operand(key, key_ty)?;
            let key_tag = self.cell_tag_value(key_rep, key_ty)?;
            let key = self.element_bits(key, key_rep);
            let result_rep = rep_of(self.state.input.types, self.place_type(destination)?)?;
            let open_values = matches!(
                resolve(self.state.input.types, value_ty.semantic_id()),
                Type::Primitive(Primitive::Valor | Primitive::Json)
            );
            if result_rep == Rep::Opt {
                // An open-data map hands its stored box back; any other optional wraps the entry.
                let symbol = if open_values {
                    &abi::MAP_GET_OPEN
                } else {
                    &abi::MAP_GET_OPT
                };
                (
                    self.call_runtime(symbol, &[handle, key_tag, key])?,
                    Rep::Opt,
                )
            } else {
                let bits = self
                    .call_runtime(&abi::MAP_GET, &[handle, key_tag, key])?
                    .ok_or_else(|| Decline::new("map get result"))?;
                (Some(self.element_value(bits, result_rep)), result_rep)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Membership/deletion share tagged keys and boolean results.
    fn collection_contains_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, key] = args else {
                return Err(Decline::new("key arity"));
            };
            let key_ty = match resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ) {
                Type::Map(key, _) | Type::Set(key) => MirType::semantic(*key),
                _ => return Err(Decline::new("key access of a non-map")),
            };
            let (key, key_rep) = self.element_operand(key, key_ty)?;
            let key_tag = self.cell_tag_value(key_rep, key_ty)?;
            let key = self.element_bits(key, key_rep);
            let symbol = if op == MirCollectionOp::Delete {
                &abi::MAP_REMOVE
            } else {
                &abi::MAP_HAS
            };
            (
                self.call_runtime(symbol, &[handle, key_tag, key])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Coerce/tag keys and values independently.
    fn collection_put_map(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, key, value] = args else {
            return Err(Decline::new("put arity"));
        };
        let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
        let (key, key_rep) = self.element_operand(key, key_ty)?;
        let (value, value_rep) = self.element_operand(value, value_ty)?;
        let key_tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        let value_tag = self.cell_tag_value(value_rep, value_ty)?;
        let value = self.element_bits(value, value_rep);
        self.call_runtime(&abi::MAP_SET, &[handle, key_tag, key, value_tag, value])?;
        Ok(())
    }

    /// Store a tagged key with unused zero value.
    fn collection_append_set(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        let element = match resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            Type::Set(element) => MirType::semantic(*element),
            _ => return Err(Decline::new("set type")),
        };
        let (value, rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(rep, element)?;
        let bits = self.element_bits(value, rep);
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.call_runtime(&abi::MAP_SET, &[handle, tag, bits, zero_tag, zero])?;
        Ok(())
    }

    /// Return keys retaining stored tags.
    fn collection_keys_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_KEYS, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// Return values retaining stored tags.
    fn collection_values_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_VALUES, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// Case/trim operations use runtime modes.
    fn collection_map_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let mode = match op {
                MirCollectionOp::Uppercase => 0,
                MirCollectionOp::Lowercase => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::TEXT_MAP, &[handle, mode])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Prefix/suffix/containment require a text needle.
    fn collection_test_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("text test arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Text {
                return Err(Decline::new("text test operand"));
            }
            let mode = match op {
                MirCollectionOp::StartsWith => 0,
                MirCollectionOp::EndsWith => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::TEXT_TEST, &[handle, other, mode])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require a text delimiter; return a list.
    fn collection_split_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, delimiter] = args else {
                return Err(Decline::new("split arity"));
            };
            let (delimiter, delimiter_rep) = self.scalar(delimiter)?;
            if delimiter_rep != Rep::Text {
                return Err(Decline::new("split delimiter"));
            }
            (
                self.call_runtime(&abi::TEXT_SPLIT, &[handle, delimiter])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require text search/replacement operands.
    fn collection_replace_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, from, to] = args else {
                return Err(Decline::new("replace arity"));
            };
            let (from, from_rep) = self.scalar(from)?;
            let (to, to_rep) = self.scalar(to)?;
            if from_rep != Rep::Text || to_rep != Rep::Text {
                return Err(Decline::new("replace operands"));
            }
            (
                self.call_runtime(&abi::TEXT_REPLACE, &[handle, from, to])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Element type selects int/float/exact-decimal sum.
    fn collection_sum_list(
        &mut self,
        destination: Option<&MirPlace>,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let element = self.element_type(self.operand_type(receiver)?)?;
            match rep_of(self.state.input.types, element)? {
                Rep::Int => (self.call_runtime(&abi::LIST_SUM_I64, &[handle])?, Rep::Int),
                Rep::Float => (
                    self.call_runtime(&abi::LIST_SUM_F64, &[handle])?,
                    Rep::Float,
                ),
                Rep::Dec => (self.call_runtime(&abi::LIST_SUM_DEC, &[handle])?, Rep::Dec),
                _ => return Err(Decline::new("sum of a non-number list")),
            }
        };

        self.finish_collection(destination, result)
    }

    /// Same-carrier -1/0/1 ordering; unordered floats give zero.
    fn collection_compare_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("compare arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("compare operand representation"));
            }
            let ordering = match rep {
                Rep::Text => self
                    .call_runtime(&abi::TEXT_CMP, &[handle, other])?
                    .ok_or_else(|| Decline::new("compare result"))?,
                Rep::Int => {
                    let less = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, handle, other);
                    let more = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, handle, other);
                    let less = self.builder.ins().uextend(types::I64, less);
                    let more = self.builder.ins().uextend(types::I64, more);
                    self.builder.ins().isub(more, less)
                }
                _ => {
                    let less = self.builder.ins().fcmp(FloatCC::LessThan, handle, other);
                    let more = self.builder.ins().fcmp(FloatCC::GreaterThan, handle, other);
                    let less = self.builder.ins().uextend(types::I64, less);
                    let more = self.builder.ins().uextend(types::I64, more);
                    self.builder.ins().isub(more, less)
                }
            };
            (Some(ordering), Rep::Int)
        };

        self.finish_collection(destination, result)
    }

    /// Paired ordering requires list keys.
    fn collection_sort_list_by_keys(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, keys] = args else {
                return Err(Decline::new("sort by keys arity"));
            };
            let (keys, keys_rep) = self.scalar(keys)?;
            if keys_rep != Rep::List {
                return Err(Decline::new("sort keys representation"));
            }
            (
                self.call_runtime(&abi::LIST_SORTED_BY_KEYS, &[handle, keys])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Coerce/tag an item for copy-on-append.
    fn collection_append_list_copy(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, item] = args else {
                return Err(Decline::new("append arity"));
            };
            let element = self.element_type(self.operand_type(receiver)?)?;
            let (value, item_rep) = self.element_operand(item, element)?;
            let tag = self.cell_tag_value(item_rep, element)?;
            let bits = self.element_bits(value, item_rep);
            (
                self.call_runtime(&abi::LIST_APPENDED, &[handle, tag, bits])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Text/list slicing requires integer half-open bounds.
    fn collection_slice_shared(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, start, end] = args else {
                return Err(Decline::new("slice arity"));
            };
            let (start, start_rep) = self.scalar(start)?;
            let (end, end_rep) = self.scalar(end)?;
            if start_rep != Rep::Int || end_rep != Rep::Int {
                return Err(Decline::new("slice bound representation"));
            }
            let symbol = if rep == Rep::Text {
                &abi::TEXT_SLICE
            } else {
                &abi::LIST_SLICE
            };
            (self.call_runtime(symbol, &[handle, start, end])?, rep)
        };

        self.finish_collection(destination, result)
    }

    /// Integer count plus mode selects take/drop window.
    fn collection_take_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, count] = args else {
                return Err(Decline::new("window arity"));
            };
            let (count, count_rep) = self.scalar(count)?;
            if count_rep != Rep::Int {
                return Err(Decline::new("window count representation"));
            }
            let mode = match op {
                MirCollectionOp::Take => 0,
                MirCollectionOp::TakeLast => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::LIST_WINDOW, &[handle, mode, count])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Optional endpoint lookup makes empty lists yield none.
    fn collection_first_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let index = if op == MirCollectionOp::First {
                self.builder.ins().iconst(types::I64, 0)
            } else {
                let length = self
                    .call_runtime(&abi::LIST_LEN, &[handle])?
                    .ok_or_else(|| Decline::new("length result"))?;
                let one = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().isub(length, one)
            };
            (
                self.call_runtime(&abi::LIST_GET_OPT, &[handle, index])?,
                Rep::Opt,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Return the optional removed endpoint.
    fn collection_remove_list_end(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let symbol = if op == MirCollectionOp::RemoveFirst {
                &abi::LIST_REMOVE_FIRST
            } else {
                &abi::LIST_REMOVE_LAST
            };
            (self.call_runtime(symbol, &[handle])?, Rep::Opt)
        };

        self.finish_collection(destination, result)
    }

    /// Reversal mutates without a result slot.
    fn collection_reverse_list_in_place(&mut self, handle: Value) -> Lowered<()> {
        self.call_runtime(&abi::LIST_REVERSE_IN_PLACE, &[handle])?;
        Ok(())
    }

    /// Retain NaN and signed-zero sign, like `f64::signum`.
    fn collection_signum_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let one = self.builder.ins().f64const(1.0);
            let signed = self.builder.ins().fcopysign(one, handle);
            let nan = self.builder.ins().fcmp(FloatCC::Unordered, handle, handle);
            (
                Some(self.builder.ins().select(nan, handle, signed)),
                Rep::Float,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Lexicographic ordering requires matching carriers.
    fn collection_compare_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("compare arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("compare operand representation"));
            }
            (
                self.call_runtime(&abi::LIST_COMPARE, &[handle, other])?,
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Compute as float; round to destination width.
    fn collection_scalar_math(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
        function: MirMathFunction,
    ) -> Lowered<()> {
        let result = {
            let Some(destination) = destination else {
                return Err(Decline::new("scalar math without destination"));
            };
            let number = if rep == Rep::Int {
                self.builder.ins().fcvt_from_sint(types::F64, handle)
            } else {
                handle
            };
            let computed = match function {
                MirMathFunction::Abs => self.builder.ins().fabs(number),
                MirMathFunction::Sqrt => self.builder.ins().sqrt(number),
                other => {
                    let code = match other {
                        MirMathFunction::Exp => 0,
                        MirMathFunction::Ln => 1,
                        MirMathFunction::Log10 => 2,
                        MirMathFunction::Sin => 3,
                        MirMathFunction::Cos => 4,
                        MirMathFunction::Cbrt => 6,
                        _ => 5,
                    };
                    let code = self.builder.ins().iconst(types::I32, code);
                    self.call_runtime(&abi::MATH_F64, &[code, number])?
                        .ok_or_else(|| Decline::new("math result"))?
                }
            };
            let rounded = if self.float_narrow_place(destination) == 1 {
                let narrow = self.builder.ins().fdemote(types::F32, computed);
                self.builder.ins().fpromote(types::F64, narrow)
            } else {
                computed
            };
            (Some(rounded), Rep::Float)
        };

        self.finish_collection(destination, result)
    }

    /// Use the common destination/discard path for tolerance tests.
    fn collection_approximate_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let result = { self.approximate(args)? };

        self.finish_collection(destination, result)
    }

    /// Argmin/argmax returns an optional index.
    fn collection_arg_extremum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let flag = i64::from(op == MirCollectionOp::ArgMax);
            let flag = self.builder.ins().iconst(types::I32, flag);
            (
                self.call_runtime(&abi::LIST_ARG_EXTREMUM, &[handle, flag])?,
                Rep::Opt,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Set algebra requires another set operand.
    fn collection_set_algebra(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("set algebra arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Set {
                return Err(Decline::new("set algebra operand"));
            }
            let code = match op {
                MirCollectionOp::Union => 0,
                MirCollectionOp::Intersection => 1,
                MirCollectionOp::Difference => 2,
                _ => 3,
            };
            let code = self.builder.ins().iconst(types::I32, code);
            (
                self.call_runtime(&abi::SET_ALGEBRA, &[handle, other, code])?,
                Rep::Set,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Subset/superset testing requires another set.
    fn collection_set_relation(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("set algebra arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Set {
                return Err(Decline::new("set algebra operand"));
            }
            let mode = i64::from(op == MirCollectionOp::IsSuperset);
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::SET_SUBSET, &[handle, other, mode])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Request a reversed copy, not mutation.
    fn collection_reverse_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            (
                self.call_runtime(&abi::LIST_REVERSED, &[handle])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Request a sorted copy using tagged ordering.
    fn collection_sort_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::LIST_SORTED, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// 1 for narrow float places; unknown/non-float types give 0.
    fn float_narrow_place(&self, place: &MirPlace) -> i64 {
        let Ok(ty) = self.place_type(place) else {
            return 0;
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Fractus, width)
                if width.is_float() && *width != NumericWidth::F64 =>
            {
                1
            }
            _ => 0,
        }
    }

    /// Binary32 round trip retains `f64`; re-rounding is idempotent.
    fn round_f32(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        self.builder.ins().fpromote(types::F64, narrow)
    }

    /// Round only narrow semantic float cells.
    fn round_float_cell(&mut self, value: Value, ty: MirType) -> Value {
        if rounds_f32(self.state.input.types, ty) {
            self.round_f32(value)
        } else {
            value
        }
    }

    /// Keep `f64`; other declared float widths use binary32.
    fn round_float_width(&mut self, value: Value, width: NumericWidth) -> Value {
        if width == NumericWidth::F64 {
            value
        } else {
            self.round_f32(value)
        }
    }

    /// Tolerance input: keep float or convert `i64`; else decline.
    fn float_operand(&mut self, operand: &MirOperand) -> Lowered<Value> {
        let (value, rep) = self.scalar(operand)?;
        match rep {
            Rep::Float => Ok(value),
            Rep::Int => Ok(self.builder.ins().fcvt_from_sint(types::F64, value)),
            _ => Err(Decline::new("approximate operand")),
        }
    }

    /// Ignore a single NaN operand when selecting maximum.
    fn rust_fmax(&mut self, a: Value, b: Value) -> Value {
        let greater = self.builder.ins().fcmp(FloatCC::GreaterThan, a, b);
        let picked = self.builder.ins().select(greater, a, b);
        let b_nan = self.builder.ins().fcmp(FloatCC::Unordered, b, b);
        self.builder.ins().select(b_nan, a, picked)
    }

    /// Three arguments select absolute tolerance; five add relative tolerance/negation. Default
    /// integer tolerances use exact runtime comparison; narrow pairs round inputs.
    fn approximate(&mut self, args: &[MirOperand]) -> Lowered<(Option<Value>, Rep)> {
        match args {
            [left, right, tolerance] => {
                let left = self.float_operand(left)?;
                let right = self.float_operand(right)?;
                let tolerance = self.float_operand(tolerance)?;
                let difference = self.builder.ins().fsub(left, right);
                let distance = self.builder.ins().fabs(difference);
                let within = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::LessThanOrEqual, distance, tolerance);
                Ok((Some(within), Rep::Bool))
            }
            [left, right, relative, absolute, negated] => {
                let (negated, negated_rep) = self.scalar(negated)?;
                if negated_rep != Rep::Bool {
                    return Err(Decline::new("approximate negation flag"));
                }
                let default_tolerance = matches!(
                    (relative, absolute),
                    (
                        MirOperand::Constant(MirConstant::Float(relative)),
                        MirOperand::Constant(MirConstant::Float(absolute)),
                    ) if (*relative - 1e-9).abs() == 0.0 && *absolute == 0.0
                );
                let (a, a_rep) = self.scalar(left)?;
                let (b, b_rep) = self.scalar(right)?;
                let equal = if a_rep == Rep::Int && b_rep == Rep::Int && default_tolerance {
                    self.call_runtime(&abi::APPROX_INT, &[a, b])?
                        .ok_or_else(|| Decline::new("approximate result"))?
                } else {
                    let narrow = [left, right].iter().all(|operand| {
                        self.operand_type(operand).is_ok_and(|ty| {
                            matches!(
                                resolve(self.state.input.types, ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Fractus, width)
                                    if *width != NumericWidth::F64
                            )
                        })
                    });
                    let mut a = self.float_operand(left)?;
                    let mut b = self.float_operand(right)?;
                    let mut relative = self.float_operand(relative)?;
                    let mut absolute = self.float_operand(absolute)?;
                    if narrow {
                        for value in [&mut a, &mut b, &mut relative, &mut absolute] {
                            let reduced = self.builder.ins().fdemote(types::F32, *value);
                            *value = self.builder.ins().fpromote(types::F64, reduced);
                        }
                    }
                    let magnitude_a = self.builder.ins().fabs(a);
                    let magnitude_b = self.builder.ins().fabs(b);
                    let larger = self.rust_fmax(magnitude_a, magnitude_b);
                    let scaled = self.builder.ins().fmul(relative, larger);
                    let limit = self.rust_fmax(scaled, absolute);
                    let difference = self.builder.ins().fsub(a, b);
                    let distance = self.builder.ins().fabs(difference);
                    self.builder
                        .ins()
                        .fcmp(FloatCC::LessThanOrEqual, distance, limit)
                };
                Ok((Some(self.builder.ins().bxor(equal, negated)), Rep::Bool))
            }
            _ => Err(Decline::new("approximate arity")),
        }
    }

    /// Plain union/unknown reads can unbox proven members.
    fn reads_union(&self, value: &MirValue) -> bool {
        let MirValueKind::Operand(operand @ MirOperand::Place(_)) = &value.kind else {
            return false;
        };
        self.operand_type(operand).is_ok_and(|ty| {
            matches!(
                resolve(self.state.input.types, ty.semantic_id()),
                Type::Union(_) | Type::Primitive(Primitive::Ignotum)
            )
        })
    }

    /// Read storage/constants/prior values; unit gives `None`.
    fn operand(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        match operand {
            MirOperand::Constant(constant) => self.constant(constant),
            MirOperand::Place(place) if !place.projections.is_empty() => {
                let (value, rep) = self.read_projected(place)?;
                Ok((Some(value), rep))
            }
            MirOperand::Place(place) => {
                let (variable, rep) = self.place_slot(place)?;
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                Ok((Some(self.builder.use_var(variable)), rep))
            }
            MirOperand::Temp(id) => {
                let (variable, rep) = self.slot(Slot::Temp(*id))?;
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                Ok((Some(self.builder.use_var(variable)), rep))
            }
            MirOperand::Value(id) => self
                .values
                .get(id)
                .copied()
                .ok_or_else(|| Decline::new("value used before definition")),
        }
    }

    /// The value a `return` hands over. A function that returns an exact `u64` as its pattern
    /// hands over the pattern of a tracked exact value; every other integer narrows to `i64`.
    fn returned_value(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        if self.pattern_return {
            let tracked = match operand {
                MirOperand::Temp(id) => self.pattern_slots.contains(&Slot::Temp(*id)),
                MirOperand::Place(place) => self.pattern_slots.contains(&Self::base_slot(place)),
                _ => false,
            };
            if tracked && let (Some(value), Rep::Int) = self.operand(operand)? {
                return Ok((Some(self.u64_pattern(value)?), Rep::Int));
            }
        }
        self.operand_narrow(operand)
    }

    /// Keep unit; narrow integer intermediates to `i64`.
    fn operand_narrow(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        match self.operand(operand)? {
            (Some(value), Rep::Int) => Ok((Some(self.narrow(value)?), Rep::Int)),
            other => Ok(other),
        }
    }

    /// Reject unit; narrowing traps overflow or declines huge constants. A `wrapping<u64>` keeps
    /// its raw 64-bit pattern: it is a bit pattern in the `i64` carrier, not a signed value.
    fn scalar(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Int {
            if self.u64_word_operand(operand) && self.is_wide(value) {
                return Ok((self.builder.ins().ireduce(types::I64, value), rep));
            }
            return Ok((self.narrow(value)?, rep));
        }
        Ok((value, rep))
    }

    /// Reject unit but retain `i128` intermediates. A `wrapping<u64>` zero-extends as it is
    /// read, so its exact value in `[0, 2^64)` takes part in exact arithmetic, ordering,
    /// display and conversions; the slot holds the same bits in an `i64`.
    fn scalar_wide(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Int
            && !self.is_wide(value)
            && (self.u64_word_operand(operand) || self.pattern_param_operand(operand))
        {
            return Ok((self.builder.ins().uextend(types::I128, value), rep));
        }
        Ok((value, rep))
    }

    /// Whether the operand reads a parameter that takes an exact `u64` as its pattern.
    fn pattern_param_operand(&self, operand: &MirOperand) -> bool {
        matches!(
            operand,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(local),
                projections,
            }) if projections.is_empty() && self.pattern_params.contains(local)
        )
    }

    /// The 64-bit pattern of an exact `u64` handed across a call: the value itself when it is
    /// narrow, the low half of a wide one after checking it lies in `[0, 2^64)`.
    fn u64_pattern(&mut self, value: Value) -> Lowered<Value> {
        if !self.is_wide(value) {
            return Ok(value);
        }
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().uextend(types::I128, low);
        let differs = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        self.trap_if(differs, trap_text::NUMERUS_OVERFLOW)?;
        Ok(low)
    }

    /// Reject unit; the operand's carrier value as stored, with no extension.
    fn scalar_pattern(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        match self.operand(operand)? {
            (Some(value), rep) => Ok((value, rep)),
            (None, _) => Err(Decline::new("unit operand")),
        }
    }

    /// The width of a `wrapping<W>` operand, by its static type; `None` for any other operand.
    fn operand_word_width(&self, operand: &MirOperand) -> Option<NumericWidth> {
        let ty = self.operand_type(operand).ok()?;
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::ModularWord(width) => Some(*width),
            _ => None,
        }
    }

    /// Whether the operand is statically a `wrapping<u64>`: an unsigned 64-bit pattern whose
    /// exact value needs a zero extension.
    fn u64_word_operand(&self, operand: &MirOperand) -> bool {
        self.operand_word_width(operand) == Some(NumericWidth::U64)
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

    /// Construct the empty tensor aggregate: the interpreter admits only the
    /// elementless form, so the bridge's empty-tensor symbol is the whole surface.
    fn construct_empty_tensor(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        if !matches!(&aggregate.fields, MirAggregateFields::Ordered(items) if items.is_empty()) {
            return Err(Decline::new("tensor construct with elements"));
        }
        let handle = self
            .call_runtime(&abi::device::TENSOR_EMPTY, &[])?
            .expect("tensor empty returns a handle");
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Resolve direct/closure/unique definition or function-value calls; ordinary direct calls
    /// refuse failable/generator targets. Copy mutable arguments back.
    fn call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirCallee,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let mut environment = None;
        let id = match callee {
            MirCallee::Function(id) => *id,
            MirCallee::Definition { source, type_args } if type_args.is_empty() => {
                let mut matches = self
                    .state
                    .input
                    .program
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(function), None) => function.id,
                    _ => return Err(Decline::new("ambiguous definition call")),
                }
            }
            MirCallee::Value(operand) => {
                return self.indirect_call(destination, operand, args);
            }
            MirCallee::Closure(closure) => {
                let (record, rep) = self.scalar(&closure.environment)?;
                if rep != Rep::Record {
                    return Err(Decline::new("closure environment representation"));
                }
                environment = Some(record);
                closure.function
            }
            MirCallee::Definition { .. } => return Err(Decline::new("indirect call")),
        };
        // Dispatch targets route through the device-session bridge, never a local body.
        if self.state.device_target(id) {
            return self.device_call(destination, id, args);
        }
        let reference = self.function_ref(id)?;
        let params: Vec<Rep> = {
            let callee = self
                .state
                .input
                .program
                .functions
                .iter()
                .find(|function| function.id == id)
                .ok_or_else(|| Decline::new("unknown callee"))?;
            callee
                .params
                .iter()
                .enumerate()
                .map(|(index, param)| {
                    rep_of(
                        self.state.input.types,
                        self.state.param_type(id, index, param.ty),
                    )
                })
                .collect::<Lowered<_>>()?
        };
        if self
            .state
            .input
            .program
            .functions
            .iter()
            .any(|function| function.id == id && function.error_ty.is_some())
        {
            return Err(Decline::new("failable call outside a try"));
        }
        if self
            .state
            .input
            .program
            .functions
            .iter()
            .any(|function| function.id == id && function.is_generator)
        {
            return Err(Decline::new("direct call of a generator"));
        }
        let mut values = Vec::with_capacity(args.len() + 2);
        values.push(self.arena.expect("arena entry parameter"));
        values.extend(environment);
        let by_address = self.address_flags(id);
        let returns = self.call_arguments(&by_address, args, &params, Some(id), &mut values)?;
        self.publish_tensors();
        let call = self.builder.ins().call(reference, &values);
        let results = self.builder.inst_results(call).to_vec();
        self.read_back_arguments(args, &returns)?;
        if let Some(destination) = destination
            && let Some(result) = results.first()
        {
            let (variable, _) = self.place_slot(destination)?;
            let result = self.pattern_result(destination, *result);
            self.builder.def_var(variable, result);
        }
        Ok(())
    }

    /// A call result stored in an exact slot: the callee handed over a `u64` pattern, which the
    /// slot holds zero-extended.
    fn pattern_result(&mut self, destination: &MirPlace, result: Value) -> Value {
        if !self.is_wide(result) && self.wide_slots.contains(&Self::base_slot(destination)) {
            self.builder.ins().uextend(types::I128, result)
        } else {
            result
        }
    }

    /// Route one call to a dispatch target through the bridge's device-call symbol.
    ///
    /// Arguments become one tagged cell per declared parameter (integers, floats and
    /// booleans by their scalar carriers, tensors by registry handle); the result list
    /// carries each mutable parameter's final value in declaration order, then the
    /// return value when the callee's result is not unit. Mutable write-back stores
    /// through the caller places, mirroring the interpreter's dispatch contract.
    /// Failable device calls, mutable arguments without caller places, and non-scalar
    /// argument or result carriers decline by name: the bridge marshals exactly these
    /// cells.
    fn device_call(
        &mut self,
        destination: Option<&MirPlace>,
        id: MirFunctionId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let callee = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        if callee.error_ty.is_some() {
            return Err(Decline::new("failable device call"));
        }
        // Lane parameters are launch builtins the dispatcher seeds, never call
        // arguments; the interpreter filters them the same way before dispatch.
        let params = callee
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        if args.len() != params.len() {
            return Err(Decline::new("device call arity"));
        }
        let mut cells = Vec::with_capacity(args.len());
        for (param, arg) in params.iter().zip(args) {
            let rep = rep_of(self.state.input.types, param.ty)?;
            if !matches!(rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor) {
                return Err(Decline::new("device call argument representation"));
            }
            if param.mode == MirParamMode::MutRef && !matches!(arg, MirOperand::Place(_)) {
                return Err(Decline::new("device call mutable argument place"));
            }
            cells.push((rep, param.ty, arg));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for &(rep, ty, arg) in &cells {
            let (value, have) = self.scalar(arg)?;
            let value = self.coerce(value, have, rep)?;
            // A float argument carries the value its own store already rounded; the tag
            // alone records the declared width for the bridge's cell decode.
            let tag = self.cell_tag_value(rep, ty)?;
            // The argument list lives for this call only, and its tensors are named by the
            // caller's slots, so the handles are not pinned.
            let bits = self.element_bits_unpinned(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        let function = self.builder.ins().iconst(types::I64, i64::from(id.0));
        let mut mutable_mask = 0u64;
        for (index, param) in params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef {
                mutable_mask |= 1 << index;
            }
        }
        let mask_bits = i64::try_from(mutable_mask)
            .map_err(|_| Decline::new("device call mutable mask width"))?;
        let mask = self.builder.ins().iconst(types::I64, mask_bits);
        let results = self
            .call_runtime(&abi::device::DEVICE_CALL, &[function, mask, list])?
            .expect("device call returns a result list");
        // Mutable write-back cells come first, in the same declaration order
        // the mask bits name; only those arguments have a result cell.
        let mut result_index = 0usize;
        for (index, &(rep, _, arg)) in cells.iter().enumerate() {
            if mutable_mask >> index & 1 == 0 {
                continue;
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            result_index += 1;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let MirOperand::Place(place) = arg else {
                return Err(Decline::new("device call mutable argument place"));
            };
            let (variable, _) = self.place_slot(place)?;
            self.builder.def_var(variable, value);
        }
        let result_rep = (destination.is_some())
            .then(|| rep_of(self.state.input.types, callee.return_ty))
            .transpose()?
            .filter(|rep| *rep != Rep::Unit);
        if let (Some(destination), Some(rep)) = (destination, result_rep) {
            if !matches!(rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor) {
                return Err(Decline::new("device call result representation"));
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, value);
        }
        Ok(())
    }

    /// Eagerly collect a unique generator; no suspension survives.
    fn cursor_stream(
        &mut self,
        destination: &MirPlace,
        callee: radix_hir::DefId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let mut matches = self
            .state
            .input
            .program
            .functions
            .iter()
            .filter(|function| function.source == Some(callee));
        let (Some(target), None) = (matches.next(), matches.next()) else {
            return Err(Decline::new("ambiguous generator"));
        };
        if !target.is_generator {
            return Err(Decline::new("cursor stream of a non-generator"));
        }
        let id = target.id;
        let params: Vec<Rep> = target
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                rep_of(
                    self.state.input.types,
                    self.state.param_type(id, index, param.ty),
                )
            })
            .collect::<Lowered<_>>()?;
        let reference = self.function_ref(id)?;
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let mut values = vec![self.arena.expect("arena entry parameter"), list];
        for (position, arg) in args.iter().enumerate() {
            let (value, have) = self.scalar(arg)?;
            let value = match params.get(position) {
                Some(want) => self.coerce(value, have, *want)?,
                None => value,
            };
            values.push(value);
        }
        self.publish_tensors();
        self.builder.ins().call(reference, &values);
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::List {
            return Err(Decline::new("cursor stream destination"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Require a function object/type; coerce retained results.
    fn indirect_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirOperand,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (object, rep) = self.scalar(callee)?;
        if rep != Rep::Func {
            return Err(Decline::new("call of a non-function"));
        }
        let ty = self.operand_type(callee)?;
        let result = self.indirect_call_value(object, ty, args)?;
        if let Some(destination) = destination
            && let Some((result, result_rep)) = result
        {
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result = self.coerce(result, result_rep, slot_rep)?;
            self.builder.def_var(variable, result);
        }
        Ok(())
    }

    /// Split status/result/error-bit returns into MIR continuations, copying mutable arguments
    /// back on both edges.
    fn try_call(
        &mut self,
        destination: Option<&MirPlace>,
        callee: &MirCallee,
        args: &[MirOperand],
        ok_block: MirBlockId,
        error_place: &MirPlace,
        error_block: MirBlockId,
    ) -> Lowered<()> {
        let (target, param_reps, result_rep, error_rep, abi_signature, indirect_flags) =
            match callee {
                MirCallee::Value(operand) => self.try_indirect_target(operand)?,
                _ => self.try_direct_target(callee)?,
            };
        let mut values = Vec::with_capacity(args.len() + 2);
        values.push(self.arena.expect("arena entry parameter"));
        if let TryTarget::Direct(_, Some(environment)) | TryTarget::Indirect(_, environment) =
            &target
        {
            values.push(*environment);
        }
        let by_address = match &target {
            TryTarget::Direct(id, _) => self.address_flags(*id),
            TryTarget::Indirect(..) => indirect_flags.clone(),
        };
        let direct = match &target {
            TryTarget::Direct(id, _) => Some(*id),
            TryTarget::Indirect(..) => None,
        };
        let returns = self.call_arguments(&by_address, args, &param_reps, direct, &mut values)?;
        self.publish_tensors();
        let call = match target {
            TryTarget::Direct(id, _) => {
                let reference = self.function_ref(id)?;
                self.builder.ins().call(reference, &values)
            }
            TryTarget::Indirect(code, _) => {
                let signature = abi_signature.ok_or_else(|| Decline::new("indirect signature"))?;
                let signature_ref = self.builder.import_signature(signature);
                self.builder
                    .ins()
                    .call_indirect(signature_ref, code, &values)
            }
        };
        let results = self.builder.inst_results(call).to_vec();
        let status = *results
            .first()
            .ok_or_else(|| Decline::new("failable call status"))?;
        let payload = *results
            .last()
            .ok_or_else(|| Decline::new("failable call payload"))?;
        let ok_target = self.block(ok_block)?;
        let error_target = self.block(error_block)?;
        let failed = self.builder.create_block();
        let succeeded = self.builder.create_block();
        self.builder.ins().brif(status, failed, &[], succeeded, &[]);

        self.builder.switch_to_block(succeeded);
        self.read_back_arguments(args, &returns)?;
        if let (Some(destination), true) = (destination, result_rep != Rep::Unit) {
            let result = *results
                .get(1)
                .ok_or_else(|| Decline::new("failable call result"))?;
            let (variable, slot_rep) = self.place_slot(destination)?;
            let result = self.coerce(result, result_rep, slot_rep)?;
            let result = self.pattern_result(destination, result);
            self.builder.def_var(variable, result);
        }
        self.builder.ins().jump(ok_target, &[]);

        self.builder.switch_to_block(failed);
        self.read_back_arguments(args, &returns)?;
        let (variable, slot_rep) = self.place_slot(error_place)?;
        let error = self.element_value(payload, error_rep);
        let error = self.coerce(error, error_rep, slot_rep)?;
        self.builder.def_var(variable, error);
        self.builder.ins().jump(error_target, &[]);
        Ok(())
    }

    /// Resolve failable direct/closure targets; generic/ambiguous calls decline.
    fn try_direct_target(&mut self, callee: &MirCallee) -> Lowered<TryCallInfo> {
        let types_table = self.state.input.types;
        let mut environment = None;
        let id = match callee {
            MirCallee::Function(id) => *id,
            MirCallee::Definition { source, type_args } if type_args.is_empty() => {
                let mut matches = self
                    .state
                    .input
                    .program
                    .functions
                    .iter()
                    .filter(|function| function.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(function), None) => function.id,
                    _ => return Err(Decline::new("ambiguous definition call")),
                }
            }
            MirCallee::Closure(closure) => {
                let (record, rep) = self.scalar(&closure.environment)?;
                if rep != Rep::Record {
                    return Err(Decline::new("closure environment representation"));
                }
                environment = Some(record);
                closure.function
            }
            _ => return Err(Decline::new("indirect call")),
        };
        let target = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        let params = target
            .params
            .iter()
            .enumerate()
            .map(|(index, param)| rep_of(types_table, self.state.param_type(id, index, param.ty)))
            .collect::<Lowered<Vec<_>>>()?;
        let error = target
            .error_ty
            .map(|ty| rep_of(types_table, ty))
            .transpose()?
            .ok_or_else(|| Decline::new("try of a non-failable callee"))?;
        let result = rep_of(types_table, target.return_ty)?;
        Ok((
            TryTarget::Direct(id, environment),
            params,
            result,
            error,
            None,
            Vec::new(),
        ))
    }

    /// Derive failable indirect ABI; decode code/environment from the object.
    fn try_indirect_target(&mut self, operand: &MirOperand) -> Lowered<TryCallInfo> {
        let types_table = self.state.input.types;
        let (object, rep) = self.scalar(operand)?;
        if rep != Rep::Func {
            return Err(Decline::new("call of a non-function"));
        }
        let ty = self.operand_type(operand)?;
        let Type::Func(signature) = resolve(types_table, ty.semantic_id()) else {
            return Err(Decline::new("call of a non-function"));
        };
        let Some(err) = signature.err else {
            return Err(Decline::new("try of a non-failable callee"));
        };
        let flags = self.type_address_flags(signature);
        let mut abi_signature = self.state.module.make_signature();
        abi_signature.params.push(AbiParam::new(self.state.pointer));
        abi_signature.params.push(AbiParam::new(types::I64));
        let mut params = Vec::with_capacity(signature.params.len());
        for (position, param) in signature.params.iter().enumerate() {
            let rep = rep_of(
                types_table,
                MirType::semantic(param_value_type(types_table, param.ty)),
            )?;
            let Some(cl) = rep.cl_type() else {
                return Err(Decline::new("unit parameter"));
            };
            let cl = if flags.get(position).copied().unwrap_or(false) {
                types::I64
            } else {
                cl
            };
            abi_signature.params.push(AbiParam::new(cl));
            params.push(rep);
        }
        let result = rep_of(types_table, MirType::semantic(signature.ret))?;
        let error = rep_of(types_table, MirType::semantic(err))?;
        abi_signature.returns.push(AbiParam::new(types::I8));
        if let Some(cl) = result.cl_type() {
            abi_signature.returns.push(AbiParam::new(cl));
        }
        abi_signature.returns.push(AbiParam::new(types::I64));
        let (code, environment) = self.function_parts(object)?;
        Ok((
            TryTarget::Indirect(code, environment),
            params,
            result,
            error,
            Some(abi_signature),
            flags,
        ))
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

    /// Lower the bridge-backed tensor collection operations: creation by fill and shape,
    /// checked coordinate reads and coordinate writes. The element carrier comes from the
    /// call's result type (creation) or the receiver's element type (reads/writes); the
    /// shape and index operands are runtime lists of integer cells the bridge validates
    /// with the interpreter's own failure behavior. Optional reads decline by name.
    fn tensor_collection(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        match op {
            MirCollectionOp::TensorShape => {
                let ([receiver], Some(destination)) = (args, destination) else {
                    return Err(Decline::new("tensor shape shape"));
                };
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor shape receiver"));
                }
                let extents = self
                    .call_runtime(&abi::device::TENSOR_SHAPE, &[handle])?
                    .expect("tensor shape returns a list");
                self.define_result(destination, Some(extents), Rep::List)
            }
            MirCollectionOp::TensorCreate => {
                let [_, fill, shape] = args else {
                    return Err(Decline::new("tensor create arity"));
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor create without destination"));
                };
                let Type::Tensor(element, _) =
                    self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor create result type"));
                };
                let kind = dense_kind_code(self.state.input.types, *element)
                    .ok_or_else(|| Decline::new("tensor create element"))?;
                let element_ty = MirType::semantic(*element);
                let (fill, rep) = self.element_operand(fill, element_ty)?;
                let tag = self.cell_tag_value(rep, element_ty)?;
                let bits = self.element_bits(fill, rep);
                let (shape, shape_rep) = self.scalar(shape)?;
                if shape_rep != Rep::List {
                    return Err(Decline::new("tensor create shape operand"));
                }
                let kind = self.builder.ins().iconst(types::I64, kind);
                let handle = self
                    .call_runtime(&abi::device::TENSOR_CREATE, &[tag, bits, shape, kind])?
                    .expect("tensor create returns a handle");
                self.define_result(destination, Some(handle), Rep::Tensor)
            }
            MirCollectionOp::TensorGet => {
                let [receiver, index] = args else {
                    return Err(Decline::new("tensor get arity"));
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor get without destination"));
                };
                if matches!(
                    self.state.input.types.get(call.return_ty.semantic_id()),
                    Type::Option(_)
                ) {
                    return Err(Decline::new("device tensor optional read"));
                }
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor get receiver"));
                }
                let element = self.tensor_element_type(receiver)?;
                let rep = rep_of(self.state.input.types, MirType::semantic(element))?;
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor get index operand"));
                }
                let bits = self
                    .call_runtime(&abi::device::TENSOR_GET, &[handle, index])?
                    .expect("tensor get returns bits");
                let value = self.element_value(bits, rep);
                self.define_result(destination, Some(value), rep)
            }
            MirCollectionOp::TensorSet => {
                let [receiver, index, value] = args else {
                    return Err(Decline::new("tensor set arity"));
                };
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor set receiver"));
                }
                let element = self.tensor_element_type(receiver)?;
                let element_ty = MirType::semantic(element);
                let (value, rep) = self.element_operand(value, element_ty)?;
                let tag = self.cell_tag_value(rep, element_ty)?;
                let bits = self.element_bits(value, rep);
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor set index operand"));
                }
                self.call_runtime(&abi::device::TENSOR_SET, &[handle, index, tag, bits])?;
                Ok(())
            }
            MirCollectionOp::TensorFlatten => {
                let ([receiver], Some(destination)) = (args, destination) else {
                    return Err(Decline::new("tensor flatten shape"));
                };
                let Type::Array(element) = self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor flatten result type"));
                };
                let element = *element;
                self.tensor_to_list(destination, receiver, element)
            }
            MirCollectionOp::TensorFromFlat => {
                let (flat, shape, fill) = match args {
                    [_, flat, shape] => (flat, shape, None),
                    [_, flat, shape, fill] => (flat, shape, Some(fill)),
                    _ => return Err(Decline::new("tensor from flat arity")),
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor from flat without destination"));
                };
                let Type::Tensor(element, _) =
                    self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor from flat result type"));
                };
                let element_ty = MirType::semantic(*element);
                let kind = self.flat_kind(*element, "tensor from flat")?;
                let (list, list_rep) = self.scalar(flat)?;
                if list_rep != Rep::List {
                    return Err(Decline::new("tensor from flat source"));
                }
                let extents =
                    self.tensor_extents(call.return_ty, Some(shape), "tensor from flat")?;
                let (fill_tag, fill_bits, flags) = match fill {
                    Some(fill) => {
                        let (value, rep) = self.element_operand(fill, element_ty)?;
                        let tag = self.cell_tag_value(rep, element_ty)?;
                        let bits = self.element_bits_unpinned(value, rep);
                        (tag, bits, 1)
                    }
                    None => (
                        self.builder.ins().iconst(types::I32, 0),
                        self.builder.ins().iconst(types::I64, 0),
                        0,
                    ),
                };
                let kind = self.builder.ins().iconst(types::I64, kind);
                let flags_value = self.builder.ins().iconst(types::I32, flags);
                let handle = self
                    .call_runtime(
                        &abi::device::TENSOR_FROM_FLAT,
                        &[list, extents, kind, fill_tag, fill_bits, flags_value],
                    )?
                    .ok_or_else(|| Decline::new("tensor from flat result"))?;
                // The exact form fails on a count mismatch as any conversion does; the padded
                // form has no recoverable failure.
                let handle = if flags == 0 {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
                    self.finish_conversion(
                        handle,
                        Some((
                            failed,
                            convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE),
                        )),
                        None,
                        Rep::Tensor,
                        None,
                    )?
                } else {
                    handle
                };
                self.define_result(destination, Some(handle), Rep::Tensor)
            }
            _ => Err(Decline::new("device collection operation")),
        }
    }

    /// The dense kind code a flat list and a tensor of `element` exchange cells under, or a named
    /// decline. A `u64` element can exceed the integer cell, so it stays declined.
    pub(super) fn flat_kind(&self, element: TypeId, what: &'static str) -> Lowered<i64> {
        match dense_kind_code(self.state.input.types, element) {
            Some(kind) if kind != abi::device::DENSE_KIND_U64 => Ok(kind),
            _ => Err(Decline::new(format!("{what} element"))),
        }
    }

    /// Copy the cells of a tensor operand into a fresh list of `element`, defining `destination`.
    fn tensor_to_list(
        &mut self,
        destination: &MirPlace,
        tensor: &MirOperand,
        element: TypeId,
    ) -> Lowered<()> {
        self.flat_kind(element, "tensor flatten")?;
        let (handle, handle_rep) = self.scalar(tensor)?;
        if handle_rep != Rep::Tensor {
            return Err(Decline::new("tensor flatten receiver"));
        }
        let element_ty = MirType::semantic(element);
        let rep = rep_of(self.state.input.types, element_ty)?;
        let tag = self.cell_tag_value(rep, element_ty)?;
        let list = self
            .call_runtime(&abi::device::TENSOR_FLATTEN, &[handle, tag])?
            .ok_or_else(|| Decline::new("tensor flatten result"))?;
        self.define_result(destination, Some(list), Rep::List)
    }

    /// The element type of a tensor-typed operand's storage, or a named decline.
    fn tensor_element_type(&self, operand: &MirOperand) -> Lowered<TypeId> {
        let ty = self.operand_type(operand)?;
        match self.state.input.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) => Ok(*element),
            _ => Err(Decline::new("tensor operand type")),
        }
    }

    /// Pass a serialized descriptor and the call's tagged operands to a shape bridge symbol.
    ///
    /// Each operand becomes one tagged cell of a fresh argument list, in order, so a descriptor's
    /// argument indexes name the same operands the interpreter's expression evaluator reads.
    fn shape_bridge_call(
        &mut self,
        symbol: &abi::RuntimeSymbol,
        bytes: &[u8],
        args: &[MirOperand],
    ) -> Lowered<Option<Value>> {
        let data = self.state.string_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let descriptor = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self.builder.ins().iconst(
            types::I64,
            i64::try_from(bytes.len()).map_err(|_| Decline::new("shape descriptor length"))?,
        );
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for argument in args {
            let (value, rep) = self.scalar(argument)?;
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        self.call_runtime(symbol, &[descriptor, length, list])
    }

    /// Evaluate one runtime shape extent from the call's operands, as the interpreter's `f64`.
    fn tensor_shape_size(
        &mut self,
        destination: Option<&MirPlace>,
        expression: &radix_mir::MirShapeExpr,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("shape size without destination"));
        };
        let bytes = crate::abi::encode_shape_size(expression)
            .ok_or_else(|| Decline::new("field-axis shape size"))?;
        let extent = self.shape_bridge_call(&abi::device::TENSOR_SHAPE_SIZE, &bytes, args)?;
        self.define_result(destination, extent, Rep::Float)
    }

    /// Evaluate one serialized shape-check obligation set against the call's operands.
    ///
    /// The bridge decodes the descriptor, evaluates it with the interpreter's expression
    /// evaluator over the marshaled argument cells, and terminates the run on mismatch;
    /// the lowering itself never sees a failure path, exactly like the interpreter's own
    /// fatal shape-mismatch error.
    fn tensor_shape_check(&mut self, check: &MirShapeCheck, args: &[MirOperand]) -> Lowered<()> {
        let bytes = crate::abi::encode_shape_check(check)
            .ok_or_else(|| Decline::new("field-axis shape check"))?;
        self.shape_bridge_call(&abi::device::TENSOR_SHAPE_CHECK, &bytes, args)?;
        Ok(())
    }

    /// Pass literal route as raw bytes/length; refuse MIR handler routes.
    fn runtime_sermo_open(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("sermo open without destination"));
        };
        let [MirOperand::Constant(MirConstant::String(symbol))] = call.args.as_slice() else {
            return Err(Decline::new("sermo route operand"));
        };
        let text = radix_lexer::textus_literal::decode_textus_literal(
            self.state.input.interner.resolve(*symbol),
        );
        if self.state.input.structs.handler_routes.contains(&text) {
            return Err(Decline::new("call handler conversation"));
        }
        // The `ad` boundary is where the effect begins (a write, a send, a process start).
        self.device_barrier()?;
        let data = self.state.string_data(text.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let route = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(text.len()).unwrap_or(0));
        let handle = self.call_runtime(&abi::SERMO_OPEN, &[route, length])?;
        self.define_result(destination, handle, Rep::Record)
    }

    /// Select nil/integer/boxed-data opener; other carriers decline.
    fn runtime_sermo_set_opener(&mut self, call: &MirRuntimeCall) -> Lowered<()> {
        let [handle, opener] = call.args.as_slice() else {
            return Err(Decline::new("sermo opener shape"));
        };
        let (handle, _) = self.scalar(handle)?;
        match self.operand(opener)? {
            (_, Rep::Unit) => {
                self.call_runtime(&abi::SERMO_SET_OPENER_NIL, &[handle])?;
            }
            (_, Rep::Opt) if matches!(opener, MirOperand::Constant(MirConstant::Nil)) => {
                self.call_runtime(&abi::SERMO_SET_OPENER_NIL, &[handle])?;
            }
            (Some(value), Rep::Int) => {
                let value = self.narrow(value)?;
                self.call_runtime(&abi::SERMO_SET_OPENER_I64, &[handle, value])?;
            }
            (Some(value), Rep::Opt) => {
                self.call_runtime(&abi::SERMO_SET_OPENER_VALOR, &[handle, value])?;
            }
            _ => return Err(Decline::new("sermo opener representation")),
        }
        Ok(())
    }

    /// Render messages only on failure; absence selects default text.
    fn runtime_assert(&mut self, call: &MirRuntimeCall) -> Lowered<()> {
        let Some(condition) = call.args.first() else {
            return Err(Decline::new("assert arity"));
        };
        let (flag, rep) = self.scalar(condition)?;
        if rep != Rep::Bool {
            return Err(Decline::new("assert on a non-boolean"));
        }
        let failing = self.builder.create_block();
        self.builder.set_cold_block(failing);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, next, &[], failing, &[]);
        self.builder.switch_to_block(failing);
        let message = match call.args.get(1) {
            Some(argument) => {
                let (value, rep) = self.scalar(argument)?;
                self.render_text(value, rep)?
            }
            None => self.text_literal(b"assertion failed")?,
        };
        self.abort_with(message)?;
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Duplicate container handles; scalar carriers pass through.
    fn runtime_duplicate(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let ([argument], Some(destination)) = (call.args.as_slice(), destination) else {
            return Err(Decline::new("duplicate shape"));
        };
        let (value, rep) = self.scalar(argument)?;
        let copied = if matches!(rep, Rep::List | Rep::Record | Rep::Map | Rep::Set) {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            self.call_runtime(&abi::DUPLICATE, &[tag, value])?
        } else {
            Some(value)
        };
        self.define_result(destination, copied, rep)
    }

    /// Append non-unit yields to a collector if present, then copy to destination.
    fn runtime_cede(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Lowered<()> {
        let ([argument], Some(destination)) = (call.args.as_slice(), destination) else {
            return Err(Decline::new("cede shape"));
        };
        let (value, rep) = self.operand_narrow(argument)?;
        if let (Some(collector), Some(item)) = (self.collector, value) {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits(item, rep);
            self.call_runtime(&abi::LIST_PUSH, &[collector, tag, bits])?;
        }
        self.define_result(destination, value, rep)
    }

    /// Emit text abort followed by a terminal trap if the runtime unexpectedly returns.
    fn abort_with(&mut self, message: Value) -> Lowered<()> {
        self.call_runtime(&abi::ABORT_TEXT, &[message])?;
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }

    /// Whole matching-carrier destination required; `None` leaves storage unchanged.
    fn define_result(
        &mut self,
        destination: &MirPlace,
        value: Option<Value>,
        rep: Rep,
    ) -> Lowered<()> {
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != rep {
            return Err(Decline::new("result representation mismatch"));
        }
        if let Some(value) = value {
            self.builder.def_var(variable, value);
        }
        Ok(())
    }

    /// Default float display width; typed sites use `render_text_at`.
    fn render_text(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        self.render_text_at(value, rep, 0)
    }

    /// Check up to 32 array/set/map/optional types for nested tuples, whose display lacks tuple
    /// heads. Unknown operand types bypass checking.
    fn refuse_nested_tuple_display(&self, operand: &MirOperand) -> Lowered<()> {
        let Ok(ty) = self.operand_type(operand) else {
            return Ok(());
        };
        let table = self.state.input.types;
        let mut pending = vec![ty.semantic_id()];
        let mut depth = 0;
        while let Some(id) = pending.pop() {
            depth += 1;
            if depth > 32 {
                break;
            }
            match resolve(table, id) {
                Type::Tuple(_) if id != ty.semantic_id() => {
                    return Err(Decline::new("display of a nested tuple"));
                }
                Type::Array(element) | Type::BoundedArray { element, .. } | Type::Set(element) => {
                    pending.push(*element);
                }
                Type::Option(inner) => pending.push(*inner),
                Type::Map(key, value) => {
                    pending.push(*key);
                    pending.push(*value);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Display flag 1 for narrow typed operands, else 0 (including unknown types).
    pub(super) fn float_narrow(&self, operand: &MirOperand) -> i64 {
        let Ok(ty) = self.operand_type(operand) else {
            return 0;
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::SizedNumeric(Primitive::Fractus, width)
                if width.is_float() && *width != NumericWidth::F64 =>
            {
                1
            }
            _ => 0,
        }
    }

    /// Select display ABI/width; unit/functions/tuples decline.
    fn render_text_at(&mut self, value: Value, rep: Rep, narrow: i64) -> Lowered<Value> {
        let rendered = match rep {
            Rep::Text | Rep::Char => return Ok(value),
            Rep::Regex => self.call_runtime(&abi::REGEX_TEXT, &[value])?,
            Rep::Match => self.call_runtime(&abi::MATCH_TEXT, &[value])?,
            Rep::Dec => self.call_runtime(&abi::DEC_TEXT, &[value])?,
            Rep::Inf => self.call_runtime(&abi::INF_TEXT, &[value])?,
            Rep::Ins => self.call_runtime(&abi::INS_TEXT, &[value])?,
            Rep::Int if self.is_wide(value) => self.text_from_wide(value)?,
            Rep::Int => self.call_runtime(&abi::TEXT_FROM_I64, &[value])?,
            Rep::Float => {
                let narrow = self.builder.ins().iconst(types::I32, narrow);
                self.call_runtime(&abi::TEXT_FROM_F64, &[value, narrow])?
            }
            Rep::Bool => self.call_runtime(&abi::TEXT_FROM_BOOL, &[value])?,
            Rep::List => self.call_runtime(&abi::TEXT_FROM_LIST, &[value])?,
            Rep::Record => self.call_runtime(&abi::TEXT_FROM_RECORD, &[value])?,
            Rep::Opt => self.call_runtime(&abi::TEXT_FROM_OPT, &[value])?,
            Rep::Map | Rep::Set => self.call_runtime(&abi::TEXT_FROM_MAP, &[value])?,
            Rep::Bits(width) => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(width.bits()));
                self.call_runtime(&abi::TEXT_FROM_BITS, &[value, bits])?
            }
            Rep::Func => return Err(Decline::new("function value as text")),
            Rep::Tuple => return Err(Decline::new("tuple as text")),
            // The interpreter renders a tensor through its dense cells; the bridge has no
            // display symbol yet, so a tensor reaching text form declines by name.
            Rep::Tensor => return Err(Decline::new("tensor display")),
            Rep::Unit => return Err(Decline::new("unit rendered as text")),
        };
        rendered.ok_or_else(|| Decline::new("text rendering result"))
    }

    /// Render operands in order; assemble `§` pieces. Invalid indices stay literal, empty
    /// templates give empty text.
    fn format_string(
        &mut self,
        destination: &MirPlace,
        template: radix_lexer::Symbol,
        args: &[MirOperand],
    ) -> Lowered<()> {
        /// Decoded template pieces; argument indices refer to already-rendered operands.
        enum Part {
            Literal(String),
            Argument(usize),
        }
        let template = radix_lexer::textus_literal::decode_textus_literal(
            self.state.input.interner.resolve(template),
        );
        let mut rendered: Vec<Value> = Vec::with_capacity(args.len());
        for arg in args {
            let (value, rep) = self.scalar_wide(arg)?;
            self.refuse_nested_tuple_display(arg)?;
            let narrow = self.float_narrow(arg);
            rendered.push(self.render_text_at(value, rep, narrow)?);
        }
        let mut parts: Vec<Part> = Vec::new();
        let mut literal = String::new();
        let mut chars = template.chars().peekable();
        let mut next_arg = 0usize;
        while let Some(ch) = chars.next() {
            if ch != '§' {
                literal.push(ch);
                continue;
            }
            let mut index = String::new();
            while chars.peek().is_some_and(char::is_ascii_digit) {
                if let Some(digit) = chars.next() {
                    index.push(digit);
                }
            }
            let arg_index = if index.is_empty() {
                let current = next_arg;
                next_arg += 1;
                current
            } else {
                index.parse::<usize>().unwrap_or(usize::MAX)
            };
            if arg_index < rendered.len() {
                if !literal.is_empty() {
                    parts.push(Part::Literal(std::mem::take(&mut literal)));
                }
                parts.push(Part::Argument(arg_index));
            } else {
                literal.push('§');
                literal.push_str(&index);
            }
        }
        if !literal.is_empty() {
            parts.push(Part::Literal(literal));
        }
        let mut accumulated: Option<Value> = None;
        for part in parts {
            let piece = match part {
                Part::Literal(text) => self.text_literal(text.as_bytes())?,
                Part::Argument(index) => rendered[index],
            };
            accumulated = Some(match accumulated {
                None => piece,
                Some(left) => self
                    .call_runtime(&abi::TEXT_CONCAT, &[left, piece])?
                    .ok_or_else(|| Decline::new("text concat result"))?,
            });
        }
        let result = match accumulated {
            Some(value) => value,
            None => self.text_literal(b"")?,
        };
        self.define_result(destination, Some(result), Rep::Text)
    }

    /// Dispatch materialization/explicit conversion/store policy; only drains may omit
    /// destinations.
    fn convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        args: &[MirOperand],
    ) -> Lowered<()> {
        // A second operand carries the run-time extents of a byte image read as a tensor.
        let (argument, shape) = match args {
            [argument] => (argument, None),
            [argument, shape] => (argument, Some(shape)),
            _ => return Err(Decline::new("conversion arity")),
        };
        if conversion.store.is_none()
            && let Some(plan) = bytes_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.bytes_to_tensor_convert(destination, conversion, plan, argument, shape);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && let Some(element) = flat_tensor_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.flat_to_tensor_convert(destination, conversion, element, argument);
        }
        if conversion.store.is_none()
            && shape.is_none()
            && let Some(element) = tensor_array_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let Some(destination) = destination else {
                return Err(Decline::new("conversion without destination"));
            };
            return self.tensor_to_list(destination, argument, element);
        }
        if shape.is_some() {
            return Err(Decline::new("conversion shape operand"));
        }
        if conversion.store.is_none() && self.state.is_sermo_handle(conversion.source_ty) {
            return self.sermo_convert(destination, conversion, argument);
        }
        let Some(destination) = destination else {
            return Err(Decline::new("conversion without destination"));
        };
        match &conversion.store {
            None if self.boxes_conversion(destination, conversion)? => {
                self.convert_into_optional(destination, conversion, argument)
            }
            None => self.explicit_convert(destination, conversion, argument),
            Some(site) => self.store_convert(destination, conversion, argument, site),
        }
    }

    /// Whether a conversion's destination is an optional slot while the conversion yields a plain
    /// value (`return raw ↦ int` in a function that returns `int ∪ none`): the value must be
    /// boxed to be stored there. A target that is itself optional or open data already is.
    fn boxes_conversion(
        &self,
        destination: &MirPlace,
        conversion: &MirConversion,
    ) -> Lowered<bool> {
        let (_, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Opt {
            return Ok(false);
        }
        let target = rep_of(self.state.input.types, conversion.target_ty)?;
        Ok(!matches!(target, Rep::Opt | Rep::Unit))
    }

    /// Lower a conversion into a scratch variable of the target's own representation, then box
    /// the result into the optional destination.
    ///
    /// A conversion with a lazy recovery region stores the destination along its own path, so it
    /// declines; the eager default and the failure return both leave the success path straight.
    fn convert_into_optional(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if self.recovery_region(conversion).is_some() {
            return Err(Decline::new(
                "conversion with a lazy recovery into an optional",
            ));
        }
        let target = rep_of(self.state.input.types, conversion.target_ty)?;
        let Some(cl) = target.cl_type() else {
            return Err(Decline::new("conversion into an optional"));
        };
        let slot = Self::base_slot(destination);
        let (stored, stored_rep) = self.slot(slot)?;
        let scratch = self.builder.declare_var(cl);
        self.slots.insert(slot, (scratch, target));
        let lowered = self.explicit_convert(destination, conversion, argument);
        self.slots.insert(slot, (stored, stored_rep));
        lowered?;
        let converted = self.builder.use_var(scratch);
        let boxed = self.wrap_some(converted, target)?;
        self.builder.def_var(stored, boxed);
        Ok(())
    }

    /// Materialize supported reply types, then handle recovery/faults/capacity. Unrecovered faults
    /// require text/open-data errors or abort in plain functions.
    fn sermo_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        /// Reply families selected by semantic target, not destination carrier.
        enum Reply {
            Drain,
            Int,
            Float,
            Bool,
            Text,
            Bytes,
            Strs,
            Valor,
            Instant,
        }
        let types = self.state.input.types;
        let target = resolve(types, conversion.target_ty.semantic_id()).clone();
        let list_capacity = match &target {
            Type::BoundedArray { capacity, .. } => match types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(capacity) => Some(*capacity),
                _ => return Err(Decline::new("bounded sermo list capacity")),
            },
            _ => None,
        };
        let reply = match &target {
            Type::Primitive(Primitive::Vacuum) => Reply::Drain,
            Type::Primitive(Primitive::Numerus) => Reply::Int,
            Type::Primitive(Primitive::Fractus) => Reply::Float,
            Type::Primitive(Primitive::Bivalens) => Reply::Bool,
            Type::Primitive(Primitive::Textus) => Reply::Text,
            Type::Primitive(Primitive::Valor | Primitive::Json) => Reply::Valor,
            Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Reply::Instant,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                match resolve(types, *element) {
                    Type::Primitive(Primitive::Textus) => Reply::Strs,
                    Type::Bits(BitsWidth::B8) => Reply::Bytes,
                    _ => return Err(Decline::new("sermo materialization target")),
                }
            }
            _ => return Err(Decline::new("sermo materialization target")),
        };
        let (handle, _rep) = self.scalar(argument)?;
        let region = self.recovery_region(conversion);
        let crossing = conversion.recovery.is_none();
        if crossing && !matches!(self.error_rep, None | Some(Rep::Opt | Rep::Text)) {
            return Err(Decline::new("sermo fault channel"));
        }
        let Some(destination) = destination else {
            if !matches!(reply, Reply::Drain) {
                return Err(Decline::new("conversion without destination"));
            }
            self.call_runtime(&abi::SERMO_DRAIN, &[handle])?;
            self.sermo_recovery_branch(handle, conversion)?;
            if crossing {
                self.sermo_fault_crossing(handle)?;
            }
            return Ok(());
        };
        let mut list_fallback = None;
        let (value, rep) = match reply {
            Reply::Drain => {
                self.call_runtime(&abi::SERMO_DRAIN, &[handle])?;
                self.sermo_recovery_branch(handle, conversion)?;
                if crossing {
                    self.sermo_fault_crossing(handle)?;
                }
                return self.define_result(destination, None, Rep::Unit);
            }
            Reply::Int => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_I64, &[handle, fallback])?,
                    Rep::Int,
                )
            }
            Reply::Float => {
                let default = self.builder.ins().f64const(0.0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_F64, &[handle, fallback])?,
                    Rep::Float,
                )
            }
            Reply::Bool => {
                let default = self.builder.ins().iconst(types::I8, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_I8, &[handle, fallback])?,
                    Rep::Bool,
                )
            }
            Reply::Text => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_TEXT, &[handle, fallback])?,
                    Rep::Text,
                )
            }
            Reply::Bytes => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_BYTES, &[handle, fallback])?,
                    Rep::List,
                )
            }
            Reply::Strs => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                list_fallback = Some(fallback);
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_STRS, &[handle, fallback])?,
                    Rep::List,
                )
            }
            Reply::Valor => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                (
                    self.call_runtime(&abi::SERMO_MATERIALIZE_VALOR, &[handle, fallback])?,
                    Rep::Opt,
                )
            }
            Reply::Instant => {
                let default = self.builder.ins().iconst(types::I64, 0);
                let fallback = self.sermo_fallback(conversion, default)?;
                let mut epoch = self
                    .call_runtime(&abi::SERMO_MATERIALIZE_I64, &[handle, fallback])?
                    .ok_or_else(|| Decline::new("sermo materialize result"))?;
                if crossing {
                    self.sermo_fault_crossing(handle)?;
                } else {
                    epoch = self.finish_sermo_region(handle, epoch, Rep::Int, region)?;
                }
                let convert::Num::Ins(code) =
                    convert::num_of(types, conversion.target_ty.semantic_id())
                        .ok_or_else(|| Decline::new("sermo instant precision"))?
                else {
                    return Err(Decline::new("sermo instant precision"));
                };
                let code = self.builder.ins().iconst(types::I32, code);
                let instant = self
                    .call_runtime(&abi::INS_FROM_EPOCH, &[epoch, code])?
                    .ok_or_else(|| Decline::new("instant result"))?;
                return self.define_result(destination, Some(instant), Rep::Ins);
            }
        };
        if crossing {
            self.sermo_fault_crossing(handle)?;
        }
        let value = value.ok_or_else(|| Decline::new("sermo materialize result"))?;
        let value = self.finish_sermo_region(handle, value, rep, region)?;
        let value = if rep == Rep::List {
            let recovery = match (&conversion.recovery, region, list_fallback) {
                (Some(_), None, Some(fallback)) => Some((fallback, Rep::List)),
                _ => None,
            };
            let failed = self.over_capacity(value, list_capacity)?;
            self.finish_conversion(value, failed, recovery, Rep::List, region)?
        } else {
            value
        };
        let (variable, slot_rep) = self.place_slot(destination)?;
        let value = self.coerce(value, rep, slot_rep)?;
        self.builder.def_var(variable, value);
        Ok(())
    }

    /// Detached root for a recovery temp, or `None` when no region is known.
    fn sermo_recovery_block(&self, conversion: &MirConversion) -> Option<Block> {
        let MirOperand::Temp(id) = conversion.recovery.as_ref()? else {
            return None;
        };
        let region = self.recovery_regions.get(id)?;
        self.blocks.get(region).copied()
    }

    /// Enter detached recovery on failure; its tail assigns the result and joins success.
    fn sermo_recovery_branch(&mut self, handle: Value, conversion: &MirConversion) -> Lowered<()> {
        let Some(recovery) = self.sermo_recovery_block(conversion) else {
            return Ok(());
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo recovery state"))?;
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, recovery, &[], next, &[]);
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Lower the recovery operand eagerly unless it names a detached recovery region.
    ///
    /// The runtime still needs a payload argument on a failed materialization; for a detached
    /// region that value is dead because the failure flag branches to the region before storing.
    fn sermo_fallback(&mut self, conversion: &MirConversion, default: Value) -> Lowered<Value> {
        Ok(
            match (&conversion.recovery, self.recovery_region(conversion)) {
                (Some(recovery), None) => self.scalar(recovery)?.0,
                _ => default,
            },
        )
    }

    /// Route a failed leaf materialization into its detached recovery region.
    fn finish_sermo_region(
        &mut self,
        handle: Value,
        value: Value,
        rep: Rep,
        region: Option<Block>,
    ) -> Lowered<Value> {
        let Some(region) = region else {
            return Ok(value);
        };
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo fault state"))?;
        self.finish_conversion(
            value,
            Some((
                failed,
                convert::Failure::Static("sermo materialization failed"),
            )),
            None,
            rep,
            Some(region),
        )
    }

    /// Return `{kind, path}` open-data or message-text faults; plain functions abort.
    fn sermo_fault_crossing(&mut self, handle: Value) -> Lowered<()> {
        let failed = self
            .call_runtime(&abi::SERMO_FAILED, &[handle])?
            .ok_or_else(|| Decline::new("sermo fault state"))?;
        let fault = self.builder.create_block();
        self.builder.set_cold_block(fault);
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, fault, &[], next, &[]);
        self.builder.switch_to_block(fault);
        match self.error_rep {
            Some(Rep::Opt) => {
                let record = self
                    .call_runtime(&abi::SERMO_FAULT_RECORD, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault record"))?;
                self.error_return(record, Rep::Opt)?;
            }
            Some(Rep::Text) => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                self.error_return(message, Rep::Text)?;
            }
            None => {
                let message = self
                    .call_runtime(&abi::SERMO_FAULT_MESSAGE, &[handle])?
                    .ok_or_else(|| Decline::new("sermo fault message"))?;
                self.abort_with(message)?;
            }
            Some(_) => return Err(Decline::new("sermo fault channel")),
        }
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Write back parameters; return failed status, inactive result and error bits.
    fn error_return(&mut self, value: Value, error_rep: Rep) -> Lowered<()> {
        let payload = self.element_bits(value, error_rep);
        self.write_back_pointer_params()?;
        let mut results = vec![self.builder.ins().iconst(types::I8, 1)];
        if let Some(zero) = self.zero(self.ret_rep) {
            results.push(zero);
        }
        results.push(payload);
        self.leave_tensor_roots()?;
        self.builder.ins().return_(&results);
        Ok(())
    }

    /// Box dynamic data, plan numeric/sequence conversions or render text; unsupported pairs
    /// decline.
    fn explicit_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Bits(BitsWidth::B64)
        ) && matches!(
            resolve(self.state.input.types, conversion.target_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
        ) {
            // The pattern's upper half does not fit the `i64` carrier, so the value is
            // zero-extended into an exact slot, which only a plan-checked flow may own.
            if !self.bit_pattern_ok || !self.wide_slots.contains(&Self::base_slot(destination)) {
                return Err(Decline::new("b64 to u64 conversion"));
            }
            let (pattern, _) = self.scalar(argument)?;
            let exact = self.builder.ins().uextend(types::I128, pattern);
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, exact);
            return Ok(());
        }
        if bytes_u64_read(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            return self.bytes_to_u64_convert(destination, conversion, argument);
        }
        // An exact `u64` converted to a trapping integer checks its range in full; every other
        // integer operand narrows to the `i64` carrier as it is read.
        let (value, rep) = self.scalar_wide(argument)?;
        if rep == Rep::Int
            && self.is_wide(value)
            && let Some(to) = u64_to_trapping_int(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
        {
            let (variable, _) = self.place_slot(destination)?;
            return self.wide_u64_to_int_convert(conversion, value, to, variable);
        }
        let value = if rep == Rep::Int {
            self.conversion_source_int(conversion, value)?
        } else {
            value
        };
        let (variable, slot_rep) = self.place_slot(destination)?;
        if rep == Rep::Set && slot_rep == Rep::List {
            let keys = self
                .call_runtime(&abi::MAP_KEYS, &[value])?
                .ok_or_else(|| Decline::new("set keys result"))?;
            self.builder.def_var(variable, keys);
            return Ok(());
        }
        // A struct read as `json` becomes an object of its fields, not a boxed record.
        if rep == Rep::Record
            && slot_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Struct(_)
            )
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Json)
            )
        {
            return self.struct_json_convert(conversion, value, variable);
        }
        // The operand carrier, not its declared open-data type, selects the payload tag.
        if rep != Rep::Opt
            && slot_rep == Rep::Opt
            && matches!(
                resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                Type::Primitive(Primitive::Json | Primitive::Valor)
            )
        {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits(value, rep);
            let boxed = self
                .call_runtime(&abi::DYN_BOX, &[tag, bits])?
                .ok_or_else(|| Decline::new("open data result"))?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        // The same box, read under the other open-data name: identity for a type onto itself,
        // and for a json document read as `valor` (which accepts every document).
        let source = resolve(self.state.input.types, conversion.source_ty.semantic_id());
        let target = resolve(self.state.input.types, conversion.target_ty.semantic_id());
        if rep == Rep::Opt
            && slot_rep == Rep::Opt
            && (source == target
                || matches!(
                    (source, target),
                    (
                        Type::Primitive(Primitive::Json),
                        Type::Primitive(Primitive::Valor)
                    )
                ))
            && matches!(target, Type::Primitive(Primitive::Json | Primitive::Valor))
        {
            self.builder.def_var(variable, value);
            return Ok(());
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Map
            && matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::Primitive(Primitive::Json | Primitive::Valor)
            )
        {
            return self.open_map_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && slot_rep == Rep::Opt
            && matches!(source, Type::Primitive(Primitive::Valor))
            && matches!(target, Type::Primitive(Primitive::Json))
        {
            return self.open_json_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && slot_rep == Rep::List
            && matches!(source, Type::Primitive(Primitive::Valor))
            && matches!(
                target,
                Type::Array(element)
                    if matches!(
                        resolve(self.state.input.types, *element),
                        Type::Primitive(Primitive::Valor)
                    )
            )
        {
            return self.open_list_convert(conversion, value, variable);
        }
        if rep == Rep::Opt
            && slot_rep == Rep::List
            && matches!(source, Type::Primitive(Primitive::Valor))
            && matches!(
                target,
                Type::Array(element)
                    if matches!(
                        resolve(self.state.input.types, *element),
                        Type::Bits(BitsWidth::B8)
                    )
            )
        {
            return self.open_bytes_convert(conversion, value, variable);
        }
        if let Some(plan) = sequence_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            return self.sequence_convert(plan, conversion, value, variable);
        }
        if let Some(plan) = numeric_conversion(
            self.state.input.types,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            return self.numeric_convert(plan, conversion, value, variable);
        }
        if slot_rep != Rep::Text || rep == Rep::Unit {
            return Err(Decline::new("explicit conversion"));
        }
        self.refuse_nested_tuple_display(argument)?;
        let narrow = self.float_narrow(argument);
        let rendered = self.render_text_at(value, rep, narrow)?;
        self.builder.def_var(variable, rendered);
        Ok(())
    }

    /// Apply typed policies once, round float cells, retain matching carriers.
    fn store_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
        site: &radix_hir::HirStoreSite,
    ) -> Lowered<()> {
        let (value, rep) = self.scalar_wide(argument)?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        let (value, rep) = if rep == Rep::Int && slot_rep == Rep::Dec {
            (self.decimal_operand(value, rep, true)?, Rep::Dec)
        } else {
            (value, rep)
        };
        if rep == Rep::Dec && slot_rep == Rep::Dec {
            let stored = self.decimal_store(site, value)?;
            self.builder.def_var(variable, stored);
            return Ok(());
        }
        let stored = match (rep, slot_rep) {
            (Rep::Int, Rep::Int) => self.int_store(site, conversion.target_ty, value)?,
            (Rep::Float, Rep::Float) => {
                // Typed stores enforce declared precision.
                self.round_float_cell(value, conversion.target_ty)
            }
            (Rep::Bool, Rep::Bool)
            | (Rep::Text, Rep::Text)
            | (Rep::List, Rep::List)
            | (Rep::Record, Rep::Record)
            | (Rep::Opt, Rep::Opt)
            | (Rep::Map, Rep::Map)
            | (Rep::Set, Rep::Set)
            | (Rep::Func, Rep::Func)
            | (Rep::Tuple, Rep::Tuple) => value,
            (Rep::Bits(from), Rep::Bits(to)) if from == to => value,
            _ => return Err(Decline::new("conversion between representations")),
        };
        let stored = if rep == Rep::Int {
            let wide = self.wide_slots.contains(&Self::base_slot(destination));
            self.fit_int(stored, wide)?
        } else {
            stored
        };
        self.builder.def_var(variable, stored);
        Ok(())
    }

    /// Integers become scale-8 carriers for arithmetic, whole numbers otherwise.
    fn decimal_operand(&mut self, value: Value, rep: Rep, carrier: bool) -> Lowered<Value> {
        let value = match rep {
            Rep::Dec => return Ok(value),
            Rep::Int => self.narrow(value)?,
            _ => return Err(Decline::new("decimal and non-decimal operands")),
        };
        let symbol = if carrier {
            &abi::DEC_STORED
        } else {
            &abi::DEC_INT
        };
        self.call_runtime(symbol, &[value])?
            .ok_or_else(|| Decline::new("decimal operand result"))
    }

    /// Keep unbounded integers or construct handles from narrow/wide integer values.
    fn inf_operand(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let result = match rep {
            Rep::Inf => return Ok(value),
            Rep::Int if self.is_wide(value) => {
                let (low, high) = self.split_wide(value);
                self.call_runtime(&abi::INF_WIDE, &[low, high])?
            }
            Rep::Int => self.call_runtime(&abi::INF_INT, &[value])?,
            _ => return Err(Decline::new("inf and non-integer operands")),
        };
        result.ok_or_else(|| Decline::new("inf operand result"))
    }

    /// Use unbounded-integer runtime arithmetic/ordering.
    fn inf_binary(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let a = self.inf_operand(lhs.0, lhs.1)?;
        let b = self.inf_operand(rhs.0, rhs.1)?;
        let arithmetic = match op {
            MirBinOp::Add => Some(0),
            MirBinOp::Sub => Some(1),
            MirBinOp::Mul => Some(2),
            MirBinOp::Div => Some(3),
            MirBinOp::Mod => Some(4),
            _ => None,
        };
        if let Some(code) = arithmetic {
            let code = self.builder.ins().iconst(types::I32, code);
            let result = self
                .call_runtime(&abi::INF_BINARY, &[a, b, code])?
                .ok_or_else(|| Decline::new("inf result"))?;
            return Ok((result, Rep::Inf));
        }
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => return Err(Decline::new("inf operation")),
        };
        let order = self
            .call_runtime(&abi::INF_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("inf comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Decimal arithmetic uses scale-8 integer operands, comparisons whole integers.
    fn dec_binary(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let arithmetic = match op {
            MirBinOp::Add => Some(0),
            MirBinOp::Sub => Some(1),
            MirBinOp::Mul => Some(2),
            MirBinOp::Div => Some(3),
            MirBinOp::Mod => Some(4),
            _ => None,
        };
        let a = self.decimal_operand(lhs.0, lhs.1, arithmetic.is_some())?;
        let b = self.decimal_operand(rhs.0, rhs.1, arithmetic.is_some())?;
        if let Some(code) = arithmetic {
            let code = self.builder.ins().iconst(types::I32, code);
            let result = self
                .call_runtime(&abi::DEC_BINARY, &[a, b, code])?
                .ok_or_else(|| Decline::new("decimal result"))?;
            return Ok((result, Rep::Dec));
        }
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => return Err(Decline::new("decimal operation")),
        };
        let order = self
            .call_runtime(&abi::DEC_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("decimal comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Exact runtime comparison avoids integer-to-float rounding; NaN is unequal.
    fn int_float_compare(
        &mut self,
        op: MirBinOp,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
    ) -> Lowered<(Value, Rep)> {
        let (int, float, flipped) = if lhs.1 == Rep::Int {
            (lhs.0, rhs.0, false)
        } else {
            (rhs.0, lhs.0, true)
        };
        let int = self.narrow(int)?;
        let op = match (op, flipped) {
            (MirBinOp::Lt, true) => MirBinOp::Gt,
            (MirBinOp::Gt, true) => MirBinOp::Lt,
            (MirBinOp::LtEq, true) => MirBinOp::GtEq,
            (MirBinOp::GtEq, true) => MirBinOp::LtEq,
            (other, _) => other,
        };
        let order = self
            .call_runtime(&abi::INT_FLOAT_COMPARE, &[int, float])?
            .ok_or_else(|| Decline::new("comparison result"))?;
        let at = |this: &mut Self, cc: IntCC, value: i64| {
            let value = this.builder.ins().iconst(types::I32, value);
            this.builder.ins().icmp(cc, order, value)
        };
        let result = match op {
            MirBinOp::Eq => at(self, IntCC::Equal, 0),
            MirBinOp::NotEq => at(self, IntCC::NotEqual, 0),
            MirBinOp::Lt => at(self, IntCC::Equal, -1),
            MirBinOp::Gt => at(self, IntCC::Equal, 1),
            MirBinOp::LtEq => {
                let less = at(self, IntCC::Equal, -1);
                let same = at(self, IntCC::Equal, 0);
                self.builder.ins().bor(less, same)
            }
            MirBinOp::GtEq => {
                let more = at(self, IntCC::Equal, 1);
                let same = at(self, IntCC::Equal, 0);
                self.builder.ins().bor(more, same)
            }
            _ => return Err(Decline::new("mixed integer and float operation")),
        };
        Ok((result, Rep::Bool))
    }

    /// Round half-even to scale 8; null result triggers contextual overflow trap.
    fn decimal_store(&mut self, site: &radix_hir::HirStoreSite, value: Value) -> Lowered<Value> {
        let stored = self
            .call_runtime(&abi::DEC_STORE, &[value])?
            .ok_or_else(|| Decline::new("decimal store result"))?;
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let suffix = radix_mir::store_trap::store_trap_suffix(
            site,
            slot.as_deref(),
            NumericWidth::D64.rust_type(),
            false,
        );
        let zero = self.builder.ins().iconst(types::I64, 0);
        let outside = self.builder.ins().icmp(IntCC::Equal, stored, zero);
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(outside, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let reference = self.runtime_ref(&abi::DEC_TRAP_STORE)?;
        self.builder.ins().call(
            reference,
            &[
                self.arena.expect("arena entry parameter"),
                value,
                pointer,
                length,
            ],
        );
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(stored)
    }

    /// Apply trap/clamp/wrap policy at declared width; `i64` limits `u64` stores.
    fn int_store(
        &mut self,
        site: &radix_hir::HirStoreSite,
        target: MirType,
        value: Value,
    ) -> Lowered<Value> {
        let table = self.state.input.types;
        let (policy, width) = match resolve(table, target.semantic_id()) {
            Type::Primitive(Primitive::Numerus) => (StorePolicy::Trapping, NumericWidth::I64),
            Type::SizedNumeric(Primitive::Numerus, width) => (StorePolicy::Trapping, *width),
            Type::ModularWord(width) => (StorePolicy::Wrapping, *width),
            Type::SaturatingWord(width) => (StorePolicy::Saturating, *width),
            _ => return Err(Decline::new("store into a non-integer slot")),
        };
        let Some((low, high)) = width.integer_range() else {
            return Err(Decline::new("store into an unbounded integer slot"));
        };
        let low = i64::try_from(low).map_err(|_| Decline::new("store range"))?;
        // The i64 carrier cannot represent the full u64 upper range.
        let high = i64::try_from(high).unwrap_or(i64::MAX);
        let wide = self.is_wide(value);
        match policy {
            StorePolicy::Trapping => {
                if width == NumericWidth::I64 && !wide {
                    return Ok(value);
                }
                let below = {
                    let bound = self.bound_const(low, wide);
                    self.builder.ins().icmp(IntCC::SignedLessThan, value, bound)
                };
                let above = {
                    let bound = self.bound_const(high, wide);
                    self.builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, value, bound)
                };
                let outside = if wide && width == NumericWidth::U64 {
                    self.trap_if(
                        above,
                        "u64 value beyond 2^63 is not carried by the clif target",
                    )?;
                    below
                } else {
                    self.builder.ins().bor(below, above)
                };
                self.trap_store_if(outside, value, site, width)?;
                self.narrow(value)
            }
            StorePolicy::Saturating => {
                let low = self.bound_const(low, wide);
                let high = self.bound_const(high, wide);
                let raised = self.builder.ins().smax(value, low);
                let clamped = self.builder.ins().smin(raised, high);
                self.narrow(clamped)
            }
            StorePolicy::Wrapping => {
                let value = if wide {
                    self.builder.ins().ireduce(types::I64, value)
                } else {
                    value
                };
                match width {
                    NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 => {
                        let mask = self.builder.ins().iconst(types::I64, high);
                        Ok(self.builder.ins().band(value, mask))
                    }
                    NumericWidth::I8 => Ok(self.reduce_word(value, Reduction::Sign(8))),
                    NumericWidth::I16 => Ok(self.reduce_word(value, Reduction::Sign(16))),
                    NumericWidth::I32 => Ok(self.reduce_word(value, Reduction::Sign(32))),
                    NumericWidth::I64 | NumericWidth::U64 => Ok(value),
                    _ => Err(Decline::new("wrapping store at this width")),
                }
            }
        }
    }

    /// Use a bound in the compared value's integer width.
    fn bound_const(&mut self, bound: i64, wide: bool) -> Value {
        if wide {
            let low = self.builder.ins().iconst(types::I64, bound);
            let high = self.builder.ins().iconst(types::I64, bound >> 63);
            self.builder.ins().iconcat(low, high)
        } else {
            self.builder.ins().iconst(types::I64, bound)
        }
    }

    /// Emit contextual store traps with narrow/split-wide value and signedness.
    fn trap_store_if(
        &mut self,
        flag: Value,
        value: Value,
        site: &radix_hir::HirStoreSite,
        width: NumericWidth,
    ) -> Lowered<()> {
        let slot = site
            .slot
            .map(|slot| self.state.input.interner.resolve(slot).to_owned());
        let suffix = radix_mir::store_trap::store_trap_suffix(
            site,
            slot.as_deref(),
            width.rust_type(),
            false,
        );
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        let unsigned = self
            .builder
            .ins()
            .iconst(types::I8, i64::from(width.is_unsigned_int()));
        if self.is_wide(value) {
            let (low, high) = self.split_wide(value);
            let reference = self.runtime_ref(&abi::TRAP_STORE_WIDE)?;
            self.builder.ins().call(
                reference,
                &[
                    self.arena.expect("arena entry parameter"),
                    low,
                    high,
                    pointer,
                    length,
                    unsigned,
                ],
            );
        } else {
            let reference = self.runtime_ref(&abi::TRAP_STORE)?;
            self.builder.ins().call(
                reference,
                &[
                    self.arena.expect("arena entry parameter"),
                    value,
                    pointer,
                    length,
                    unsigned,
                ],
            );
        }
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Deliver pending device faults before a host effect, as the interpreter's delivery points
    /// do: a program that faulted in a kernel performs no later observable effect. Only a device
    /// route has queued work to deliver.
    fn device_barrier(&mut self) -> Lowered<()> {
        if self.state.input.device.is_some() {
            self.call_unrooted(&abi::device::DEVICE_FLUSH, &[])?;
        }
        Ok(())
    }

    /// Select stream/display ABI after nested-tuple checks.
    fn print(&mut self, kind: MirDiagnosticKind, argument: &MirOperand) -> Lowered<()> {
        self.device_barrier()?;
        let stream = match kind {
            MirDiagnosticKind::Nota | MirDiagnosticKind::Scribe => 0,
            MirDiagnosticKind::Vide | MirDiagnosticKind::Mone => 1,
        };
        let stream = self.builder.ins().iconst(types::I32, stream);
        let (value, rep) = self.scalar_wide(argument)?;
        self.refuse_nested_tuple_display(argument)?;
        match rep {
            Rep::Int if self.is_wide(value) => self.print_wide(stream, value)?,
            Rep::Int => {
                let reference = self.runtime_ref(&abi::PRINT_I64)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Float => {
                let reference = self.runtime_ref(&abi::PRINT_F64)?;
                let narrow = self.float_narrow(argument);
                let narrow = self.builder.ins().iconst(types::I32, narrow);
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        narrow,
                    ],
                );
            }
            Rep::Bool => {
                let reference = self.runtime_ref(&abi::PRINT_BOOL)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Bits(width) => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(width.bits()));
                let reference = self.runtime_ref(&abi::PRINT_BITS)?;
                self.builder.ins().call(
                    reference,
                    &[
                        self.arena.expect("arena entry parameter"),
                        stream,
                        value,
                        bits,
                    ],
                );
            }
            Rep::List => {
                let reference = self.runtime_ref(&abi::PRINT_LIST)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Record => {
                let reference = self.runtime_ref(&abi::PRINT_RECORD)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Opt => {
                let reference = self.runtime_ref(&abi::PRINT_OPT)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Map | Rep::Set => {
                let reference = self.runtime_ref(&abi::PRINT_MAP)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Regex | Rep::Match | Rep::Dec | Rep::Inf | Rep::Ins => {
                let text = self.render_text(value, rep)?;
                let reference = self.runtime_ref(&abi::PRINT_TEXT)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, text],
                );
            }
            Rep::Text | Rep::Char => {
                let reference = self.runtime_ref(&abi::PRINT_TEXT)?;
                self.builder.ins().call(
                    reference,
                    &[self.arena.expect("arena entry parameter"), stream, value],
                );
            }
            Rep::Func => return Err(Decline::new("function value print")),
            Rep::Tuple => return Err(Decline::new("tuple print")),
            Rep::Tensor => return Err(Decline::new("tensor print")),
            Rep::Unit => return Err(Decline::new("unit print")),
        }
        Ok(())
    }

    /// Mask/sign-extension for modular words; `None` means ordinary lowering.
    fn word_reduction(&self, ty: MirType) -> Option<Reduction> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::ModularWord(NumericWidth::U8) => Some(Reduction::Mask(0xff)),
            Type::ModularWord(NumericWidth::U16) => Some(Reduction::Mask(0xffff)),
            Type::ModularWord(NumericWidth::U32) => Some(Reduction::Mask(0xffff_ffff)),
            Type::ModularWord(NumericWidth::I8) => Some(Reduction::Sign(8)),
            Type::ModularWord(NumericWidth::I16) => Some(Reduction::Sign(16)),
            Type::ModularWord(NumericWidth::I32) => Some(Reduction::Sign(32)),
            Type::ModularWord(NumericWidth::I64) => Some(Reduction::Sign(64)),
            Type::ModularWord(NumericWidth::U64) => Some(Reduction::Pattern64),
            _ => None,
        }
    }

    /// Reduce an `i64` modular result; signed 64-bit reduction is identity.
    fn reduce_word(&mut self, value: Value, reduction: Reduction) -> Value {
        match reduction {
            Reduction::Mask(mask) => {
                let mask = self.builder.ins().iconst(types::I64, mask);
                self.builder.ins().band(value, mask)
            }
            Reduction::Sign(64) | Reduction::Pattern64 => value,
            Reduction::Sign(bits) => {
                let shift = i64::from(64 - bits);
                let raised = self.builder.ins().ishl_imm_u(value, shift);
                self.builder.ins().sshr_imm_u(raised, shift)
            }
        }
    }

    /// A word operand for modular arithmetic. A `wrapping<u64>` computes on its 64-bit pattern,
    /// so an exact wider operand (a literal above `i64::MAX`, a `u64` intermediate) keeps its low
    /// 64 bits: the wrap that the store would apply, taken before the operation.
    fn word_operand(&mut self, operand: &MirOperand, pattern: bool) -> Lowered<(Value, Rep)> {
        if !pattern {
            return self.scalar(operand);
        }
        let (value, rep) = self.scalar_pattern(operand)?;
        if rep == Rep::Int && self.is_wide(value) {
            return Ok((self.builder.ins().ireduce(types::I64, value), rep));
        }
        Ok((value, rep))
    }

    /// Unsigned quotient or remainder of two 64-bit patterns; a zero divisor fails.
    fn unsigned_div(&mut self, a: Value, b: Value, remainder: bool) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, "numerus division failed")?;
        Ok(if remainder {
            self.builder.ins().urem(a, b)
        } else {
            self.builder.ins().udiv(a, b)
        })
    }

    /// Compute then reduce modular results; `None` selects ordinary lowering.
    fn word_value(
        &mut self,
        value: &MirValue,
        reduction: Reduction,
    ) -> Lowered<Option<(Value, Rep)>> {
        let unsigned = reduction == Reduction::Pattern64;
        let computed = match &value.kind {
            MirValueKind::Unary { op, operand } if matches!(op, MirUnOp::BitNot | MirUnOp::Neg) => {
                let (operand, rep) = self.word_operand(operand, unsigned)?;
                if rep != Rep::Int {
                    return Ok(None);
                }
                if *op == MirUnOp::BitNot {
                    self.builder.ins().bnot(operand)
                } else {
                    self.builder.ins().ineg(operand)
                }
            }
            MirValueKind::Binary { op, lhs, rhs }
                if matches!(
                    op,
                    MirBinOp::Add
                        | MirBinOp::Sub
                        | MirBinOp::Mul
                        | MirBinOp::Div
                        | MirBinOp::Mod
                        | MirBinOp::BitAnd
                        | MirBinOp::BitOr
                        | MirBinOp::BitXor
                        | MirBinOp::Shl
                        | MirBinOp::Shr
                ) =>
            {
                let (a, a_rep) = self.word_operand(lhs, unsigned)?;
                let (b, b_rep) = self.word_operand(rhs, unsigned)?;
                if a_rep != Rep::Int || b_rep != Rep::Int {
                    return Ok(None);
                }
                match op {
                    MirBinOp::Div | MirBinOp::Mod if unsigned => {
                        self.unsigned_div(a, b, *op == MirBinOp::Mod)?
                    }
                    MirBinOp::Shr if unsigned => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let limit = self.builder.ins().iconst(types::I64, 64);
                        let large =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, b, limit);
                        let moved = self.builder.ins().ushr(a, b);
                        self.builder.ins().select(large, zero, moved)
                    }
                    MirBinOp::Add => self.builder.ins().iadd(a, b),
                    MirBinOp::Sub => self.builder.ins().isub(a, b),
                    MirBinOp::Mul => self.builder.ins().imul(a, b),
                    // Divide reduced representatives first; only then reduce the result (`-128 /
                    // -1` wraps).
                    MirBinOp::Div => self.floor_div(a, b, false)?,
                    MirBinOp::Mod => self.floor_div(a, b, true)?,
                    MirBinOp::BitAnd => self.builder.ins().band(a, b),
                    MirBinOp::BitOr => self.builder.ins().bor(a, b),
                    MirBinOp::BitXor => self.builder.ins().bxor(a, b),
                    MirBinOp::Shl => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let limit = self.builder.ins().iconst(types::I64, 64);
                        let large =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThanOrEqual, b, limit);
                        let moved = self.builder.ins().ishl(a, b);
                        self.builder.ins().select(large, zero, moved)
                    }
                    _ => {
                        let limit = self.builder.ins().iconst(types::I64, 63);
                        let clamped = self.builder.ins().umin(b, limit);
                        // Unsigned representatives are nonnegative, so arithmetic shift floors.
                        self.builder.ins().sshr(a, clamped)
                    }
                }
            }
            _ => return Ok(None),
        };
        Ok(Some((self.reduce_word(computed, reduction), Rep::Int)))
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

    /// Handle/wide cases precede narrow instructions and guards.
    fn unary(&mut self, op: MirUnOp, operand: &MirOperand, cap: bool) -> Lowered<(Value, Rep)> {
        let (value, rep) = self.scalar_wide(operand)?;
        if rep == Rep::Inf && op == MirUnOp::Neg {
            let negated = self.call_runtime(&abi::INF_NEG, &[value])?;
            return Ok((negated.ok_or_else(|| Decline::new("inf result"))?, Rep::Inf));
        }
        if rep == Rep::Dec && op == MirUnOp::Neg {
            let negated = self.call_runtime(&abi::DEC_NEG, &[value])?;
            return Ok((
                negated.ok_or_else(|| Decline::new("decimal result"))?,
                Rep::Dec,
            ));
        }
        if (cap || self.is_wide(value)) && rep == Rep::Int {
            match op {
                MirUnOp::Neg => return Ok((self.wide_negate(value)?, Rep::Int)),
                MirUnOp::BitNot => return Ok((self.wide_bit_not(value)?, Rep::Int)),
                _ => {}
            }
        }
        let value = if rep == Rep::Int {
            self.narrow(value)?
        } else {
            value
        };
        match (op, rep) {
            (MirUnOp::Neg, Rep::Int) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                Ok((self.checked_sub(zero, value)?, Rep::Int))
            }
            (MirUnOp::Neg, Rep::Float) => Ok((self.builder.ins().fneg(value), Rep::Float)),
            (MirUnOp::Not, Rep::Bool) => {
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok((self.builder.ins().bxor(value, one), Rep::Bool))
            }
            (MirUnOp::IsNil | MirUnOp::IsNotNil, Rep::Opt) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let cc = if op == MirUnOp::IsNil {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                Ok((self.builder.ins().icmp(cc, value, zero), Rep::Bool))
            }
            (MirUnOp::IsNil | MirUnOp::IsNotNil, _) => Ok((
                self.builder
                    .ins()
                    .iconst(types::I8, i64::from(op == MirUnOp::IsNotNil)),
                Rep::Bool,
            )),
            (MirUnOp::Sqrt, Rep::Float | Rep::Int) => {
                let number = if rep == Rep::Int {
                    self.builder.ins().fcvt_from_sint(types::F64, value)
                } else {
                    value
                };
                let zero = self.builder.ins().f64const(0.0);
                let valid = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, number, zero);
                let one = self.builder.ins().iconst(types::I8, 1);
                let invalid = self.builder.ins().bxor(valid, one);
                self.trap_if(invalid, "sqrt of negative float")?;
                Ok((self.builder.ins().sqrt(number), Rep::Float))
            }
            (MirUnOp::Exp | MirUnOp::Log, Rep::Float | Rep::Int) => self.exp_log(op, value, rep),
            (MirUnOp::BitNot, Rep::Int) => Ok((self.builder.ins().bnot(value), Rep::Int)),
            (MirUnOp::BitNot, Rep::Bits(width)) => {
                let mask = if width == BitsWidth::B64 {
                    -1
                } else {
                    (1i64 << width.bits()) - 1
                };
                let mask = self.builder.ins().iconst(types::I64, mask);
                Ok((self.builder.ins().bxor(value, mask), Rep::Bits(width)))
            }
            _ => Err(Decline::new(format!("unary operation {op:?} on {rep:?}"))),
        }
    }

    /// Guard log domain and non-finite runtime results.
    fn exp_log(&mut self, op: MirUnOp, value: Value, rep: Rep) -> Lowered<(Value, Rep)> {
        let number = if rep == Rep::Int {
            self.builder.ins().fcvt_from_sint(types::F64, value)
        } else {
            value
        };
        let logarithm = op == MirUnOp::Log;
        if logarithm {
            let zero = self.builder.ins().f64const(0.0);
            let positive = self.builder.ins().fcmp(FloatCC::GreaterThan, number, zero);
            let one = self.builder.ins().iconst(types::I8, 1);
            let invalid = self.builder.ins().bxor(positive, one);
            self.trap_if(invalid, "log requires positive input")?;
        }
        let code = self.builder.ins().iconst(types::I32, i64::from(logarithm));
        let result = self
            .call_runtime(&abi::MATH_F64, &[code, number])?
            .ok_or_else(|| Decline::new("math result"))?;
        let magnitude = self.builder.ins().fabs(result);
        let infinity = self.builder.ins().f64const(f64::INFINITY);
        let finite = self
            .builder
            .ins()
            .fcmp(FloatCC::LessThan, magnitude, infinity);
        let one = self.builder.ins().iconst(types::I8, 1);
        let trap = self.builder.ins().bxor(finite, one);
        self.trap_if(
            trap,
            if logarithm {
                "log produced non-finite result"
            } else {
                "exp overflow"
            },
        )?;
        Ok((result, Rep::Float))
    }

    /// Exact/handle arithmetic precedes narrowing and optional/structural/bits cases.
    fn binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        result: Rep,
        cap: bool,
        narrow: bool,
    ) -> Lowered<(Value, Rep)> {
        let (mut a, a_rep) = self.scalar_wide(lhs)?;
        let (mut b, b_rep) = self.scalar_wide(rhs)?;
        if (a_rep == Rep::Dec || b_rep == Rep::Dec || result == Rep::Dec)
            && op != MirBinOp::Coalesce
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
        {
            return self.dec_binary(op, (a, a_rep), (b, b_rep));
        }
        if a_rep == Rep::Ins && b_rep == Rep::Ins {
            return self.instant_compare(op, a, b);
        }
        if (a_rep == Rep::Inf || b_rep == Rep::Inf || result == Rep::Inf)
            && op != MirBinOp::Coalesce
            && a_rep != Rep::Opt
            && b_rep != Rep::Opt
        {
            return self.inf_binary(op, (a, a_rep), (b, b_rep));
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Int, Rep::Float) | (Rep::Float, Rep::Int)
        ) {
            return self.int_float_compare(op, (a, a_rep), (b, b_rep));
        }
        let exact = a_rep == Rep::Int && b_rep == Rep::Int;
        if exact && op != MirBinOp::Coalesce {
            return self.int_binary(op, a, b, cap);
        }
        if a_rep == Rep::Int {
            a = self.narrow(a)?;
        }
        if b_rep == Rep::Int {
            b = self.narrow(b)?;
        }
        if op == MirBinOp::Coalesce {
            return self.coalesce((a, a_rep), (b, b_rep), result);
        }
        if (a_rep == Rep::Opt || b_rep == Rep::Opt) && matches!(op, MirBinOp::Eq | MirBinOp::NotEq)
        {
            let a = self.coerce(a, a_rep, Rep::Opt)?;
            let b = self.coerce(b, b_rep, Rep::Opt)?;
            let same = self
                .call_runtime(&abi::OPT_EQ, &[a, b])?
                .ok_or_else(|| Decline::new("optional equality result"))?;
            if op == MirBinOp::Eq {
                return Ok((same, Rep::Bool));
            }
            let one = self.builder.ins().iconst(types::I8, 1);
            return Ok((self.builder.ins().bxor(same, one), Rep::Bool));
        }
        if matches!(
            (a_rep, b_rep),
            (Rep::Record, Rep::Record) | (Rep::List, Rep::List) | (Rep::Tuple, Rep::Tuple)
        ) && matches!(op, MirBinOp::Eq | MirBinOp::NotEq)
        {
            return self.structural_equal(op, a, b, a_rep);
        }
        if let Some(width) = [a_rep, b_rep, result]
            .into_iter()
            .find_map(|rep| match rep {
                Rep::Bits(width) => Some(width),
                _ => None,
            })
        {
            return self.bits_binary(op, (lhs, a, a_rep), (rhs, b, b_rep), width);
        }
        let (a_rep, b_rep) = match (a_rep, b_rep) {
            (Rep::Char, Rep::Text | Rep::Char) | (Rep::Text, Rep::Char) => (Rep::Text, Rep::Text),
            other => other,
        };
        if a_rep != b_rep {
            return Err(Decline::new("mixed-representation operands"));
        }
        match a_rep {
            Rep::Int => self.int_binary(op, a, b, cap),
            Rep::Float => self.float_binary(op, a, b, narrow),
            Rep::Bool => self.bool_binary(op, a, b),
            Rep::Text => self.text_binary(op, a, b),
            Rep::Char
            | Rep::Regex
            | Rep::Match
            | Rep::Dec
            | Rep::Inf
            | Rep::Ins
            | Rep::Bits(_)
            | Rep::List
            | Rep::Record
            | Rep::Opt
            | Rep::Map
            | Rep::Set
            | Rep::Func
            | Rep::Tuple
            | Rep::Tensor
            | Rep::Unit => Err(Decline::new(format!(
                "operands of {a_rep:?} representation"
            ))),
        }
    }

    /// Use instant runtime ordering; arithmetic declines.
    fn instant_compare(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<(Value, Rep)> {
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => return Err(Decline::new("instant operation")),
        };
        let order = self
            .call_runtime(&abi::INS_COMPARE, &[a, b])?
            .ok_or_else(|| Decline::new("instant comparison result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        Ok((self.builder.ins().icmp(cc, order, zero), Rep::Bool))
    }

    /// Recursive record/list/tuple equality; invert for inequality.
    fn structural_equal(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        a_rep: Rep,
    ) -> Lowered<(Value, Rep)> {
        let symbol = if a_rep == Rep::Record {
            &abi::RECORD_EQ
        } else {
            &abi::LIST_EQ
        };
        let same = self
            .call_runtime(symbol, &[a, b])?
            .ok_or_else(|| Decline::new("structural equality result"))?;
        if op == MirBinOp::Eq {
            return Ok((same, Rep::Bool));
        }
        let one = self.builder.ins().iconst(types::I8, 1);
        Ok((self.builder.ins().bxor(same, one), Rep::Bool))
    }

    /// Keep required arithmetic wide; guard narrow overflow.
    fn int_binary(&mut self, op: MirBinOp, a: Value, b: Value, cap: bool) -> Lowered<(Value, Rep)> {
        // Operand width matters: `(max + 1) % 1000` has a narrow result type but a wide dividend.
        if wide::arithmetic(op) && (cap || self.is_wide(a) || self.is_wide(b)) {
            return Ok((self.wide_arithmetic(op, a, b)?, Rep::Int));
        }
        let compare = |this: &mut Self, cc: IntCC| (this.wide_compare(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::Add => (self.checked_add(a, b)?, Rep::Int),
            MirBinOp::Sub => (self.checked_sub(a, b)?, Rep::Int),
            MirBinOp::Mul => (self.checked_mul(a, b)?, Rep::Int),
            MirBinOp::Div => (self.floor_div(a, b, false)?, Rep::Int),
            MirBinOp::Mod => (self.floor_div(a, b, true)?, Rep::Int),
            MirBinOp::BitAnd => (self.builder.ins().band(a, b), Rep::Int),
            MirBinOp::BitOr => (self.builder.ins().bor(a, b), Rep::Int),
            MirBinOp::BitXor => (self.builder.ins().bxor(a, b), Rep::Int),
            MirBinOp::Shl => (self.int_shift_left(a, b)?, Rep::Int),
            MirBinOp::Shr => (self.int_shift_right(a, b)?, Rep::Int),
            MirBinOp::Eq => compare(self, IntCC::Equal),
            MirBinOp::NotEq => compare(self, IntCC::NotEqual),
            MirBinOp::Lt => compare(self, IntCC::SignedLessThan),
            MirBinOp::Gt => compare(self, IntCC::SignedGreaterThan),
            MirBinOp::LtEq => compare(self, IntCC::SignedLessThanOrEqual),
            MirBinOp::GtEq => compare(self, IntCC::SignedGreaterThanOrEqual),
            _ => return Err(Decline::new("integer operation")),
        })
    }

    /// Negative counts trap; counts at least 63 trap for nonzero inputs.
    fn int_shift_left(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, "negative shift count")?;
        let limit = self.builder.ins().iconst(types::I64, 63);
        let large = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, count, limit);
        let one = self.builder.ins().iconst(types::I64, 1);
        let moved = self.builder.ins().ishl(one, count);
        let power = self.builder.ins().select(large, zero, moved);
        let (product, overflow) = self.builder.ins().smul_overflow(a, power);
        let nonzero = self.builder.ins().icmp(IntCC::NotEqual, a, zero);
        let too_far = self.builder.ins().band(large, nonzero);
        let failed = self.builder.ins().bor(overflow, too_far);
        self.overflow_guard(failed)?;
        Ok(self.builder.ins().select(large, zero, product))
    }

    /// Floor power-of-two division; negative counts trap, clamp to 63.
    fn int_shift_right(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, "negative shift count")?;
        let limit = self.builder.ins().iconst(types::I64, 63);
        let clamped = self.builder.ins().umin(count, limit);
        Ok(self.builder.ins().sshr(a, clamped))
    }

    /// Narrow arithmetic, not comparisons, rounds via binary32. Separate multiply/add instructions
    /// do not request fusion.
    fn float_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        narrow: bool,
    ) -> Lowered<(Value, Rep)> {
        if narrow
            && matches!(
                op,
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
            )
        {
            let a = self.round_f32(a);
            let b = self.round_f32(b);
            let computed = match op {
                MirBinOp::Add => self.builder.ins().fadd(a, b),
                MirBinOp::Sub => self.builder.ins().fsub(a, b),
                MirBinOp::Mul => self.builder.ins().fmul(a, b),
                MirBinOp::Div => self.builder.ins().fdiv(a, b),
                _ => self.float_floor_rem(a, b)?,
            };
            return Ok((self.round_f32(computed), Rep::Float));
        }
        let compare = |this: &mut Self, cc: FloatCC| (this.builder.ins().fcmp(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::Add => (self.builder.ins().fadd(a, b), Rep::Float),
            MirBinOp::Sub => (self.builder.ins().fsub(a, b), Rep::Float),
            MirBinOp::Mul => (self.builder.ins().fmul(a, b), Rep::Float),
            MirBinOp::Div => (self.builder.ins().fdiv(a, b), Rep::Float),
            MirBinOp::Mod => (self.float_floor_rem(a, b)?, Rep::Float),
            MirBinOp::Eq => compare(self, FloatCC::Equal),
            MirBinOp::NotEq => compare(self, FloatCC::NotEqual),
            MirBinOp::Lt => compare(self, FloatCC::LessThan),
            MirBinOp::Gt => compare(self, FloatCC::GreaterThan),
            MirBinOp::LtEq => compare(self, FloatCC::LessThanOrEqual),
            MirBinOp::GtEq => compare(self, FloatCC::GreaterThanOrEqual),
            _ => return Err(Decline::new(format!("float operation {op:?}"))),
        })
    }

    /// Correct `fmod` to divisor-sign remainder, including signed zero.
    fn float_floor_rem(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let rest = self
            .call_runtime(&abi::FLOAT_REM, &[a, b])?
            .ok_or_else(|| Decline::new("float remainder result"))?;
        let zero = self.builder.ins().f64const(0.0);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, rest, zero);
        let signed_zero = self.builder.ins().fcopysign(zero, b);
        let rest_negative = self.builder.ins().fcmp(FloatCC::LessThan, rest, zero);
        let divisor_negative = self.builder.ins().fcmp(FloatCC::LessThan, b, zero);
        let differ = self.builder.ins().bxor(rest_negative, divisor_negative);
        let shifted = self.builder.ins().fadd(rest, b);
        let adjusted = self.builder.ins().select(differ, shifted, rest);
        Ok(self.builder.ins().select(exact, signed_zero, adjusted))
    }

    /// Matching bits or range-checked integer literal pattern required.
    fn bits_pattern(
        &mut self,
        operand: &MirOperand,
        value: Value,
        rep: Rep,
        width: BitsWidth,
    ) -> Lowered<Value> {
        match (rep, operand) {
            (Rep::Bits(have), _) if have == width => Ok(value),
            (Rep::Int, MirOperand::Constant(MirConstant::Int(literal))) => {
                Ok(self.builder.ins().iconst(types::I64, *literal))
            }
            (Rep::Int, MirOperand::Constant(MirConstant::UInt(literal))) => Ok(self
                .builder
                .ins()
                .iconst(types::I64, i64::from_ne_bytes(literal.to_ne_bytes()))),
            _ => Err(Decline::new("mixed-representation operands")),
        }
    }

    /// Mask/compare at width; negative shifts trap, oversized shifts yield zero.
    fn bits_binary(
        &mut self,
        op: MirBinOp,
        lhs: (&MirOperand, Value, Rep),
        rhs: (&MirOperand, Value, Rep),
        width: BitsWidth,
    ) -> Lowered<(Value, Rep)> {
        let bits = i64::from(width.bits());
        let mask = if width == BitsWidth::B64 {
            -1
        } else {
            (1i64 << bits) - 1
        };
        let a = self.bits_pattern(lhs.0, lhs.1, lhs.2, width)?;
        if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
            if rhs.2 != Rep::Int {
                return Err(Decline::new("shift count representation"));
            }
            let count = rhs.1;
            let negative = {
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().icmp(IntCC::SignedLessThan, count, zero)
            };
            self.trap_if(negative, "negative shift count")?;
            let limit = self.builder.ins().iconst(types::I64, bits);
            let inside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, count, limit);
            let shifted = if op == MirBinOp::Shl {
                let moved = self.builder.ins().ishl(a, count);
                let mask = self.builder.ins().iconst(types::I64, mask);
                self.builder.ins().band(moved, mask)
            } else {
                self.builder.ins().ushr(a, count)
            };
            let zero = self.builder.ins().iconst(types::I64, 0);
            let result = self.builder.ins().select(inside, shifted, zero);
            return Ok((result, Rep::Bits(width)));
        }
        let b = self.bits_pattern(rhs.0, rhs.1, rhs.2, width)?;
        let compare = |this: &mut Self, cc: IntCC| (this.builder.ins().icmp(cc, a, b), Rep::Bool);
        Ok(match op {
            MirBinOp::BitAnd => (self.builder.ins().band(a, b), Rep::Bits(width)),
            MirBinOp::BitOr => (self.builder.ins().bor(a, b), Rep::Bits(width)),
            MirBinOp::BitXor => (self.builder.ins().bxor(a, b), Rep::Bits(width)),
            MirBinOp::Eq => compare(self, IntCC::Equal),
            MirBinOp::NotEq => compare(self, IntCC::NotEqual),
            MirBinOp::Lt => compare(self, IntCC::UnsignedLessThan),
            MirBinOp::Gt => compare(self, IntCC::UnsignedGreaterThan),
            MirBinOp::LtEq => compare(self, IntCC::UnsignedLessThanOrEqual),
            MirBinOp::GtEq => compare(self, IntCC::UnsignedGreaterThanOrEqual),
            _ => return Err(Decline::new("bits operation")),
        })
    }

    /// Use runtime concatenation/equality/ordering; refuse operations without a text ABI.
    fn text_binary(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<(Value, Rep)> {
        let equal = |this: &mut Self| -> Lowered<Value> {
            this.call_runtime(&abi::TEXT_EQ, &[a, b])?
                .ok_or_else(|| Decline::new("text equality result"))
        };
        let order = |this: &mut Self, cc: IntCC| -> Lowered<(Value, Rep)> {
            let ordering = this
                .call_runtime(&abi::TEXT_CMP, &[a, b])?
                .ok_or_else(|| Decline::new("text ordering result"))?;
            let zero = this.builder.ins().iconst(types::I64, 0);
            Ok((this.builder.ins().icmp(cc, ordering, zero), Rep::Bool))
        };
        match op {
            MirBinOp::Add => {
                let joined = self
                    .call_runtime(&abi::TEXT_CONCAT, &[a, b])?
                    .ok_or_else(|| Decline::new("text concat result"))?;
                Ok((joined, Rep::Text))
            }
            MirBinOp::Eq => Ok((equal(self)?, Rep::Bool)),
            MirBinOp::NotEq => {
                let same = equal(self)?;
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok((self.builder.ins().bxor(same, one), Rep::Bool))
            }
            MirBinOp::Lt => order(self, IntCC::SignedLessThan),
            MirBinOp::Gt => order(self, IntCC::SignedGreaterThan),
            MirBinOp::LtEq => order(self, IntCC::SignedLessThanOrEqual),
            MirBinOp::GtEq => order(self, IntCC::SignedGreaterThanOrEqual),
            _ => Err(Decline::new("text operation")),
        }
    }

    /// Already-evaluated operands: short-circuit CFG belongs upstream.
    fn bool_binary(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<(Value, Rep)> {
        Ok(match op {
            MirBinOp::And => (self.builder.ins().band(a, b), Rep::Bool),
            MirBinOp::Or => (self.builder.ins().bor(a, b), Rep::Bool),
            MirBinOp::Eq => (self.builder.ins().icmp(IntCC::Equal, a, b), Rep::Bool),
            MirBinOp::NotEq => (self.builder.ins().icmp(IntCC::NotEqual, a, b), Rep::Bool),
            _ => return Err(Decline::new("bool operation")),
        })
    }

    /// Emit a cold message-reporting trap edge, then continue in a fresh block.
    fn trap_if(&mut self, flag: Value, message: &'static str) -> Lowered<()> {
        let trap = self.builder.create_block();
        self.builder.set_cold_block(trap);
        let next = self.builder.create_block();
        self.builder.ins().brif(flag, trap, &[], next, &[]);
        self.builder.switch_to_block(trap);
        let data = self.state.string_data(message.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(message.len()).unwrap_or(0));
        let reference = self.runtime_ref(&abi::TRAP)?;
        self.builder.ins().call(
            reference,
            &[self.arena.expect("arena entry parameter"), pointer, length],
        );
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Guard signed-add overflow before narrow storage.
    fn checked_add(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().sadd_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Guard signed-subtract overflow before narrow storage.
    fn checked_sub(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().ssub_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Guard signed-multiply overflow before narrow storage.
    fn checked_mul(&mut self, a: Value, b: Value) -> Lowered<Value> {
        let (result, flag) = self.builder.ins().smul_overflow(a, b);
        self.overflow_guard(flag)?;
        Ok(result)
    }

    /// Emit the shared numerus-overflow trap.
    fn overflow_guard(&mut self, flag: Value) -> Lowered<()> {
        self.trap_if(flag, trap_text::NUMERUS_OVERFLOW)
    }

    /// Guard zero, substitute safe divisor for -1, then adjust to floor. Guarded negation checks
    /// `MIN / -1` even for remainder.
    fn floor_div(&mut self, a: Value, b: Value, remainder: bool) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, "numerus division failed")?;
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, b, minus_one);
        let one = self.builder.ins().iconst(types::I64, 1);
        let safe = self.builder.ins().select(is_minus_one, one, b);
        let quotient = self.builder.ins().sdiv(a, safe);
        let rest = self.builder.ins().srem(a, safe);
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, rest, zero);
        let signs = self.builder.ins().bxor(rest, safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let adjust_wide = self.builder.ins().uextend(types::I64, adjust);
        let floored = self.builder.ins().isub(quotient, adjust_wide);
        let floored_rest = {
            let corrected = self.builder.ins().iadd(rest, safe);
            self.builder.ins().select(adjust, corrected, rest)
        };
        let negated = {
            let (negated, flag) = self.builder.ins().ssub_overflow(zero, a);
            let guarded = self.builder.ins().band(flag, is_minus_one);
            self.trap_if(guarded, trap_text::NUMERUS_OVERFLOW)?;
            negated
        };
        Ok(if remainder {
            self.builder.ins().select(is_minus_one, zero, floored_rest)
        } else {
            self.builder.ins().select(is_minus_one, negated, floored)
        })
    }

    /// Publish mutable slots through saved addresses before return.
    fn write_back_pointer_params(&mut self) -> Lowered<()> {
        for (slot, address) in self.pointer_params.clone() {
            let (variable, _) = self.slot(slot)?;
            let value = self.builder.use_var(variable);
            let address = self.builder.use_var(address);
            self.builder
                .ins()
                .store(MemFlagsData::new(), value, address, 0);
        }
        Ok(())
    }

    /// Mutable-address flags; unknown functions give an empty vector.
    fn address_flags(&self, id: MirFunctionId) -> Vec<bool> {
        let table = self.state.input.types;
        self.state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .map(|function| {
                (0..function.params.len())
                    .map(|index| pointer_param(table, function, index))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Mutable reference wrappers select indirect-call address arguments.
    fn type_address_flags(&self, signature: &radix_types::FuncSig) -> Vec<bool> {
        let table = self.state.input.types;
        signature
            .params
            .iter()
            .map(|param| match table.get(param.ty) {
                Type::Ref(SemanticMutability::Mutable, inner) => {
                    pointer_rep(table, MirType::semantic(*inner))
                }
                _ => false,
            })
            .collect()
    }

    /// Address arguments use eight-byte cells. Append coercions; return cell/index/carrier triples
    /// for writable place/temp arguments.
    fn call_arguments(
        &mut self,
        by_address: &[bool],
        args: &[MirOperand],
        param_reps: &[Rep],
        callee: Option<MirFunctionId>,
        values: &mut Vec<Value>,
    ) -> Lowered<Vec<(StackSlot, usize, Rep)>> {
        let mut returns = Vec::new();
        for (position, arg) in args.iter().enumerate() {
            // A parameter that takes an exact `u64` as its pattern receives the pattern of the
            // exact value, which no `i64` narrowing could carry.
            let (value, have) = if callee.is_some_and(|id| self.state.patterns.param(id, position))
            {
                let (value, have) = self.scalar_wide(arg)?;
                if have == Rep::Int {
                    (self.u64_pattern(value)?, have)
                } else {
                    (value, have)
                }
            } else {
                self.scalar(arg)?
            };
            let value = match param_reps.get(position) {
                Some(want) => self.coerce(value, have, *want)?,
                None => value,
            };
            if by_address.get(position).copied().unwrap_or(false) {
                let rep = param_reps
                    .get(position)
                    .copied()
                    .ok_or_else(|| Decline::new("reference parameter"))?;
                let writes_back = matches!(arg, MirOperand::Place(_) | MirOperand::Temp(_));
                let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
                let pointer = self.state.pointer;
                let address = self.builder.ins().stack_addr(pointer, slot, 0);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), value, address, 0);
                values.push(address);
                if writes_back {
                    returns.push((slot, position, rep));
                }
            } else {
                values.push(value);
            }
        }
        Ok(returns)
    }

    /// Copy call cells to original places/temps, fitting wide storage.
    fn read_back_arguments(
        &mut self,
        args: &[MirOperand],
        returns: &[(StackSlot, usize, Rep)],
    ) -> Lowered<()> {
        for (slot, position, rep) in returns {
            let cl = rep
                .cl_type()
                .ok_or_else(|| Decline::new("unit parameter"))?;
            let pointer = self.state.pointer;
            let address = self.builder.ins().stack_addr(pointer, *slot, 0);
            let value = self.builder.ins().load(cl, MemFlagsData::new(), address, 0);
            match &args[*position] {
                MirOperand::Place(place) if place.projections.is_empty() => {
                    let (variable, _) = self.place_slot(place)?;
                    let wide = self.wide_slots.contains(&Self::base_slot(place));
                    let value = self.fit_int(value, wide && *rep == Rep::Int)?;
                    self.builder.def_var(variable, value);
                }
                MirOperand::Place(place) => self.write_projected(place, value, *rep)?,
                MirOperand::Temp(id) => {
                    let (variable, _) = self.slot(Slot::Temp(*id))?;
                    let wide = self.wide_slots.contains(&Slot::Temp(*id));
                    let value = self.fit_int(value, wide && *rep == Rep::Int)?;
                    self.builder.def_var(variable, value);
                }
                _ => return Err(Decline::new("reference argument")),
            }
        }
        Ok(())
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
