//! Device-form MIR to Cranelift lowering for lane-kernel chunk executors.
//!
//! The executor entry is `(lane_start u32, lane_end u32, args *const PackedArgRepr,
//! args_len usize, status_out *mut u32) -> void`. It runs the kernel body once
//! per lane of the interval with the interpreter's semantics and writes one
//! status record. See `mod.rs` for the byte-identity contract and `abi.rs` for
//! the frozen machine shapes.
//!
//! VALUE MODEL: integers travel as i64 (exact arithmetic; widths apply only at
//! tensor-cell stores and explicit conversions — the store-boundary law),
//! floats travel as f64 with a binary32 round after every operation whose
//! declared type is `f32` (the runner's `float_binop` law: operands rounded,
//! operation in f64, result rounded — native f32 division would double-round
//! differently in the corner cases), booleans as i8 flags. Tensor parameters
//! are not values: their places resolve to launch bindings, and flat `Index`
//! projections check `0 <= index < total elements` exactly like the runner's
//! `value_at`. Guards (division by zero, flat bounds, cell-width narrowing)
//! branch to a fatal exit instead of trapping: a native chunk never aborts the
//! process.

use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlagsData, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use handroll::FxHashMap;
use radix_lexer::Interner;
use radix_lexer::Symbol;
use radix_mir::{
    MirBinOp, MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection,
    MirRuntimeCall, MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirUnOp, MirValue,
    MirValueId, MirValueKind, visit::MirVisitor as _,
};
use radix_types::{
    BitsWidth, MirMathFunction, NumericWidth, Primitive, Type as SemanticType, TypeTable,
};

#[path = "aggregate_lower.rs"]
mod aggregate_lower;
#[path = "declared_lower.rs"]
mod declared_lower;
#[path = "matmul_lower.rs"]
mod matmul_lower;
#[path = "scan_lower.rs"]
mod scan_lower;
#[path = "state.rs"]
mod state;
#[path = "stripe.rs"]
pub(super) mod stripe;
#[path = "tensor_lower.rs"]
mod tensor_lower;

use self::state::{EntryAbi, EntryBinding};

use super::abi::{self, PackedArgRepr};
use super::{
    BindingFact, CellCodec, GatherSite, LaneKernelJit, LaneKernelRequest, ParamSeed, define_error,
    descriptor_flags, host_isa, libm_symbols,
};

/// The compiled entry's declared name inside its module.
const ENTRY_NAME: &str = "faber_clif_lane_chunk";

/// Scalar carrier of one MIR slot during lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carrier {
    /// Exact integer in an i64 value.
    Int,
    /// Float in an f64 value (a wide float, or a narrow one without a native form).
    Float,
    /// Binary32 float in an f32 value. A slot or value whose declared type is
    /// `f32` travels as a native f32: the interpreter rounds both operands to
    /// binary32, computes in f64 and rounds the result back, which equals the
    /// hardware f32 operation for `+ - * /` and `sqrt` (binary64 carries more
    /// than twice binary32's precision plus two bits, so the double rounding
    /// is innocuous). Conversions to and from f64 are exact in one direction
    /// and the interpreter's own rounding in the other.
    F32,
    /// Boolean flag in an i8 value.
    Bool,
    /// An exact d64 intermediate: a signed 128-bit decimal mantissa at the carried scale 10^-n,
    /// the sum of the scales of the stored scale-eight values it was multiplied from. Only a
    /// store rounds it back to scale eight; sums, differences and comparisons stay exact.
    Wide(u8),
}

impl Carrier {
    /// The Cranelift type a value of this carrier has.
    const fn clif_type(self) -> types::Type {
        match self {
            Self::Int => types::I64,
            Self::Float => types::F64,
            Self::F32 => types::F32,
            Self::Bool => types::I8,
            Self::Wide(_) => types::I128,
        }
    }

    /// Whether this carrier holds a float of either width.
    const fn is_float(self) -> bool {
        matches!(self, Self::Float | Self::F32)
    }
}

/// Addressable slot keys: locals and temps share the variable namespace.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SlotKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

/// Lowered scalar with its carrier.
type Scalar = (Value, Carrier);

/// Compiled tensor facts for one tensor parameter.
struct TensorBinding {
    /// Launch binding index.
    binding: usize,
    /// Element codec.
    codec: CellCodec,
    /// Per-axis extent binding indices.
    extent_args: Vec<usize>,
}

/// A tensor binding's cell access, hoisted out of a tensor expression's
/// copy loop: the selected read base and the scratch write base, the
/// element codec, and the descriptor's total cell count. The loop proof
/// and the unchecked fast loop share them instead of recomputing them per
/// cell.
struct HoistedBinding {
    read_base: Value,
    write_base: Value,
    #[allow(dead_code)]
    codec: CellCodec,
    total: Value,
}

/// The divisor-guard facts shared by floor division and remainder.
struct Guarded {
    /// Whether the divisor is -1 (the `i64::MIN` overflow and zero-remainder
    /// corner the plain instructions cannot express).
    is_minus_one: Value,
    /// `-a`, the correct quotient when the divisor is -1 and `a` is exact.
    negated: Value,
    /// Truncated quotient by the guarded divisor.
    quotient: Value,
    /// Truncated remainder by the guarded divisor.
    rest: Value,
    /// The divisor the instructions actually used.
    safe: Value,
}

/// The libm entry points a kernel body may call. The interpreter evaluates
/// the same math through the platform libm (`f64::exp` and friends), so the
/// native call returns the same bits.
#[derive(Clone, Copy)]
struct LibmRefs {
    exp: cranelift_codegen::ir::FuncRef,
    ln: cranelift_codegen::ir::FuncRef,
    log10: cranelift_codegen::ir::FuncRef,
    sin: cranelift_codegen::ir::FuncRef,
    cos: cranelift_codegen::ir::FuncRef,
    tan: cranelift_codegen::ir::FuncRef,
    cbrt: cranelift_codegen::ir::FuncRef,
    asin: cranelift_codegen::ir::FuncRef,
    acos: cranelift_codegen::ir::FuncRef,
    atan: cranelift_codegen::ir::FuncRef,
    sinh: cranelift_codegen::ir::FuncRef,
    cosh: cranelift_codegen::ir::FuncRef,
    tanh: cranelift_codegen::ir::FuncRef,
    asinh: cranelift_codegen::ir::FuncRef,
    acosh: cranelift_codegen::ir::FuncRef,
    atanh: cranelift_codegen::ir::FuncRef,
    exp2: cranelift_codegen::ir::FuncRef,
    log2: cranelift_codegen::ir::FuncRef,
    expm1: cranelift_codegen::ir::FuncRef,
    log1p: cranelift_codegen::ir::FuncRef,
    hypot: cranelift_codegen::ir::FuncRef,
    fmod: cranelift_codegen::ir::FuncRef,
    atan2: cranelift_codegen::ir::FuncRef,
    half_to_f32: cranelift_codegen::ir::FuncRef,
    f32_to_half: cranelift_codegen::ir::FuncRef,
}

/// The grouped-reduction bucket helpers (`grouped.rs`) as imported into a chunk function.
#[derive(Clone, Copy)]
struct GroupedRefs {
    new: cranelift_codegen::ir::FuncRef,
    free: cranelift_codegen::ir::FuncRef,
    slots: Option<cranelift_codegen::ir::FuncRef>,
    add_f64: Option<cranelift_codegen::ir::FuncRef>,
    add_i64: Option<cranelift_codegen::ir::FuncRef>,
    result_f64: cranelift_codegen::ir::FuncRef,
    result_i64: cranelift_codegen::ir::FuncRef,
}

/// Raw bucket buffers fetched once from [`super::grouped::faber_grouped_slots`] before an inline
/// grouped fold loop.
#[derive(Clone, Copy)]
struct GroupedInlineSlots {
    values_ptr: Value,
    seen_ptr: Value,
    len: Value,
}

/// Which optional grouped-reduction helpers a chunk function actually calls.
#[derive(Default, Clone, Copy)]
struct GroupedNeeds {
    slots: bool,
    add_f64: bool,
    add_i64: bool,
}

/// Whether a grouped reduction op folds inline through [`super::grouped::faber_grouped_slots`]
/// instead of calling `faber_grouped_add_*` per term. Exact float sums keep the helper call.
const fn grouped_uses_inline_fold(op: radix_mir::MirReduceOp, float: bool) -> bool {
    matches!(
        (op, float),
        (
            radix_mir::MirReduceOp::Sum | radix_mir::MirReduceOp::Count,
            false
        ) | (radix_mir::MirReduceOp::Max | radix_mir::MirReduceOp::Min, _)
    )
}

/// Collects which optional grouped-reduction helpers a chunk function needs to import.
struct GroupedNeedsCollector<'a> {
    types: &'a TypeTable,
    needs: GroupedNeeds,
}

impl radix_mir::visit::MirVisitor for GroupedNeedsCollector<'_> {
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        match &call.intrinsic {
            MirIntrinsic::Scan(_) | MirIntrinsic::Collection(MirCollectionOp::Sum) => {
                self.needs.add_f64 = true;
            }
            MirIntrinsic::ThreadReduce(op) => {
                let float = carrier_of(self.types, op.term_ty).is_ok_and(Carrier::is_float);
                if op.form == radix_mir::MirFilumForm::Declared {
                    if float {
                        self.needs.add_f64 = true;
                    } else {
                        self.needs.add_i64 = true;
                    }
                } else if op.group.is_some() {
                    if grouped_uses_inline_fold(op.op, float) {
                        self.needs.slots = true;
                    } else if float {
                        self.needs.add_f64 = true;
                    } else {
                        self.needs.add_i64 = true;
                    }
                }
            }
            _ => {}
        }
        radix_mir::visit::walk_runtime_call(self, call);
    }
}

/// Declare the grouped-reduction bucket helpers in the module and bring them into `func`.
fn declare_grouped(
    module: &mut JITModule,
    func: &mut cranelift_codegen::ir::Function,
    pointer: types::Type,
    needs: GroupedNeeds,
) -> Result<GroupedRefs, String> {
    let signature = |params: &[types::Type], returns: &[types::Type]| {
        let mut signature = module.make_signature();
        signature.params = params.iter().map(|ty| AbiParam::new(*ty)).collect();
        signature.returns = returns.iter().map(|ty| AbiParam::new(*ty)).collect();
        signature
    };
    let new = signature(&[types::I32, types::I32, types::I64], &[pointer]);
    let free = signature(&[pointer], &[]);
    let slots = signature(&[pointer, pointer, pointer, pointer], &[types::I32]);
    let add_f64 = signature(&[pointer, types::I64, types::F64], &[types::I32]);
    let add_integer = signature(&[pointer, types::I64, types::I64], &[types::I32]);
    let result = signature(&[pointer, types::I64, pointer], &[types::I32]);
    let mut import = |name: &str, signature: &cranelift_codegen::ir::Signature| {
        let id = module
            .declare_function(name, Linkage::Import, signature)
            .map_err(|e| e.to_string())?;
        Ok::<_, String>(module.declare_func_in_func(id, func))
    };
    Ok(GroupedRefs {
        new: import("faber_grouped_new", &new)?,
        free: import("faber_grouped_free", &free)?,
        slots: needs
            .slots
            .then(|| import("faber_grouped_slots", &slots))
            .transpose()?,
        add_f64: needs
            .add_f64
            .then(|| import("faber_grouped_add_f64", &add_f64))
            .transpose()?,
        add_i64: needs
            .add_i64
            .then(|| import("faber_grouped_add_i64", &add_integer))
            .transpose()?,
        result_f64: import("faber_grouped_result_f64", &result)?,
        result_i64: import("faber_grouped_result_i64", &result)?,
    })
}

/// Declare the libm imports in the module and bring them into `func`.
fn declare_libm(
    module: &mut JITModule,
    func: &mut cranelift_codegen::ir::Function,
) -> Result<LibmRefs, String> {
    let mut unary = module.make_signature();
    unary.params.push(AbiParam::new(types::F64));
    unary.returns.push(AbiParam::new(types::F64));
    let mut binary = module.make_signature();
    binary.params.push(AbiParam::new(types::F64));
    binary.params.push(AbiParam::new(types::F64));
    binary.returns.push(AbiParam::new(types::F64));
    let mut half_to_f32 = module.make_signature();
    half_to_f32.params.push(AbiParam::new(types::I32));
    half_to_f32.returns.push(AbiParam::new(types::F32));
    let mut f32_to_half = module.make_signature();
    f32_to_half.params.push(AbiParam::new(types::F32));
    f32_to_half.returns.push(AbiParam::new(types::I32));
    let mut import = |name: &str, signature: &cranelift_codegen::ir::Signature| {
        let id = module
            .declare_function(name, Linkage::Import, signature)
            .map_err(|e| e.to_string())?;
        Ok::<_, String>(module.declare_func_in_func(id, func))
    };
    Ok(LibmRefs {
        exp: import("exp", &unary)?,
        ln: import("log", &unary)?,
        log10: import("log10", &unary)?,
        sin: import("sin", &unary)?,
        cos: import("cos", &unary)?,
        tan: import("tan", &unary)?,
        cbrt: import("cbrt", &unary)?,
        asin: import("asin", &unary)?,
        acos: import("acos", &unary)?,
        atan: import("atan", &unary)?,
        sinh: import("sinh", &unary)?,
        cosh: import("cosh", &unary)?,
        tanh: import("tanh", &unary)?,
        asinh: import("asinh", &unary)?,
        acosh: import("acosh", &unary)?,
        atanh: import("atanh", &unary)?,
        exp2: import("exp2", &unary)?,
        log2: import("log2", &unary)?,
        expm1: import("expm1", &unary)?,
        log1p: import("log1p", &unary)?,
        hypot: import("hypot", &binary)?,
        fmod: import("fmod", &binary)?,
        atan2: import("atan2", &binary)?,
        half_to_f32: import("faber_kernel_half_to_f32", &half_to_f32)?,
        f32_to_half: import("faber_kernel_f32_to_half", &f32_to_half)?,
    })
}

/// usize widening of a u32 count (usize is at least 32 bits).
fn usize_from_u32_saturating(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// Lowered chunk module and entry function prior to JIT definition/finalization.
struct BuiltChunk {
    module: JITModule,
    entry_id: cranelift_module::FuncId,
    ctx: cranelift_codegen::Context,
    gather_sites: Vec<GatherSite>,
}

/// Lower one kernel into an unfinalized JIT module + Cranelift function context.
fn build_module(request: &LaneKernelRequest<'_>) -> Result<BuiltChunk, String> {
    let program = request.validated.program();
    let function = program
        .functions
        .iter()
        .find(|function| function.id == request.function)
        .ok_or_else(|| "kernel function is not in the program".to_owned())?;
    // A whole-call kernel that returns its result stores it into its output
    // binding; any other returning kernel has nowhere to put the value.
    let has_output = request
        .bindings
        .iter()
        .any(|binding| matches!(binding, BindingFact::Output { .. }));
    if !is_void_return(request.types, function) && !has_output {
        return Err("lane kernel returns a value".to_owned());
    }
    let isa = host_isa()?;
    let mut jit = JITBuilder::with_isa(isa.clone(), default_libcall_names());
    jit.symbols(crate::lower::jit_libcall_symbols());
    jit.symbols(libm_symbols());
    jit.symbols(super::grouped::grouped_symbols());
    let mut module = JITModule::new(jit);
    let pointer = isa.pointer_type();

    // Grid reductions reference their term functions as constants; compile
    // those first as internal scalar helpers the chunk calls directly.
    let mut collector = TermCollector::default();
    collector.visit_function(function);
    let captured = helper_tensor_bindings(function, request);
    let mut term_ids = FxHashMap::<
        radix_mir::MirFunctionId,
        (
            cranelift_module::FuncId,
            bool,
            Vec<Option<Carrier>>,
            Carrier,
            bool,
        ),
    >::default();
    for term_id in &collector.functions {
        let Some(term_function) = program.functions.iter().find(|f| f.id == *term_id) else {
            return Err("reduce term function is not in the program".to_owned());
        };
        let bindings = captured.get(term_id).cloned().unwrap_or_default();
        let (id, faults) =
            compile_internal(&mut module, request, term_function, pointer, &bindings)?;
        let mut params = Vec::with_capacity(term_function.params.len());
        for (index, param) in term_function.params.iter().enumerate() {
            params.push(if bindings.get(index).copied().flatten().is_some() {
                None
            } else {
                Some(carrier_of(request.types, param.ty)?)
            });
        }
        let result = carrier_of(request.types, term_function.return_ty)?;
        let takes_args = bindings.iter().any(Option::is_some);
        term_ids.insert(*term_id, (id, faults, params, result, takes_args));
    }

    let mut signature = module.make_signature();
    signature.params = vec![
        AbiParam::new(types::I32),
        AbiParam::new(types::I32),
        AbiParam::new(pointer),
        AbiParam::new(types::I64),
        AbiParam::new(pointer),
    ];
    signature.returns = Vec::new();
    let entry_id = module
        .declare_function(ENTRY_NAME, Linkage::Export, &signature)
        .map_err(|e| e.to_string())?;
    let mut ctx = module.make_context();
    ctx.func.signature = signature;
    // Import each helper into the chunk function before the builder owns it.
    let mut term_refs = FxHashMap::<radix_mir::MirFunctionId, TermRef>::default();
    for (term_id, (func_id, faults, params, result, takes_args)) in &term_ids {
        let func = module.declare_func_in_func(*func_id, &mut ctx.func);
        term_refs.insert(
            *term_id,
            TermRef {
                func,
                faults: *faults,
                params: params.clone(),
                result: *result,
                takes_args: *takes_args,
            },
        );
    }
    let libm = declare_libm(&mut module, &mut ctx.func)?;
    let mut grouped_needs = GroupedNeedsCollector {
        types: request.types,
        needs: GroupedNeeds::default(),
    };
    grouped_needs.visit_function(function);
    let grouped = declare_grouped(&mut module, &mut ctx.func, pointer, grouped_needs.needs)?;
    let mut fb_ctx = FunctionBuilderContext::new();
    let gather_sites;
    {
        let builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mut lowerer = KernelLowerer::new(
            builder,
            KernelLoweringInputs {
                request,
                function,
                pointer,
                entry_kind: EntryKind::Chunk,
                term_refs,
                libm,
                grouped: Some(grouped),
                internal_tensors: FxHashMap::default(),
            },
        )?;
        lowerer.emit()?;
        gather_sites = lowerer.gather_sites.clone();
        lowerer.builder.seal_all_blocks();
        let config = module.isa().frontend_config();
        lowerer.builder.finalize(config);
    }
    Ok(BuiltChunk {
        module,
        entry_id,
        ctx,
        gather_sites,
    })
}

/// Compile one kernel; see `mod.rs` for the request contract.
pub(super) fn compile(request: &LaneKernelRequest<'_>) -> Result<LaneKernelJit, String> {
    let BuiltChunk {
        mut module,
        entry_id,
        mut ctx,
        gather_sites,
    } = build_module(request)?;
    module
        .define_function(entry_id, &mut ctx)
        .map_err(define_error)?;
    module.finalize_definitions().map_err(|e| e.to_string())?;
    let code = module.get_finalized_function(entry_id);
    // SAFETY: the definition was declared
    // `(u32, u32, *const PackedArgRepr, usize, *mut u32) -> void` with the
    // host C convention; the image stays alive in `module` for as long as
    // the returned handle exists.
    let entry: abi::ChunkEntry = unsafe { std::mem::transmute::<*const u8, abi::ChunkEntry>(code) };
    // SAFETY: `entry` comes directly from `module.get_finalized_function(entry_id)` above.
    Ok(unsafe { LaneKernelJit::from_finalized(module, entry, gather_sites) })
}

#[cfg(test)]
pub(super) struct ChunkInspection {
    pub(super) imports: Vec<String>,
    pub(super) calls: Vec<String>,
    pub(super) ir: String,
}

#[cfg(test)]
pub(super) fn inspect_chunk(request: &LaneKernelRequest<'_>) -> Result<ChunkInspection, String> {
    use cranelift_codegen::ir::{ExternalName, InstructionData};
    use cranelift_module::FuncId;

    let BuiltChunk {
        mut module,
        entry_id,
        mut ctx,
        ..
    } = build_module(request)?;
    let ir = ctx.func.display().to_string();
    let imports: Vec<String> = module
        .declarations()
        .get_functions()
        .filter(|(_, decl)| decl.linkage == Linkage::Import)
        .filter_map(|(_, decl)| decl.name.clone())
        .collect();
    let mut calls = Vec::new();
    for block in ctx.func.layout.blocks() {
        for inst in ctx.func.layout.block_insts(block) {
            if let InstructionData::Call { func_ref, .. } = ctx.func.dfg.insts[inst]
                && let ExternalName::User(name_ref) = ctx.func.dfg.ext_funcs[func_ref].name
            {
                let user_name = &ctx.func.params.user_named_funcs()[name_ref];
                let id = FuncId::from_u32(user_name.index);
                if let Some(name) = module.declarations().get_function_decl(id).name.clone()
                    && !calls.contains(&name)
                {
                    calls.push(name);
                }
            }
        }
    }
    module
        .define_function(entry_id, &mut ctx)
        .map_err(define_error)?;
    Ok(ChunkInspection { imports, calls, ir })
}

/// Compile one internal scalar helper (a grid-reduce term function).
///
/// The signature is the parameter carriers followed by a fault-status
/// out-parameter; a body that can fault writes the status words and returns
/// a poison value, and the caller checks the word when `faults` is set.
fn compile_internal(
    module: &mut JITModule,
    request: &LaneKernelRequest<'_>,
    function: &MirFunction,
    pointer: types::Type,
    captured: &[Option<usize>],
) -> Result<(cranelift_module::FuncId, bool), String> {
    let mut signature = module.make_signature();
    let mut internal_tensors = FxHashMap::default();
    for (index, param) in function.params.iter().enumerate() {
        if let Some(binding) = captured.get(index).copied().flatten() {
            internal_tensors.insert(param.local, binding);
            continue;
        }
        let carrier = carrier_of(request.types, param.ty)?;
        signature.params.push(AbiParam::new(carrier.clif_type()));
    }
    if !internal_tensors.is_empty() {
        signature.params.push(AbiParam::new(pointer));
    }
    if matches!(
        request.types.get(function.return_ty.semantic_id()),
        SemanticType::Primitive(Primitive::Void)
    ) {
        signature.returns = Vec::new();
    } else {
        let carrier = carrier_of(request.types, function.return_ty)?;
        signature.returns.push(AbiParam::new(carrier.clif_type()));
    }
    signature.params.push(AbiParam::new(pointer));
    let name = format!("{ENTRY_NAME}_term_{}", function.id.0);
    let id = module
        .declare_function(&name, Linkage::Local, &signature)
        .map_err(|e| e.to_string())?;
    let mut ctx = module.make_context();
    ctx.func.signature = signature;
    let libm = declare_libm(module, &mut ctx.func)?;
    let mut fb_ctx = FunctionBuilderContext::new();
    let faults;
    {
        let builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mut lowerer = KernelLowerer::new(
            builder,
            KernelLoweringInputs {
                request,
                function,
                pointer,
                entry_kind: EntryKind::Internal,
                term_refs: FxHashMap::default(),
                libm,
                grouped: None,
                internal_tensors,
            },
        )?;
        lowerer.emit()?;
        faults = lowerer.faults_possible;
        lowerer.builder.seal_all_blocks();
        let config = module.isa().frontend_config();
        lowerer.builder.finalize(config);
    }
    module.define_function(id, &mut ctx).map_err(define_error)?;
    Ok((id, faults))
}

/// Whether the kernel body's return type is the unit type.
fn is_void_return(types: &TypeTable, function: &MirFunction) -> bool {
    matches!(
        types.get(function.return_ty.semantic_id()),
        SemanticType::Primitive(Primitive::Void)
    )
}

/// How the function is entered.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    /// The chunk executor: lane loop, binding arguments, status exits.
    Chunk,
    /// An internal scalar helper (a reduction term function): plain
    /// parameters, plain returns, and a fault-status out-parameter instead
    /// of process-level exits.
    Internal,
}

/// Collects the term functions a kernel body reduces over, in first-use order.
#[derive(Default)]
struct TermCollector {
    functions: Vec<radix_mir::MirFunctionId>,
}

impl radix_mir::visit::MirVisitor for TermCollector {
    /// Record every helper a grid reduction calls: its term and, for a grouped reduction, each
    /// group key, all passed as function constants among its operands.
    fn visit_runtime_call(&mut self, call: &MirRuntimeCall) {
        if matches!(
            &call.intrinsic,
            MirIntrinsic::ThreadReduce(_) | MirIntrinsic::Scan(_)
        ) {
            for operand in &call.args {
                if let radix_mir::MirOperand::Constant(MirConstant::Function(id)) = operand
                    && !self.functions.contains(id)
                {
                    self.functions.push(*id);
                }
            }
        }
        radix_mir::visit::walk_runtime_call(self, call);
    }
}

/// A compiled term helper, imported into the function that calls it.
#[derive(Clone)]
struct TermRef {
    /// The callee inside the calling function.
    func: cranelift_codegen::ir::FuncRef,
    /// Whether the helper can fault (the caller checks its status word).
    faults: bool,
    /// Carrier of each declared parameter, in order; `None` for a captured
    /// tensor parameter, which the helper reads through the chunk's argument
    /// descriptors instead of receiving a value. The descriptor pointer (when
    /// `takes_args`) and then the status pointer follow the value parameters.
    params: Vec<Option<Carrier>>,
    /// Carrier of the returned value.
    result: Carrier,
    /// Whether the helper reads a captured tensor and takes the descriptors.
    takes_args: bool,
}

/// A compiled term helper a reduce calls.
struct TermCall {
    /// The helper as imported into the chunk function.
    callee: TermRef,
    /// Capture operands evaluated per element, in order.
    captures: Vec<MirOperand>,
    /// Carrier the fold accumulates in: f64 for either float width (the
    /// narrow case rounds after each combine), else the term's own.
    carrier: Carrier,
}

struct KernelLoweringInputs<'a, 'r> {
    request: &'a LaneKernelRequest<'r>,
    function: &'a MirFunction,
    pointer: types::Type,
    entry_kind: EntryKind,
    term_refs: FxHashMap<radix_mir::MirFunctionId, TermRef>,
    libm: LibmRefs,
    grouped: Option<GroupedRefs>,
    internal_tensors: FxHashMap<MirLocalId, usize>,
}

/// One lowering pass over one kernel body.
struct KernelLowerer<'a, 'f> {
    builder: FunctionBuilder<'f>,
    pointer: types::Type,
    types: &'a TypeTable,
    interner: &'a Interner,
    bindings: &'a [BindingFact],
    params: &'a [ParamSeed],
    recoverable: &'a [(u32, String)],
    /// The fault-record slot of each checked run-time site (a conversion
    /// without a default, a panic), by block and statement position; see
    /// `radix_mir::checked_sites`. A lane that fails one leaves through the
    /// record exit with that slot, and the host raises the site's outcome.
    checked: FxHashMap<(usize, usize), u32>,
    /// Site exits are filled after all body edges have been emitted. Switching away from an
    /// unfinished body block or sealing an exit before its guard is emitted breaks SSA building.
    checked_exits: Vec<(Block, u32)>,
    /// The block and statement position being lowered.
    current_statement: (usize, usize),
    function: &'a MirFunction,
    /// MIR block id to Cranelift block.
    blocks: FxHashMap<MirBlockId, Block>,
    /// Carrier variables for locals and temps.
    slots: FxHashMap<SlotKey, (Variable, Carrier)>,
    /// Tensor parameters by their base local.
    tensors: FxHashMap<MirLocalId, TensorBinding>,
    /// Folded bodies route tensor parameters through synthetic tensor
    /// locals; each alias records the parameter local it currently names.
    tensor_aliases: FxHashMap<MirLocalId, MirLocalId>,
    /// Immutable expression DAGs for straight-line whole-tensor values.
    tensor_values: FxHashMap<SlotKey, std::rc::Rc<tensor_lower::TensorExpression>>,
    /// Block-local scalarized aggregate fields, including index tuples.
    aggregates: FxHashMap<SlotKey, aggregate_lower::AggregateValue>,
    /// A rank-r (r >= 2) arg reduction's coordinate tuple, as component variables by slot.
    /// Variables merge definitions at control-flow joins, including forwarding assignments.
    arg_coordinates: FxHashMap<SlotKey, Vec<Variable>>,
    /// Scalar fields of by-value genus parameters, loaded once at the chunk entry.
    genus_params: FxHashMap<MirLocalId, Vec<(Symbol, Scalar)>>,
    text_values: FxHashMap<SlotKey, Symbol>,
    struct_fields: &'a FxHashMap<radix_hir::DefId, FxHashMap<Symbol, MirType>>,
    /// Proven-present tensor reads whose option wrapper has no physical representation.
    present_reads: FxHashMap<SlotKey, Scalar>,
    /// Values defined by the statement currently being lowered (block-local).
    statement_values: FxHashMap<MirValueId, Scalar>,
    /// The loop's current lane as an i64 variable.
    lane: Variable,
    /// Fault detail word shared with the exit blocks.
    fault_detail: Variable,
    /// The entry block, whose parameters are bound when the lowerer is built.
    entry: Block,
    /// Bound entry-parameter shape, fixed for the whole pass.
    entry_abi: EntryAbi<Value>,
    /// Whether the chunk is one sequential call with no lane identity, so a
    /// read of a write target sees the call's own earlier writes (see
    /// [`Self::cell_read_base`]). A lane grid keeps the launch snapshot.
    reads_own_writes: bool,
    /// Per-binding `(stride, offset)` when every write to the tensor lands inside
    /// `[offset + lane * stride, offset + (lane + 1) * stride)`.
    row_stripes: FxHashMap<usize, (i64, i64)>,
    /// Compiled internal term functions by their MIR id.
    term_refs: FxHashMap<radix_mir::MirFunctionId, TermRef>,
    /// The libm imports available to this function's body.
    libm: LibmRefs,
    /// The grouped-reduction bucket helpers; `None` in an internal helper.
    grouped: Option<GroupedRefs>,
    /// The live grouped-reduction bucket state (null when none is live); every
    /// exit releases it.
    grouped_state: Variable,
    /// The binding each bulk result (grouped reduction or product) is written into: the
    /// output buffer it is returned in, or the tensor parameter it is copied
    /// into. The forward or return that names the temp then moves nothing.
    bulk_targets: FxHashMap<MirTempId, TensorBinding>,
    /// The fresh output buffer of a whole-call kernel that returns a value.
    output: Option<TensorBinding>,
    /// Records an invalid descriptor access until emission can return an error.
    missing_descriptor: bool,
    /// Set when this function emitted any guard that can fault.
    faults_possible: bool,
    /// The body's gather sites, in lowering order: where a gather-bounds fault
    /// reads the id and row extent it names.
    gather_sites: Vec<GatherSite>,
    /// Scaffolding blocks.
    loop_head: Block,
    lane_next: Block,
    done_ok: Block,
    recoverable_exit: Block,
    fatal_bounds: Block,
    fatal_arithmetic: Block,
    fatal_gather_bounds: Block,
}

impl<'a, 'f> KernelLowerer<'a, 'f> {
    fn new(
        mut builder: FunctionBuilder<'f>,
        inputs: KernelLoweringInputs<'a, '_>,
    ) -> Result<Self, String> {
        let KernelLoweringInputs {
            request,
            function,
            pointer,
            entry_kind,
            term_refs,
            libm,
            grouped,
            internal_tensors,
        } = inputs;
        // The tensor-parameter map is the chunk function's own local space;
        // internal helpers must not inherit it (ids collide across functions).
        let mut tensors = FxHashMap::default();
        // An internal helper reads its captured tensor parameters through the
        // chunk's bindings, passed in as the argument descriptors.
        for (local, binding) in &internal_tensors {
            let Some(BindingFact::Tensor { codec, extent_args }) = request.bindings.get(*binding)
            else {
                return Err("captured tensor binding is not a tensor".to_owned());
            };
            tensors.insert(
                *local,
                TensorBinding {
                    binding: *binding,
                    codec: *codec,
                    extent_args: extent_args.clone(),
                },
            );
        }
        let takes_args = !internal_tensors.is_empty();
        if entry_kind == EntryKind::Chunk {
            for seed in &request.params {
                if let ParamSeed::Tensor { local, binding } = *seed {
                    let BindingFact::Tensor { codec, extent_args } = request
                        .bindings
                        .get(binding)
                        .ok_or_else(|| "tensor binding is out of range".to_owned())?
                    else {
                        return Err("tensor parameter binding is not a tensor".to_owned());
                    };
                    tensors.insert(
                        local,
                        TensorBinding {
                            binding,
                            codec: *codec,
                            extent_args: extent_args.clone(),
                        },
                    );
                }
            }
        }
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        let entry_params = builder.block_params(entry).to_vec();
        let entry_binding = match entry_kind {
            EntryKind::Chunk => {
                EntryBinding::Unbound.bind_chunk(entry_params[1], entry_params[2], entry_params[4])
            }
            EntryKind::Internal => {
                EntryBinding::Unbound.bind_internal_params(&entry_params, takes_args)
            }
        }?;
        let entry_abi = entry_binding
            .abi()
            .ok_or_else(|| "kernel entry parameters are unbound".to_owned())?;
        let loop_head = builder.create_block();
        let lane_next = builder.create_block();
        let done_ok = builder.create_block();
        let recoverable_exit = builder.create_block();
        let fatal_bounds = builder.create_block();
        let fatal_arithmetic = builder.create_block();
        let fatal_gather_bounds = builder.create_block();
        let lane = builder.declare_var(types::I64);
        let fault_detail = builder.declare_var(types::I64);
        let grouped_state = builder.declare_var(pointer);
        let output = request
            .bindings
            .iter()
            .enumerate()
            .find_map(|(binding, fact)| match fact {
                BindingFact::Output { codec } => Some(TensorBinding {
                    binding,
                    codec: *codec,
                    extent_args: Vec::new(),
                }),
                _ => None,
            })
            .filter(|_| entry_kind == EntryKind::Chunk);
        let bulk_targets = bulk_result_targets(function, &tensors, output.as_ref());
        let wide_temps = wide_d64_temps(function, request.types);
        let mut slots = FxHashMap::default();
        // Tensor parameters have no scalar slot; every other local and temp
        // gets a variable of its carrier type.
        let mut declare = |builder: &mut FunctionBuilder,
                           local: Option<SlotKey>,
                           temp: Option<SlotKey>,
                           ty: MirType|
         -> Result<(), String> {
            let key = local.or(temp);
            let Some(key) = key else {
                return Ok(());
            };
            if slots.contains_key(&key) {
                return Ok(());
            }
            if let SlotKey::Local(local) = key
                && tensors.contains_key(&local)
            {
                return Ok(());
            }
            if matches!(
                request.types.get(ty.semantic_id()),
                SemanticType::Tensor(..) | SemanticType::Matrix(..) | SemanticType::Sparse(..)
            ) {
                // Synthetic tensor-valued storage (lane iteration sources) has
                // no scalar carrier; bodies never read it as a value.
                return Ok(());
            }
            // A slot with no scalar carrier (a bounded array or other aggregate
            // the device form left behind, such as a dead shift-offset literal)
            // gets no variable. A body that reads or writes it declines at
            // that access ("undeclared slot"); a body that never touches it
            // lowers.
            let Ok(mut carrier) = carrier_of(request.types, ty) else {
                return Ok(());
            };
            if let SlotKey::Temp(temp) = key
                && let Some(scale) = wide_temps.get(&temp)
            {
                carrier = Carrier::Wide(*scale);
            }
            let variable = builder.declare_var(carrier.clif_type());
            slots.insert(key, (variable, carrier));
            Ok(())
        };
        for param in &function.params {
            declare(
                &mut builder,
                Some(SlotKey::Local(param.local)),
                None,
                param.ty,
            )?;
        }
        for local in &function.locals {
            declare(&mut builder, Some(SlotKey::Local(local.id)), None, local.ty)?;
        }
        for temp in &function.temps {
            declare(&mut builder, None, Some(SlotKey::Temp(temp.id)), temp.ty)?;
        }
        let row_stripes = stripe::row_stripes(
            function,
            request.params.as_slice(),
            &bulk_targets.values().map(|b| b.binding).collect(),
        );
        Ok(Self {
            builder,
            pointer,
            types: request.types,
            interner: request.interner,
            bindings: &request.bindings,
            params: request.params.as_slice(),
            recoverable: request.recoverable.as_slice(),
            checked: radix_mir::checked_sites(function, request.types)
                .into_iter()
                .zip(request.checked_slots.iter().copied())
                .map(|(site, slot)| ((site.block, site.statement), slot))
                .collect(),
            checked_exits: Vec::new(),
            current_statement: (0, 0),
            function,
            blocks: FxHashMap::default(),
            slots,
            tensors,
            tensor_aliases: FxHashMap::default(),
            tensor_values: FxHashMap::default(),
            aggregates: FxHashMap::default(),
            arg_coordinates: FxHashMap::default(),
            genus_params: FxHashMap::default(),
            text_values: FxHashMap::default(),
            struct_fields: &request.validated.validation().struct_fields,
            present_reads: FxHashMap::default(),
            statement_values: FxHashMap::default(),
            reads_own_writes: matches!(entry_kind, EntryKind::Chunk)
                && !request
                    .params
                    .iter()
                    .any(|seed| matches!(seed, ParamSeed::Lane { .. })),
            row_stripes,
            term_refs,
            libm,
            grouped,
            grouped_state,
            bulk_targets,
            output,
            missing_descriptor: false,
            faults_possible: false,
            gather_sites: Vec::new(),
            lane,
            fault_detail,
            entry,
            entry_abi,
            loop_head,
            lane_next,
            done_ok,
            recoverable_exit,
            fatal_bounds,
            fatal_arithmetic,
            fatal_gather_bounds,
        })
    }

    /// Emit the whole executor: entry, per-lane loop, body, exits.
    fn emit(&mut self) -> Result<(), String> {
        match self.entry_abi {
            EntryAbi::Chunk { lane_end, .. } => {
                self.emit_entry()?;
                self.create_body_blocks();
                self.emit_loop_head(lane_end);
                self.emit_body_blocks()?;
                self.emit_lane_next();
                self.emit_exits();
            }
            EntryAbi::Internal { .. } => {
                self.emit_internal_entry();
                self.emit_body_blocks()?;
                // Guards in a helper write the fault-status words the caller
                // relays; the lane word stays zero (no lane identity here).
                self.emit_exits();
            }
        }
        if self.missing_descriptor {
            return Err("kernel entry has no descriptor argument".to_owned());
        }
        Ok(())
    }

    /// Entry block: read parameters, decode scalar bindings once per chunk.
    fn emit_entry(&mut self) -> Result<(), String> {
        let entry = self.entry;
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);
        let params: Vec<_> = self.builder.block_params(entry).to_vec();
        // Scalar parameters are launch-invariant: decode once per chunk.
        let scalar_seeds: Vec<(MirLocalId, usize)> = self
            .params
            .iter()
            .filter_map(|seed| match *seed {
                ParamSeed::Scalar { local, binding } => Some((local, binding)),
                _ => None,
            })
            .collect();
        for (local, binding) in scalar_seeds {
            let value = self.load_scalar_binding(binding);
            let Some((variable, slot_carrier)) = self.slots.get(&SlotKey::Local(local)).copied()
            else {
                continue;
            };
            let carrier = match &self.bindings[binding] {
                BindingFact::Scalar { codec } => cell_carrier(*codec),
                _ => continue,
            };
            let value = self.coerce(value, carrier, slot_carrier)?;
            self.builder.def_var(variable, value);
        }
        let genus_seeds: Vec<(MirLocalId, usize)> = self
            .params
            .iter()
            .filter_map(|seed| match *seed {
                ParamSeed::Class { local, binding } => Some((local, binding)),
                _ => None,
            })
            .collect();
        for (local, binding) in genus_seeds {
            let BindingFact::Class { fields } = &self.bindings[binding] else {
                return Err("genus parameter binding is not a genus".to_owned());
            };
            let fields = fields.clone();
            let base = self.binding_read_ptr(binding);
            let mut values = Vec::with_capacity(fields.len());
            for field in fields {
                let address = self.builder.ins().iadd_imm_u(base, i64::from(field.offset));
                let value = self.load_cell(field.codec, address);
                values.push((field.name, (value, cell_carrier(field.codec))));
            }
            self.genus_params.insert(local, values);
        }
        let lane_start = params[0];
        let lane = self.builder.ins().uextend(types::I64, lane_start);
        self.builder.def_var(self.lane, lane);
        // The exits read the fault-detail word on every path, including
        // bodies that never throw; define it once here.
        let no_fault = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.fault_detail, no_fault);
        let no_state = self.builder.ins().iconst(self.pointer, 0);
        self.builder.def_var(self.grouped_state, no_state);
        self.builder.ins().jump(self.loop_head, &[]);
        Ok(())
    }

    /// Internal entry: parameters become block parameters of the carrier
    /// signature, followed by the fault-status out-parameter.
    fn emit_internal_entry(&mut self) {
        let entry = self.entry;
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);
        let params: Vec<_> = self.builder.block_params(entry).to_vec();
        let mut next = 0usize;
        for param in &self.function.params {
            let Some((variable, carrier)) = self.slots.get(&SlotKey::Local(param.local)).copied()
            else {
                continue;
            };
            let _ = carrier;
            let value = params[next];
            next += 1;
            self.builder.def_var(variable, value);
        }
        let no_fault = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.fault_detail, no_fault);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.lane, zero);
        let body_entry = self.create_body_blocks();
        self.builder.ins().jump(body_entry, &[]);
    }

    /// Create the body blocks and return the entry block; shared by entries.
    fn create_body_blocks(&mut self) -> Block {
        for block in &self.function.blocks {
            let clif_block = self.builder.create_block();
            self.blocks.insert(block.id, clif_block);
        }
        self.blocks[&MirBlockId(0)]
    }

    /// Emit all MIR body blocks in order; the caller has already created them and the loop head.
    fn emit_body_blocks(&mut self) -> Result<(), String> {
        for (block_index, block) in self.function.blocks.iter().enumerate() {
            self.builder.switch_to_block(self.blocks[&block.id]);
            self.statement_values.clear();
            for (statement_index, statement) in block.statements.iter().enumerate() {
                self.current_statement = (block_index, statement_index);
                self.lower_statement(&statement.kind)?;
            }
            self.lower_terminator(&block.terminator.kind)?;
        }
        Ok(())
    }

    /// Per-lane loop head: stop past the interval end, otherwise seed the
    /// builtin lane parameters and enter the body's first block.
    fn emit_loop_head(&mut self, lane_end: Value) {
        self.builder.switch_to_block(self.loop_head);
        // Seeding happens per iteration before the body runs.
        for seed in self.params {
            match *seed {
                ParamSeed::Lane { local } => {
                    let lane = self.builder.use_var(self.lane);
                    self.def_local(local, lane, Carrier::Int);
                }
                ParamSeed::LaneZero { local } => {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    self.def_local(local, zero, Carrier::Int);
                }
                ParamSeed::Scalar { .. } | ParamSeed::Class { .. } | ParamSeed::Tensor { .. } => {}
            }
        }
        let lane = self.builder.use_var(self.lane);
        let lane_end = self.builder.ins().uextend(types::I64, lane_end);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, lane, lane_end);
        let body_entry = self.blocks[&MirBlockId(0)];
        self.builder
            .ins()
            .brif(more, body_entry, &[], self.done_ok, &[]);
    }

    fn emit_lane_next(&mut self) {
        self.builder.switch_to_block(self.lane_next);
        let lane = self.builder.use_var(self.lane);
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(lane, one);
        self.builder.def_var(self.lane, next);
        self.builder.ins().jump(self.loop_head, &[]);
    }

    /// Release a live grouped-reduction state (null is ignored) before an exit.
    fn release_grouped_state(&mut self) {
        if let Some(grouped) = self.grouped {
            let state = self.builder.use_var(self.grouped_state);
            self.builder.ins().call(grouped.free, &[state]);
            let null = self.builder.ins().iconst(self.pointer, 0);
            self.builder.def_var(self.grouped_state, null);
        }
    }

    /// Store the status record for each exit and return.
    fn emit_exits(&mut self) {
        for (exit, slot) in std::mem::take(&mut self.checked_exits) {
            self.builder.switch_to_block(exit);
            let slot = self.builder.ins().iconst(types::I64, i64::from(slot));
            self.builder.def_var(self.fault_detail, slot);
            self.builder.ins().jump(self.recoverable_exit, &[]);
            self.builder.seal_block(exit);
        }
        self.builder.switch_to_block(self.done_ok);
        self.release_grouped_state();
        let kind = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(abi::STATUS_OK));
        let lane = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(abi::LANE_NONE));
        let zero = self.builder.ins().iconst(types::I32, 0);
        self.store_status(kind, lane, zero);
        self.emit_exit_return();

        self.builder.switch_to_block(self.recoverable_exit);
        self.release_grouped_state();
        let kind = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(abi::STATUS_RECOVERABLE));
        let lane = self.builder.use_var(self.lane);
        let lane32 = self.builder.ins().ireduce(types::I32, lane);
        let slot = self.builder.use_var(self.fault_detail);
        let slot32 = self.builder.ins().ireduce(types::I32, slot);
        self.store_status(kind, lane32, slot32);
        self.emit_exit_return();

        for (block, reason) in [
            (self.fatal_bounds, abi::FATAL_BOUNDS),
            (self.fatal_arithmetic, abi::FATAL_ARITHMETIC),
            (self.fatal_gather_bounds, abi::FATAL_GATHER_BOUNDS),
        ] {
            self.builder.switch_to_block(block);
            self.release_grouped_state();
            let kind = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(abi::STATUS_FATAL));
            let lane = self.builder.use_var(self.lane);
            let lane32 = self.builder.ins().ireduce(types::I32, lane);
            let reason = self.builder.ins().iconst(types::I32, i64::from(reason));
            self.store_status(kind, lane32, reason);
            self.emit_exit_return();
        }
    }

    /// Return from an exit block. A chunk entry returns nothing; an internal
    /// helper's signature still declares its value, so a faulting path returns
    /// a zero of that type as the poison value (the caller reads the status
    /// words before it uses the result).
    fn emit_exit_return(&mut self) {
        let returns = self.builder.func.signature.returns.clone();
        let mut poison = Vec::with_capacity(returns.len());
        for abi in &returns {
            let value = if abi.value_type == types::F64 {
                self.builder.ins().f64const(0.0)
            } else if abi.value_type == types::F32 {
                self.builder.ins().f32const(0.0)
            } else {
                self.builder.ins().iconst(abi.value_type, 0)
            };
            poison.push(value);
        }
        self.builder.ins().return_(&poison);
    }

    /// Write the three little-endian status words.
    fn store_status(&mut self, kind: Value, lane: Value, detail: Value) {
        let status = self.status_ptr();
        let flags = MemFlagsData::new();
        self.builder.ins().store(flags, kind, status, 0);
        self.builder.ins().store(flags, lane, status, 4);
        self.builder.ins().store(flags, detail, status, 8);
    }

    fn lower_statement(&mut self, statement: &MirStatementKind) -> Result<(), String> {
        match statement {
            MirStatementKind::Assign { place, value } => self.lower_assign(place, value),
            MirStatementKind::Call { .. } => Err("kernel body call statement".to_owned()),
            MirStatementKind::RuntimeCall { destination, call } => {
                self.lower_runtime_call(destination.as_ref(), call)
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => self.lower_aggregate(destination, aggregate),
        }
    }

    fn store_arg_coordinates(
        &mut self,
        place: &MirPlace,
        values: Vec<Value>,
    ) -> Result<(), String> {
        let key = Self::slot_key(place);
        let variables = self.arg_coordinates.entry(key).or_insert_with(|| {
            values
                .iter()
                .map(|_| self.builder.declare_var(types::I64))
                .collect()
        });
        if variables.len() != values.len() {
            return Err("kernel arg coordinate tuple rank mismatch".to_owned());
        }
        for (&variable, value) in variables.iter().zip(values) {
            self.builder.def_var(variable, value);
        }
        Ok(())
    }

    fn lower_assign(&mut self, place: &MirPlace, value: &MirValue) -> Result<(), String> {
        if place.projections.is_empty()
            && let MirValueKind::Operand(operand) = &value.kind
        {
            if let Some(aggregate) = self.aggregate_operand(operand) {
                let aggregate = aggregate.clone();
                self.aggregates.insert(Self::slot_key(place), aggregate);
                return Ok(());
            }
            // A rank-r arg reduction's coordinate tuple is carried as its r component
            // values; an assignment naming another slot forwards them.
            if let Some(coordinates) =
                operand_slot(operand).and_then(|source| self.arg_coordinates.get(&source).cloned())
            {
                let values = coordinates
                    .into_iter()
                    .map(|var| self.builder.use_var(var))
                    .collect();
                self.store_arg_coordinates(place, values)?;
                return Ok(());
            }
            if let Some(symbol) = self.text_operand(operand) {
                if self
                    .text_values
                    .insert(Self::slot_key(place), symbol)
                    .is_some_and(|previous| previous != symbol)
                {
                    return Err("kernel text slot has multiple values".to_owned());
                }
                return Ok(());
            }
        }
        if place.projections.is_empty()
            && matches!(
                self.types.get(value.ty.semantic_id()),
                SemanticType::Tensor(..)
            )
            && let MirValueKind::Unary {
                op: MirUnOp::Exp,
                operand,
            } = &value.kind
        {
            return self.lower_tensor_exp(place, operand);
        }
        if place.projections.is_empty()
            && let MirValueKind::Operand(operand) = &value.kind
            && self.tensor_operand(operand).is_some()
            && (self.tensor_value_operand(operand)
                || matches!(place.base, MirPlaceBase::Local(local) if self.tensors.contains_key(&local)))
        {
            return self.assign_tensor(place, operand);
        }
        // A bulk operation already wrote its proven sink's storage;
        // forwarding its result temp moves nothing.
        if place.projections.is_empty()
            && let MirValueKind::Operand(operand) = &value.kind
            && operand_temp(operand).is_some_and(|temp| self.bulk_targets.contains_key(&temp))
        {
            return Ok(());
        }
        // A product carries scale sixteen until a d64 store; collapsing it to
        // scale eight is exact only at that store boundary. A temp that feeds
        // more d64 arithmetic holds the exact intermediate; any other slot a
        // product or quotient would land in is refused by name.
        if let MirValueKind::Binary {
            op: op @ (MirBinOp::Mul | MirBinOp::Div),
            lhs,
            rhs,
        } = &value.kind
            && is_d64(self.types, value.ty)
            && place.projections.is_empty()
            && self.wide_scale(&MirOperand::Place(place.clone())).is_some()
        {
            let computed = self.wide_mul_div(*op, lhs, rhs)?;
            return self.store_slot(place, computed.0, computed.1);
        }
        if let MirValueKind::Binary { op, .. } = &value.kind
            && is_d64(self.types, value.ty)
            && matches!(op, MirBinOp::Mul | MirBinOp::Div)
            && !(place.projections.len() == 1 && self.tensor_binding_of(place).is_some())
        {
            return Err("d64 intermediate scale retention".to_owned());
        }
        // Tensor rebind: a bare tensor local naming another tensor binding is
        // an alias, not data movement; nothing executes.
        if place.projections.is_empty()
            && let MirPlaceBase::Local(destination) = place.base
            && self.local_is_tensor(destination)
        {
            // A tensor parameter is a launch binding, not a name: assigning to it moves data
            // into the buffer the host reads back (`out ⇇ a`), which an alias would drop.
            if self.tensors.contains_key(&destination) {
                return Err("kernel tensor assignment to a parameter".to_owned());
            }
            let MirValueKind::Operand(MirOperand::Place(source)) = &value.kind else {
                return Err("kernel tensor rebind source".to_owned());
            };
            let MirPlaceBase::Local(source_local) = source.base else {
                return Err("kernel tensor rebind base".to_owned());
            };
            if !source.projections.is_empty()
                || !self.local_is_tensor(source_local)
                || self.tensor_binding_of(source).is_none()
            {
                return Err("kernel tensor rebind source".to_owned());
            }
            let resolved = self
                .tensor_aliases
                .get(&source_local)
                .copied()
                .unwrap_or(source_local);
            if let Some(previous) = self.tensor_aliases.insert(destination, resolved)
                && previous != resolved
            {
                return Err("kernel tensor rebind to another binding".to_owned());
            }
            return Ok(());
        }
        // Tensor store: base local is a tensor parameter with one flat index.
        if place.projections.len() == 1
            && let Some(binding) = self.tensor_binding_of(place)
        {
            let owned = owned_binding(binding);
            // Only indexed tensor writes have a writable scratch binding. Packed vector
            // parameters are read-only inputs; admitting VectorLane here would write through
            // their null scratch pointer instead of a private output buffer.
            let operand = place.projections[0]
                .index_operand()
                .ok_or("kernel tensor projection")?
                .clone();
            let index = self.eval_int_operand(&operand)?;
            let cell = cell_carrier(owned.codec);
            let computed = self.lower_value_as(value, cell)?;
            self.store_tensor_cell(&owned, index, computed);
            return Ok(());
        }
        if !place.projections.is_empty() {
            return Err("kernel body place projection".to_owned());
        }
        let key = Self::slot_key(place);
        let (_, slot_carrier) = self
            .slots
            .get(&key)
            .copied()
            .ok_or("assignment to undeclared slot")?;
        let computed = self.lower_value_as(value, slot_carrier)?;
        self.store_slot(place, computed, slot_carrier)
    }

    fn lower_value(&mut self, value: &MirValue) -> Result<Scalar, String> {
        match &value.kind {
            MirValueKind::Operand(operand) => self.eval_operand(operand),
            MirValueKind::TensorExtent { tensor, axis } => self.eval_tensor_extent(tensor, *axis),
            MirValueKind::Unary { op, operand } => self.lower_unary(*op, operand, value.ty),
            MirValueKind::Binary { op, lhs, rhs } => self.lower_binary(*op, lhs, rhs, value.ty),
            MirValueKind::Option(radix_mir::MirOptionOp::Unwrap {
                value,
                mode: radix_mir::MirOptionUnwrapMode::Assume,
            }) => self
                .present_reads
                .get(&operand_slot(value).ok_or("kernel option operand")?)
                .copied()
                .ok_or_else(|| "kernel option without proven tensor read".to_owned()),
            MirValueKind::Closure(_) | MirValueKind::Option(_) => {
                Err("kernel body closure or optional value".to_owned())
            }
        }
    }

    fn lower_unary(
        &mut self,
        op: MirUnOp,
        operand: &MirOperand,
        ty: MirType,
    ) -> Result<Scalar, String> {
        let (value, carrier) = self.eval_operand(operand)?;
        match (op, carrier) {
            (MirUnOp::Neg, Carrier::Int) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                Ok((self.builder.ins().isub(zero, value), Carrier::Int))
            }
            (MirUnOp::Neg, Carrier::Wide(scale)) => {
                Ok((self.builder.ins().ineg(value), Carrier::Wide(scale)))
            }
            (MirUnOp::Neg, Carrier::Float | Carrier::F32) => {
                if carrier == Carrier::F32 && rounds_f32(self.types, ty) {
                    return Ok((self.builder.ins().fneg(value), Carrier::F32));
                }
                let wide = self.widen_to_f64(value, carrier)?;
                let negated = self.builder.ins().fneg(wide);
                Ok(self.round_result(negated, ty))
            }
            (MirUnOp::Not, Carrier::Bool) => {
                let one = self.builder.ins().iconst(types::I8, 1);
                Ok((self.builder.ins().bxor(value, one), Carrier::Bool))
            }
            (MirUnOp::BitNot, Carrier::Int) => {
                // Number-domain complement: -x - 1.
                let minus_one = self.builder.ins().iconst(types::I64, -1);
                Ok((self.builder.ins().isub(minus_one, value), Carrier::Int))
            }
            (MirUnOp::Sqrt, Carrier::Float | Carrier::F32) => {
                // The runner refuses a negative or NaN operand (`v >= 0.0`
                // fails); the native chunk reports the same refusal as fatal
                // arithmetic instead of returning NaN.
                let narrow = carrier == Carrier::F32 && rounds_f32(self.types, ty);
                let operand = if narrow {
                    value
                } else {
                    self.widen_to_f64(value, carrier)?
                };
                let zero = if narrow {
                    self.builder.ins().f32const(0.0)
                } else {
                    self.builder.ins().f64const(0.0)
                };
                let refused = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::UnorderedOrLessThan, operand, zero);
                self.branch_if(refused, self.fatal_arithmetic);
                let root = self.builder.ins().sqrt(operand);
                if narrow {
                    Ok((root, Carrier::F32))
                } else {
                    Ok(self.round_result(root, ty))
                }
            }
            (MirUnOp::Exp | MirUnOp::Log, Carrier::Float | Carrier::F32) => {
                // Domain: `ln` needs a positive operand. Both refuse a
                // non-finite result, like the runner's `result.is_finite()`.
                let value = self.widen_to_f64(value, carrier)?;
                if op == MirUnOp::Log {
                    let zero = self.builder.ins().f64const(0.0);
                    let refused =
                        self.builder
                            .ins()
                            .fcmp(FloatCC::UnorderedOrLessThanOrEqual, value, zero);
                    self.branch_if(refused, self.fatal_arithmetic);
                }
                let function = if op == MirUnOp::Exp {
                    self.libm.exp
                } else {
                    self.libm.ln
                };
                let computed = self.libm_unary(function, value);
                let magnitude = self.builder.ins().fabs(computed);
                let infinity = self.builder.ins().f64const(f64::INFINITY);
                let non_finite = self.builder.ins().fcmp(
                    FloatCC::UnorderedOrGreaterThanOrEqual,
                    magnitude,
                    infinity,
                );
                self.branch_if(non_finite, self.fatal_arithmetic);
                Ok(self.round_result(computed, ty))
            }
            _ => Err(format!("kernel body unary operation {op:?} on {carrier:?}")),
        }
    }

    /// Whether an operand is already a stored scale-eight d64 carrier. Untyped
    /// constants and value-ids need the runner's decimal normalization step;
    /// decline those shapes rather than treating whole-number carriers as d64.
    fn operand_is_d64(&self, operand: &MirOperand) -> Result<bool, String> {
        let ty = match operand {
            MirOperand::Temp(temp) => self.function.temp_ty(*temp).ok_or("kernel d64 temp type")?,
            MirOperand::Place(place) => {
                let base = self.place_type(place)?;
                if place.projections.is_empty() {
                    return Ok(is_d64(self.types, base));
                }
                if place.projections.len() != 1
                    || !matches!(
                        place.projections[0],
                        radix_mir::MirProjection::Index(_)
                            | radix_mir::MirProjection::ProvenIndex(_)
                    )
                {
                    return Ok(false);
                }
                let SemanticType::Tensor(element, _) = self.types.get(base.semantic_id()) else {
                    return Ok(false);
                };
                return Ok(is_d64(self.types, MirType::semantic(*element)));
            }
            MirOperand::Value(_) | MirOperand::Constant(_) => return Ok(false),
        };
        Ok(is_d64(self.types, ty))
    }

    fn lower_binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        ty: MirType,
    ) -> Result<Scalar, String> {
        // Operand-origin policy does not change the kernel's arithmetic instructions.
        let op = op.without_word_route();
        if self.wide_scale(lhs).is_some() || self.wide_scale(rhs).is_some() {
            return self.wide_binary(op, lhs, rhs);
        }
        if let Some(compared) = self.d64_literal_compare(op, lhs, rhs)? {
            return Ok(compared);
        }
        if is_d64(self.types, ty) && matches!(op, MirBinOp::Mul | MirBinOp::Div) {
            // A stored result: the product or quotient rounds half-even at the store.
            let a = self.d64_mantissa(lhs, true)?;
            let b = self.d64_mantissa(rhs, true)?;
            let (Some(a), Some(b)) = (a, b) else {
                return Err("d64 operand scale normalization".to_owned());
            };
            return self.decimal_mul_div(op, a, b);
        }
        let (a, a_carrier) = self.eval_operand(lhs)?;
        let (b, b_carrier) = self.eval_operand(rhs)?;
        match (a_carrier, b_carrier) {
            (Carrier::Int, Carrier::Int) => self.int_binary(op, a, b, lhs, rhs, ty),
            (x, y) if x.is_float() && y.is_float() => {
                self.float_binary(op, (lhs, a, a_carrier), (rhs, b, b_carrier), ty)
            }
            (Carrier::Bool, Carrier::Bool) => self.bool_binary(op, a, b),
            (Carrier::Int, f) | (f, Carrier::Int) if f.is_float() => {
                self.int_float_compare(op, a, a_carrier, b, b_carrier)
            }
            _ => Err(format!(
                "kernel body mixed operands {op:?} {a_carrier:?} {b_carrier:?}"
            )),
        }
    }

    /// Multiply an intermediate by a power of ten, 10^k with k at most 19 (a 64-bit word). The
    /// carrier overflow is the arithmetic fault.
    fn rescale_wide(&mut self, wide: Value, from: u8, to: u8) -> Result<Value, String> {
        if to == from {
            return Ok(wide);
        }
        let digits = u32::from(to - from);
        let Some(factor) = 10_u64.checked_pow(digits) else {
            return Err("d64 intermediate scale beyond 64 bits".to_owned());
        };
        let factor = self
            .builder
            .ins()
            .iconst(types::I64, i64::from_ne_bytes(factor.to_ne_bytes()));
        let positive = self.builder.ins().iconst(types::I8, 0);
        Ok(self.wide_times_word(wide, factor, positive))
    }

    /// An exact intermediate times a 64-bit magnitude (`negative` flips the sign): the product
    /// of the magnitudes in 128-bit limbs, and the arithmetic fault if it leaves the carrier.
    fn wide_times_word(&mut self, wide: Value, magnitude: Value, negative: Value) -> Value {
        let (low, high) = self.builder.ins().isplit(wide);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let wide_negative = self.builder.ins().icmp(IntCC::SignedLessThan, high, zero);
        let (high, low) = self.unsigned_magnitude_128(high, low);
        let low_product = self.builder.ins().imul(low, magnitude);
        let low_carry = self.builder.ins().umulhi(low, magnitude);
        let high_product = self.builder.ins().imul(high, magnitude);
        let high_carry = self.builder.ins().umulhi(high, magnitude);
        let (middle, middle_carry) = self.builder.ins().uadd_overflow(low_carry, high_product);
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let middle_carry = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, middle_carry, zero8);
        let top = self.builder.ins().icmp(IntCC::NotEqual, high_carry, zero);
        let sign_bit = self.builder.ins().icmp(IntCC::SignedLessThan, middle, zero);
        let overflow = self.builder.ins().bor(middle_carry, top);
        let overflow = self.builder.ins().bor(overflow, sign_bit);
        self.branch_if(overflow, self.fatal_arithmetic);
        let magnitude_product = self.builder.ins().iconcat(low_product, middle);
        let negated = self.builder.ins().ineg(magnitude_product);
        let result_negative = self.builder.ins().bxor(wide_negative, negative);
        self.builder
            .ins()
            .select(result_negative, negated, magnitude_product)
    }

    /// Round an exact intermediate half-even to the stored scale-eight carrier; a value
    /// outside the carrier is the arithmetic fault.
    fn round_wide_to_stored(&mut self, wide: Value, scale: u8) -> Result<Value, String> {
        let Some(denominator) = 10_u64
            .checked_pow(u32::from(scale.saturating_sub(8)))
            .and_then(|denominator| i64::try_from(denominator).ok())
        else {
            return Err("d64 intermediate scale beyond a 64-bit store divisor".to_owned());
        };
        let (low, high) = self.builder.ins().isplit(wide);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, high, zero);
        let denominator = self.builder.ins().iconst(types::I64, denominator);
        Ok(self.store_wide_words(high, low, denominator, negative))
    }

    /// The scale-eight mantissa of a d64 arithmetic operand: a stored d64, or a literal MIR has
    /// already joined to the d64 carrier (its integer is the mantissa). A comparison literal is
    /// not joined: it reads as a number and scales here. `None` for anything else.
    fn d64_mantissa(
        &mut self,
        operand: &MirOperand,
        joined: bool,
    ) -> Result<Option<Value>, String> {
        if let MirOperand::Constant(constant) = operand {
            let mantissa = match constant {
                MirConstant::Int(value) if joined => Some(*value),
                MirConstant::UInt(value) if joined => i64::try_from(*value).ok(),
                _ if joined => None,
                _ => scaled_d64_literal(operand),
            };
            return Ok(mantissa.map(|mantissa| self.builder.ins().iconst(types::I64, mantissa)));
        }
        if !self.operand_is_d64(operand)? {
            return Ok(None);
        }
        let (value, carrier) = self.eval_operand(operand)?;
        Ok((carrier == Carrier::Int).then_some(value))
    }

    /// The scale of the d64 intermediate an operand reads, `None` for any other operand.
    fn wide_scale(&self, operand: &MirOperand) -> Option<u8> {
        let key = match operand {
            MirOperand::Temp(temp) => SlotKey::Temp(*temp),
            MirOperand::Place(place) if place.projections.is_empty() => Self::slot_key(place),
            _ => return None,
        };
        match self.slots.get(&key) {
            Some((_, Carrier::Wide(scale))) => Some(*scale),
            _ => None,
        }
    }

    /// An operand of wide arithmetic as an exact intermediate, with its scale.
    fn wide_operand(&mut self, operand: &MirOperand, joined: bool) -> Result<(Value, u8), String> {
        if let Some(scale) = self.wide_scale(operand) {
            return Ok((self.eval_operand(operand)?.0, scale));
        }
        let mantissa = self
            .d64_mantissa(operand, joined)?
            .ok_or("d64 operand scale normalization")?;
        Ok((self.builder.ins().sextend(types::I128, mantissa), 8))
    }

    /// `+`, `-`, `*` and comparisons over d64 intermediates. Sums are exact in 128 bits at the
    /// larger operand scale; a carrier overflow is the arithmetic fault, as at the host's store.
    fn wide_binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Result<Scalar, String> {
        if matches!(op, MirBinOp::Mul | MirBinOp::Div) {
            return self.wide_mul_div(op, lhs, rhs);
        }
        let joined = matches!(op, MirBinOp::Add | MirBinOp::Sub);
        let (a, a_scale) = self.wide_operand(lhs, joined)?;
        let (b, b_scale) = self.wide_operand(rhs, joined)?;
        let scale = a_scale.max(b_scale);
        let a = self.rescale_wide(a, a_scale, scale)?;
        let b = self.rescale_wide(b, b_scale, scale)?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zero = self.builder.ins().uextend(types::I128, zero);
        let cc = match op {
            MirBinOp::Add => {
                let sum = self.builder.ins().iadd(a, b);
                let left = self.builder.ins().bxor(a, sum);
                let right = self.builder.ins().bxor(b, sum);
                let both = self.builder.ins().band(left, right);
                let overflow = self.builder.ins().icmp(IntCC::SignedLessThan, both, zero);
                self.branch_if(overflow, self.fatal_arithmetic);
                return Ok((sum, Carrier::Wide(scale)));
            }
            MirBinOp::Sub => {
                let difference = self.builder.ins().isub(a, b);
                let operands = self.builder.ins().bxor(a, b);
                let result = self.builder.ins().bxor(a, difference);
                let both = self.builder.ins().band(operands, result);
                let overflow = self.builder.ins().icmp(IntCC::SignedLessThan, both, zero);
                self.branch_if(overflow, self.fatal_arithmetic);
                return Ok((difference, Carrier::Wide(scale)));
            }
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => return Err(format!("kernel d64 intermediate operation {op:?}")),
        };
        Ok((self.builder.ins().icmp(cc, a, b), Carrier::Bool))
    }

    /// A d64 product or quotient of stored values, kept exact for later arithmetic. A product
    /// of two stored values is the 128-bit mantissa at scale sixteen; an intermediate times a
    /// stored value adds eight to its scale. A quotient of stored values rounds half-even at
    /// scale eight, as the host divides, and enters at scale sixteen; a zero divisor or a
    /// quotient beyond 64 bits is the arithmetic fault. A quotient's operand that is itself an
    /// intermediate has a scale the host sets from its digits, so it is refused by name.
    fn wide_mul_div(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Result<Scalar, String> {
        let (wide_side, stored_side) = match (self.wide_scale(lhs), self.wide_scale(rhs)) {
            (None, None) => (None, None),
            (Some(_), Some(_)) => return Err("d64 product of two intermediates".to_owned()),
            (Some(scale), None) => (Some((lhs, scale)), Some(rhs)),
            (None, Some(scale)) => (Some((rhs, scale)), Some(lhs)),
        };
        if let (Some((wide, scale)), Some(stored)) = (wide_side, stored_side) {
            if op != MirBinOp::Mul {
                return Err("d64 quotient of an intermediate".to_owned());
            }
            let mantissa = self
                .d64_mantissa(stored, true)?
                .ok_or("d64 operand scale normalization")?;
            let (wide, _) = self.wide_operand(wide, true)?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThan, mantissa, zero);
            let negated = self.builder.ins().ineg(mantissa);
            let magnitude = self.builder.ins().select(negative, negated, mantissa);
            let product = self.wide_times_word(wide, magnitude, negative);
            return Ok((product, Carrier::Wide(scale + 8)));
        }
        let a = self
            .d64_mantissa(lhs, true)?
            .ok_or("d64 operand scale normalization")?;
        let b = self
            .d64_mantissa(rhs, true)?
            .ok_or("d64 operand scale normalization")?;
        match op {
            MirBinOp::Mul => {
                let a = self.builder.ins().sextend(types::I128, a);
                let b = self.builder.ins().sextend(types::I128, b);
                Ok((self.builder.ins().imul(a, b), Carrier::Wide(16)))
            }
            MirBinOp::Div => {
                let scale = self.builder.ins().iconst(types::I64, 100_000_000);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
                self.branch_if(is_zero, self.fatal_arithmetic);
                let low = self.builder.ins().imul(a, scale);
                let high = self.builder.ins().smulhi(a, scale);
                let a_negative = self.builder.ins().icmp(IntCC::SignedLessThan, a, zero);
                let b_negative = self.builder.ins().icmp(IntCC::SignedLessThan, b, zero);
                let negative = self.builder.ins().bxor(a_negative, b_negative);
                let negated_b = self.builder.ins().ineg(b);
                let denominator = self.builder.ins().select(b_negative, negated_b, b);
                let (magnitude_high, magnitude_low) = self.unsigned_magnitude_128(high, low);
                let (quotient_high, quotient_low, round_increment) =
                    self.rounded_quotient_words(magnitude_high, magnitude_low, denominator);
                let oversized = self
                    .builder
                    .ins()
                    .icmp(IntCC::NotEqual, quotient_high, zero);
                self.branch_if(oversized, self.fatal_arithmetic);
                let (rounded, carry) = self
                    .builder
                    .ins()
                    .uadd_overflow(quotient_low, round_increment);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let carried = self.builder.ins().icmp(IntCC::NotEqual, carry, zero8);
                self.branch_if(carried, self.fatal_arithmetic);
                let magnitude = self.builder.ins().uextend(types::I128, rounded);
                let negated = self.builder.ins().ineg(magnitude);
                let signed = self.builder.ins().select(negative, negated, magnitude);
                Ok((self.rescale_wide(signed, 8, 16)?, Carrier::Wide(16)))
            }
            _ => Err(format!("kernel d64 arithmetic operation {op:?}")),
        }
    }

    /// A comparison between a stored d64 and a numeric literal. MIR does not join a comparison
    /// literal to the d64 carrier, so the literal scales to the scale-eight mantissa here and
    /// the two compare as plain signed integers. `None` when this is not such a comparison.
    fn d64_literal_compare(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Result<Option<Scalar>, String> {
        let cc = match op {
            MirBinOp::Eq => IntCC::Equal,
            MirBinOp::NotEq => IntCC::NotEqual,
            MirBinOp::Lt => IntCC::SignedLessThan,
            MirBinOp::Gt => IntCC::SignedGreaterThan,
            MirBinOp::LtEq => IntCC::SignedLessThanOrEqual,
            MirBinOp::GtEq => IntCC::SignedGreaterThanOrEqual,
            _ => return Ok(None),
        };
        let (left, right) = match (scaled_d64_literal(lhs), scaled_d64_literal(rhs)) {
            (None, Some(scaled)) if self.operand_is_d64(lhs)? => {
                let (a, carrier) = self.eval_operand(lhs)?;
                if carrier != Carrier::Int {
                    return Ok(None);
                }
                (a, self.builder.ins().iconst(types::I64, scaled))
            }
            (Some(scaled), None) if self.operand_is_d64(rhs)? => {
                let (b, carrier) = self.eval_operand(rhs)?;
                if carrier != Carrier::Int {
                    return Ok(None);
                }
                (self.builder.ins().iconst(types::I64, scaled), b)
            }
            _ => return Ok(None),
        };
        Ok(Some((
            self.builder.ins().icmp(cc, left, right),
            Carrier::Bool,
        )))
    }

    /// d64 multiplication and division operate on scale-eight carriers. Form
    /// the exact signed 128-bit numerator as two i64 words, divide its unsigned
    /// magnitude by the scale/divisor, and round the quotient half-even. A
    /// quotient outside the stored i64 carrier is a fatal arithmetic fault.
    fn decimal_mul_div(&mut self, op: MirBinOp, a: Value, b: Value) -> Result<Scalar, String> {
        let scale = self.builder.ins().iconst(types::I64, 100_000_000);
        let (high, low, denominator, negative) = match op {
            MirBinOp::Mul => {
                let low = self.builder.ins().imul(a, b);
                let high = self.builder.ins().smulhi(a, b);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let a_negative = self.builder.ins().icmp(IntCC::SignedLessThan, a, zero);
                let b_negative = self.builder.ins().icmp(IntCC::SignedLessThan, b, zero);
                let negative = self.builder.ins().bxor(a_negative, b_negative);
                (high, low, scale, negative)
            }
            MirBinOp::Div => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
                self.branch_if(is_zero, self.fatal_arithmetic);
                let low = self.builder.ins().imul(a, scale);
                let high = self.builder.ins().smulhi(a, scale);
                let b_negative = self.builder.ins().icmp(IntCC::SignedLessThan, b, zero);
                let a_negative = self.builder.ins().icmp(IntCC::SignedLessThan, a, zero);
                let negative = self.builder.ins().bxor(a_negative, b_negative);
                let negated_b = self.builder.ins().ineg(b);
                let denominator = self.builder.ins().select(b_negative, negated_b, b);
                (high, low, denominator, negative)
            }
            _ => return Err(format!("kernel d64 arithmetic operation {op:?}")),
        };
        let result = self.store_wide_words(high, low, denominator, negative);
        Ok((result, Carrier::Int))
    }

    /// Round the signed 128-bit numerator `(high, low)` over `denominator` half-even and narrow
    /// it to the stored i64 carrier; a quotient outside the carrier is a fatal arithmetic fault.
    fn store_wide_words(
        &mut self,
        high: Value,
        low: Value,
        denominator: Value,
        negative: Value,
    ) -> Value {
        let (magnitude_high, magnitude_low) = self.unsigned_magnitude_128(high, low);
        let (quotient_high, quotient_low, round_increment) =
            self.rounded_quotient_words(magnitude_high, magnitude_low, denominator);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let high_overflow = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, quotient_high, zero);
        let (rounded_low, add_overflow) = self
            .builder
            .ins()
            .uadd_overflow(quotient_low, round_increment);
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let add_overflow = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, add_overflow, zero8);
        let overflow = self.builder.ins().bor(high_overflow, add_overflow);
        self.branch_if(overflow, self.fatal_arithmetic);

        // The signed range differs by one at the negative endpoint.
        let positive_limit = self.builder.ins().iconst(types::I64, i64::MAX);
        let negative_limit = self.builder.ins().iconst(types::I64, i64::MIN);
        let limit = self
            .builder
            .ins()
            .select(negative, negative_limit, positive_limit);
        let outside_range = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, rounded_low, limit);
        self.branch_if(outside_range, self.fatal_arithmetic);
        let negative_value = self.builder.ins().ineg(rounded_low);
        self.builder
            .ins()
            .select(negative, negative_value, rounded_low)
    }

    /// Divide an unsigned 128-bit magnitude by `denominator` and decide the half-even carry.
    /// Returns the quotient's nonzero-high flag, its low word, and the round increment (0 or 1).
    fn rounded_quotient_words(
        &mut self,
        magnitude_high: Value,
        magnitude_low: Value,
        denominator: Value,
    ) -> (Value, Value, Value) {
        let (quotient_high, quotient_low, remainder) =
            self.divide_unsigned_128_by_64(magnitude_high, magnitude_low, denominator);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let one = self.builder.ins().iconst(types::I64, 1);
        let low_bit = self.builder.ins().band(quotient_low, one);
        let is_odd = self.builder.ins().icmp(IntCC::NotEqual, low_bit, zero);
        let doubled_remainder = self.builder.ins().ishl_imm_u(remainder, 1);
        let greater_half =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, doubled_remainder, denominator);
        let equal_half = self
            .builder
            .ins()
            .icmp(IntCC::Equal, doubled_remainder, denominator);
        let tie_odd = self.builder.ins().band(equal_half, is_odd);
        let round = self.builder.ins().bor(greater_half, tie_odd);
        let round_increment = self.builder.ins().uextend(types::I64, round);
        (quotient_high, quotient_low, round_increment)
    }

    fn unsigned_magnitude_128(&mut self, high: Value, low: Value) -> (Value, Value) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, high, zero);
        let negated_low = self.builder.ins().ineg(low);
        let negated_high = self.builder.ins().ineg(high);
        let low_nonzero = self.builder.ins().icmp(IntCC::NotEqual, low, zero);
        let carry = self.builder.ins().uextend(types::I64, low_nonzero);
        let negated_high = self.builder.ins().isub(negated_high, carry);
        (
            self.builder.ins().select(negative, negated_high, high),
            self.builder.ins().select(negative, negated_low, low),
        )
    }

    /// Unsigned 128/64 division. Return the quotient words and remainder so
    /// the caller can apply the decimal half-even rule.
    fn divide_unsigned_128_by_64(
        &mut self,
        high: Value,
        low: Value,
        denominator: Value,
    ) -> (Value, Value, Value) {
        let quotient_high = self.builder.ins().udiv(high, denominator);
        let mut remainder = self.builder.ins().urem(high, denominator);
        let mut quotient_low = self.builder.ins().iconst(types::I64, 0);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let one = self.builder.ins().iconst(types::I64, 1);
        for bit in (0..64).rev() {
            let incoming = self.builder.ins().ushr_imm_u(low, bit);
            let incoming = self.builder.ins().band(incoming, one);
            let carry = self.builder.ins().ushr_imm_u(remainder, 63);
            let shifted = self.builder.ins().ishl_imm_u(remainder, 1);
            let shifted = self.builder.ins().bor(shifted, incoming);
            let carry = self.builder.ins().icmp(IntCC::NotEqual, carry, zero);
            let at_least =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, shifted, denominator);
            let subtract = self.builder.ins().bor(carry, at_least);
            let difference = self.builder.ins().isub(shifted, denominator);
            remainder = self.builder.ins().select(subtract, difference, shifted);
            let quotient_bit = self.builder.ins().uextend(types::I64, subtract);
            quotient_low = self.builder.ins().ishl_imm_u(quotient_low, 1);
            quotient_low = self.builder.ins().bor(quotient_low, quotient_bit);
        }
        // An overflow from high/denominator represents quotient bits above 64;
        // retain it as the high quotient for the caller's range check.
        let nonzero_quotient_high = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, quotient_high, zero);
        let quotient_high_flag = self
            .builder
            .ins()
            .uextend(types::I64, nonzero_quotient_high);
        (quotient_high_flag, quotient_low, remainder)
    }

    /// Exact integer arithmetic in i64; widths apply at typed stores. Static operand types
    /// retain the signed/unsigned distinction that the shared i64 carrier does not.
    fn int_binary(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        lhs: &MirOperand,
        rhs: &MirOperand,
        ty: MirType,
    ) -> Result<Scalar, String> {
        let compare = |this: &mut Self| this.integer_compare(op, a, b, lhs, rhs);
        Ok(match op {
            MirBinOp::Add => (self.builder.ins().iadd(a, b), Carrier::Int),
            MirBinOp::Sub => (self.builder.ins().isub(a, b), Carrier::Int),
            MirBinOp::Mul => (self.builder.ins().imul(a, b), Carrier::Int),
            MirBinOp::Div => (self.floor_division(a, b), Carrier::Int),
            MirBinOp::Mod => (self.floor_remainder(a, b), Carrier::Int),

            MirBinOp::BitAnd => (self.builder.ins().band(a, b), Carrier::Int),
            MirBinOp::BitOr => (self.builder.ins().bor(a, b), Carrier::Int),
            MirBinOp::BitXor => (self.builder.ins().bxor(a, b), Carrier::Int),
            MirBinOp::Shl | MirBinOp::Shr => {
                return Ok(self.int_shift(op, a, b, lhs, rhs, ty));
            }
            MirBinOp::Eq => (self.builder.ins().icmp(IntCC::Equal, a, b), Carrier::Bool),
            MirBinOp::NotEq => (
                self.builder.ins().icmp(IntCC::NotEqual, a, b),
                Carrier::Bool,
            ),
            MirBinOp::Lt | MirBinOp::Gt | MirBinOp::LtEq | MirBinOp::GtEq => compare(self)?,
            _ => return Err(format!("kernel body integer operation {op:?}")),
        })
    }

    /// Emit a mathematical integer ordering, including the mixed Int/UInt cases. When both
    /// operands have the same signedness one comparison instruction suffices; a negative signed
    /// value is always below an unsigned value, regardless of its raw i64 bit pattern.
    fn integer_compare(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Result<Scalar, String> {
        let a_unsigned = self.operand_is_unsigned(lhs);
        let b_unsigned = self.operand_is_unsigned(rhs);
        let (signed_cc, unsigned_cc) = match op {
            MirBinOp::Lt => (IntCC::SignedLessThan, IntCC::UnsignedLessThan),
            MirBinOp::Gt => (IntCC::SignedGreaterThan, IntCC::UnsignedGreaterThan),
            MirBinOp::LtEq => (IntCC::SignedLessThanOrEqual, IntCC::UnsignedLessThanOrEqual),
            MirBinOp::GtEq => (
                IntCC::SignedGreaterThanOrEqual,
                IntCC::UnsignedGreaterThanOrEqual,
            ),
            _ => return Err(format!("kernel integer comparison {op:?}")),
        };
        let value = if a_unsigned == b_unsigned {
            self.builder
                .ins()
                .icmp(if a_unsigned { unsigned_cc } else { signed_cc }, a, b)
        } else {
            let zero = self.builder.ins().iconst(types::I64, 0);
            if a_unsigned {
                // An unsigned left operand is greater than every negative signed right operand.
                let b_negative = self.builder.ins().icmp(IntCC::SignedLessThan, b, zero);
                let compared = self.builder.ins().icmp(unsigned_cc, a, b);
                let negative_result = matches!(op, MirBinOp::Gt | MirBinOp::GtEq);
                let negative_result = self
                    .builder
                    .ins()
                    .iconst(types::I8, i64::from(negative_result));
                self.builder
                    .ins()
                    .select(b_negative, negative_result, compared)
            } else {
                // A negative signed left operand is less than every unsigned right operand.
                let a_negative = self.builder.ins().icmp(IntCC::SignedLessThan, a, zero);
                let compared = self.builder.ins().icmp(unsigned_cc, a, b);
                let negative_result = matches!(op, MirBinOp::Lt | MirBinOp::LtEq);
                let negative_result = self
                    .builder
                    .ins()
                    .iconst(types::I8, i64::from(negative_result));
                self.builder
                    .ins()
                    .select(a_negative, negative_result, compared)
            }
        };
        Ok((value, Carrier::Bool))
    }

    /// Integer shifts have an unmasked, nonnegative count. Right shifts use the left operand's
    /// signedness; oversized signed shifts extend the sign and oversized unsigned shifts yield
    /// zero. Exact left shifts trap on a nonzero value shifted out of the [`i64::MIN`, `u64::MAX`]
    /// runner carrier, while wrapping<u64> shifts discard those high bits.
    fn int_shift(
        &mut self,
        op: MirBinOp,
        value: Value,
        count: Value,
        lhs: &MirOperand,
        rhs: &MirOperand,
        result_ty: MirType,
    ) -> Scalar {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let count_unsigned = self.operand_is_unsigned(rhs);
        if !count_unsigned {
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
            self.branch_if(negative, self.fatal_arithmetic);
        }
        let width = self.builder.ins().iconst(types::I64, 64);
        let in_width = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, count, width);
        let max_count = self.builder.ins().iconst(types::I64, 63);
        let safe_count = self.builder.ins().umin(count, max_count);
        let value_unsigned = self.operand_is_unsigned(lhs);
        let result_is_wrapping_u64 = self.is_wrapping_u64(result_ty);
        let shifted = if op == MirBinOp::Shl {
            let moved = self.builder.ins().ishl(value, safe_count);
            if !result_is_wrapping_u64 {
                let sign = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
                let arithmetic_back = self.builder.ins().sshr(moved, safe_count);
                let logical_back = self.builder.ins().ushr(moved, safe_count);
                let signed_back = self
                    .builder
                    .ins()
                    .select(sign, arithmetic_back, logical_back);
                let back = if value_unsigned {
                    logical_back
                } else {
                    signed_back
                };
                let not_reversible = self.builder.ins().icmp(IntCC::NotEqual, back, value);
                let lost_bits_in_range = self.builder.ins().band(in_width, not_reversible);
                let past_width =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, count, width);
                let nonzero = self.builder.ins().icmp(IntCC::NotEqual, value, zero);
                let nonzero_past_width = self.builder.ins().band(past_width, nonzero);
                let failed = self
                    .builder
                    .ins()
                    .bor(lost_bits_in_range, nonzero_past_width);
                let signed_overflow = if self.is_signed_i64(result_ty) && !value_unsigned {
                    let source_nonnegative =
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThanOrEqual, value, zero);
                    let result_negative =
                        self.builder.ins().icmp(IntCC::SignedLessThan, moved, zero);
                    self.builder.ins().band(source_nonnegative, result_negative)
                } else {
                    self.builder.ins().icmp(IntCC::NotEqual, value, value)
                };
                let failed = self.builder.ins().bor(failed, signed_overflow);
                self.branch_if(failed, self.fatal_arithmetic);
            }
            self.builder.ins().select(in_width, moved, zero)
        } else if value_unsigned {
            let right = self.builder.ins().ushr(value, safe_count);
            self.builder.ins().select(in_width, right, zero)
        } else {
            self.builder.ins().sshr(value, safe_count)
        };
        (shifted, Carrier::Int)
    }

    /// Whether the static operand type carries an unsigned integer representative. `UInt` literals
    /// carry this information directly; places, temps, and statement values use their declared
    /// MIR types (including tensor element types).
    fn operand_is_unsigned(&self, operand: &MirOperand) -> bool {
        if let MirOperand::Constant(MirConstant::UInt(_)) = operand {
            return true;
        }
        self.operand_type(operand)
            .is_some_and(|ty| type_is_unsigned(self.types, ty))
    }

    /// Static scalar type of an operand. A tensor projection resolves to its element type.
    fn operand_type(&self, operand: &MirOperand) -> Option<MirType> {
        match operand {
            MirOperand::Temp(temp) => self.function.temp_ty(*temp),
            MirOperand::Place(place) => {
                let ty = self.place_type(place).ok()?;
                if place.projections.is_empty() {
                    return Some(ty);
                }
                if place.projections.len() != 1
                    || !matches!(
                        place.projections[0],
                        radix_mir::MirProjection::Index(_)
                            | radix_mir::MirProjection::ProvenIndex(_)
                    )
                {
                    return None;
                }
                let SemanticType::Tensor(element, _) = self.types.get(ty.semantic_id()) else {
                    return None;
                };
                Some(MirType::semantic(*element))
            }
            MirOperand::Value(id) => self.function.blocks.iter().find_map(|block| {
                block
                    .statements
                    .iter()
                    .find_map(|statement| match &statement.kind {
                        MirStatementKind::Assign { value, .. } if value.id == *id => Some(value.ty),
                        _ => None,
                    })
            }),
            MirOperand::Constant(_) => None,
        }
    }

    fn is_wrapping_u64(&self, ty: MirType) -> bool {
        let mut id = ty.semantic_id();
        while let SemanticType::Alias(_, inner) = self.types.get(id) {
            id = *inner;
        }
        matches!(
            self.types.get(id),
            SemanticType::ModularWord(NumericWidth::U64)
        )
    }

    fn is_signed_i64(&self, ty: MirType) -> bool {
        let mut id = ty.semantic_id();
        while let SemanticType::Alias(_, inner) = self.types.get(id) {
            id = *inner;
        }
        matches!(
            self.types.get(id),
            SemanticType::Primitive(Primitive::Int)
                | SemanticType::SizedNumeric(Primitive::Int, NumericWidth::I64)
        )
    }

    /// Shared divisor guard: a zero divisor or the `i64::MIN / -1` overflow
    /// is a fatal arithmetic status, never a hardware trap.
    fn guarded_divisor(&mut self, a: Value, b: Value) -> Guarded {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.branch_if(is_zero, self.fatal_arithmetic);
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, b, minus_one);
        // EDGE: i64::MIN / -1 overflows even though both operands are exact.
        let min = self.builder.ins().iconst(types::I64, i64::MIN);
        let is_min = self.builder.ins().icmp(IntCC::Equal, a, min);
        let min_case = self.builder.ins().band(is_minus_one, is_min);
        self.branch_if(min_case, self.fatal_arithmetic);
        let one = self.builder.ins().iconst(types::I64, 1);
        let safe = self.builder.ins().select(is_minus_one, one, b);
        let quotient = self.builder.ins().sdiv(a, safe);
        let rest = self.builder.ins().srem(a, safe);
        let negated = self.builder.ins().ineg(a);
        Guarded {
            is_minus_one,
            negated,
            quotient,
            rest,
            safe,
        }
    }

    /// Floor division: quotient adjusted toward negative infinity when the
    /// truncated remainder is nonzero with differing signs.
    fn floor_division(&mut self, a: Value, b: Value) -> Value {
        let guard = self.guarded_divisor(a, b);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, guard.rest, zero);
        let signs = self.builder.ins().bxor(guard.rest, guard.safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let adjust = self.builder.ins().uextend(types::I64, adjust);
        let floored = self.builder.ins().isub(guard.quotient, adjust);
        self.builder
            .ins()
            .select(guard.is_minus_one, guard.negated, floored)
    }

    /// Divisor-sign remainder: the truncated remainder shifted onto the
    /// divisor's sign side.
    fn floor_remainder(&mut self, a: Value, b: Value) -> Value {
        let guard = self.guarded_divisor(a, b);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, guard.rest, zero);
        let signs = self.builder.ins().bxor(guard.rest, guard.safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let corrected = self.builder.ins().iadd(guard.rest, guard.safe);
        let floored = self.builder.ins().select(adjust, corrected, guard.rest);
        self.builder.ins().select(guard.is_minus_one, zero, floored)
    }

    /// On `condition`, branch to `target`; emission continues in a fresh block
    /// whose only predecessor is the current one.
    fn branch_if(&mut self, condition: Value, target: Block) {
        self.faults_possible = true;
        let continue_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(condition, target, &[], continue_block, &[]);
        self.builder.switch_to_block(continue_block);
        self.builder.seal_block(continue_block);
    }

    /// Float arithmetic and comparison.
    ///
    /// A narrow (`f32`) result is computed natively in binary32 from operands
    /// rounded to binary32 -- the interpreter's law (operands rounded, the
    /// operation in f64, the result rounded back), which the hardware f32
    /// operation reproduces exactly for `+ - * /`. Everything else is f64:
    /// a binary32 operand widens exactly, so comparisons and wide arithmetic
    /// see the same numbers the interpreter does. A comparison whose operands
    /// are both exactly representable in binary32 skips the widening.
    fn float_binary(
        &mut self,
        op: MirBinOp,
        lhs: (&MirOperand, Value, Carrier),
        rhs: (&MirOperand, Value, Carrier),
        ty: MirType,
    ) -> Result<Scalar, String> {
        let (lhs_operand, a, a_carrier) = lhs;
        let (rhs_operand, b, b_carrier) = rhs;
        if rounds_f32(self.types, ty)
            && matches!(
                op,
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div
            )
        {
            let a = self.as_f32(lhs_operand, a, a_carrier)?;
            let b = self.as_f32(rhs_operand, b, b_carrier)?;
            let computed = match op {
                MirBinOp::Add => self.builder.ins().fadd(a, b),
                MirBinOp::Sub => self.builder.ins().fsub(a, b),
                MirBinOp::Mul => self.builder.ins().fmul(a, b),
                _ => self.builder.ins().fdiv(a, b),
            };
            return Ok((computed, Carrier::F32));
        }
        let comparison = match op {
            MirBinOp::Eq => Some((FloatCC::Equal, IntCC::Equal)),
            MirBinOp::NotEq => Some((FloatCC::NotEqual, IntCC::NotEqual)),
            MirBinOp::Lt => Some((FloatCC::LessThan, IntCC::SignedLessThan)),
            MirBinOp::Gt => Some((FloatCC::GreaterThan, IntCC::SignedGreaterThan)),
            MirBinOp::LtEq => Some((FloatCC::LessThanOrEqual, IntCC::SignedLessThanOrEqual)),
            MirBinOp::GtEq => Some((FloatCC::GreaterThanOrEqual, IntCC::SignedGreaterThanOrEqual)),
            _ => None,
        };
        if let Some((cc, _)) = comparison {
            let narrow = (
                self.exact_f32(lhs_operand, a, a_carrier),
                self.exact_f32(rhs_operand, b, b_carrier),
            );
            if let (Some(a), Some(b)) = narrow {
                return Ok((self.builder.ins().fcmp(cc, a, b), Carrier::Bool));
            }
            let a = self.widen_to_f64(a, a_carrier)?;
            let b = self.widen_to_f64(b, b_carrier)?;
            return Ok((self.builder.ins().fcmp(cc, a, b), Carrier::Bool));
        }
        let narrow_mod = op == MirBinOp::Mod && rounds_f32(self.types, ty);
        let a = self.widen_to_f64(a, a_carrier)?;
        let b = self.widen_to_f64(b, b_carrier)?;
        let computed = match op {
            MirBinOp::Add => self.builder.ins().fadd(a, b),
            MirBinOp::Sub => self.builder.ins().fsub(a, b),
            MirBinOp::Mul => self.builder.ins().fmul(a, b),
            MirBinOp::Div => self.builder.ins().fdiv(a, b),
            MirBinOp::Mod => {
                // Operands round to binary32 first when the result is narrow;
                // the divisor-sign remainder itself stays in f64 (the
                // correction add is not a binary32 operation).
                let (a, b) = if narrow_mod {
                    (self.round_f32(a), self.round_f32(b))
                } else {
                    (a, b)
                };
                self.float_floor_rem(a, b)
            }
            _ => return Err(format!("kernel body float operation {op:?}")),
        };
        if narrow_mod {
            let narrow = self.builder.ins().fdemote(types::F32, computed);
            return Ok((narrow, Carrier::F32));
        }
        Ok((computed, Carrier::Float))
    }

    /// Emit a binary64 literal rounded to the native binary32 carrier.
    fn f32_literal(&mut self, literal: f64) -> Value {
        let wide = self.builder.ins().f64const(literal);
        self.builder.ins().fdemote(types::F32, wide)
    }

    /// An operand as binary32: a binary32 value as is, a wider one rounded the
    /// way the interpreter rounds an operand, a literal folded.
    fn as_f32(
        &mut self,
        operand: &MirOperand,
        value: Value,
        carrier: Carrier,
    ) -> Result<Value, String> {
        if let MirOperand::Constant(MirConstant::Float(literal)) = operand {
            return Ok(self.f32_literal(*literal));
        }
        self.coerce(value, carrier, Carrier::F32)
    }

    /// The operand as a binary32 value when that loses nothing: a binary32
    /// value, or a literal that survives the round trip.
    fn exact_f32(&mut self, operand: &MirOperand, value: Value, carrier: Carrier) -> Option<Value> {
        match (operand, carrier) {
            (_, Carrier::F32) => Some(value),
            (MirOperand::Constant(MirConstant::Float(literal)), _) if is_exact_f32(*literal) => {
                Some(self.f32_literal(*literal))
            }
            _ => None,
        }
    }

    /// One libm call on a single f64 argument.
    fn libm_unary(&mut self, function: cranelift_codegen::ir::FuncRef, value: Value) -> Value {
        let call = self.builder.ins().call(function, &[value]);
        self.builder.inst_results(call)[0]
    }

    /// Divisor-sign float remainder, the runner's `float_floor_rem`: libm
    /// `fmod`, then a zero takes the divisor's sign and a remainder on the
    /// other side of zero from the divisor shifts by the divisor once.
    fn float_floor_rem(&mut self, a: Value, b: Value) -> Value {
        let call = self.builder.ins().call(self.libm.fmod, &[a, b]);
        let rest = self.builder.inst_results(call)[0];
        let zero = self.builder.ins().f64const(0.0);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, rest, zero);
        let signed_zero = self.builder.ins().fcopysign(zero, b);
        let rest_negative = self.builder.ins().fcmp(FloatCC::LessThan, rest, zero);
        let divisor_negative = self.builder.ins().fcmp(FloatCC::LessThan, b, zero);
        let differ = self.builder.ins().bxor(rest_negative, divisor_negative);
        let shifted = self.builder.ins().fadd(rest, b);
        let adjusted = self.builder.ins().select(differ, shifted, rest);
        self.builder.ins().select(exact, signed_zero, adjusted)
    }

    fn bool_binary(&mut self, op: MirBinOp, a: Value, b: Value) -> Result<Scalar, String> {
        Ok(match op {
            // MIR `And`/`Or` are eager: both operands are already evaluated
            // (source short-circuit is CFG), so they are plain flag algebra.
            MirBinOp::And | MirBinOp::BitAnd => (self.builder.ins().band(a, b), Carrier::Bool),
            MirBinOp::Or | MirBinOp::BitOr => (self.builder.ins().bor(a, b), Carrier::Bool),
            MirBinOp::Eq => (self.builder.ins().icmp(IntCC::Equal, a, b), Carrier::Bool),
            MirBinOp::NotEq => (
                self.builder.ins().icmp(IntCC::NotEqual, a, b),
                Carrier::Bool,
            ),
            _ => return Err(format!("kernel body boolean operation {op:?}")),
        })
    }

    /// Cross-family comparison. i64 operands beyond 2^53 lose exactness in
    /// the f64 view; lane indices and i32 kernel values stay exact, which the
    /// admitted kernels guarantee. A wider exact tail can refuse by width if
    /// a corpus case ever needs it.
    fn int_float_compare(
        &mut self,
        op: MirBinOp,
        a: Value,
        a_carrier: Carrier,
        b: Value,
        b_carrier: Carrier,
    ) -> Result<Scalar, String> {
        let (int_value, float_value, float_carrier) = if a_carrier == Carrier::Int {
            (a, b, b_carrier)
        } else {
            (b, a, a_carrier)
        };
        let float_value = self.widen_to_f64(float_value, float_carrier)?;
        let as_float = self.builder.ins().fcvt_from_sint(types::F64, int_value);
        let cc = match op {
            MirBinOp::Eq => FloatCC::Equal,
            MirBinOp::NotEq => FloatCC::NotEqual,
            MirBinOp::Lt => FloatCC::LessThan,
            MirBinOp::Gt => FloatCC::GreaterThan,
            MirBinOp::LtEq => FloatCC::LessThanOrEqual,
            MirBinOp::GtEq => FloatCC::GreaterThanOrEqual,
            _ => return Err(format!("kernel body cross-family arithmetic {op:?}")),
        };
        let (left, right) = if a_carrier == Carrier::Int {
            (as_float, float_value)
        } else {
            (float_value, as_float)
        };
        Ok((self.builder.ins().fcmp(cc, left, right), Carrier::Bool))
    }

    /// The runner's extremum: a number beats NaN, the previous value is
    /// retained on ties (`if !b.is_nan() && (a.is_nan() || wins) { b } else { a }`).
    fn extremum_float(&mut self, a: Value, b: Value, take_greater: bool) -> Value {
        let take_b = self.takes_next_float(a, b, take_greater);
        self.builder.ins().select(take_b, b, a)
    }

    /// Whether the next float replaces the running extremum: it must be a number, and either
    /// beat the running value strictly or find it NaN. A tie keeps the earlier element.
    fn takes_next_float(&mut self, a: Value, b: Value, take_greater: bool) -> Value {
        let nan_a = self.builder.ins().fcmp(FloatCC::NotEqual, a, a);
        let nan_b = self.builder.ins().fcmp(FloatCC::NotEqual, b, b);
        let cc = if take_greater {
            FloatCC::GreaterThan
        } else {
            FloatCC::LessThan
        };
        let wins = self.builder.ins().fcmp(cc, b, a);
        let one = self.builder.ins().iconst(types::I8, 1);
        let b_number = self.builder.ins().bxor(nan_b, one);
        let a_nan_or_wins = self.builder.ins().bor(nan_a, wins);
        self.builder.ins().band(b_number, a_nan_or_wins)
    }

    fn extremum_int(&mut self, a: Value, b: Value, take_greater: bool) -> Value {
        let wins = self.takes_next_int(a, b, take_greater);
        self.builder.ins().select(wins, b, a)
    }

    /// Whether the next integer replaces the running extremum: strictly, so a tie keeps the
    /// earlier element.
    fn takes_next_int(&mut self, a: Value, b: Value, take_greater: bool) -> Value {
        let cc = if take_greater {
            IntCC::SignedGreaterThan
        } else {
            IntCC::SignedLessThan
        };
        self.builder.ins().icmp(cc, b, a)
    }

    fn lower_runtime_call(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
    ) -> Result<(), String> {
        match &call.intrinsic {
            MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)) => {
                let [operand] = call.args.as_slice() else {
                    return Err("kernel scalar math arity".to_owned());
                };
                let (value, carrier) = self.eval_operand(operand)?;
                if !carrier.is_float() {
                    return Err("kernel scalar math carrier".to_owned());
                }
                let destination = destination.ok_or("kernel scalar math without destination")?;
                // `abs` is exact in either width; `sqrt` of a binary32 value into
                // a binary32 destination is the hardware f32 square root (the
                // interpreter's f64 root rounded back is identical). Everything
                // else computes in f64 and rounds to the destination.
                let narrow = carrier == Carrier::F32
                    && rounds_f32(self.types, self.place_type(destination)?);
                let (computed, computed_carrier) = match function {
                    MirMathFunction::Abs if carrier == Carrier::F32 => {
                        (self.builder.ins().fabs(value), Carrier::F32)
                    }
                    MirMathFunction::Sqrt if narrow => {
                        (self.builder.ins().sqrt(value), Carrier::F32)
                    }
                    _ => {
                        let wide = self.widen_to_f64(value, carrier)?;
                        let computed = match function {
                            MirMathFunction::Abs => self.builder.ins().fabs(wide),
                            MirMathFunction::Sqrt => self.builder.ins().sqrt(wide),
                            MirMathFunction::Rsqrt => {
                                let root = self.builder.ins().sqrt(wide);
                                let one = self.builder.ins().f64const(1.0);
                                self.builder.ins().fdiv(one, root)
                            }
                            MirMathFunction::Sign => {
                                let one = self.builder.ins().f64const(1.0);
                                let signed = self.builder.ins().fcopysign(one, wide);
                                let nan = self.builder.ins().fcmp(FloatCC::Unordered, wide, wide);
                                self.builder.ins().select(nan, wide, signed)
                            }
                            MirMathFunction::Floor => self.builder.ins().floor(wide),
                            MirMathFunction::Ceiling => self.builder.ins().ceil(wide),
                            MirMathFunction::Round => self.builder.ins().nearest(wide),
                            MirMathFunction::Truncate => self.builder.ins().trunc(wide),
                            MirMathFunction::Cbrt => self.libm_unary(self.libm.cbrt, wide),
                            MirMathFunction::Exp => self.libm_unary(self.libm.exp, wide),
                            MirMathFunction::Ln => self.libm_unary(self.libm.ln, wide),
                            MirMathFunction::Log10 => self.libm_unary(self.libm.log10, wide),
                            MirMathFunction::Sin => self.libm_unary(self.libm.sin, wide),
                            MirMathFunction::Cos => self.libm_unary(self.libm.cos, wide),
                            MirMathFunction::Tan => self.libm_unary(self.libm.tan, wide),
                            MirMathFunction::Asin => self.libm_unary(self.libm.asin, wide),
                            MirMathFunction::Acos => self.libm_unary(self.libm.acos, wide),
                            MirMathFunction::Atan => self.libm_unary(self.libm.atan, wide),
                            MirMathFunction::Sinh => self.libm_unary(self.libm.sinh, wide),
                            MirMathFunction::Cosh => self.libm_unary(self.libm.cosh, wide),
                            MirMathFunction::Tanh => self.libm_unary(self.libm.tanh, wide),
                            MirMathFunction::Asinh => self.libm_unary(self.libm.asinh, wide),
                            MirMathFunction::Acosh => self.libm_unary(self.libm.acosh, wide),
                            MirMathFunction::Atanh => self.libm_unary(self.libm.atanh, wide),
                            MirMathFunction::Exp2 => self.libm_unary(self.libm.exp2, wide),
                            MirMathFunction::Log2 => self.libm_unary(self.libm.log2, wide),
                            MirMathFunction::Expm1 => self.libm_unary(self.libm.expm1, wide),
                            MirMathFunction::Log1p => self.libm_unary(self.libm.log1p, wide),
                        };
                        self.round_to_place(computed, destination)?
                    }
                };
                self.store_slot(destination, computed, computed_carrier)
            }
            MirIntrinsic::Collection(MirCollectionOp::Atan2) => {
                let [y, x] = call.args.as_slice() else {
                    return Err("kernel atan2 arity".to_owned());
                };
                let (y, y_carrier) = self.eval_operand(y)?;
                let (x, x_carrier) = self.eval_operand(x)?;
                if !y_carrier.is_float() || !x_carrier.is_float() {
                    return Err("kernel atan2 carrier".to_owned());
                }
                let destination = destination.ok_or("kernel atan2 without destination")?;
                // Computed in f64 and rounded to the destination, like scalar math.
                let y = self.widen_to_f64(y, y_carrier)?;
                let x = self.widen_to_f64(x, x_carrier)?;
                let call = self.builder.ins().call(self.libm.atan2, &[y, x]);
                let computed = self.builder.inst_results(call)[0];
                let (computed, carrier) = self.round_to_place(computed, destination)?;
                self.store_slot(destination, computed, carrier)
            }
            MirIntrinsic::Collection(MirCollectionOp::Hypot) => {
                let [y, x] = call.args.as_slice() else {
                    return Err("kernel hypot arity".to_owned());
                };
                let (y, y_carrier) = self.eval_operand(y)?;
                let (x, x_carrier) = self.eval_operand(x)?;
                if !y_carrier.is_float() || !x_carrier.is_float() {
                    return Err("kernel hypot carrier".to_owned());
                }
                let destination = destination.ok_or("kernel hypot without destination")?;
                // Computed in f64 and rounded to the destination, like scalar math.
                let y = self.widen_to_f64(y, y_carrier)?;
                let x = self.widen_to_f64(x, x_carrier)?;
                let call = self.builder.ins().call(self.libm.hypot, &[y, x]);
                let computed = self.builder.inst_results(call)[0];
                let (computed, carrier) = self.round_to_place(computed, destination)?;
                self.store_slot(destination, computed, carrier)
            }
            MirIntrinsic::Collection(MirCollectionOp::Fma) => {
                let [a_op, b_op, c_op] = call.args.as_slice() else {
                    return Err("kernel fma arity".to_owned());
                };
                let destination = destination.ok_or("kernel fma without destination")?;
                let dest_ty = self.place_type(destination)?;
                match native_fma_carrier(self.types, dest_ty) {
                    Some(Carrier::F32) => {
                        let mut f32_arg = |op: &MirOperand| -> Result<Value, String> {
                            if let MirOperand::Constant(MirConstant::Float(value)) = op {
                                return Ok(self.builder.ins().f32const(*value as f32));
                            }
                            let (value, carrier) = self.eval_operand(op)?;
                            if !carrier.is_float() {
                                return Err("kernel fma carrier".to_owned());
                            }
                            if carrier == Carrier::F32 {
                                Ok(value)
                            } else {
                                Err("kernel fma mixed float width".to_owned())
                            }
                        };
                        let a = f32_arg(a_op)?;
                        let b = f32_arg(b_op)?;
                        let c = f32_arg(c_op)?;
                        let computed = self.builder.ins().fma(a, b, c);
                        self.store_slot(destination, computed, Carrier::F32)
                    }
                    Some(Carrier::Float) => {
                        let (a, a_carrier) = self.eval_operand(a_op)?;
                        let (b, b_carrier) = self.eval_operand(b_op)?;
                        let (c, c_carrier) = self.eval_operand(c_op)?;
                        if !a_carrier.is_float() || !b_carrier.is_float() || !c_carrier.is_float() {
                            return Err("kernel fma carrier".to_owned());
                        }
                        let a = self.widen_to_f64(a, a_carrier)?;
                        let b = self.widen_to_f64(b, b_carrier)?;
                        let c = self.widen_to_f64(c, c_carrier)?;
                        let computed = self.builder.ins().fma(a, b, c);
                        self.store_slot(destination, computed, Carrier::Float)
                    }
                    _ => Err("kernel fma narrow float format".to_owned()),
                }
            }
            MirIntrinsic::Collection(MirCollectionOp::Absolute) => {
                let [operand] = call.args.as_slice() else {
                    return Err("kernel absolute arity".to_owned());
                };
                let (value, carrier) = self.eval_operand(operand)?;
                let destination = destination.ok_or("kernel absolute without destination")?;
                match carrier {
                    Carrier::Float | Carrier::F32 => {
                        // Exact in either width; the store widens or keeps it.
                        let computed = self.builder.ins().fabs(value);
                        self.store_slot(destination, computed, carrier)
                    }
                    Carrier::Int => {
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
                        let negated = self.builder.ins().ineg(value);
                        let computed = self.builder.ins().select(negative, negated, value);
                        self.store_slot(destination, computed, Carrier::Int)
                    }
                    Carrier::Bool => Err("kernel absolute boolean".to_owned()),
                    Carrier::Wide(_) => Err("kernel absolute d64 intermediate".to_owned()),
                }
            }
            MirIntrinsic::Collection(
                op @ (MirCollectionOp::Maximum | MirCollectionOp::Minimum),
            ) => {
                let take_greater = *op == MirCollectionOp::Maximum;
                let [lhs, rhs] = call.args.as_slice() else {
                    return Err("kernel extremum arity".to_owned());
                };
                let (a, a_carrier) = self.eval_operand(lhs)?;
                let (b, b_carrier) = self.eval_operand(rhs)?;
                let destination = destination.ok_or("kernel extremum without destination")?;
                if a_carrier.is_float() && b_carrier.is_float() {
                    // Both operands move to the destination's width first:
                    // rounding is monotone, so the larger of the rounded pair
                    // is the rounded larger, and ties keep the same value.
                    let want = if rounds_f32(self.types, self.place_type(destination)?) {
                        Carrier::F32
                    } else {
                        Carrier::Float
                    };
                    let a = self.eval_operand_as(lhs, want)?;
                    let b = self.eval_operand_as(rhs, want)?;
                    // The scalar method is the IEEE-754 minimum/maximum: a NaN
                    // operand gives NaN and `-0.0` orders below `0.0`. (The
                    // fold below keeps the reductions' number-beats-NaN law.)
                    let computed = if take_greater {
                        self.builder.ins().fmax(a, b)
                    } else {
                        self.builder.ins().fmin(a, b)
                    };
                    return self.store_slot(destination, computed, want);
                }
                if a_carrier != b_carrier {
                    return Err("kernel extremum carrier mismatch".to_owned());
                }
                match a_carrier {
                    Carrier::Int => {
                        let computed = self.extremum_int(a, b, take_greater);
                        self.store_slot(destination, computed, Carrier::Int)
                    }
                    _ => Err("kernel extremum boolean".to_owned()),
                }
            }
            MirIntrinsic::TensorLift(_)
            | MirIntrinsic::Collection(
                MirCollectionOp::TensorAdd
                | MirCollectionOp::TensorSub
                | MirCollectionOp::TensorMul
                | MirCollectionOp::TensorDiv
                | MirCollectionOp::TensorNeg
                | MirCollectionOp::TensorMath(_)
                | MirCollectionOp::TensorFma
                | MirCollectionOp::TensorTranspose
                | MirCollectionOp::TensorGather
                | MirCollectionOp::TensorFill,
            ) => self.lower_tensor_expression(destination, call),
            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul) => {
                self.lower_matmul(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::TensorGet) => {
                self.lower_present_tensor_get(destination, &call.args)
            }
            MirIntrinsic::Collection(MirCollectionOp::Sum) => {
                self.lower_tensor_sum(destination, &call.args)
            }
            MirIntrinsic::Convert(conversion) => {
                self.lower_convert(destination, conversion, &call.args)
            }
            MirIntrinsic::ThreadReduce(op) => self.lower_thread_reduce(destination, op, &call.args),
            MirIntrinsic::Scan(op) => self.lower_sum_scan(destination, op, &call.args),
            MirIntrinsic::ShapedCompare(compare) => {
                self.lower_shaped_compare(destination, *compare, &call.args)
            }
            MirIntrinsic::Panic | MirIntrinsic::Abort if destination.is_none() => {
                // The panic ends the lane through its site; the rest of the
                // MIR block (its `Unreachable`) lowers into a dead block.
                let exit = self.checked_exit("kernel panic without a fault site")?;
                self.builder.ins().jump(exit, &[]);
                let dead = self.builder.create_block();
                self.builder.switch_to_block(dead);
                self.builder.seal_block(dead);
                Ok(())
            }
            // The binary tensor lifts have no kernel lane form: refuse by
            // function name (`tensor hypot`), like the printer refusal.
            MirIntrinsic::Collection(MirCollectionOp::TensorMath2(function)) => {
                Err(format!("tensor {}", function.name()))
            }
            // Name the intrinsic: the CPU device refuses the kernel with this text (`ENGINE002`),
            // so the decline must say which call has no native lane form.
            other => Err(format!(
                "kernel body runtime call {}",
                intrinsic_variant_name(other)
            )),
        }
    }

    /// Explicit numeric conversions. Float-to-integer keeps the guarded-select
    /// law every route shares (commit 0a80086fe4): round, compare against the
    /// target's exact power-of-two bounds, convert only in range, take the
    /// recovery value otherwise (NaN and infinity fail both compares).
    fn lower_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        conversion_args: &[MirOperand],
    ) -> Result<(), String> {
        if !matches!(
            conversion.flavor,
            MirConversionFlavor::Cast | MirConversionFlavor::Runtime
        ) {
            return Err("kernel conversion flavor".to_owned());
        }
        let source = semantic_family(self.types, conversion.source_ty);
        let target = semantic_family(self.types, conversion.target_ty);
        let [operand] = conversion_args else {
            return Err("kernel conversion arity".to_owned());
        };
        if is_d64(self.types, conversion.source_ty) || is_d64(self.types, conversion.target_ty) {
            return self.lower_d64_convert(destination, conversion, operand);
        }
        if matches!(
            self.types.get(conversion.source_ty.semantic_id()),
            SemanticType::Bits(_)
        ) || matches!(
            self.types.get(conversion.target_ty.semantic_id()),
            SemanticType::Bits(_)
        ) {
            return self.lower_bits_convert(destination, conversion, operand);
        }
        let (value, carrier) = self.eval_operand(operand)?;
        let destination = destination.ok_or("kernel conversion without destination")?;
        let (computed, computed_carrier) = match (source, target, carrier) {
            (Family::Int(_), Family::Float(width), Carrier::Int) => {
                // Two roundings, like the interpreter's `as f64` then
                // binary32 rounding: never a direct i64 to f32 conversion.
                let as_float = self.builder.ins().fcvt_from_sint(types::F64, value);
                if width == NumericWidth::F32 {
                    (
                        self.builder.ins().fdemote(types::F32, as_float),
                        Carrier::F32,
                    )
                } else {
                    (as_float, Carrier::Float)
                }
            }
            (Family::Float(_), Family::Float(width), carrier) if carrier.is_float() => {
                if width == NumericWidth::F32 {
                    (self.coerce(value, carrier, Carrier::F32)?, Carrier::F32)
                } else {
                    (self.widen_to_f64(value, carrier)?, Carrier::Float)
                }
            }
            (Family::Float(_), Family::Int(width), carrier) if carrier.is_float() => {
                let wide = self.widen_to_f64(value, carrier)?;
                return self.lower_float_to_int(destination, conversion, wide, width);
            }
            (Family::Int(_), Family::Int(_), Carrier::Int) => {
                // Same-carrier integer conversions keep the exact value; the
                // width applies at the store boundary.
                (value, Carrier::Int)
            }
            _ => return Err("kernel conversion family".to_owned()),
        };
        self.store_slot(destination, computed, computed_carrier)
    }

    /// A bit reinterpretation between `b32` and `f32` or `u32`. A `b32` is its 32-bit pattern
    /// zero-extended in the integer carrier, exactly like a `u32` cell, so `b32` and `u32`
    /// convert as copies and `f32` crosses by bitcast. Every other bits pairing declines by name.
    fn lower_bits_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        operand: &MirOperand,
    ) -> Result<(), String> {
        let destination = destination.ok_or("kernel conversion without destination")?;
        if conversion.store.is_some()
            || !conversion.params.is_empty()
            || conversion.recovery.is_some()
        {
            return Err("kernel bit reinterpretation with a store policy or hints".to_owned());
        }
        let source = self.types.get(conversion.source_ty.semantic_id()).clone();
        let target = self.types.get(conversion.target_ty.semantic_id()).clone();
        let (value, carrier) = self.eval_operand(operand)?;
        let f32_type = SemanticType::SizedNumeric(Primitive::Float, NumericWidth::F32);
        let u32_type = SemanticType::SizedNumeric(Primitive::Int, NumericWidth::U32);
        let b32_type = SemanticType::Bits(BitsWidth::B32);
        let (computed, computed_carrier) =
            if source == f32_type && target == b32_type && carrier == Carrier::F32 {
                let bits = self
                    .builder
                    .ins()
                    .bitcast(types::I32, MemFlagsData::new(), value);
                (self.builder.ins().uextend(types::I64, bits), Carrier::Int)
            } else if source == b32_type && target == f32_type && carrier == Carrier::Int {
                let low = self.builder.ins().ireduce(types::I32, value);
                (
                    self.builder
                        .ins()
                        .bitcast(types::F32, MemFlagsData::new(), low),
                    Carrier::F32,
                )
            } else if (source == b32_type && target == u32_type
                || source == u32_type && target == b32_type)
                && carrier == Carrier::Int
            {
                (value, Carrier::Int)
            } else {
                return Err(
                    "kernel bit reinterpretation requires a same-width f32/b32 or b32/u32 pair"
                        .to_owned(),
                );
            };
        self.store_slot(destination, computed, computed_carrier)
    }

    /// A conversion with a d64 end. A stored d64 is its scale-eight mantissa, so an integer
    /// enters by scaling up (a product outside the carrier is the arithmetic fault) and leaves
    /// by rounding the mantissa to scale zero by the authored mode, range-checking the target
    /// width, and taking the recovery or the checked fault. A d64 to d64 store is a copy. A
    /// float end has no native form and declines by name rather than reading the mantissa.
    fn lower_d64_convert(
        &mut self,
        destination: Option<&MirPlace>,
        conversion: &MirConversion,
        operand: &MirOperand,
    ) -> Result<(), String> {
        let source_d64 = is_d64(self.types, conversion.source_ty);
        let target_d64 = is_d64(self.types, conversion.target_ty);
        let destination = destination.ok_or("kernel conversion without destination")?;
        let (value, carrier) = self.eval_operand(operand)?;
        // An exact intermediate is a d64 source only; a store rounds it to the cell scale.
        if carrier != Carrier::Int && !(matches!(carrier, Carrier::Wide(_)) && source_d64) {
            return Err("kernel d64 conversion with a non-integer end".to_owned());
        }
        if source_d64 && target_d64 {
            return self.store_slot(destination, value, carrier);
        }
        if target_d64 {
            if conversion.recovery.is_some() || !conversion.params.is_empty() {
                return Err("kernel d64 conversion with a recovery or parameters".to_owned());
            }
            let scale = self.builder.ins().iconst(types::I64, 100_000_000);
            let unsigned = type_is_unsigned(self.types, conversion.source_ty);
            let (product, overflow) = if unsigned {
                let (product, overflow) = self.builder.ins().umul_overflow(value, scale);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let negative = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, product, zero);
                let overflow = self.builder.ins().bor(overflow, negative);
                (product, overflow)
            } else {
                self.builder.ins().smul_overflow(value, scale)
            };
            self.branch_if(overflow, self.fatal_arithmetic);
            return self.store_slot(destination, product, Carrier::Int);
        }
        let width = match self.types.get(conversion.target_ty.semantic_id()) {
            SemanticType::SizedNumeric(Primitive::Int, width)
            | SemanticType::SaturatingWord(width) => Some(*width),
            SemanticType::ModularWord(_) => None,
            _ => return Err("kernel d64 conversion to a non-integer".to_owned()),
        };
        let mode = rounding_mode(self.interner, &conversion.params);
        let (rounded, in_carrier) = if let Carrier::Wide(scale) = carrier {
            let (rounded, fits) = self.round_wide_to_int(value, mode, scale)?;
            (rounded, Some(fits))
        } else {
            (self.round_stored_to_int(value, mode), None)
        };
        let Some(width) = width else {
            if let Some(fits) = in_carrier {
                let failed = self.builder.ins().bxor_imm_u(fits, 1);
                self.branch_if(failed, self.fatal_arithmetic);
            }
            return self.store_slot(destination, rounded, Carrier::Int);
        };
        let (low, high) = int_bounds_i64(width);
        let low = self.builder.ins().iconst(types::I64, low);
        let high = self.builder.ins().iconst(types::I64, high);
        let at_least = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, rounded, low);
        let at_most = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThanOrEqual, rounded, high);
        let fits = self.builder.ins().band(at_least, at_most);
        let fits = match in_carrier {
            Some(in_i64) => self.builder.ins().band(fits, in_i64),
            None => fits,
        };
        let Some(recovery) = conversion.recovery.as_ref() else {
            // A d64 endpoint owns no checked site: a value outside the width leaves the lane
            // through the arithmetic fault, as the d64 slot of the Metal fault record does.
            let failed = self.builder.ins().bxor_imm_u(fits, 1);
            self.branch_if(failed, self.fatal_arithmetic);
            return self.store_slot(destination, rounded, Carrier::Int);
        };
        let (fallback, fallback_carrier) = self.eval_operand(recovery)?;
        if fallback_carrier != Carrier::Int {
            return Err("kernel d64 to integer recovery carrier".to_owned());
        }
        let selected = self.builder.ins().select(fits, rounded, fallback);
        self.store_slot(destination, selected, Carrier::Int)
    }

    /// A stored scale-eight mantissa rounded to an integer by `mode`.
    fn round_stored_to_int(&mut self, value: Value, mode: Rounding) -> Value {
        let scale = self.builder.ins().iconst(types::I64, 100_000_000);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let one = self.builder.ins().iconst(types::I64, 1);
        let quotient = self.builder.ins().sdiv(value, scale);
        let rest = self.builder.ins().srem(value, scale);
        let rest_negative = self.builder.ins().icmp(IntCC::SignedLessThan, rest, zero);
        let rest_positive = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, rest, zero);
        let negative_step = self.builder.ins().ineg(one);
        match mode {
            Rounding::Trunc => quotient,
            Rounding::Floor => {
                let step = self
                    .builder
                    .ins()
                    .select(rest_negative, negative_step, zero);
                self.builder.ins().iadd(quotient, step)
            }
            Rounding::Ceil => {
                let step = self.builder.ins().select(rest_positive, one, zero);
                self.builder.ins().iadd(quotient, step)
            }
            Rounding::HalfEven => {
                // |rest| < 10^8, so doubling it cannot overflow; a tie moves only an odd quotient.
                let magnitude = self.builder.ins().iabs(rest);
                let doubled = self.builder.ins().ishl_imm_u(magnitude, 1);
                let above = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, doubled, scale);
                let tie = self.builder.ins().icmp(IntCC::Equal, doubled, scale);
                let low_bit = self.builder.ins().band(quotient, one);
                let odd = self.builder.ins().icmp(IntCC::NotEqual, low_bit, zero);
                let tie_odd = self.builder.ins().band(tie, odd);
                let away = self.builder.ins().bor(above, tie_odd);
                let direction = self.builder.ins().select(rest_negative, negative_step, one);
                let step = self.builder.ins().select(away, direction, zero);
                self.builder.ins().iadd(quotient, step)
            }
        }
    }

    /// An exact scale-sixteen intermediate rounded to an integer by `mode`: the i64 result and
    /// whether the rounded magnitude fits that carrier (otherwise the result is meaningless).
    fn round_wide_to_int(
        &mut self,
        wide: Value,
        mode: Rounding,
        scale: u8,
    ) -> Result<(Value, Value), String> {
        let Some(denominator) = 10_u64
            .checked_pow(u32::from(scale))
            .and_then(|denominator| i64::try_from(denominator).ok())
        else {
            return Err("d64 intermediate scale beyond a 64-bit rounding divisor".to_owned());
        };
        let (low, high) = self.builder.ins().isplit(wide);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, high, zero);
        let (magnitude_high, magnitude_low) = self.unsigned_magnitude_128(high, low);
        let denominator = self.builder.ins().iconst(types::I64, denominator);
        let (quotient_high, quotient, remainder) =
            self.divide_unsigned_128_by_64(magnitude_high, magnitude_low, denominator);
        let inexact = self.builder.ins().icmp(IntCC::NotEqual, remainder, zero);
        let increment = match mode {
            Rounding::Trunc => zero,
            Rounding::Floor => {
                let away = self.builder.ins().band(inexact, negative);
                self.builder.ins().uextend(types::I64, away)
            }
            Rounding::Ceil => {
                let positive = self.builder.ins().bxor_imm_u(negative, 1);
                let away = self.builder.ins().band(inexact, positive);
                self.builder.ins().uextend(types::I64, away)
            }
            Rounding::HalfEven => {
                // remainder < 10^18, so doubling it cannot overflow the unsigned word.
                let one = self.builder.ins().iconst(types::I64, 1);
                let low_bit = self.builder.ins().band(quotient, one);
                let odd = self.builder.ins().icmp(IntCC::NotEqual, low_bit, zero);
                let doubled = self.builder.ins().ishl_imm_u(remainder, 1);
                let above =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, doubled, denominator);
                let tie = self.builder.ins().icmp(IntCC::Equal, doubled, denominator);
                let tie_odd = self.builder.ins().band(tie, odd);
                let away = self.builder.ins().bor(above, tie_odd);
                self.builder.ins().uextend(types::I64, away)
            }
        };
        let (magnitude, carried) = self.builder.ins().uadd_overflow(quotient, increment);
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let carried = self.builder.ins().icmp(IntCC::NotEqual, carried, zero8);
        // The signed range differs by one at the negative endpoint.
        let positive_limit = self.builder.ins().iconst(types::I64, i64::MAX);
        let negative_limit = self.builder.ins().iconst(types::I64, i64::MIN);
        let limit = self
            .builder
            .ins()
            .select(negative, negative_limit, positive_limit);
        let outside = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, magnitude, limit);
        let high_set = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, quotient_high, zero);
        let failed = self.builder.ins().bor(outside, carried);
        let failed = self.builder.ins().bor(failed, high_set);
        let fits = self.builder.ins().bxor_imm_u(failed, 1);
        let negated = self.builder.ins().ineg(magnitude);
        let rounded = self.builder.ins().select(negative, negated, magnitude);
        Ok((rounded, fits))
    }

    /// Guarded float-to-integer conversion with the mandatory recovery value.
    fn lower_float_to_int(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        value: Value,
        width: NumericWidth,
    ) -> Result<(), String> {
        let mode = rounding_mode(self.interner, &conversion.params);
        let rounded = match mode {
            Rounding::Floor => self.builder.ins().floor(value),
            Rounding::Ceil => self.builder.ins().ceil(value),
            Rounding::HalfEven => self.builder.ins().nearest(value),
            Rounding::Trunc => self.builder.ins().trunc(value),
        };
        let (low, high) = int_bounds_f64(width);
        let low = self.builder.ins().f64const(low);
        let high = self.builder.ins().f64const(high);
        let at_least = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, rounded, low);
        let below = self.builder.ins().fcmp(FloatCC::LessThan, rounded, high);
        let fits = self.builder.ins().band(at_least, below);
        let converted = self.builder.ins().fcvt_to_sint_sat(types::I64, rounded);
        let Some(recovery) = conversion.recovery.as_ref() else {
            // No `⊥` default: a value outside the target fails the conversion
            // through its site, which the kernel's text error channel delivers.
            let exit = self.checked_exit("kernel float-to-int without recovery")?;
            let failed = self.builder.ins().bxor_imm_u(fits, 1);
            self.branch_if(failed, exit);
            return self.store_slot(destination, converted, Carrier::Int);
        };
        let (fallback, fallback_carrier) = self.eval_operand(recovery)?;
        if fallback_carrier != Carrier::Int {
            return Err("kernel float-to-int recovery carrier".to_owned());
        }
        let selected = self.builder.ins().select(fits, converted, fallback);
        self.store_slot(destination, selected, Carrier::Int)
    }

    /// Grid reduction: the interpreter's row-major fold with exact rounding and tie posture
    /// (`filum_grid.rs`), including its fixed 1,024-element partial order for float sums/products.
    /// The term function is a compiled internal helper called with captures, then per-axis
    /// coordinates, then the element.
    fn lower_thread_reduce(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        use radix_mir::MirReduceOp;
        if op.form == radix_mir::MirFilumForm::Declared {
            return self.lower_declared_sum(destination, op, args);
        }
        if op.group.is_some() {
            return self.lower_grouped_reduce(destination, op, args);
        }
        let rank = op.coordinates.len();
        let term_operands = usize::from(op.term_captures.is_some())
            + op.term_captures.map_or(0, usize_from_u32_saturating);
        let has_identity = args.len() == 2 + rank + term_operands;
        let Some(source) = args.first() else {
            return Err("kernel reduce arity".to_owned());
        };
        // A grid reduce carries one extent operand per source axis before any
        // identity or term operands; a shorter call is a shape this lowering
        // does not model and declines rather than slices.
        if args.len() < 1 + rank {
            return Err("kernel reduce arity".to_owned());
        }
        let MirOperand::Place(source_place) = source else {
            return Err("kernel reduce source".to_owned());
        };
        let binding = self
            .tensor_binding_of(source_place)
            .map(owned_binding)
            .ok_or("kernel reduce source is not a tensor")?;

        // Extent operands first; the product is the fold's domain.
        let mut extents = Vec::with_capacity(rank);
        for operand in &args[1..=rank] {
            extents.push(self.eval_int_operand(operand)?);
        }
        let mut total = self.builder.ins().iconst(types::I64, 1);
        for extent in &extents {
            let zero64 = self.builder.ins().iconst(types::I64, 0);
            let negative = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThan, *extent, zero64);
            self.branch_if(negative, self.fatal_arithmetic);
            let (product, overflow) = self.builder.ins().umul_overflow(total, *extent);
            let zero8 = self.builder.ins().iconst(types::I8, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
            self.branch_if(failed, self.fatal_arithmetic);
            total = product;
        }

        let round_f32 = rounds_f32(self.types, op.term_ty);
        let blocked_float_reduce = op.form == radix_mir::MirFilumForm::Grid
            && matches!(op.op, MirReduceOp::Sum | MirReduceOp::Product)
            && matches!(
                self.types.get(op.term_ty.semantic_id()),
                SemanticType::Primitive(Primitive::Float)
                    | SemanticType::SizedNumeric(Primitive::Float, _)
            );
        // Function-term form only: the interpreter refuses flat inline bodies.
        let Some(MirOperand::Constant(MirConstant::Function(term_id))) = args.last() else {
            return Err("kernel reduce term body".to_owned());
        };
        let Some(callee) = self.term_refs.get(term_id).cloned() else {
            return Err("kernel reduce term is not compiled".to_owned());
        };
        let captures: Vec<MirOperand> = match op.term_captures {
            Some(count) => {
                let start = 1 + rank + usize::from(has_identity);
                let count = usize_from_u32_saturating(count);
                let Some(slice) = args.get(start..start + count) else {
                    return Err("kernel reduce captures".to_owned());
                };
                slice.to_vec()
            }
            None => Vec::new(),
        };
        let carrier = match carrier_of(self.types, op.term_ty)? {
            Carrier::F32 => Carrier::Float,
            other => other,
        };
        let destination = destination.ok_or("kernel reduce without destination")?;

        // Identity value for the empty fold (evaluated even when unused, like
        // the interpreter); a reduce without identity on an empty domain is a
        // launch error, relayed as fatal arithmetic.
        let empty_block = self.builder.create_block();
        let first_block = self.builder.create_block();
        let merge_block = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_empty = self.builder.ins().icmp(IntCC::Equal, total, zero);
        self.builder
            .ins()
            .brif(is_empty, empty_block, &[], first_block, &[]);

        // Fold state as variables so the loop carries them.
        let acc_variable = self.builder.declare_var(types::F64);
        let acc_int_variable = self.builder.declare_var(types::I64);
        let index_variable = self.builder.declare_var(types::I64);
        let winner_variable = self.builder.declare_var(types::I64);
        let partial_variable = self.builder.declare_var(types::F64);
        let partial_count_variable = self.builder.declare_var(types::I64);
        let supported = matches!(
            op.op,
            MirReduceOp::Sum
                | MirReduceOp::Product
                | MirReduceOp::Max
                | MirReduceOp::Min
                | MirReduceOp::ArgMax
                | MirReduceOp::ArgMin
        );
        if !supported {
            return Err(format!("kernel reduce operator {:?}", op.op));
        }
        // An arg reduction folds the extremum and reports where it last moved; the fold is
        // rank-agnostic in its linear index and its recorded result is the rank-one index or
        // the rank-r winner's coordinate tuple.
        let arg = matches!(op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin);
        let fold_op = match op.op {
            MirReduceOp::ArgMax => MirReduceOp::Max,
            MirReduceOp::ArgMin => MirReduceOp::Min,
            other => other,
        };

        // The loop.
        let term = TermCall {
            callee,
            captures: captures.clone(),
            carrier,
        };

        let loop_head = self.builder.create_block();
        let loop_body = self.builder.create_block();
        let done_block = self.builder.create_block();

        self.builder.switch_to_block(first_block);
        let zero_index = self.builder.ins().iconst(types::I64, 0);
        let first = self.element_term_value(&binding, &extents, &term, zero_index)?;
        let first = match term.carrier {
            Carrier::Float if round_f32 => self.round_f32(first),
            _ => first,
        };
        match term.carrier {
            Carrier::Float => self.builder.def_var(acc_variable, first),
            _ => self.builder.def_var(acc_int_variable, first),
        }
        let partial_identity = if op.op == MirReduceOp::Product {
            self.builder.ins().f64const(1.0)
        } else {
            self.builder.ins().f64const(0.0)
        };
        self.builder.def_var(partial_variable, partial_identity);
        let zero_count = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(partial_count_variable, zero_count);
        self.builder.def_var(winner_variable, zero);
        let one = self.builder.ins().iconst(types::I64, 1);
        self.builder.def_var(index_variable, one);
        self.builder.ins().jump(loop_head, &[]);

        self.builder.switch_to_block(loop_head);
        let index = self.builder.use_var(index_variable);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, total);
        self.builder
            .ins()
            .brif(more, loop_body, &[], done_block, &[]);

        self.builder.switch_to_block(loop_body);
        let index = self.builder.use_var(index_variable);
        let next = self.element_term_value(&binding, &extents, &term, index)?;
        let one = self.builder.ins().iconst(types::I64, 1);
        let next_index = self.builder.ins().iadd(index, one);
        if term.carrier == Carrier::Float {
            let previous = self.builder.use_var(acc_variable);
            if arg {
                // The index moves exactly when the extremum does: a tie keeps the earlier
                // element, and a number beats NaN.
                let takes = self.takes_next_float(previous, next, fold_op == MirReduceOp::Max);
                let winner = self.builder.use_var(winner_variable);
                let moved = self.builder.ins().select(takes, index, winner);
                self.builder.def_var(winner_variable, moved);
            }
            let combined = self.combine_float(fold_op, previous, next, round_f32)?;
            if blocked_float_reduce {
                let block_size = self.builder.ins().iconst(types::I64, 1_024);
                let remainder = self.builder.ins().urem(next_index, block_size);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let boundary = self.builder.ins().icmp(IntCC::Equal, remainder, zero);
                let fold_in_block = self.builder.create_block();
                let finish_block = self.builder.create_block();
                let ordinary_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(boundary, fold_in_block, &[], ordinary_block, &[]);

                self.builder.switch_to_block(ordinary_block);
                self.builder.def_var(acc_variable, combined);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);

                self.builder.switch_to_block(fold_in_block);
                let partial_count = self.builder.use_var(partial_count_variable);
                let zero_count = self.builder.ins().iconst(types::I64, 0);
                let first_partial =
                    self.builder
                        .ins()
                        .icmp(IntCC::Equal, partial_count, zero_count);
                let first_partial_block = self.builder.create_block();
                let append_partial_block = self.builder.create_block();
                let partial_join_block = self.builder.create_block();
                self.builder.ins().brif(
                    first_partial,
                    first_partial_block,
                    &[],
                    append_partial_block,
                    &[],
                );

                self.builder.switch_to_block(first_partial_block);
                self.builder.def_var(partial_variable, combined);
                self.builder.ins().jump(partial_join_block, &[]);

                self.builder.switch_to_block(append_partial_block);
                let partial = self.builder.use_var(partial_variable);
                let folded = self.combine_float(fold_op, partial, combined, round_f32)?;
                self.builder.def_var(partial_variable, folded);
                self.builder.ins().jump(partial_join_block, &[]);

                self.builder.switch_to_block(partial_join_block);
                self.builder.seal_block(partial_join_block);
                let partial_count = self.builder.use_var(partial_count_variable);
                let one = self.builder.ins().iconst(types::I64, 1);
                let partial_count = self.builder.ins().iadd(partial_count, one);
                self.builder.def_var(partial_count_variable, partial_count);
                let more = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, next_index, total);
                let continue_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(more, continue_block, &[], finish_block, &[]);

                self.builder.switch_to_block(continue_block);
                let first_next = self.element_term_value(&binding, &extents, &term, next_index)?;
                let first_next = if round_f32 {
                    self.round_f32(first_next)
                } else {
                    first_next
                };
                self.builder.def_var(acc_variable, first_next);
                let one = self.builder.ins().iconst(types::I64, 1);
                let after_first = self.builder.ins().iadd(next_index, one);
                self.builder.def_var(index_variable, after_first);
                self.builder.ins().jump(loop_head, &[]);

                self.builder.switch_to_block(finish_block);
                let partial = self.builder.use_var(partial_variable);
                self.builder.def_var(acc_variable, partial);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);
            } else {
                self.builder.def_var(acc_variable, combined);
                self.builder.def_var(index_variable, next_index);
                self.builder.ins().jump(loop_head, &[]);
            }
        } else {
            let previous = self.builder.use_var(acc_int_variable);
            if arg {
                let takes = self.takes_next_int(previous, next, fold_op == MirReduceOp::Max);
                let winner = self.builder.use_var(winner_variable);
                let moved = self.builder.ins().select(takes, index, winner);
                self.builder.def_var(winner_variable, moved);
            }
            let combined = self.combine_int(fold_op, previous, next)?;
            self.builder.def_var(acc_int_variable, combined);
            self.builder.def_var(index_variable, next_index);
            self.builder.ins().jump(loop_head, &[]);
        }

        // Both the folded and the empty-domain paths rejoin at `merge_block`,
        // where the statements after the reduction continue.
        self.builder.switch_to_block(done_block);
        if arg {
            let winner = self.builder.use_var(winner_variable);
            if rank == 1 {
                self.store_slot(destination, winner, Carrier::Int)?;
            } else {
                // A rank-r arg result is its winner's r row-major coordinates. The tuple has
                // no scalar slot: keep its components beside the destination until the
                // forwarding assignment or the result store that reads them.
                if !destination.projections.is_empty() {
                    return Err(
                        "kernel arg coordinate tuple with a projected destination".to_owned()
                    );
                }
                let coordinates = self.linear_coordinates(&extents, winner);
                self.store_arg_coordinates(destination, coordinates)?;
            }
        } else {
            match term.carrier {
                Carrier::Float if blocked_float_reduce => {
                    let current = self.builder.use_var(acc_variable);
                    let partial = self.builder.use_var(partial_variable);
                    let combined = self.combine_float(fold_op, partial, current, round_f32)?;
                    let partial_count = self.builder.use_var(partial_count_variable);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let has_partial = self
                        .builder
                        .ins()
                        .icmp(IntCC::NotEqual, partial_count, zero);
                    let block_size = self.builder.ins().iconst(types::I64, 1_024);
                    let remainder = self.builder.ins().urem(total, block_size);
                    let incomplete = self.builder.ins().icmp(IntCC::NotEqual, remainder, zero);
                    let combine_partial = self.builder.ins().band(has_partial, incomplete);
                    let result = self
                        .builder
                        .ins()
                        .select(combine_partial, combined, current);
                    self.store_slot(destination, result, Carrier::Float)?;
                }
                Carrier::Float => {
                    let acc = self.builder.use_var(acc_variable);
                    self.store_slot(destination, acc, Carrier::Float)?;
                }
                _ => {
                    let acc = self.builder.use_var(acc_int_variable);
                    self.store_slot(destination, acc, Carrier::Int)?;
                }
            }
        }
        self.builder.ins().jump(merge_block, &[]);

        self.builder.switch_to_block(empty_block);
        if has_identity {
            let (identity, carrier) = self.eval_operand(&args[1 + rank])?;
            self.store_slot(destination, identity, carrier)?;
            self.builder.ins().jump(merge_block, &[]);
        } else {
            // The interpreter errors on an empty identity-less fold; relay
            // the same failure as the chunk's fatal arithmetic exit.
            self.faults_possible = true;
            self.builder.ins().jump(self.fatal_arithmetic, &[]);
        }
        self.builder.switch_to_block(merge_block);
        Ok(())
    }

    /// One element's term value at `linear`: load the cell, decompose the
    /// coordinates, call the compiled term helper, relay its fault word.
    fn element_term_value(
        &mut self,
        binding: &TensorBinding,
        extents: &[Value],
        term: &TermCall,
        linear: Value,
    ) -> Result<Value, String> {
        let coordinates = self.linear_coordinates(extents, linear);
        let (element, element_carrier) = self.load_tensor_cell(binding, linear);
        let params = term.callee.params.clone();
        if params.len() != term.captures.len() + coordinates.len() + 1 {
            return Err("kernel reduce term arity".to_owned());
        }
        let mut call_args = self.capture_args(&term.captures, &params)?;
        call_args.extend(coordinates.iter().copied());
        let element_want = params[params.len() - 1].ok_or("kernel reduce term element carrier")?;
        call_args.push(self.coerce(element, element_carrier, element_want)?);
        let result = self.call_helper(&term.callee, call_args)?;
        Ok(result)
    }

    /// The row-major coordinates of a linear element ordinal, one value per axis.
    ///
    /// Last axis fastest, like the interpreter's walk. The fold only reaches an element when
    /// `linear < total` and `total` (the product of the extents) is nonzero, so every extent is
    /// positive and `linear` is non-negative: unsigned division is the floor division with no
    /// divisor guard, and a rank-1 coordinate is `linear` itself.
    fn linear_coordinates(&mut self, extents: &[Value], linear: Value) -> Vec<Value> {
        let mut coordinates = Vec::with_capacity(extents.len());
        if let [_] = extents {
            coordinates.push(linear);
        } else {
            let mut rest = linear;
            for extent in extents.iter().rev() {
                coordinates.push(self.builder.ins().urem(rest, *extent));
                rest = self.builder.ins().udiv(rest, *extent);
            }
            coordinates.reverse();
        }
        coordinates
    }

    /// A grouped grid reduction (`reduce via … per …`): the interpreter's fold law
    /// (`filum_grid.rs`, `grouped.rs`). Each element's term (the element itself without a term
    /// helper) folds into the bucket its keys name; a key outside its axis is a fatal bounds
    /// fault, as in the interpreter. Buckets live in a helper state, since a float sum is exact;
    /// after the walk every bucket is stored, row-major, into the binding the result ends up in,
    /// an empty `max`/`min` bucket taking the reduction's `coalesce` identity.
    fn lower_grouped_reduce(
        &mut self,
        destination: Option<&MirPlace>,
        op: &radix_mir::MirFilumReduceOp,
        args: &[MirOperand],
    ) -> Result<(), String> {
        use super::grouped::{OP_COUNT, OP_MAX, OP_MIN, OP_SUM};
        use radix_mir::MirReduceOp;
        let group = op.group.as_ref().ok_or("kernel grouped reduce metadata")?;
        let grouped = self
            .grouped
            .ok_or("kernel grouped reduce outside a chunk entry")?;
        let op_code = match op.op {
            MirReduceOp::Sum => OP_SUM,
            MirReduceOp::Count => OP_COUNT,
            MirReduceOp::Max => OP_MAX,
            MirReduceOp::Min => OP_MIN,
            other => return Err(format!("kernel grouped reduce operator {other:?}")),
        };
        let target = destination
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                MirPlaceBase::Temp(temp) => self.bulk_targets.get(&temp).map(owned_binding),
                MirPlaceBase::Local(_) => None,
            })
            .ok_or("kernel grouped reduce result is not stored into a tensor binding")?;
        let rank = op.coordinates.len();
        let term_operands = op
            .term_captures
            .map_or(0, |count| usize_from_u32_saturating(count) + 1);
        let group_operands = group
            .keys
            .iter()
            .map(|key| usize_from_u32_saturating(key.captures) + 1)
            .sum::<usize>();
        let identity_operands = args
            .len()
            .checked_sub(1 + rank + term_operands + group_operands)
            .filter(|count| *count <= 1)
            .ok_or("kernel grouped reduce arity")?;
        let Some(MirOperand::Place(source_place)) = args.first() else {
            return Err("kernel grouped reduce source".to_owned());
        };
        let source = self
            .tensor_binding_of(source_place)
            .map(owned_binding)
            .ok_or("kernel grouped reduce source is not a tensor")?;

        // The traversal domain: the product of the source extents.
        let mut extents = Vec::with_capacity(rank);
        for operand in &args[1..=rank] {
            extents.push(self.eval_int_operand(operand)?);
        }
        let mut total = self.builder.ins().iconst(types::I64, 1);
        for extent in &extents {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThan, *extent, zero);
            self.branch_if(negative, self.fatal_arithmetic);
            let (product, overflow) = self.builder.ins().umul_overflow(total, *extent);
            let zero8 = self.builder.ins().iconst(types::I8, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
            self.branch_if(failed, self.fatal_arithmetic);
            total = product;
        }
        let identity = (identity_operands == 1).then(|| args[1 + rank].clone());

        // The term helper and the key helpers, read from the operand suffix.
        let carrier = match carrier_of(self.types, op.term_ty)? {
            Carrier::F32 => Carrier::Float,
            other => other,
        };
        let term = match op.term_captures {
            Some(count) => {
                let start = 1 + rank + identity_operands;
                let count = usize_from_u32_saturating(count);
                let captures = args
                    .get(start..start + count)
                    .ok_or("kernel grouped reduce captures")?
                    .to_vec();
                let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(start + count)
                else {
                    return Err("kernel grouped reduce term body".to_owned());
                };
                let callee = self
                    .term_refs
                    .get(id)
                    .cloned()
                    .ok_or("kernel grouped reduce term is not compiled")?;
                Some(TermCall {
                    callee,
                    captures,
                    carrier,
                })
            }
            None => None,
        };
        let mut keys = Vec::with_capacity(group.keys.len());
        let mut position = args.len() - group_operands;
        for key in &group.keys {
            let count = usize_from_u32_saturating(key.captures);
            let captures = args[position..position + count].to_vec();
            let Some(MirOperand::Constant(MirConstant::Function(id))) = args.get(position + count)
            else {
                return Err("kernel grouped reduce key helper".to_owned());
            };
            let callee = self
                .term_refs
                .get(id)
                .cloned()
                .ok_or("kernel grouped reduce key is not compiled")?;
            keys.push((callee, captures));
            position += count + 1;
        }
        let bucket_count = group
            .dimensions
            .iter()
            .try_fold(1_u64, |count, extent| count.checked_mul(*extent))
            .and_then(|count| i64::try_from(count).ok())
            .ok_or("kernel grouped reduce bucket count")?;
        let float = carrier.is_float();
        let counting = op.op == MirReduceOp::Count;
        if float && counting {
            return Err("kernel grouped count over a float term".to_owned());
        }

        // The bucket state.
        let op_value = self.builder.ins().iconst(types::I32, i64::from(op_code));
        let float_value = self.builder.ins().iconst(types::I32, i64::from(float));
        let buckets = self.builder.ins().iconst(types::I64, bucket_count);
        let call = self
            .builder
            .ins()
            .call(grouped.new, &[op_value, float_value, buckets]);
        let state = self.builder.inst_results(call)[0];
        self.builder.def_var(self.grouped_state, state);
        let null = self.builder.ins().iconst(self.pointer, 0);
        let missing = self.builder.ins().icmp(IntCC::Equal, state, null);
        self.branch_if(missing, self.fatal_arithmetic);
        let inline_slots = if grouped_uses_inline_fold(op.op, float) {
            let slots_fn = grouped.slots.ok_or("kernel grouped slots helper")?;
            Some(self.load_grouped_inline_slots(slots_fn, state)?)
        } else {
            None
        };

        // The walk: one term into one bucket per element.
        let index_variable = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(index_variable, zero);
        let walk_head = self.builder.create_block();
        let walk_body = self.builder.create_block();
        let walk_done = self.builder.create_block();
        self.builder.ins().jump(walk_head, &[]);
        self.builder.switch_to_block(walk_head);
        let index = self.builder.use_var(index_variable);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, total);
        self.builder
            .ins()
            .brif(more, walk_body, &[], walk_done, &[]);
        self.builder.switch_to_block(walk_body);
        self.builder.seal_block(walk_body);
        let index = self.builder.use_var(index_variable);
        let value = if let Some(term) = &term {
            self.element_term_value(&source, &extents, term, index)?
        } else {
            let (element, element_carrier) = self.load_tensor_cell(&source, index);
            if element_carrier.is_float() {
                self.widen_to_f64(element, element_carrier)?
            } else {
                element
            }
        };
        let value = match (float, self.builder.func.dfg.value_type(value)) {
            (false, ty) if ty != types::I64 => self.builder.ins().uextend(types::I64, value),
            _ => value,
        };
        // Coordinates, last axis fastest; then the row-major bucket of the keys.
        let mut coordinates = Vec::with_capacity(rank);
        if let [_] = extents.as_slice() {
            coordinates.push(index);
        } else {
            let mut rest = index;
            for extent in extents.iter().rev() {
                coordinates.push(self.builder.ins().urem(rest, *extent));
                rest = self.builder.ins().udiv(rest, *extent);
            }
            coordinates.reverse();
        }
        let mut bucket = self.builder.ins().iconst(types::I64, 0);
        for ((callee, captures), dimension) in keys.iter().zip(&group.dimensions) {
            let params = callee.params.clone();
            if params.len() != captures.len() + coordinates.len() {
                return Err("kernel grouped reduce key arity".to_owned());
            }
            let mut call_args = self.capture_args(captures, &params)?;
            call_args.extend(coordinates.iter().copied());
            if callee.result != Carrier::Int {
                return Err("kernel grouped reduce key carrier".to_owned());
            }
            let key = self.call_helper(callee, call_args)?;
            let dimension = self.builder.ins().iconst(
                types::I64,
                i64::try_from(*dimension).map_err(|_| "kernel group extent")?,
            );
            // A negative key fails the unsigned compare, like the interpreter's index refusal.
            let outside =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, key, dimension);
            self.branch_if(outside, self.fatal_bounds);
            let scaled = self.builder.ins().imul(bucket, dimension);
            bucket = self.builder.ins().iadd(scaled, key);
        }
        if let Some(slots) = inline_slots {
            self.emit_grouped_inline_fold(op.op, float, slots, bucket, value)?;
        } else {
            let state = self.builder.use_var(self.grouped_state);
            let add = if float {
                grouped.add_f64.ok_or("kernel grouped float add helper")?
            } else {
                grouped.add_i64.ok_or("kernel grouped int add helper")?
            };
            let call = self.builder.ins().call(add, &[state, bucket, value]);
            let status = self.builder.inst_results(call)[0];
            let zero32 = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero32);
            self.branch_if(failed, self.fatal_arithmetic);
        }
        let index = self.builder.use_var(index_variable);
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(index, one);
        self.builder.def_var(index_variable, next);
        self.builder.ins().jump(walk_head, &[]);
        self.builder.seal_block(walk_head);
        self.builder.switch_to_block(walk_done);
        self.builder.seal_block(walk_done);

        // Store every bucket; an empty extremum bucket takes the identity.
        let cell_layout = cell_carrier(target.codec);
        let identity = if let Some(identity) = identity {
            let want = if float { Carrier::Float } else { Carrier::Int };
            Some(self.eval_operand_as(&identity, want)?)
        } else {
            None
        };
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let bucket_variable = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(bucket_variable, zero);
        let store_head = self.builder.create_block();
        let store_body = self.builder.create_block();
        let store_done = self.builder.create_block();
        self.builder.ins().jump(store_head, &[]);
        self.builder.switch_to_block(store_head);
        let bucket = self.builder.use_var(bucket_variable);
        let last = self.builder.ins().iconst(types::I64, bucket_count);
        let more = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, bucket, last);
        self.builder
            .ins()
            .brif(more, store_body, &[], store_done, &[]);
        self.builder.switch_to_block(store_body);
        self.builder.seal_block(store_body);
        let bucket = self.builder.use_var(bucket_variable);
        let state = self.builder.use_var(self.grouped_state);
        let address = self.builder.ins().stack_addr(self.pointer, slot, 0);
        let read = if float {
            grouped.result_f64
        } else {
            grouped.result_i64
        };
        let call = self.builder.ins().call(read, &[state, bucket, address]);
        let status = self.builder.inst_results(call)[0];
        let invalid = self.builder.ins().iconst(types::I32, 2);
        let broken = self.builder.ins().icmp(IntCC::Equal, status, invalid);
        self.branch_if(broken, self.fatal_arithmetic);
        let loaded = self.builder.ins().load(
            if float { types::F64 } else { types::I64 },
            MemFlagsData::new(),
            address,
            0,
        );
        let value = if let Some(identity) = identity {
            let one = self.builder.ins().iconst(types::I32, 1);
            let empty = self.builder.ins().icmp(IntCC::Equal, status, one);
            self.builder.ins().select(empty, identity, loaded)
        } else {
            // Only an extremum leaves a bucket empty, and it always carries an identity.
            let one = self.builder.ins().iconst(types::I32, 1);
            let empty = self.builder.ins().icmp(IntCC::Equal, status, one);
            self.branch_if(empty, self.fatal_arithmetic);
            loaded
        };
        let value = self.coerce(
            value,
            if float { Carrier::Float } else { Carrier::Int },
            cell_layout,
        )?;
        self.store_tensor_cell(&target, bucket, value);
        let one = self.builder.ins().iconst(types::I64, 1);
        let next = self.builder.ins().iadd(bucket, one);
        self.builder.def_var(bucket_variable, next);
        self.builder.ins().jump(store_head, &[]);
        self.builder.seal_block(store_head);
        self.builder.switch_to_block(store_done);
        self.builder.seal_block(store_done);

        // Release the state; the exits release whatever is still live.
        let state = self.builder.use_var(self.grouped_state);
        self.builder.ins().call(grouped.free, &[state]);
        let null = self.builder.ins().iconst(self.pointer, 0);
        self.builder.def_var(self.grouped_state, null);
        Ok(())
    }

    /// Fetch raw bucket buffers once before an inline grouped fold loop; any nonzero status
    /// branches to `fatal_arithmetic` (which releases the live grouped state).
    fn load_grouped_inline_slots(
        &mut self,
        slots_fn: cranelift_codegen::ir::FuncRef,
        state: Value,
    ) -> Result<GroupedInlineSlots, String> {
        let word = self.pointer.bytes();
        let align = u8::try_from(word.trailing_zeros()).map_err(|_| "pointer alignment")?;
        let stack_slot =
            self.builder
                .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                    cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                    word * 3,
                    align,
                ));
        let word_i32 = i32::try_from(word).map_err(|_| "pointer width")?;
        let out_values = self.builder.ins().stack_addr(self.pointer, stack_slot, 0);
        let out_seen = self
            .builder
            .ins()
            .stack_addr(self.pointer, stack_slot, word_i32);
        let out_len = self
            .builder
            .ins()
            .stack_addr(self.pointer, stack_slot, word_i32 * 2);
        let call = self
            .builder
            .ins()
            .call(slots_fn, &[state, out_values, out_seen, out_len]);
        let status = self.builder.inst_results(call)[0];
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero32);
        self.branch_if(failed, self.fatal_arithmetic);
        let flags = MemFlagsData::new();
        let values_ptr = self.builder.ins().load(self.pointer, flags, out_values, 0);
        let seen_ptr = self.builder.ins().load(self.pointer, flags, out_seen, 0);
        let raw_len = self.builder.ins().load(self.pointer, flags, out_len, 0);
        let len = if self.pointer == types::I64 {
            raw_len
        } else {
            self.builder.ins().uextend(types::I64, raw_len)
        };
        Ok(GroupedInlineSlots {
            values_ptr,
            seen_ptr,
            len,
        })
    }

    /// Fold one term inline into a grouped bucket buffer exposed by `faber_grouped_slots`.
    ///
    /// Matches `grouped.rs` exactly: unsigned `bucket < len` bounds check, overflow-checked
    /// `IntSum`/`Count`, and `seen`-gated `IntExtremum`/`FloatExtremum` (keeping the earlier
    /// value on ties, with a number beating NaN).
    fn emit_grouped_inline_fold(
        &mut self,
        op: radix_mir::MirReduceOp,
        float: bool,
        slots: GroupedInlineSlots,
        bucket: Value,
        value: Value,
    ) -> Result<(), String> {
        use radix_mir::MirReduceOp;
        let out_of_range =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, bucket, slots.len);
        self.branch_if(out_of_range, self.fatal_arithmetic);

        let bucket_offset = if self.pointer == types::I64 {
            bucket
        } else {
            self.builder.ins().ireduce(self.pointer, bucket)
        };
        let value_offset = self.builder.ins().ishl_imm_u(bucket_offset, 3);
        let value_addr = self.builder.ins().iadd(slots.values_ptr, value_offset);
        let flags = MemFlagsData::new();

        match (op, float) {
            (MirReduceOp::Sum, false) => {
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let (sum, overflow) = self.builder.ins().sadd_overflow(current, value);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
                self.branch_if(failed, self.fatal_arithmetic);
                self.builder.ins().store(flags, sum, value_addr, 0);
            }
            (MirReduceOp::Count, false) => {
                let zero64 = self.builder.ins().iconst(types::I64, 0);
                let nonzero = self.builder.ins().icmp(IntCC::NotEqual, value, zero64);
                let increment = self.builder.ins().uextend(types::I64, nonzero);
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let (sum, overflow) = self.builder.ins().sadd_overflow(current, increment);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero8);
                self.branch_if(failed, self.fatal_arithmetic);
                self.builder.ins().store(flags, sum, value_addr, 0);
            }
            (MirReduceOp::Max | MirReduceOp::Min, false) => {
                let take_greater = op == MirReduceOp::Max;
                let seen_addr = self.builder.ins().iadd(slots.seen_ptr, bucket_offset);
                let seen_byte = self.builder.ins().load(types::I8, flags, seen_addr, 0);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let already_seen = self.builder.ins().icmp(IntCC::NotEqual, seen_byte, zero8);
                let current = self.builder.ins().load(types::I64, flags, value_addr, 0);
                let combined = if take_greater {
                    self.builder.ins().smax(current, value)
                } else {
                    self.builder.ins().smin(current, value)
                };
                let next = self.builder.ins().select(already_seen, combined, value);
                self.builder.ins().store(flags, next, value_addr, 0);
                let one8 = self.builder.ins().iconst(types::I8, 1);
                self.builder.ins().store(flags, one8, seen_addr, 0);
            }
            (MirReduceOp::Max | MirReduceOp::Min, true) => {
                let take_greater = op == MirReduceOp::Max;
                let seen_addr = self.builder.ins().iadd(slots.seen_ptr, bucket_offset);
                let seen_byte = self.builder.ins().load(types::I8, flags, seen_addr, 0);
                let zero8 = self.builder.ins().iconst(types::I8, 0);
                let already_seen = self.builder.ins().icmp(IntCC::NotEqual, seen_byte, zero8);
                let current = self.builder.ins().load(types::F64, flags, value_addr, 0);
                let combined = self.extremum_float(current, value, take_greater);
                let next = self.builder.ins().select(already_seen, combined, value);
                self.builder.ins().store(flags, next, value_addr, 0);
                let one8 = self.builder.ins().iconst(types::I8, 1);
                self.builder.ins().store(flags, one8, seen_addr, 0);
            }
            _ => return Err("kernel grouped inline fold operator".to_owned()),
        }
        Ok(())
    }

    /// The value arguments of a helper's captures: a captured tensor (`None` carrier) passes no
    /// value, since the helper reads it through the argument descriptors.
    fn capture_args(
        &mut self,
        captures: &[MirOperand],
        params: &[Option<Carrier>],
    ) -> Result<Vec<Value>, String> {
        let mut values = Vec::with_capacity(params.len() + 1);
        for (capture, want) in captures.iter().zip(params) {
            if let Some(want) = want {
                values.push(self.eval_operand_as(capture, *want)?);
            }
        }
        Ok(values)
    }

    /// Call a compiled internal helper (a reduce term or a group key) with its carrier arguments,
    /// relaying a fault the helper reports under this chunk's lane. A float result is widened to
    /// f64.
    fn call_helper(
        &mut self,
        callee: &TermRef,
        mut call_args: Vec<Value>,
    ) -> Result<Value, String> {
        // The fault-status word lives in a stack slot the helper writes on a
        // guard; zero it before every call and relay a nonzero word.
        let slot = self
            .builder
            .create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                12,
                4,
            ));
        let slot_addr = self.builder.ins().stack_addr(types::I64, slot, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .store(MemFlagsData::new(), zero32, slot_addr, 0);
        if callee.takes_args {
            call_args.push(self.args_ptr());
        }
        call_args.push(slot_addr);
        let result = self.builder.ins().call(callee.func, &call_args);
        let result = self.builder.inst_results(result)[0];
        let result = if callee.result.is_float() {
            self.widen_to_f64(result, callee.result)?
        } else {
            result
        };
        if callee.faults {
            let faulted = self
                .builder
                .ins()
                .load(types::I32, MemFlagsData::new(), slot_addr, 0);
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, faulted, zero);
            let relay = self.builder.create_block();
            let continue_block = self.builder.create_block();
            self.builder
                .ins()
                .brif(failed, relay, &[], continue_block, &[]);
            self.builder.switch_to_block(continue_block);
            self.builder.seal_block(continue_block);
            self.builder.switch_to_block(relay);
            // Relay the helper's kind and detail words under this chunk's
            // lane; the run_native_chunk wrapper turns them into delivery.
            let status = self.status_ptr();
            let flags = MemFlagsData::new();
            let lane = self.builder.use_var(self.lane);
            let lane32 = self.builder.ins().ireduce(types::I32, lane);
            self.builder.ins().store(flags, faulted, status, 0);
            self.builder.ins().store(flags, lane32, status, 4);
            let detail = self
                .builder
                .ins()
                .load(types::I32, MemFlagsData::new(), slot_addr, 8);
            self.builder.ins().store(flags, detail, status, 8);
            self.release_grouped_state();
            self.builder.ins().return_(&[]);
            self.builder.seal_block(relay);
            // Emission continues on the path where the helper did not fault.
            self.builder.switch_to_block(continue_block);
        }
        Ok(result)
    }

    /// The float combine law of `filum_grid.rs`: sum/product round through
    /// binary32 when narrow; extrema keep the previous value on ties and a
    /// number beats NaN.
    fn combine_float(
        &mut self,
        op: radix_mir::MirReduceOp,
        previous: Value,
        next: Value,
        round_f32: bool,
    ) -> Result<Value, String> {
        use radix_mir::MirReduceOp;
        Ok(match op {
            MirReduceOp::Sum => {
                let sum = self.builder.ins().fadd(previous, next);
                if round_f32 { self.round_f32(sum) } else { sum }
            }
            MirReduceOp::Product => {
                let product = self.builder.ins().fmul(previous, next);
                if round_f32 {
                    self.round_f32(product)
                } else {
                    product
                }
            }
            MirReduceOp::Max => self.extremum_float(previous, next, true),
            MirReduceOp::Min => self.extremum_float(previous, next, false),
            _ => return Err("kernel float reduce operator".to_owned()),
        })
    }

    /// Integer combine with the checked add/product posture.
    fn combine_int(
        &mut self,
        op: radix_mir::MirReduceOp,
        previous: Value,
        next: Value,
    ) -> Result<Value, String> {
        use radix_mir::MirReduceOp;
        Ok(match op {
            MirReduceOp::Sum => {
                let (sum, overflow) = self.builder.ins().sadd_overflow(previous, next);
                let zero = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero);
                self.branch_if(failed, self.fatal_arithmetic);
                sum
            }
            MirReduceOp::Product => {
                let (product, overflow) = self.builder.ins().smul_overflow(previous, next);
                let zero = self.builder.ins().iconst(types::I8, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, overflow, zero);
                self.branch_if(failed, self.fatal_arithmetic);
                product
            }
            MirReduceOp::Max => self.extremum_int(previous, next, true),
            MirReduceOp::Min => self.extremum_int(previous, next, false),
            _ => return Err("kernel integer reduce operator".to_owned()),
        })
    }

    fn lower_terminator(&mut self, terminator: &MirTerminatorKind) -> Result<(), String> {
        match terminator {
            MirTerminatorKind::Return(None) => {
                match self.entry_abi {
                    EntryAbi::Chunk { .. } => {
                        self.builder.ins().jump(self.lane_next, &[]);
                    }
                    EntryAbi::Internal { .. } => {
                        self.builder.ins().return_(&[]);
                    }
                }
                Ok(())
            }
            MirTerminatorKind::Return(Some(operand)) => match self.entry_abi {
                EntryAbi::Chunk { .. } => {
                    let Some(output) = self.output.as_ref().map(owned_binding) else {
                        return Err("kernel lane return value".to_owned());
                    };
                    // A rank-r arg reduction returns its winner's coordinate tuple through
                    // the result buffer's r cells, one coordinate each.
                    if let Some(coordinates) = operand_slot(operand)
                        .and_then(|slot| self.arg_coordinates.get(&slot).cloned())
                    {
                        for (cell, coordinate) in coordinates.iter().enumerate() {
                            let cell = i64::try_from(cell)
                                .map(|cell| self.builder.ins().iconst(types::I64, cell))
                                .map_err(|_| "kernel arg coordinate cell".to_owned())?;
                            let value = self.builder.use_var(*coordinate);
                            self.store_tensor_cell(&output, cell, value);
                        }
                        self.builder.ins().jump(self.lane_next, &[]);
                        return Ok(());
                    }
                    // A bulk operation wrote the output buffer itself.
                    if !operand_temp(operand)
                        .is_some_and(|temp| self.bulk_targets.contains_key(&temp))
                    {
                        if let Some(expression) = self.tensor_operand(operand) {
                            self.emit_tensor_expression(&output, &expression)?;
                        } else {
                            let value =
                                self.eval_operand_as(operand, cell_carrier(output.codec))?;
                            let zero = self.builder.ins().iconst(types::I64, 0);
                            self.store_tensor_cell(&output, zero, value);
                        }
                    }
                    self.builder.ins().jump(self.lane_next, &[]);
                    Ok(())
                }
                EntryAbi::Internal { .. } => {
                    let want = carrier_of(self.types, self.function.return_ty)?;
                    let value = self.eval_operand_as(operand, want)?;
                    self.builder.ins().return_(&[value]);
                    Ok(())
                }
            },
            MirTerminatorKind::Goto(target) => {
                self.builder.ins().jump(self.blocks[target], &[]);
                Ok(())
            }
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => {
                let (condition, carrier) = self.eval_operand(condition)?;
                if carrier != Carrier::Bool {
                    return Err("kernel branch condition carrier".to_owned());
                }
                let then_block = self.blocks[then_block];
                let else_block = self.blocks[else_block];
                self.builder
                    .ins()
                    .brif(condition, then_block, &[], else_block, &[]);
                Ok(())
            }
            MirTerminatorKind::Switch {
                value,
                cases,
                default,
            } => {
                let (value, carrier) = self.eval_operand(value)?;
                if carrier != Carrier::Int {
                    return Err("kernel switch carrier".to_owned());
                }
                let default_block = self.blocks[default];
                // Compare-and-branch chain: kernel dispatch arms are few.
                for case in cases {
                    let mismatch = self.builder.create_block();
                    let MirConstant::Int(constant) = case.value else {
                        return Err("kernel switch case constant".to_owned());
                    };
                    let case_value = self.builder.ins().iconst(types::I64, constant);
                    let equal = self.builder.ins().icmp(IntCC::Equal, value, case_value);
                    let target = self.blocks[&case.target];
                    self.builder.ins().brif(equal, target, &[], mismatch, &[]);
                    self.builder.switch_to_block(mismatch);
                    self.builder.seal_block(mismatch);
                }
                self.builder.ins().jump(default_block, &[]);
                Ok(())
            }
            MirTerminatorKind::ReturnError(operand) => self.lower_throw(operand),
            // Only a panic's block ends here, and the panic already left the
            // lane: this is the dead block after its exit.
            MirTerminatorKind::Unreachable => {
                self.builder.ins().jump(self.fatal_arithmetic, &[]);
                Ok(())
            }
            MirTerminatorKind::TryCall { .. } | MirTerminatorKind::ReturnThread => {
                Err("kernel body terminator".to_owned())
            }
        }
    }

    /// The exit of the checked run-time site being lowered: it names the
    /// site's slot and leaves through the record exit. `missing` is the
    /// refusal when the statement has no site.
    fn checked_exit(&mut self, missing: &str) -> Result<Block, String> {
        let Some(&slot) = self.checked.get(&self.current_statement) else {
            return Err(missing.to_owned());
        };
        self.faults_possible = true;
        let exit = self.builder.create_block();
        self.checked_exits.push((exit, slot));
        Ok(exit)
    }

    /// A thrown constant text matching a recoverable site ends the chunk with
    /// that site's status; a constant text with no site has no native form
    /// (the interpreter's fatal path owns it).
    fn lower_throw(&mut self, operand: &MirOperand) -> Result<(), String> {
        let symbol = self
            .text_operand(operand)
            .ok_or("kernel throw without constant text")?;
        let text = self.interner.resolve(symbol).to_owned();
        // SITE: recoverable pairs match by exact text, first pair wins.
        let Some(slot) = self
            .recoverable
            .iter()
            .find(|(_, site_text)| *site_text == text)
            .map(|(slot, _)| *slot)
        else {
            return Err(format!("kernel throw without recoverable site: {text}"));
        };
        let slot = self.builder.ins().iconst(types::I64, i64::from(slot));
        self.builder.def_var(self.fault_detail, slot);
        self.builder.ins().jump(self.recoverable_exit, &[]);
        Ok(())
    }

    // ---- Operand and place evaluation ----

    /// Move a value between float carriers: f64 to f32 is the interpreter's
    /// own binary32 rounding, f32 to f64 is exact. Any other pairing is a body
    /// shape this lowering does not model.
    fn coerce(&mut self, value: Value, from: Carrier, to: Carrier) -> Result<Value, String> {
        Ok(match (from, to) {
            _ if from == to => value,
            (Carrier::Float, Carrier::F32) => self.builder.ins().fdemote(types::F32, value),
            (Carrier::F32, Carrier::Float) => self.builder.ins().fpromote(types::F64, value),
            // A stored d64 mantissa into the exact intermediate: scale eight up to its scale.
            (Carrier::Int, Carrier::Wide(scale)) => {
                let wide = self.builder.ins().sextend(types::I128, value);
                self.rescale_wide(wide, 8, scale)?
            }
            (Carrier::Wide(from), Carrier::Wide(to)) if from < to => {
                self.rescale_wide(value, from, to)?
            }
            // The d64 store boundary: round the exact intermediate half-even to scale eight.
            (Carrier::Wide(scale), Carrier::Int) => self.round_wide_to_stored(value, scale)?,
            _ => return Err(format!("kernel carrier mismatch {from:?} to {to:?}")),
        })
    }

    /// A float value as an f64.
    fn widen_to_f64(&mut self, value: Value, carrier: Carrier) -> Result<Value, String> {
        self.coerce(value, carrier, Carrier::Float)
    }

    /// An operand as `target`; a float literal folds straight to the target
    /// width instead of converting at run time.
    fn eval_operand_as(&mut self, operand: &MirOperand, target: Carrier) -> Result<Value, String> {
        if target == Carrier::F32
            && let MirOperand::Constant(MirConstant::Float(literal)) = operand
        {
            return Ok(self.f32_literal(*literal));
        }
        let (value, carrier) = self.eval_operand(operand)?;
        self.coerce(value, carrier, target)
    }

    /// A value as `target`, folding literals like [`Self::eval_operand_as`].
    fn lower_value_as(&mut self, value: &MirValue, target: Carrier) -> Result<Value, String> {
        if let MirValueKind::Operand(operand) = &value.kind {
            return self.eval_operand_as(operand, target);
        }
        let (computed, carrier) = self.lower_value(value)?;
        self.coerce(computed, carrier, target)
    }

    fn eval_operand(&mut self, operand: &MirOperand) -> Result<Scalar, String> {
        match operand {
            MirOperand::Constant(constant) => self.eval_constant(constant),
            MirOperand::Place(place) => self.eval_place(place),
            MirOperand::Temp(temp) => self.use_slot(SlotKey::Temp(*temp)),
            MirOperand::Value(id) => self
                .statement_values
                .get(id)
                .copied()
                .ok_or_else(|| "value read before its defining statement".to_owned()),
        }
    }

    fn eval_constant(&mut self, constant: &MirConstant) -> Result<Scalar, String> {
        match constant {
            MirConstant::Int(value) => {
                Ok((self.builder.ins().iconst(types::I64, *value), Carrier::Int))
            }
            MirConstant::UInt(value) => Ok((
                self.builder
                    .ins()
                    .iconst(types::I64, i64::from_ne_bytes(value.to_ne_bytes())),
                Carrier::Int,
            )),
            MirConstant::Float(value) => Ok((self.builder.ins().f64const(*value), Carrier::Float)),
            MirConstant::Bool(value) => Ok((
                self.builder.ins().iconst(types::I8, i64::from(*value)),
                Carrier::Bool,
            )),
            _ => Err("kernel body constant".to_owned()),
        }
    }

    fn eval_place(&mut self, place: &MirPlace) -> Result<Scalar, String> {
        if let MirPlaceBase::Local(local) = place.base
            && let Some(fields) = self.genus_params.get(&local)
        {
            let [radix_mir::MirProjection::Field(name)] = place.projections.as_slice() else {
                return Err("kernel genus parameter projection".to_owned());
            };
            return fields
                .iter()
                .find(|(field, _)| field == name)
                .map(|(_, scalar)| *scalar)
                .ok_or_else(|| "kernel genus parameter field".to_owned());
        }
        if !place.projections.is_empty() && self.aggregates.contains_key(&Self::slot_key(place)) {
            return self.eval_aggregate_projection(place);
        }
        // Tensor read: one flat index projection on a tensor parameter.
        if place.projections.len() == 1
            && let Some(binding) = self.tensor_binding_of(place)
        {
            let owned = owned_binding(binding);
            let index = self.tensor_projection_index(&place.projections[0])?;
            return Ok(self.load_tensor_cell(&owned, index));
        }
        if !place.projections.is_empty() {
            return Err("kernel body place projection".to_owned());
        }
        let key = Self::slot_key(place);
        self.use_slot(key)
    }

    fn tensor_projection_index(&mut self, projection: &MirProjection) -> Result<Value, String> {
        match projection {
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                self.eval_int_operand(operand)
            }
            // Register-vector accesses are literal lanes, stored contiguously in
            // the packed CPU parameter ABI just like tensor cells.
            MirProjection::VectorLane(lane) => {
                Ok(self.builder.ins().iconst(types::I64, i64::from(*lane)))
            }
            _ => Err("kernel tensor projection".to_owned()),
        }
    }

    fn eval_int_operand(&mut self, operand: &MirOperand) -> Result<Value, String> {
        let (value, carrier) = self.eval_operand(operand)?;
        if carrier != Carrier::Int {
            return Err("tensor index carrier".to_owned());
        }
        Ok(value)
    }

    fn eval_tensor_extent(&mut self, tensor: &MirOperand, axis: u32) -> Result<Scalar, String> {
        let MirOperand::Place(place) = tensor else {
            return Err("tensor extent base".to_owned());
        };
        let owned = self
            .tensor_binding_of(place)
            .map(owned_binding)
            .ok_or("extent of non-tensor")?;
        let axis_index = usize::try_from(axis).map_err(|_| "tensor axis".to_owned())?;
        let extent_binding = owned
            .extent_args
            .get(axis_index)
            .copied()
            .ok_or("tensor axis extent binding".to_owned())?;
        let extent = self.load_u32_binding(extent_binding);
        Ok((self.builder.ins().uextend(types::I64, extent), Carrier::Int))
    }

    fn use_slot(&mut self, key: SlotKey) -> Result<Scalar, String> {
        let (variable, carrier) = self
            .slots
            .get(&key)
            .copied()
            .ok_or_else(|| format!("read of undeclared slot {key:?}"))?;
        Ok((self.builder.use_var(variable), carrier))
    }

    fn slot_key(place: &MirPlace) -> SlotKey {
        match place.base {
            MirPlaceBase::Local(local) => SlotKey::Local(local),
            MirPlaceBase::Temp(temp) => SlotKey::Temp(temp),
        }
    }

    fn store_slot(
        &mut self,
        place: &MirPlace,
        value: Value,
        carrier: Carrier,
    ) -> Result<(), String> {
        if !place.projections.is_empty() {
            return Err("kernel store projection".to_owned());
        }
        let key = Self::slot_key(place);
        let (variable, slot_carrier) = self
            .slots
            .get(&key)
            .copied()
            .ok_or("store to undeclared slot")?;
        let value = self.coerce(value, carrier, slot_carrier)?;
        let ty = self.place_type(place)?;
        let value = self.reduce_wrapping_store(value, ty);
        let value = match self.types.get(ty.semantic_id()) {
            SemanticType::SizedNumeric(Primitive::Float, NumericWidth::BF16) => {
                let bits = self.bf16_bits(value);
                let bits = self.builder.ins().ishl_imm_u(bits, 16);
                let narrow = self
                    .builder
                    .ins()
                    .bitcast(types::F32, MemFlagsData::new(), bits);
                self.builder.ins().fpromote(types::F64, narrow)
            }
            SemanticType::SizedNumeric(Primitive::Float, NumericWidth::F16) => {
                let bits = self.f16_bits(value);
                let call = self.builder.ins().call(self.libm.half_to_f32, &[bits]);
                let narrow = self.builder.inst_results(call)[0];
                self.builder.ins().fpromote(types::F64, narrow)
            }
            _ => value,
        };
        self.builder.def_var(variable, value);
        Ok(())
    }

    /// Apply a modular word's reduction when a scalar local or temporary is stored.
    /// Kernel arithmetic uses the shared i64 carrier, so omitting this boundary leaves values
    /// wider than their declared word and changes later conversions and decisions.
    fn reduce_wrapping_store(&mut self, value: Value, ty: MirType) -> Value {
        let mut id = ty.semantic_id();
        while let SemanticType::Alias(_, inner) = self.types.get(id) {
            id = *inner;
        }
        let SemanticType::ModularWord(width) = self.types.get(id) else {
            return value;
        };
        let Some((lo, hi)) = width.integer_range() else {
            return value;
        };
        let bits = (hi - lo + 1).trailing_zeros();
        if bits == 64 {
            return value;
        }
        let mask = self
            .builder
            .ins()
            .iconst(types::I64, i64::MAX >> (63 - bits));
        let reduced = self.builder.ins().band(value, mask);
        if width.is_signed_int() {
            let shift = i64::from(64 - bits);
            let raised = self.builder.ins().ishl_imm_u(reduced, shift);
            self.builder.ins().sshr_imm_u(raised, shift)
        } else {
            reduced
        }
    }

    /// Define a seeded builtin local when its carrier matches.
    fn def_local(&mut self, local: MirLocalId, value: Value, carrier: Carrier) {
        if let Some((variable, slot_carrier)) = self.slots.get(&SlotKey::Local(local)).copied()
            && slot_carrier == carrier
        {
            self.builder.def_var(variable, value);
        }
    }

    fn tensor_binding_of(&self, place: &MirPlace) -> Option<&TensorBinding> {
        if let MirPlaceBase::Local(local) = place.base {
            let local = self.tensor_aliases.get(&local).copied().unwrap_or(local);
            self.tensors.get(&local)
        } else {
            None
        }
    }

    /// Whether a local's declared type is a tensor family value.
    fn local_is_tensor(&self, local: MirLocalId) -> bool {
        self.function
            .locals
            .iter()
            .find(|slot| slot.id == local)
            .is_some_and(|slot| {
                matches!(
                    self.types.get(slot.ty.semantic_id()),
                    SemanticType::Tensor(..) | SemanticType::Matrix(..) | SemanticType::Sparse(..)
                )
            })
    }

    // ---- Binding access ----

    /// Decode one inline scalar binding into its carrier value.
    fn load_scalar_binding(&mut self, index: usize) -> Value {
        let codec = match &self.bindings[index] {
            BindingFact::Scalar { codec } => *codec,
            _ => CellCodec::I32,
        };
        let read_ptr = self.binding_read_ptr(index);
        self.load_cell(codec, read_ptr)
    }

    /// Load a typed cell from `address`, widening into the carrier.
    fn load_cell(&mut self, codec: CellCodec, address: Value) -> Value {
        match codec {
            CellCodec::F16 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I16, MemFlagsData::new(), address, 0);
                let bits = self.builder.ins().uextend(types::I32, cell);
                let call = self.builder.ins().call(self.libm.half_to_f32, &[bits]);
                let narrow = self.builder.inst_results(call)[0];
                self.builder.ins().fpromote(types::F64, narrow)
            }
            CellCodec::Bf16 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I16, MemFlagsData::new(), address, 0);
                let bits = self.builder.ins().uextend(types::I32, cell);
                let bits = self.builder.ins().ishl_imm_u(bits, 16);
                let narrow = self
                    .builder
                    .ins()
                    .bitcast(types::F32, MemFlagsData::new(), bits);
                self.builder.ins().fpromote(types::F64, narrow)
            }
            CellCodec::F32 => self
                .builder
                .ins()
                .load(types::F32, MemFlagsData::new(), address, 0),
            CellCodec::F64 => self
                .builder
                .ins()
                .load(types::F64, MemFlagsData::new(), address, 0),
            // A signed cell sign-extends into the exact i64 carrier; an unsigned
            // one zero-extends.
            CellCodec::I32 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I32, MemFlagsData::new(), address, 0);
                self.builder.ins().sextend(types::I64, cell)
            }
            CellCodec::U32 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I32, MemFlagsData::new(), address, 0);
                self.builder.ins().uextend(types::I64, cell)
            }
            CellCodec::I64 | CellCodec::U64 => {
                self.builder
                    .ins()
                    .load(types::I64, MemFlagsData::new(), address, 0)
            }
            CellCodec::I8 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlagsData::new(), address, 0);
                self.builder.ins().sextend(types::I64, cell)
            }
            CellCodec::U8 => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlagsData::new(), address, 0);
                self.builder.ins().uextend(types::I64, cell)
            }
            CellCodec::Bool => {
                let cell = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlagsData::new(), address, 0);
                let zero = self.builder.ins().iconst(types::I8, 0);
                self.builder.ins().icmp(IntCC::NotEqual, cell, zero)
            }
        }
    }

    /// Load a binding's little-endian u32 payload (scalar/extent bindings).
    fn load_u32_binding(&mut self, index: usize) -> Value {
        let read_ptr = self.binding_read_ptr(index);
        self.builder
            .ins()
            .load(types::I32, descriptor_flags(), read_ptr, 0)
    }

    /// Byte offset of binding `index`'s descriptor row.
    fn args_ptr(&mut self) -> Value {
        match self.entry_abi.args() {
            Some(args) => args,
            None => {
                self.missing_descriptor = true;
                self.builder.ins().iconst(self.pointer, 0)
            }
        }
    }

    fn status_ptr(&self) -> Value {
        self.entry_abi.status()
    }

    fn descriptor_offset(&mut self, index: usize) -> Value {
        let stride = std::mem::size_of::<PackedArgRepr>() as i64;
        let offset = i64::try_from(index).unwrap_or(i64::MAX) * stride;
        self.builder.ins().iconst(self.pointer, offset)
    }

    /// Load the read pointer of binding `index`.
    fn binding_read_ptr(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(self.pointer, descriptor_flags(), address, 0)
    }

    /// Load the scratch pointer of binding `index` (write targets only).
    fn binding_scratch_ptr(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(self.pointer, descriptor_flags(), address, 8)
    }

    /// Load the byte length of binding `index`.
    fn binding_len(&mut self, index: usize) -> Value {
        let base = self.args_ptr();
        let offset = self.descriptor_offset(index);
        let address = self.builder.ins().iadd(base, offset);
        self.builder
            .ins()
            .load(types::I64, descriptor_flags(), address, 16)
    }

    // ---- Tensor cell access ----

    /// Checked flat load: `0 <= index < total elements`, like `value_at`.
    fn load_tensor_cell(&mut self, binding: &TensorBinding, index: Value) -> Scalar {
        let total = self.total_elements(binding);
        self.bounds_guard(index, total);
        let base = self.cell_read_base(binding, index);
        self.load_cell_at(base, binding.codec, index)
    }

    /// Load through a selected base after the caller has proved the index in bounds.
    fn load_cell_at(&mut self, base: Value, codec: CellCodec, index: Value) -> Scalar {
        let address = self.cell_address(base, codec, index);
        let value = self.load_cell(codec, address);
        (value, cell_carrier(codec))
    }

    /// Checked flat store into the binding's private scratch. `value` already
    /// has the cell's carrier (callers coerce through `lower_value_as`).
    fn store_tensor_cell(&mut self, binding: &TensorBinding, index: Value, value: Value) {
        let total = self.total_elements(binding);
        self.bounds_guard(index, total);
        let base = self.binding_scratch_ptr(binding.binding);
        self.store_cell_at(base, binding.codec, index, value);
    }

    /// Store through a preselected base after the caller has proved the index in bounds.
    fn store_cell_at(&mut self, base: Value, codec: CellCodec, index: Value, value: Value) {
        let address = self.cell_address(base, codec, index);
        match codec {
            CellCodec::F16 => {
                let bits = self.f16_bits(value);
                let cell = self.builder.ins().ireduce(types::I16, bits);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), cell, address, 0);
            }
            CellCodec::Bf16 => {
                let high = self.bf16_bits(value);
                let cell = self.builder.ins().ireduce(types::I16, high);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), cell, address, 0);
            }
            // A binary32 cell takes the binary32 value as is: the store
            // boundary's rounding already happened when the value was made.
            CellCodec::F32 | CellCodec::F64 | CellCodec::I64 | CellCodec::U64 | CellCodec::Bool => {
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), value, address, 0);
            }
            CellCodec::I32 | CellCodec::U32 | CellCodec::I8 | CellCodec::U8 => {
                self.checked_int_store(codec, value, address);
            }
        }
    }

    /// The read base that is the same for every cell: the launch snapshot,
    /// or the binding's scratch when a whole call reads its own writes. A
    /// chunk row stripe makes the base move with the cell index and is not
    /// handled here (see [`Self::cell_read_base`]).
    fn index_free_read_base(&mut self, binding: &TensorBinding) -> Value {
        let base = self.binding_read_ptr(binding.binding);
        if self.reads_own_writes {
            let scratch = self.binding_scratch_ptr(binding.binding);
            let none = self.builder.ins().icmp_imm_s(IntCC::Equal, scratch, 0);
            self.builder.ins().select(none, base, scratch)
        } else {
            base
        }
    }

    /// The binding's cell access facts when its read base does not depend
    /// on the cell index; `None` when a chunk row stripe keeps the read
    /// base index-dependent and the caller must stay on the checked path.
    fn hoisted_binding(
        &mut self,
        binding: &TensorBinding,
        known_total: Option<Value>,
    ) -> Option<HoistedBinding> {
        if !self.reads_own_writes && self.row_stripes.contains_key(&binding.binding) {
            return None;
        }
        let read_base = self.index_free_read_base(binding);
        let write_base = self.binding_scratch_ptr(binding.binding);
        let total = known_total.unwrap_or_else(|| self.total_elements(binding));
        Some(HoistedBinding {
            read_base,
            write_base,
            codec: binding.codec,
            total,
        })
    }

    /// Base for cell `index` in the launch snapshot view; in a whole-call
    /// kernel, the write target's scratch when the binding has one.
    ///
    /// A lane reads the launch snapshot because no other lane's writes are
    /// visible to it. A whole call is one sequential body, so a read after a
    /// write of the same cell must see the write: its scratch is seeded whole
    /// from the snapshot (a whole call has no lane-write proof to window it), so
    /// it holds every cell's current value. A read-only binding has no scratch
    /// (a null pointer) and keeps the snapshot.
    fn cell_read_base(&mut self, binding: &TensorBinding, index: Value) -> Value {
        let mut base = self.index_free_read_base(binding);
        if !self.reads_own_writes
            && let Some(&(stride, offset)) = self.row_stripes.get(&binding.binding)
        {
            let lane = self.builder.use_var(self.lane);
            let stride_val = self.builder.ins().iconst(types::I64, stride);
            let mut row_start = self.builder.ins().imul(lane, stride_val);
            if offset != 0 {
                let offset_val = self.builder.ins().iconst(types::I64, offset);
                row_start = self.builder.ins().iadd(row_start, offset_val);
            }
            let rel = self.builder.ins().isub(index, row_start);
            let in_stripe = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, rel, stride_val);
            let scratch = self.binding_scratch_ptr(binding.binding);
            let none = self.builder.ins().icmp_imm_s(IntCC::Equal, scratch, 0);
            let scratch_or_read = self.builder.ins().select(none, base, scratch);
            base = self.builder.ins().select(in_stripe, scratch_or_read, base);
        }
        base
    }

    fn cell_address(&mut self, base: Value, codec: CellCodec, index: Value) -> Value {
        let stride = self
            .builder
            .ins()
            .iconst(types::I64, i64::from(codec.width()));
        let offset = self.builder.ins().imul(index, stride);
        self.builder.ins().iadd(base, offset)
    }

    /// Range-check an integer against the cell width, then store the low
    /// bytes. The interpreter's cell encode refuses out-of-range values, so a
    /// compiled body reports fatal arithmetic at the same store.
    fn checked_int_store(&mut self, codec: CellCodec, value: Value, address: Value) {
        let (low, high, cell_ty, signed) = match codec {
            CellCodec::I8 => (-128i64, 127i64, types::I8, true),
            CellCodec::U8 => (0, 255, types::I8, false),
            CellCodec::I32 => (-1 << 31, (1 << 31) - 1, types::I32, true),
            CellCodec::U32 => (0, (1 << 32) - 1, types::I32, false),
            _ => return,
        };
        let low = self.builder.ins().iconst(types::I64, low);
        let high = self.builder.ins().iconst(types::I64, high);
        let (cc_low, cc_high) = if signed {
            (IntCC::SignedLessThan, IntCC::SignedGreaterThan)
        } else {
            (IntCC::UnsignedLessThan, IntCC::UnsignedGreaterThan)
        };
        let too_low = self.builder.ins().icmp(cc_low, value, low);
        let too_high = self.builder.ins().icmp(cc_high, value, high);
        let out_of_range = self.builder.ins().bor(too_low, too_high);
        self.branch_if(out_of_range, self.fatal_arithmetic);
        let cell = self.builder.ins().ireduce(cell_ty, value);
        self.builder
            .ins()
            .store(MemFlagsData::new(), cell, address, 0);
    }

    /// Total element count of a tensor binding: byte length / cell width.
    fn total_elements(&mut self, binding: &TensorBinding) -> Value {
        let len = self.binding_len(binding.binding);
        let width = self
            .builder
            .ins()
            .iconst(types::I64, i64::from(binding.codec.width()));
        self.builder.ins().udiv(len, width)
    }

    /// Flat bounds guard against `total`; a negative index fails the unsigned
    /// compare exactly like the runner's `as_index` refusal.
    fn bounds_guard(&mut self, index: Value, total: Value) {
        // EDGE: `bnot` is bitwise, not logical, on flags; build the inverse
        // compare directly so a canonical boolean reaches `brif`.
        let out_of_range = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, index, total);
        self.branch_if(out_of_range, self.fatal_bounds);
    }

    /// IEEE binary16 (`f16`) slot rounding, matching the CPU runner's f32
    /// intermediate and nearest-even rounding.
    fn f16_bits(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        let call = self.builder.ins().call(self.libm.f32_to_half, &[narrow]);
        self.builder.inst_results(call)[0]
    }

    /// BF16 slot rounding, matching the CPU runner's f32 intermediate and
    /// nearest-even high-word rounding. NaNs retain a quiet payload instead
    /// of carrying into the infinity exponent.
    fn bf16_bits(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I32, MemFlagsData::new(), narrow);
        let high = self.builder.ins().ushr_imm_u(bits, 16);
        let odd = self.builder.ins().band_imm_u(high, 1);
        let round_bias = self.builder.ins().iadd_imm_u(odd, 0x7fff);
        let rounded = self.builder.ins().iadd(bits, round_bias);
        let rounded = self.builder.ins().ushr_imm_u(rounded, 16);
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let quiet = self.builder.ins().bor_imm_u(high, 0x40);
        self.builder.ins().select(nan, quiet, rounded)
    }

    /// Binary32 round trip of an f64 value.
    fn round_f32(&mut self, value: Value) -> Value {
        let narrow = self.builder.ins().fdemote(types::F32, value);
        self.builder.ins().fpromote(types::F64, narrow)
    }

    /// Round a computed f64 to a destination place's declared width.
    fn round_to_place(&mut self, value: Value, place: &MirPlace) -> Result<Scalar, String> {
        let ty = self.place_type(place)?;
        Ok(self.round_result(value, ty))
    }

    /// Round a computed f64 for a value type: binary32 for an `f32` type (the
    /// result is then an f32 value), otherwise the f64 as is.
    fn round_result(&mut self, value: Value, ty: MirType) -> Scalar {
        if rounds_f32(self.types, ty) {
            (self.builder.ins().fdemote(types::F32, value), Carrier::F32)
        } else {
            (value, Carrier::Float)
        }
    }

    fn place_type(&self, place: &MirPlace) -> Result<MirType, String> {
        match place.base {
            MirPlaceBase::Local(local) => self
                .function
                .locals
                .iter()
                .find(|slot| slot.id == local)
                .map(|slot| slot.ty)
                .ok_or_else(|| "place local type".to_owned()),
            MirPlaceBase::Temp(temp) => self
                .function
                .temp_ty(temp)
                .ok_or_else(|| "place temp type".to_owned()),
        }
    }
}

/// The temps that hold exact d64 intermediates, each with the scale it carries: every temp a
/// d64 product or quotient lands in, and every temp a d64 sum, difference, negation or copy of
/// one of those lands in. A product of stored values is at scale sixteen, an intermediate times
/// a stored value adds eight, a sum takes the larger scale. Their value stays exact until a d64
/// store rounds it.
fn wide_d64_temps(function: &MirFunction, types: &TypeTable) -> FxHashMap<MirTempId, u8> {
    let temp_of = |operand: &MirOperand| match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            MirPlaceBase::Local(_) => None,
        },
        _ => None,
    };
    let mut wide: FxHashMap<MirTempId, u8> = FxHashMap::default();
    loop {
        let before = wide.clone();
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let MirPlaceBase::Temp(destination) = place.base else {
                continue;
            };
            if !place.projections.is_empty() || !is_d64(types, value.ty) {
                continue;
            }
            let scale_of =
                |operand: &MirOperand| temp_of(operand).and_then(|t| wide.get(&t).copied());
            let scale = match &value.kind {
                MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs,
                    rhs,
                } => Some(match (scale_of(lhs), scale_of(rhs)) {
                    (Some(scale), None) | (None, Some(scale)) => scale.saturating_add(8),
                    (Some(a), Some(b)) => a.saturating_add(b),
                    (None, None) => 16,
                }),
                MirValueKind::Binary {
                    op: MirBinOp::Div, ..
                } => Some(16),
                MirValueKind::Binary {
                    op: MirBinOp::Add | MirBinOp::Sub,
                    lhs,
                    rhs,
                } => match (scale_of(lhs), scale_of(rhs)) {
                    (None, None) => None,
                    (a, b) => Some(a.unwrap_or(8).max(b.unwrap_or(8))),
                },
                MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand,
                }
                | MirValueKind::Operand(operand) => scale_of(operand),
                _ => None,
            };
            if let Some(scale) = scale {
                let entry = wide.entry(destination).or_insert(scale);
                *entry = (*entry).max(scale).min(64);
            }
        }
        if wide == before {
            return wide;
        }
    }
}

/// For each reduce helper, the launch binding behind each captured tensor parameter, by
/// parameter position: a term or key helper capturing one of the kernel's tensor parameters
/// reads it through that binding. Positions past the captures (coordinates, the element) and
/// value captures are `None`.
fn helper_tensor_bindings(
    function: &MirFunction,
    request: &LaneKernelRequest<'_>,
) -> FxHashMap<radix_mir::MirFunctionId, Vec<Option<usize>>> {
    let tensor_params: FxHashMap<MirLocalId, usize> = request
        .params
        .iter()
        .filter_map(|seed| match *seed {
            ParamSeed::Tensor { local, binding } => Some((local, binding)),
            _ => None,
        })
        .collect();
    let binding_of = |operand: &MirOperand| match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => tensor_params.get(&local).copied(),
            MirPlaceBase::Temp(_) => None,
        },
        _ => None,
    };
    let mut helpers = FxHashMap::default();
    let mut record = |captures: &[MirOperand], helper: Option<&MirOperand>| {
        if let Some(MirOperand::Constant(MirConstant::Function(id))) = helper {
            let bindings: Vec<Option<usize>> = captures.iter().map(&binding_of).collect();
            if bindings.iter().any(Option::is_some) {
                helpers.insert(*id, bindings);
            }
        }
    };
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        if let MirIntrinsic::Scan(op) = &call.intrinsic {
            let mut position = 1;
            let counts = std::iter::once(op.term_captures).chain(
                op.group
                    .iter()
                    .flat_map(|group| group.axes.iter().map(|axis| axis.captures)),
            );
            for count in counts {
                let count = usize_from_u32_saturating(count);
                if let Some(captures) = call.args.get(position..position + count) {
                    record(captures, call.args.get(position + count));
                }
                position += count + 1;
            }
            continue;
        }
        let MirIntrinsic::ThreadReduce(op) = &call.intrinsic else {
            continue;
        };
        let args = &call.args;
        let rank = op.coordinates.len();
        let term_operands = op
            .term_captures
            .map_or(0, |count| usize_from_u32_saturating(count) + 1);
        let group_operands = op.group.as_ref().map_or(0, |group| {
            group
                .keys
                .iter()
                .map(|key| usize_from_u32_saturating(key.captures) + 1)
                .sum::<usize>()
        });
        let Some(identity) = args
            .len()
            .checked_sub(1 + rank + term_operands + group_operands)
            .filter(|count| *count <= 1)
        else {
            continue;
        };
        if let Some(count) = op.term_captures {
            let start = 1 + rank + identity;
            let count = usize_from_u32_saturating(count);
            if let Some(captures) = args.get(start..start + count) {
                record(captures, args.get(start + count));
            }
        }
        if let Some(group) = &op.group {
            let mut position = args.len() - group_operands;
            for key in &group.keys {
                let count = usize_from_u32_saturating(key.captures);
                if let Some(captures) = args.get(position..position + count) {
                    record(captures, args.get(position + count));
                }
                position += count + 1;
            }
        }
    }
    helpers
}

fn operand_slot(operand: &MirOperand) -> Option<SlotKey> {
    match operand {
        MirOperand::Temp(temp) => Some(SlotKey::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => {
            Some(KernelLowerer::slot_key(place))
        }
        _ => None,
    }
}

/// The temp an operand names directly or as an unprojected temp place.
fn operand_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            MirPlaceBase::Local(_) => None,
        },
        _ => None,
    }
}

/// The sink each grouped reduction or product temp ends up in: the output buffer when
/// returned, or the tensor parameter it is forwarded into whole (`out ⇇ expression`).
/// A result with neither destination is absent, and its bulk operation declines.
fn bulk_result_targets(
    function: &MirFunction,
    tensors: &FxHashMap<MirLocalId, TensorBinding>,
    output: Option<&TensorBinding>,
) -> FxHashMap<MirTempId, TensorBinding> {
    let mut targets = FxHashMap::default();
    let bulk: Vec<MirTempId> = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(op),
                        ..
                    },
            } if op.group.is_some() && destination.projections.is_empty() => {
                match destination.base {
                    MirPlaceBase::Temp(temp) => Some(temp),
                    MirPlaceBase::Local(_) => None,
                }
            }
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic:
                            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
                            | MirIntrinsic::Scan(_),
                        ..
                    },
            } if destination.projections.is_empty() => match destination.base {
                MirPlaceBase::Temp(temp) => Some(temp),
                MirPlaceBase::Local(_) => None,
            },
            _ => None,
        })
        .collect();
    for temp in bulk {
        // More than one consumer needs a materialized tensor, not a single
        // copy-elided sink. Never skip a second forward and leave stale data.
        let mut sinks = Vec::new();
        for block in &function.blocks {
            if matches!(&block.terminator.kind, MirTerminatorKind::Return(Some(operand))
                if operand_temp(operand) == Some(temp))
            {
                sinks.push(output);
            }
            for statement in &block.statements {
                if let MirStatementKind::Assign { place, value } = &statement.kind
                    && matches!(&value.kind, MirValueKind::Operand(operand)
                        if operand_temp(operand) == Some(temp))
                {
                    let sink = if place.projections.is_empty() {
                        match place.base {
                            MirPlaceBase::Local(local) => tensors.get(&local),
                            MirPlaceBase::Temp(_) => None,
                        }
                    } else {
                        None
                    };
                    sinks.push(sink);
                }
            }
        }
        if let [Some(binding)] = sinks.as_slice() {
            targets.insert(temp, owned_binding(binding));
        }
    }
    targets
}

/// Whether a finite `f64` value is exactly representable by the binary32 format.
fn is_exact_f32(value: f64) -> bool {
    let bits = value.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("f64 exponent fits i32");
    let fraction = bits & ((1_u64 << 52) - 1);
    if exponent == 0x7ff {
        return fraction == 0;
    }
    if exponent == 0 && fraction == 0 {
        return true;
    }
    let (significand, scale) = if exponent == 0 {
        (fraction, -1_074)
    } else {
        ((1_u64 << 52) | fraction, exponent - 1_023 - 52)
    };
    let trailing = significand.trailing_zeros();
    let significant_bits = (significand >> trailing).bit_width();
    let least_bit = scale + i32::try_from(trailing).expect("f64 significand trailing count fits");
    let greatest_bit =
        scale + i32::try_from(significant_bits - 1).expect("significand bit count fits");
    least_bit >= -149 && greatest_bit <= 127 && significant_bits <= 24
}

/// An owned copy of a tensor binding's facts, so emission can borrow the
/// lowerer mutably while using them.
fn owned_binding(binding: &TensorBinding) -> TensorBinding {
    TensorBinding {
        binding: binding.binding,
        codec: binding.codec,
        extent_args: binding.extent_args.clone(),
    }
}

/// Carrier of a scalar semantic type, or an error naming the unsupported slot.
fn carrier_of(table: &TypeTable, ty: MirType) -> Result<Carrier, String> {
    let mut id = table.peel_access_marker(ty.semantic_id()).1;
    while let SemanticType::Alias(_, inner) = table.get(id) {
        id = *inner;
    }
    match table.get(id) {
        SemanticType::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | SemanticType::SizedNumeric(Primitive::Int, _)
        | SemanticType::ModularWord(_)
        | SemanticType::SaturatingWord(_)
        | SemanticType::Bits(_) => Ok(Carrier::Int),
        SemanticType::SizedNumeric(Primitive::Float, NumericWidth::F32) => Ok(Carrier::F32),
        SemanticType::Primitive(Primitive::Float)
        | SemanticType::SizedNumeric(Primitive::Float, _)
        | SemanticType::PolicyFloat(_, _) => Ok(Carrier::Float),
        SemanticType::Primitive(Primitive::Bool) => Ok(Carrier::Bool),
        _ => Err(format!(
            "kernel body slot carrier: {:?}",
            table.get(ty.semantic_id())
        )),
    }
}

pub(super) fn type_is_unsigned(table: &TypeTable, ty: MirType) -> bool {
    let mut id = table.peel_access_marker(ty.semantic_id()).1;
    while let SemanticType::Alias(_, inner) = table.get(id) {
        id = *inner;
    }
    match table.get(id) {
        SemanticType::Primitive(Primitive::Unsigned) => true,
        SemanticType::SizedNumeric(Primitive::Int, width)
        | SemanticType::ModularWord(width)
        | SemanticType::SaturatingWord(width)
        | SemanticType::RangedInt { width, .. }
        | SemanticType::WitnessRangedInt { width, .. } => width.is_unsigned_int(),
        _ => false,
    }
}

/// A numeric literal as a scale-eight d64 mantissa, the way a stored d64 is read.
fn scaled_d64_literal(operand: &MirOperand) -> Option<i64> {
    const SCALE: i64 = 100_000_000;
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) => value.checked_mul(SCALE),
        MirOperand::Constant(MirConstant::UInt(value)) => {
            i64::try_from(*value).ok()?.checked_mul(SCALE)
        }
        MirOperand::Constant(MirConstant::Float(value)) if value.is_finite() => {
            let scaled = (*value * SCALE as f64).round();
            (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                .contains(&scaled)
                .then_some(scaled as i64)
        }
        _ => None,
    }
}

fn is_d64(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        table.get(ty.semantic_id()),
        SemanticType::SizedNumeric(Primitive::Int, NumericWidth::D64)
    )
}

/// Whether a declared float type carries the binary32 arithmetic law.
fn rounds_f32(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        table.get(ty.semantic_id()),
        SemanticType::SizedNumeric(
            Primitive::Float,
            NumericWidth::F32 | NumericWidth::F16 | NumericWidth::BF16
        )
    )
}

/// Native IEEE carrier (`f32` or `f64`) whose hardware FMA executes with one
/// rounding directly in `ty`. Narrow formats (`f16`, `bf16`, parametric floats)
/// return `None` so CLIF kernel lowering fails closed rather than double-rounding.
fn native_fma_carrier(table: &TypeTable, ty: MirType) -> Option<Carrier> {
    let mut id = ty.semantic_id();
    while let SemanticType::Alias(_, inner) = table.get(id) {
        id = *inner;
    }
    match table.get(id) {
        SemanticType::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | SemanticType::PolicyFloat(_, NumericWidth::F32) => Some(Carrier::F32),
        SemanticType::Primitive(Primitive::Float)
        | SemanticType::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | SemanticType::PolicyFloat(_, NumericWidth::F64) => Some(Carrier::Float),
        _ => None,
    }
}

/// Cell carrier of a codec.
fn cell_carrier(codec: CellCodec) -> Carrier {
    match codec {
        CellCodec::F32 => Carrier::F32,
        CellCodec::F16 | CellCodec::Bf16 | CellCodec::F64 => Carrier::Float,
        CellCodec::Bool => Carrier::Bool,
        _ => Carrier::Int,
    }
}

/// Scalar family of a conversion endpoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Family {
    /// Integer endpoint, exact in the i64 carrier.
    Int(NumericWidth),
    /// Float endpoint with its width.
    Float(NumericWidth),
}

fn semantic_family(table: &TypeTable, ty: MirType) -> Family {
    match table.get(ty.semantic_id()) {
        SemanticType::SizedNumeric(Primitive::Float, width) => Family::Float(*width),
        SemanticType::Primitive(Primitive::Float) => Family::Float(NumericWidth::F64),
        SemanticType::SizedNumeric(Primitive::Int, width) => Family::Int(*width),
        _ => Family::Int(NumericWidth::I64),
    }
}

/// Explicit float-to-integer rounding hints.
#[derive(Clone, Copy)]
enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

/// Resolve the first recognized rounding hint, truncating when none matches.
fn rounding_mode(interner: &Interner, params: &[Symbol]) -> Rounding {
    params
        .iter()
        .find_map(|param| match interner.resolve(*param) {
            "floor" => Some(Rounding::Floor),
            "ceil" => Some(Rounding::Ceil),
            "half_even" => Some(Rounding::HalfEven),
            "trunc" => Some(Rounding::Trunc),
            _ => None,
        })
        .unwrap_or(Rounding::Trunc)
}

/// Exact power-of-two bounds of an integer width as f64 compare limits: the
/// guard is `low <= rounded < high`, both bounds exact in binary64.
fn int_bounds_f64(width: NumericWidth) -> (f64, f64) {
    match width {
        NumericWidth::I8 => (-128.0, 128.0),
        NumericWidth::U8 => (0.0, 256.0),
        NumericWidth::I16 => (-32_768.0, 32_768.0),
        NumericWidth::U16 => (0.0, 65_536.0),
        NumericWidth::I32 => (-2_147_483_648.0, 2_147_483_648.0),
        NumericWidth::U32 => (0.0, 4_294_967_296.0),
        NumericWidth::I64 => (-9_223_372_036_854_775_808.0, 9_223_372_036_854_775_808.0),
        _ => (0.0, 18_446_744_073_709_551_616.0),
    }
}

/// Inclusive bounds of an integer width in the i64 carrier. A d64 rounded to scale zero is
/// below 10^11 in magnitude, so a 64-bit unsigned target needs only the sign check.
fn int_bounds_i64(width: NumericWidth) -> (i64, i64) {
    match width {
        NumericWidth::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        NumericWidth::U8 => (0, i64::from(u8::MAX)),
        NumericWidth::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        NumericWidth::U16 => (0, i64::from(u16::MAX)),
        NumericWidth::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        NumericWidth::U32 => (0, i64::from(u32::MAX)),
        NumericWidth::I64 => (i64::MIN, i64::MAX),
        _ => (0, i64::MAX),
    }
}

/// The variant path of an intrinsic without its operands, stable across type numbering:
/// `Collection(TensorMatMul)` stays whole, `Scan(MirScanOp { … })` becomes `Scan(MirScanOp)`.
fn intrinsic_variant_name(intrinsic: &MirIntrinsic) -> String {
    let text = format!("{intrinsic:?}");
    let Some(at) = text.find(" {") else {
        return text;
    };
    let head = &text[..at];
    let open = head
        .matches('(')
        .count()
        .saturating_sub(head.matches(')').count());
    format!("{head}{}", ")".repeat(open))
}
