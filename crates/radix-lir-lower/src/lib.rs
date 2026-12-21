//! MIR-to-LIR lowering. The lowered program names no target; WASM is not a LIR target.
//!
//! This crate owns the boundary between `radix-mir` (`ValidatedMir`) and `radix-lir`
//! (`Program`), mirroring `radix-kir-lower` on the device side. Unsupported MIR constructs
//! are refused by name via [`LowerError::Unsupported`] rather than silently mislowered.
//!
//! # Scalar vertical slice (v1)
//!
//! * **Storage**: MIR parameters, locals, and temporaries lower to function-local
//!   [`radix_lir::StackSlot`]s so arbitrary MIR CFGs stay SSA-valid without phi insertion;
//!   block-local [`radix_mir::MirValueId`]s stay directly in SSA [`radix_lir::ValId`]s.
//! * **Exact-and-fast integer arithmetic**: trapping `i64` `Add`/`Sub`/`Mul` emit native
//!   [`radix_lir::IntOvfOp`] checks branching to [`radix_lir::BlockHint::Cold`] trap blocks;
//!   `ModularWord` emits wrapping [`radix_lir::IntBinOp`]; `SaturatingWord` emits
//!   [`radix_lir::IntSatOp`]; integer `/` and `%` guard against zero divisors and emit
//!   flooring `SDivFloor`/`SRemFloor` (or `UDiv`/`URem` for unsigned). Shifts trap negative
//!   counts where the MIR evaluator traps (exact numbers, raw bits), convert the count to the
//!   shifted value's width, give wrapping words and raw bits their defined oversized-count
//!   results (all bits shifted out, or a floor at the sign bit), and apply the exact family's
//!   store policy on oversized counts (overflow trap or saturate).
//! * **Multi-return `⇥` error channel**: fallible MIR functions (`error_ty: Some(_)`) lower
//!   to 2-value [`radix_lir::CallConv::FaberFast`] returns `(payload, err_val)` and
//!   [`radix_mir::MirTerminatorKind::TryCall`] branches directly on the error lane.

use crate::aggregate::{LocalStorage, LoweredValue, ResolvedPlace, collect_referenced_value_ids};
use crate::layout::{
    AggregateLayoutKind, DataTable, ImportTable, ValueRepr, classify_repr_with_channels,
    collect_channel_handle_types,
};
use radix_hir::DefId;
use radix_lir::{
    BitOp, Block, BlockHint, BlockId, CallConv, CmpOp, Constant, ConvertOp, FloatBinOp, FuncId,
    Function, Inst, IntBinOp, IntOvfOp, IntSatOp, MemFlags, Op, Program, Sig, SlotId, SlotKind,
    StackSlot, Term, TrapKind, Ty, ValId, ValidationError, sexp, validate,
};
use radix_mir::{
    MirBinOp, MirBlockId, MirCallee, MirClosureEnvironment, MirClosureEnvironmentId, MirConstant,
    MirFunction, MirFunctionId, MirLocalId, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirUnOp, MirValidationContext,
    MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{BitsWidth, FloatPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Lowering configuration for [`lower_program_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerConfig {
    /// When `true`, prepend an explicit `arena: Ptr` parameter to every lowered function
    /// and runtime import.
    pub thread_arena: bool,
}

impl LowerConfig {
    /// Canonical native lowering configuration with explicit arena threading enabled.
    #[must_use]
    pub const fn canonical() -> Self {
        Self { thread_arena: true }
    }
}

impl Default for LowerConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

/// Extended options for [`lower_program_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerOptions<'a> {
    /// Core calling-convention configuration.
    pub config: LowerConfig,
    /// Optional generated `--help` text for the program's native CLI entry.
    pub cli_help: Option<&'a str>,
    /// When `true` and the program has an explicit `main` entry, drop functions
    /// statically unreachable from `main` before signature and body lowering.
    pub prune_unreachable: bool,
}

impl Default for LowerOptions<'_> {
    fn default() -> Self {
        Self {
            config: LowerConfig::default(),
            cli_help: None,
            prune_unreachable: false,
        }
    }
}

#[derive(Clone, Copy)]
struct EntryPrologue<'a> {
    display_tokens: Option<&'a radix_runtime_contract::display_tokens::DisplayTokens>,
    cli_help: Option<&'a str>,
}

fn compute_reachable_functions(
    program: &radix_mir::MirProgram,
    root: MirFunctionId,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    handler_targets: &HashMap<String, MirFunctionId>,
    interner: Option<&radix_lexer::Interner>,
) -> HashSet<MirFunctionId> {
    use radix_mir::visit::{MirVisitor, walk_callee, walk_operand, walk_runtime_call, walk_value};

    struct ReachableEdges<'a> {
        def_index: &'a HashMap<DefId, Vec<MirFunctionId>>,
        handler_targets: &'a HashMap<String, MirFunctionId>,
        interner: Option<&'a radix_lexer::Interner>,
        found: Vec<MirFunctionId>,
    }

    impl MirVisitor for ReachableEdges<'_> {
        fn visit_callee(&mut self, callee: &MirCallee) {
            match callee {
                MirCallee::Function(id) => self.found.push(*id),
                MirCallee::Definition { source, .. } => {
                    if let Some(ids) = self.def_index.get(source) {
                        self.found.extend(ids.iter().copied());
                    }
                }
                MirCallee::Closure(closure) => self.found.push(closure.function),
                MirCallee::Value(_) => {}
            }
            walk_callee(self, callee);
        }

        fn visit_value(&mut self, value: &MirValue) {
            if let MirValueKind::Closure(closure) = &value.kind {
                self.found.push(closure.function);
            }
            walk_value(self, value);
        }

        fn visit_operand(&mut self, operand: &MirOperand) {
            if let MirOperand::Constant(MirConstant::Function(id)) = operand {
                self.found.push(*id);
            }
            walk_operand(self, operand);
        }

        fn visit_runtime_call(&mut self, call: &radix_mir::MirRuntimeCall) {
            if let radix_mir::MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic {
                self.found.push(launch.body);
            }
            if let radix_mir::MirIntrinsic::CursorStream(stream) = &call.intrinsic
                && let Some(ids) = self.def_index.get(&stream.callee)
            {
                self.found.extend(ids.iter().copied());
            }
            if matches!(call.intrinsic, radix_mir::MirIntrinsic::ChannelOpen)
                && let [MirOperand::Constant(MirConstant::String(sym))] = call.args.as_slice()
                && let Some(interner) = self.interner
            {
                let route =
                    radix_lexer::string_literal::decode_textus_literal(interner.resolve(*sym));
                if let Some(&handler_id) = self.handler_targets.get(&route) {
                    self.found.push(handler_id);
                }
            }
            walk_runtime_call(self, call);
        }
    }

    let fn_by_id: HashMap<MirFunctionId, &MirFunction> =
        program.functions.iter().map(|f| (f.id, f)).collect();
    let mut seen = HashSet::new();
    let mut work = vec![root];
    while let Some(id) = work.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&func) = fn_by_id.get(&id) else {
            continue;
        };
        let mut edges = ReachableEdges {
            def_index,
            handler_targets,
            interner,
            found: Vec::new(),
        };
        edges.visit_function(func);
        work.extend(edges.found);
    }
    seen
}

/// Failure during `MIR -> LIR` lowering or post-lowering validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LowerError {
    /// The MIR program uses a construct not yet admitted by the scalar vertical slice
    /// or unsupported by the selected [`Target`].
    Unsupported {
        feature: &'static str,
        context: String,
    },
    UnknownFunction(MirFunctionId),
    UnknownBlock(MirBlockId),
    UnknownLocal(MirLocalId),
    UnknownTemp(MirTempId),
    UnknownValue(MirValueId),
    Validation(Vec<ValidationError>),
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { feature, context } => {
                write!(f, "unsupported MIR feature `{feature}` in {context}")
            }
            Self::UnknownFunction(id) => write!(f, "unknown MIR function fn{}", id.0),
            Self::UnknownBlock(id) => write!(f, "unknown MIR block bb{}", id.0),
            Self::UnknownLocal(id) => write!(f, "unknown MIR local l{}", id.0),
            Self::UnknownTemp(id) => write!(f, "unknown MIR temp t{}", id.0),
            Self::UnknownValue(id) => write!(f, "unknown MIR value v{}", id.0),
            Self::Validation(errs) => {
                if let Some(first) = errs.first() {
                    write!(
                        f,
                        "lowered LIR failed validation ({} error(s): {first})",
                        errs.len()
                    )
                } else {
                    write!(f, "lowered LIR failed validation (0 error(s))")
                }
            }
        }
    }
}

impl std::error::Error for LowerError {}

/// Scalar classification derived from a semantic [`Type`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarPolicy {
    TrappingSigned,
    TrappingUnsigned,
    WrappingSigned,
    WrappingUnsigned,
    SaturatingSigned,
    SaturatingUnsigned,
    Float,
    Bool,
    Bits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScalarInfo {
    ty: Ty,
    policy: ScalarPolicy,
    /// Mathematical width. Narrower than `ty` for `signed[W]` / `unsigned[W]` / `bits[W]`.
    bit_width: u16,
}

impl ScalarInfo {
    const fn is_unsigned(self) -> bool {
        matches!(
            self.policy,
            ScalarPolicy::TrappingUnsigned
                | ScalarPolicy::WrappingUnsigned
                | ScalarPolicy::SaturatingUnsigned
        )
    }

    /// Signed two's-complement carriers admit negative shift counts; unsigned
    /// words and raw-bits patterns are nonnegative by construction, so a count
    /// of that policy can never trip a sign guard.
    const fn count_can_be_negative(self) -> bool {
        matches!(
            self.policy,
            ScalarPolicy::TrappingSigned
                | ScalarPolicy::WrappingSigned
                | ScalarPolicy::SaturatingSigned
        )
    }

    const fn is_signed_int(self) -> bool {
        matches!(
            self.policy,
            ScalarPolicy::TrappingSigned
                | ScalarPolicy::WrappingSigned
                | ScalarPolicy::SaturatingSigned
        )
    }

    const fn is_raw_bits(self) -> bool {
        matches!(self.policy, ScalarPolicy::Bits)
    }

    /// Inclusive mathematical range of an integer or bits carrier representable in `i128`.
    fn int_range(self) -> Option<(i128, i128)> {
        let w = u32::from(self.bit_width);
        if w == 0 || w > 128 {
            return None;
        }
        if self.is_signed_int() {
            if w == 128 {
                return Some((i128::MIN, i128::MAX));
            }
            let min = -1i128 << (w - 1);
            let max = (1i128 << (w - 1)) - 1;
            Some((min, max))
        } else if self.is_unsigned()
            || self.is_raw_bits()
            || matches!(self.policy, ScalarPolicy::Bool)
        {
            if w >= 128 {
                return None;
            }
            Some((0, (1i128 << w) - 1))
        } else {
            None
        }
    }
}

fn carrier_ty(bits: u16) -> Option<Ty> {
    match bits {
        1..=8 => Some(Ty::I8),
        9..=16 => Some(Ty::I16),
        17..=32 => Some(Ty::I32),
        33..=64 => Some(Ty::I64),
        65..=128 => Some(Ty::I128),
        _ => None,
    }
}

fn scalar(ty: Ty, policy: ScalarPolicy, bit_width: u16) -> ScalarInfo {
    ScalarInfo {
        ty,
        policy,
        bit_width,
    }
}

/// Choose the widest integer carrier across operands and destination so narrower
/// destinations never truncate operands before exact or saturating computation.
fn widest_int_op_info(lhs: ScalarInfo, rhs: ScalarInfo, dst: ScalarInfo) -> ScalarInfo {
    let widest = [lhs.ty, rhs.ty, dst.ty]
        .into_iter()
        .max_by_key(|ty| ty.int_bits().unwrap_or(0))
        .unwrap_or(dst.ty);
    if widest == dst.ty {
        return dst;
    }
    let unsigned = lhs.is_unsigned() && rhs.is_unsigned();
    let policy = match (dst.policy, unsigned) {
        (ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned, true) => {
            ScalarPolicy::TrappingUnsigned
        }
        (ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned, false) => {
            ScalarPolicy::TrappingSigned
        }
        (ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned, true) => {
            ScalarPolicy::SaturatingUnsigned
        }
        (ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned, false) => {
            ScalarPolicy::SaturatingSigned
        }
        (ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned, true) => {
            ScalarPolicy::WrappingUnsigned
        }
        (ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned, false) => {
            ScalarPolicy::WrappingSigned
        }
        (other, _) => other,
    };
    let bits = u16::try_from(widest.int_bits().unwrap_or(64)).unwrap_or(64);
    scalar(widest, policy, bits)
}

pub(crate) fn classify_scalar_type(
    types: &TypeTable,
    ty_id: TypeId,
    context: &str,
) -> Result<ScalarInfo, LowerError> {
    match types.get(ty_id) {
        Type::Primitive(Primitive::Int) => Ok(scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64)),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64) => {
            Ok(scalar(Ty::F64, ScalarPolicy::Float, 64))
        }
        Type::Primitive(Primitive::Bool) => Ok(scalar(Ty::I8, ScalarPolicy::Bool, 1)),
        Type::SizedNumeric(Primitive::Int, width) => {
            classify_int_width(*width, false, false, context)
        }
        Type::ModularWord(width) => classify_int_width(*width, true, false, context),
        Type::SaturatingWord(width) => classify_int_width(*width, false, true, context),
        Type::RangedInt { policy, width, .. } => match policy {
            radix_types::IntPolicy::Trapping => classify_int_width(*width, false, false, context),
            radix_types::IntPolicy::Wrapping => classify_int_width(*width, true, false, context),
            radix_types::IntPolicy::Saturating => classify_int_width(*width, false, true, context),
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32) => {
            Ok(scalar(Ty::F32, ScalarPolicy::Float, 32))
        }
        Type::SizedNumeric(Primitive::Float, width)
        | Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. } => match width.float_format() {
            Some(radix_types::FloatFormat::F32) => Ok(scalar(Ty::F32, ScalarPolicy::Float, 32)),
            Some(fmt) => Ok(scalar(
                Ty::F64,
                ScalarPolicy::Float,
                u16::from(fmt.total_bits()),
            )),
            None => Err(LowerError::Unsupported {
                feature: "non-native-float-width",
                context: context.to_owned(),
            }),
        },
        Type::Bits(width) => classify_bits(*width, context),
        _ => Err(LowerError::Unsupported {
            feature: "non-scalar-type",
            context: context.to_owned(),
        }),
    }
}

fn classify_type(
    types: &TypeTable,
    mir_ty: MirType,
    context: &str,
) -> Result<Option<ScalarInfo>, LowerError> {
    let ty_id = mir_ty.semantic_id();
    match types.get(ty_id) {
        Type::Primitive(Primitive::Void | Primitive::Never) => Ok(None),
        _ => classify_scalar_type(types, ty_id, context).map(Some),
    }
}

fn refuse(feature: &'static str, context: &str) -> LowerError {
    LowerError::Unsupported {
        feature,
        context: context.to_owned(),
    }
}

fn classify_bits(width: BitsWidth, context: &str) -> Result<ScalarInfo, LowerError> {
    let bits = width.bits();
    if bits == 0 || bits > 64 {
        return Err(refuse("wide-bits-width", context));
    }
    let Some(ty) = carrier_ty(u16::try_from(bits).unwrap_or(0)) else {
        return Err(refuse("wide-bits-width", context));
    };
    Ok(scalar(
        ty,
        ScalarPolicy::Bits,
        u16::try_from(bits).unwrap_or(0),
    ))
}

fn classify_int_width(
    width: NumericWidth,
    wrapping: bool,
    saturating: bool,
    context: &str,
) -> Result<ScalarInfo, LowerError> {
    let (bits, unsigned) = match width {
        NumericWidth::I8 => (8, false),
        NumericWidth::I16 => (16, false),
        NumericWidth::I32 => (32, false),
        NumericWidth::I64 => (64, false),
        NumericWidth::U8 => (8, true),
        NumericWidth::U16 => (16, true),
        NumericWidth::U32 => (32, true),
        NumericWidth::U64 => (64, true),
        NumericWidth::SignedBits(w) if (2..=128).contains(&w) => (w, false),
        NumericWidth::UnsignedBits(w) if (1..=128).contains(&w) => (w, true),
        NumericWidth::SignedBits(w) | NumericWidth::UnsignedBits(w) if w > 128 => {
            return Err(refuse("wide-int-width", context));
        }
        NumericWidth::Inf => return Err(refuse("inf-int-width", context)),
        NumericWidth::D64 | NumericWidth::DecimalBits(_) => {
            return Err(refuse("decimal-width", context));
        }
        NumericWidth::F16
        | NumericWidth::BF16
        | NumericWidth::F32
        | NumericWidth::F64
        | NumericWidth::FloatBits(_) => return Err(refuse("non-native-float-width", context)),
        NumericWidth::SignedBits(_) | NumericWidth::UnsignedBits(_) => {
            return Err(refuse("non-native-int-width", context));
        }
    };
    let Some(ty) = carrier_ty(bits) else {
        return Err(refuse("wide-int-width", context));
    };
    let policy = match (wrapping, saturating, unsigned) {
        (true, _, false) => ScalarPolicy::WrappingSigned,
        (true, _, true) => ScalarPolicy::WrappingUnsigned,
        (_, true, false) => ScalarPolicy::SaturatingSigned,
        (_, true, true) => ScalarPolicy::SaturatingUnsigned,
        (false, false, false) => ScalarPolicy::TrappingSigned,
        (false, false, true) => ScalarPolicy::TrappingUnsigned,
    };
    Ok(scalar(ty, policy, bits))
}

pub(crate) fn zero_constant(ty: Ty) -> Constant {
    match ty {
        Ty::I8 => Constant::I8(0),
        Ty::I16 => Constant::I16(0),
        Ty::I32 => Constant::I32(0),
        Ty::I64 => Constant::I64(0),
        Ty::I128 => Constant::I128(0),
        Ty::F32 => Constant::F32(0.0),
        Ty::F64 => Constant::F64(0.0),
        Ty::Ptr | Ty::V128(_) => Constant::NullPtr,
    }
}

fn signed_min_constant(ty: Ty) -> Constant {
    match ty {
        Ty::I8 => Constant::I8(i8::MIN),
        Ty::I16 => Constant::I16(i16::MIN),
        Ty::I32 => Constant::I32(i32::MIN),
        Ty::I64 => Constant::I64(i64::MIN),
        Ty::I128 => Constant::I128(i128::MIN),
        _ => zero_constant(ty),
    }
}

fn signed_max_constant(ty: Ty) -> Constant {
    match ty {
        Ty::I8 => Constant::I8(i8::MAX),
        Ty::I16 => Constant::I16(i16::MAX),
        Ty::I32 => Constant::I32(i32::MAX),
        Ty::I64 => Constant::I64(i64::MAX),
        Ty::I128 => Constant::I128(i128::MAX),
        _ => zero_constant(ty),
    }
}

fn signed_neg_one_constant(ty: Ty) -> Constant {
    match ty {
        Ty::I8 => Constant::I8(-1),
        Ty::I16 => Constant::I16(-1),
        Ty::I32 => Constant::I32(-1),
        Ty::I64 => Constant::I64(-1),
        Ty::I128 => Constant::I128(-1),
        _ => zero_constant(ty),
    }
}

/// All-ones bit pattern for an unsigned word carried in a signed LIR integer type.
fn unsigned_max_constant(ty: Ty) -> Constant {
    signed_neg_one_constant(ty)
}

/// Smallest integer constant carrier for `ty` holding `value`.
///
/// Callers pass shift-width facts (a bit width or width minus one, at most 64),
/// which fit every integer carrier including `I8`; the `unwrap_or(0)` fallback
/// keeps the helper total for the float/pointer carriers it never sees, without
/// a panic path.
fn int_constant(ty: Ty, value: i64) -> Constant {
    match ty {
        Ty::I8 => Constant::I8(i8::try_from(value).unwrap_or(0)),
        Ty::I16 => Constant::I16(i16::try_from(value).unwrap_or(0)),
        Ty::I32 => Constant::I32(i32::try_from(value).unwrap_or(0)),
        Ty::I128 => Constant::I128(i128::from(value)),
        _ => Constant::I64(value),
    }
}

#[derive(Debug, Clone)]
struct FnSigInfo {
    lir_id: FuncId,
    sig: Sig,
    /// Full MIR parameter representations in MIR parameter order (including erased `Void`).
    param_reprs: Vec<ValueRepr>,
    /// Whether each MIR parameter crosses the ABI by copy-in/copy-out address (`MutRef`).
    param_by_ref: Vec<bool>,
    /// Semantic parameter types in MIR parameter order (for monomorphized overload selection).
    param_tys: Vec<TypeId>,
    ret_repr: ValueRepr,
    /// Physical aggregate returns are written into a caller-allocated trailing `OutParam` `Ptr`.
    ret_out: bool,
    err_repr: Option<ValueRepr>,
    /// Error payload is written through a trailing `OutParam` `Ptr` (physical errors, or when
    /// both a register normal result and an error payload are present).
    err_out: bool,
    /// Whether this function expects a hidden closure environment `Ptr` right after `arena`.
    has_closure_env: bool,
    /// Hidden environment local and descriptor ID when `has_closure_env` is true.
    env_local: Option<(MirLocalId, MirClosureEnvironmentId)>,
    /// Whether this function is a `@ cursor` / `fiunt` generator (hidden `collector: ptr` param).
    is_generator: bool,
}

/// Lower a [`ValidatedMir`] program to a validated [`Program`].
///
/// The same MIR lowers to the same LIR on every host. Target capability is a consumer check.
///
/// # Errors
/// Returns [`LowerError`] if the MIR program uses an unsupported construct or if the
/// lowered LIR fails validation.
pub fn lower_program(mir: &ValidatedMir<'_>) -> Result<Program, LowerError> {
    lower_program_with_config(mir, LowerConfig::default())
}

/// Lower a [`ValidatedMir`] program to a `+++ sexp lir` section string.
///
/// # Errors
/// Returns [`LowerError`] if lowering or validation fails.
pub fn lower_to_sexp(mir: &ValidatedMir<'_>) -> Result<String, LowerError> {
    let program = lower_program(mir)?;
    Ok(sexp::format_section(&program))
}

/// Lower a [`ValidatedMir`] program to a validated [`Program`] using explicit [`LowerConfig`].
///
/// # Errors
/// Returns [`LowerError`] if lowering or validation fails.
pub fn lower_program_with_config(
    mir: &ValidatedMir<'_>,
    config: LowerConfig,
) -> Result<Program, LowerError> {
    lower_program_with_options(
        mir,
        LowerOptions {
            config,
            ..LowerOptions::default()
        },
    )
}

/// Lower a [`ValidatedMir`] program to a validated [`Program`] using explicit [`LowerOptions`].
///
/// # Errors
/// Returns [`LowerError`] if lowering or validation fails.
pub fn lower_program_with_options(
    mir: &ValidatedMir<'_>,
    options: LowerOptions<'_>,
) -> Result<Program, LowerError> {
    let config = options.config;
    let mir_ctx = mir.validation();
    let types = mir_ctx.types.as_table();
    let interner = mir_ctx.interner.as_interner();

    let channel_handles = collect_channel_handle_types(mir.program(), mir_ctx);

    let mut fn_map: HashMap<MirFunctionId, FnSigInfo> = HashMap::new();
    let mut def_index: HashMap<DefId, Vec<MirFunctionId>> = HashMap::new();
    for func in &mir.program().functions {
        if let Some(source) = func.source {
            def_index.entry(source).or_default().push(func.id);
        }
    }
    let handler_targets: HashMap<String, MirFunctionId> = mir_ctx
        .ad_routes
        .iter()
        .filter_map(|(route, source)| {
            let ids = def_index.get(source)?;
            if ids.len() == 1 {
                Some((route.clone(), ids[0]))
            } else {
                None
            }
        })
        .collect();
    let handler_routes: HashSet<String> = mir_ctx.ad_routes.keys().cloned().collect();
    let explicit_main = runtime::find_explicit_main(mir.program(), types);
    let reachable = if options.prune_unreachable {
        explicit_main.map(|main_id| {
            compute_reachable_functions(
                mir.program(),
                main_id,
                &def_index,
                &handler_targets,
                interner,
            )
        })
    } else {
        None
    };
    let active_functions: Vec<&MirFunction> = mir
        .program()
        .functions
        .iter()
        .filter(|func| reachable.as_ref().is_none_or(|set| set.contains(&func.id)))
        .collect();
    let closure_envs: HashMap<MirClosureEnvironmentId, &MirClosureEnvironment> = mir_ctx
        .closure_environments
        .iter()
        .map(|(&id, env)| (id, env))
        .collect();
    let env_by_fn: HashMap<MirFunctionId, &MirClosureEnvironment> = mir_ctx
        .closure_environments
        .values()
        .map(|env| (env.function, env))
        .collect();
    for (idx, func) in active_functions.iter().copied().enumerate() {
        let name = func_name(func, interner);
        if func.shader_stage.is_some() {
            return Err(LowerError::Unsupported {
                feature: "shader-stage-function",
                context: name,
            });
        }

        let mut params = Vec::new();
        let mut param_reprs = Vec::with_capacity(func.params.len());
        let mut param_by_ref = Vec::with_capacity(func.params.len());
        let mut param_tys = Vec::with_capacity(func.params.len());
        if config.thread_arena {
            params.push(Ty::Ptr);
        }
        if func.is_generator {
            params.push(Ty::Ptr);
        }
        let env_info = env_by_fn.get(&func.id).copied();
        if env_info.is_some() {
            params.push(Ty::Ptr);
        }
        for param in &func.params {
            let repr = classify_repr_with_channels(mir_ctx, param.ty, &name, &channel_handles)?;
            if matches!(repr, ValueRepr::Never) {
                return Err(refuse("never-param", &name));
            }
            let by_ref = !func.is_generator
                && param.mode == MirParamMode::MutRef
                && !matches!(repr, ValueRepr::Void | ValueRepr::Nil);
            if by_ref {
                params.push(Ty::Ptr);
            } else {
                match &repr {
                    ValueRepr::Void | ValueRepr::Nil => {}
                    ValueRepr::Never => return Err(refuse("never-param", &name)),
                    ValueRepr::Scalar(info) => params.push(info.ty),
                    ValueRepr::Physical(_) | ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                        params.push(Ty::Ptr);
                    }
                }
            }
            param_reprs.push(repr);
            param_by_ref.push(by_ref);
            param_tys.push(param.ty.semantic_id());
        }

        let ret_repr =
            classify_repr_with_channels(mir_ctx, func.return_ty, &name, &channel_handles)?;
        let err_repr = match func.error_ty {
            Some(et) => match classify_repr_with_channels(mir_ctx, et, &name, &channel_handles)? {
                ValueRepr::Void | ValueRepr::Nil => None,
                ValueRepr::Never => return Err(refuse("never-error-type", &name)),
                other => Some(other),
            },
            None => None,
        };

        let ret_out = !func.is_generator && matches!(ret_repr, ValueRepr::Physical(_));
        if ret_out {
            params.push(Ty::Ptr);
        }
        let has_reg_ret = !func.is_generator
            && matches!(
                ret_repr,
                ValueRepr::Scalar(_) | ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_)
            );
        let err_out = match &err_repr {
            Some(ValueRepr::Physical(_)) => true,
            Some(_) => has_reg_ret,
            None => false,
        };
        if err_out {
            params.push(Ty::Ptr);
        }

        let mut rets = Vec::new();
        if !func.is_generator {
            match &ret_repr {
                ValueRepr::Scalar(r) => rets.push(r.ty),
                ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => rets.push(Ty::Ptr),
                ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
            }
        }
        if let Some(err) = &err_repr {
            if !err_out {
                match err {
                    ValueRepr::Scalar(e) => rets.push(e.ty),
                    ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => rets.push(Ty::Ptr),
                    ValueRepr::Physical(_)
                    | ValueRepr::Void
                    | ValueRepr::Nil
                    | ValueRepr::Never => {}
                }
            }
            rets.push(Ty::I8);
        }

        let lir_id = FuncId(u32::try_from(idx).unwrap_or(u32::MAX));
        fn_map.insert(
            func.id,
            FnSigInfo {
                lir_id,
                sig: Sig {
                    params,
                    rets,
                    cc: CallConv::FaberFast,
                },
                param_reprs,
                param_by_ref,
                param_tys,
                ret_repr,
                ret_out,
                err_repr,
                err_out,
                has_closure_env: env_info.is_some(),
                env_local: env_info.map(|env| (env.environment_local, env.id)),
                is_generator: func.is_generator,
            },
        );
    }

    let fn_names = runtime::assign_function_names(mir.program(), explicit_main, interner);
    let recursive_fns = lifecycle::compute_recursive_functions(mir.program(), &def_index);

    let mut data = DataTable::new();
    let mut imports = ImportTable::new(config.thread_arena);
    let mut functions = Vec::with_capacity(active_functions.len());
    let mut shim_map: HashMap<MirFunctionId, FuncId> = HashMap::new();
    let mut pending_shims: Vec<MirFunctionId> = Vec::new();
    let mut producer_map: HashMap<MirFunctionId, FuncId> = HashMap::new();
    let mut pending_producers: Vec<MirFunctionId> = Vec::new();
    let mut next_func_id = u32::try_from(active_functions.len()).unwrap_or(u32::MAX);
    for func in active_functions {
        let sig_info = &fn_map[&func.id];
        let assigned_name = fn_names
            .get(&func.id)
            .cloned()
            .unwrap_or_else(|| func_name(func, interner));
        let entry_prologue = if Some(func.id) == explicit_main && config.thread_arena {
            let display_tokens = mir_ctx.display_tokens.for_function(func.id);
            let cli_help = options.cli_help;
            if display_tokens.is_some() || cli_help.is_some() {
                Some(EntryPrologue {
                    display_tokens,
                    cli_help,
                })
            } else {
                None
            }
        } else {
            None
        };
        let lowered = lower_function(
            func,
            assigned_name,
            sig_info,
            &fn_map,
            &def_index,
            &closure_envs,
            &mut shim_map,
            &mut pending_shims,
            &mut producer_map,
            &mut pending_producers,
            &mut next_func_id,
            recursive_fns.contains(&func.id),
            entry_prologue,
            &channel_handles,
            &handler_targets,
            &handler_routes,
            mir_ctx,
            types,
            interner,
            &mut data,
            &mut imports,
            config,
        )?;
        functions.push(lowered);
    }
    for mir_fn_id in pending_shims {
        let shim_lir_id = shim_map[&mir_fn_id];
        let target_sig = &fn_map[&mir_fn_id];
        let target_name = fn_names.get(&mir_fn_id).map(String::as_str).unwrap_or("fn");
        functions.push(closures::build_value_shim(
            shim_lir_id,
            target_sig,
            target_name,
            config,
        ));
    }
    for gen_id in pending_producers {
        let trampoline_id = producer_map[&gen_id];
        functions.push(lifecycle::build_producer_trampoline(
            trampoline_id,
            gen_id,
            &fn_map,
            &mut imports,
        )?);
    }

    let entries = runtime::collect_entries(mir.program(), explicit_main, &fn_map, &fn_names);

    let program = Program {
        name: "faber_lir".to_owned(),
        data: data.into_vec(),
        imports: imports.into_vec(),
        functions,
        entries,
    };

    validate(&program).map_err(LowerError::Validation)?;
    Ok(program)
}

fn func_name(func: &MirFunction, interner: Option<&radix_lexer::Interner>) -> String {
    if let (Some(sym), Some(int)) = (func.name, interner) {
        int.resolve(sym).to_owned()
    } else {
        format!("fn_{}", func.id.0)
    }
}

pub(crate) struct BlockCursor {
    pub(crate) cur_bb_id: BlockId,
    pub(crate) cur_bb_params: Vec<(ValId, Ty)>,
    pub(crate) insts: Vec<Inst>,
    pub(crate) block_vals: HashMap<MirValueId, LoweredValue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ChannelSlot {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl ChannelSlot {
    pub(crate) fn from_place(place: &MirPlace) -> Option<Self> {
        if !place.projections.is_empty() {
            return None;
        }
        match place.base {
            MirPlaceBase::Local(id) => Some(Self::Local(id)),
            MirPlaceBase::Temp(id) => Some(Self::Temp(id)),
        }
    }

    pub(crate) fn from_operand(op: &MirOperand) -> Option<Self> {
        match op {
            MirOperand::Place(place) => Self::from_place(place),
            MirOperand::Temp(id) => Some(Self::Temp(*id)),
            _ => None,
        }
    }
}

pub(crate) struct FnLowerer<'a> {
    pub(crate) name: String,
    pub(crate) mir_ctx: &'a MirValidationContext<'a>,
    pub(crate) types: &'a TypeTable,
    pub(crate) fn_map: &'a HashMap<MirFunctionId, FnSigInfo>,
    pub(crate) def_index: &'a HashMap<DefId, Vec<MirFunctionId>>,
    pub(crate) closure_envs: &'a HashMap<MirClosureEnvironmentId, &'a MirClosureEnvironment>,
    pub(crate) shim_map: &'a mut HashMap<MirFunctionId, FuncId>,
    pub(crate) pending_shims: &'a mut Vec<MirFunctionId>,
    pub(crate) producer_map: &'a mut HashMap<MirFunctionId, FuncId>,
    pub(crate) pending_producers: &'a mut Vec<MirFunctionId>,
    pub(crate) next_func_id: &'a mut u32,
    pub(crate) lifecycle: lifecycle::LifecycleState,
    pub(crate) lifecycle_has_error: bool,
    pub(crate) lifecycle_err_reg_ty: Option<Ty>,
    pub(crate) ret_repr: ValueRepr,
    pub(crate) err_repr: Option<ValueRepr>,
    pub(crate) err_out: bool,
    pub(crate) is_generator: bool,
    pub(crate) thread_arena: bool,
    pub(crate) channel_handles: &'a HashSet<TypeId>,
    pub(crate) handler_targets: &'a HashMap<String, MirFunctionId>,
    pub(crate) handler_routes: &'a HashSet<String>,
    pub(crate) channel_handlers: HashMap<ChannelSlot, MirFunctionId>,
    pub(crate) interner: Option<&'a radix_lexer::Interner>,
    pub(crate) data: &'a mut DataTable,
    pub(crate) imports: &'a mut ImportTable,
    pub(crate) arena_val: Option<ValId>,
    pub(crate) ret_out_ptr: Option<ValId>,
    pub(crate) err_ptr: Option<ValId>,
    pub(crate) mut_ref_out_slots: Vec<(MirLocalId, SlotId)>,
    pub(crate) next_val: u32,
    pub(crate) next_block: u32,
    pub(crate) slots: Vec<StackSlot>,
    pub(crate) local_storage: HashMap<MirLocalId, LocalStorage>,
    pub(crate) temp_storage: HashMap<MirTempId, LocalStorage>,
    pub(crate) local_tys: HashMap<MirLocalId, TypeId>,
    pub(crate) temp_tys: HashMap<MirTempId, TypeId>,
    pub(crate) val_reprs: HashMap<MirValueId, ValueRepr>,
    pub(crate) block_val_tys: HashMap<MirValueId, TypeId>,
    pub(crate) block_map: HashMap<MirBlockId, BlockId>,
    pub(crate) extra_blocks: Vec<Block>,
}

/// Overflow trap policy for scalar range/store checks.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ScalarOverflowTrap<'a> {
    /// Emit a bare `Term::Trap { kind: TrapKind::StoreOverflow }`.
    Bare,
    /// Emit a cold call to `__faber_rt_v1_trap_store` (or `_wide`) with baked suffix bytes.
    Store(&'a StoreTrapInfo),
    /// Emit a cold call to `__faber_rt_v1_trap_conversion_status(6)` (`integer conversion out of range`, exit 65).
    ConversionOutOfRange,
}

/// Compiler-baked diagnostic metadata for a checked implicit store-overflow trap.
#[derive(Debug, Clone)]
pub(crate) struct StoreTrapInfo {
    /// Raw UTF-8 suffix matching `radix_mir::store_trap::store_trap_suffix` (plus
    /// `" (integer overflow)"` on integer stores).
    pub(crate) suffix: String,
    /// Whether the destination slot is unsigned (controls `UNSIGNED_SLOT_NEGATIVE` note).
    pub(crate) unsigned_slot: bool,
}

impl FnLowerer<'_> {
    pub(crate) fn alloc_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub(crate) fn alloc_block(&mut self) -> BlockId {
        let id = BlockId(self.next_block);
        self.next_block += 1;
        id
    }

    fn alloc_slot_kind(&mut self, ty: Ty, kind: SlotKind) -> SlotId {
        let size = ty.canonical_byte_size();
        self.alloc_sized_slot(size, size.max(1), kind)
    }

    pub(crate) fn alloc_sized_slot(&mut self, size: u32, align: u32, kind: SlotKind) -> SlotId {
        let id = SlotId(u32::try_from(self.slots.len()).unwrap_or(u32::MAX));
        self.slots.push(StackSlot {
            id,
            size,
            align: align.max(1),
            kind,
        });
        id
    }

    pub(crate) fn alloc_layout_slot(&mut self, size: u32, align: u32) -> SlotId {
        self.alloc_sized_slot(size, align, SlotKind::Local)
    }

    pub(crate) fn alloc_out_layout_slot(&mut self, size: u32, align: u32) -> SlotId {
        self.alloc_sized_slot(size, align, SlotKind::OutParam)
    }

    pub(crate) fn alloc_slot(&mut self, ty: Ty) -> SlotId {
        self.alloc_slot_kind(ty, SlotKind::Local)
    }

    pub(crate) fn alloc_out_slot(&mut self, ty: Ty) -> SlotId {
        self.alloc_slot_kind(ty, SlotKind::OutParam)
    }

    fn store_through(&mut self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn emit_const(&mut self, insts: &mut Vec<Inst>, c: Constant) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, c.ty())],
            op: Op::Const(c),
        });
        v
    }

    pub(crate) fn load_slot(&mut self, insts: &mut Vec<Inst>, slot: SlotId, ty: Ty) -> ValId {
        let addr = self.alloc_val();
        insts.push(Inst {
            results: vec![(addr, Ty::Ptr)],
            op: Op::StackAddr(slot),
        });
        let val = self.alloc_val();
        insts.push(Inst {
            results: vec![(val, ty)],
            op: Op::Load {
                addr,
                offset: 0,
                ty,
                flags: MemFlags::natural(),
            },
        });
        val
    }

    fn store_slot(&mut self, insts: &mut Vec<Inst>, slot: SlotId, val: ValId) {
        let addr = self.alloc_val();
        insts.push(Inst {
            results: vec![(addr, Ty::Ptr)],
            op: Op::StackAddr(slot),
        });
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    /// Emit the early error-return sequence for a failable function using an already-materialized
    /// error value (mirroring `MirTerminatorKind::ReturnError`).
    pub(crate) fn emit_failable_error_return(
        &mut self,
        err_val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let mut vals = Vec::new();
        let Some(err_repr) = self.err_repr.clone() else {
            return Err(refuse("return-error-without-error-ty", &self.name));
        };
        if !self.is_generator {
            match &self.ret_repr {
                ValueRepr::Scalar(ret_info) => {
                    let dummy = self.emit_const(&mut cursor.insts, zero_constant(ret_info.ty));
                    vals.push(dummy);
                }
                ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                    let dummy = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                    vals.push(dummy);
                }
                ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
            }
        }
        let mut err_child = None;
        match &err_repr {
            ValueRepr::Scalar(err_info) => {
                let LoweredValue::Scalar(ev, ev_info) = err_val else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                let ev = self.widen_scalar(&mut cursor.insts, ev, ev_info, err_info.ty);
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, ev);
                    }
                } else {
                    vals.push(ev);
                }
            }
            ValueRepr::RuntimeArray(_) => {
                let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                let LoweredValue::RuntimeArray { handle } = coerced else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                err_child = self.emit_arena_detach(&mut cursor.insts)?;
                let handle = match err_child {
                    Some(c) => {
                        self.emit_arena_promote_ptr(&mut cursor.insts, c, handle, &err_repr)?
                    }
                    None => handle,
                };
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, handle);
                    }
                } else {
                    vals.push(handle);
                }
            }
            ValueRepr::Handle(kind) => {
                let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                let LoweredValue::Handle {
                    ptr: handle,
                    kind: val_kind,
                } = coerced
                else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                if val_kind != *kind {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                }
                err_child = self.emit_arena_detach(&mut cursor.insts)?;
                let handle = match err_child {
                    Some(c) => {
                        self.emit_arena_promote_ptr(&mut cursor.insts, c, handle, &err_repr)?
                    }
                    None => handle,
                };
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, handle);
                    }
                } else {
                    vals.push(handle);
                }
            }
            ValueRepr::Physical(layout) => {
                if let Some(err_ptr) = self.err_ptr {
                    if matches!(layout.kind, AggregateLayoutKind::Option { .. }) {
                        self.write_option_into_addr(
                            err_ptr, None, layout, err_val, cursor, completed,
                        )?;
                    } else if matches!(layout.kind, AggregateLayoutKind::Union { .. }) {
                        self.write_union_into_addr(
                            err_ptr, None, layout, err_val, cursor, completed,
                        )?;
                    } else {
                        let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                        let LoweredValue::Physical { addr: src_addr, .. } = coerced else {
                            return Err(refuse("return-error-repr-mismatch", &self.name));
                        };
                        self.emit_mem_copy(&mut cursor.insts, err_ptr, src_addr, layout.size);
                    }
                    err_child = self.emit_arena_detach(&mut cursor.insts)?;
                    if let Some(c) = err_child {
                        self.emit_arena_promote_physical_in_place(
                            c, err_ptr, layout, cursor, completed,
                        )?;
                    }
                }
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                return Err(refuse("return-error-repr-mismatch", &self.name));
            }
        }
        let tag = self.emit_const(&mut cursor.insts, Constant::I8(1));
        vals.push(tag);
        if err_child.is_none() {
            err_child = self.emit_arena_detach(&mut cursor.insts)?;
        }
        self.emit_mut_ref_writebacks(err_child, cursor, completed)?;
        self.emit_lifecycle_epilogue_finish(&mut cursor.insts, err_child)?;
        Ok(Term::Return { vals })
    }

    /// Copy every `MutRef` parameter's final value back through its caller-supplied address.
    ///
    /// When `child` is `Some`, heap handles and pointer-bearing physical aggregates are
    /// promoted out of the detached child arena before writing through `*out_addr` and
    /// before the child arena is released.
    pub(crate) fn emit_mut_ref_writebacks(
        &mut self,
        child: Option<ValId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let entries = self.mut_ref_out_slots.clone();
        for (local_id, addr_slot) in entries {
            let out_addr = self.load_slot(&mut cursor.insts, addr_slot, Ty::Ptr);
            let storage = self.local_storage[&local_id].clone();
            match storage {
                LocalStorage::Void | LocalStorage::Nil => {}
                LocalStorage::Scalar { slot, info } => {
                    let val = self.load_slot(&mut cursor.insts, slot, info.ty);
                    self.store_through(&mut cursor.insts, out_addr, val);
                }
                LocalStorage::RuntimeArray { slot, info } => {
                    let mut handle = self.load_slot(&mut cursor.insts, slot, Ty::Ptr);
                    if let Some(c) = child {
                        let repr = ValueRepr::RuntimeArray(info);
                        handle =
                            self.emit_arena_promote_ptr(&mut cursor.insts, c, handle, &repr)?;
                    }
                    self.store_through(&mut cursor.insts, out_addr, handle);
                }
                LocalStorage::Handle { slot, kind } => {
                    let mut ptr = self.load_slot(&mut cursor.insts, slot, Ty::Ptr);
                    if let Some(c) = child {
                        let repr = ValueRepr::Handle(kind);
                        ptr = self.emit_arena_promote_ptr(&mut cursor.insts, c, ptr, &repr)?;
                    }
                    self.store_through(&mut cursor.insts, out_addr, ptr);
                }
                LocalStorage::Physical { slot, layout } => {
                    let src_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                    self.emit_mem_copy(&mut cursor.insts, out_addr, src_addr, layout.size);
                    if let Some(c) = child {
                        self.emit_arena_promote_physical_in_place(
                            c, out_addr, &layout, cursor, completed,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Write caller `MutRef` scratch cells back to their pre-call resolved destinations.
    pub(crate) fn apply_mut_ref_writebacks(
        &mut self,
        writebacks: &[MutRefWriteback],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        for wb in writebacks {
            let final_val = match &wb.repr {
                ValueRepr::Void => LoweredValue::Void,
                ValueRepr::Nil => LoweredValue::Nil,
                ValueRepr::Never => return Err(refuse("never-arg", &self.name)),
                ValueRepr::Scalar(info) => {
                    let v = self.load_slot(&mut cursor.insts, wb.cell_slot, info.ty);
                    LoweredValue::Scalar(v, *info)
                }
                ValueRepr::RuntimeArray(_) => {
                    let handle = self.load_slot(&mut cursor.insts, wb.cell_slot, Ty::Ptr);
                    LoweredValue::RuntimeArray { handle }
                }
                ValueRepr::Handle(kind) => {
                    let ptr = self.load_slot(&mut cursor.insts, wb.cell_slot, Ty::Ptr);
                    LoweredValue::Handle { ptr, kind: *kind }
                }
                ValueRepr::Physical(layout) => {
                    let addr = self.emit_stack_addr(&mut cursor.insts, wb.cell_slot);
                    LoweredValue::Physical {
                        addr,
                        layout: layout.clone(),
                        base_place: None,
                    }
                }
            };
            self.write_resolved_place(wb.dest.clone(), final_val, cursor, completed)?;
        }
        Ok(())
    }

    fn resolve_block(&self, id: MirBlockId) -> Result<BlockId, LowerError> {
        self.block_map
            .get(&id)
            .copied()
            .ok_or(LowerError::UnknownBlock(id))
    }

    fn peek_operand_info(
        &self,
        op: &MirOperand,
        block_vals: &HashMap<MirValueId, LoweredValue>,
    ) -> Option<ScalarInfo> {
        match op {
            MirOperand::Place(place) if place.projections.is_empty() => {
                match self.base_storage(&place.base).ok()? {
                    LocalStorage::Scalar { info, .. } => Some(*info),
                    _ => None,
                }
            }
            MirOperand::Temp(id) => match self.temp_storage.get(id)? {
                LocalStorage::Scalar { info, .. } => Some(*info),
                _ => None,
            },
            MirOperand::Value(id) => match block_vals.get(id)? {
                LoweredValue::Scalar(_, info) => Some(*info),
                _ => None,
            },
            MirOperand::Place(_) | MirOperand::Constant(_) => None,
        }
    }

    fn emit_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        kind: TrapKind,
    ) {
        self.emit_cold_trap_branch(cursor, completed_blocks, cond, vec![], kind);
    }

    fn emit_cold_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        trap_insts: Vec<Inst>,
        kind: TrapKind,
    ) {
        let trap_bb = self.alloc_block();
        let cont_bb = self.alloc_block();
        self.extra_blocks.push(Block {
            id: trap_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: trap_insts,
            term: Term::Trap { kind, site: 0 },
        });
        completed_blocks.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond,
                then_bb: trap_bb,
                then_args: vec![],
                else_bb: cont_bb,
                else_args: vec![],
            },
        });
        cursor.cur_bb_id = cont_bb;
    }

    /// Branch to a cold block that reports `msg` through
    /// `__faber_rt_v1_trap([arena: ptr], message: ptr, rt_kind)` and terminates with `lir_kind`.
    pub(crate) fn emit_message_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        msg: &str,
        rt_kind: i32,
        lir_kind: TrapKind,
    ) {
        let mut trap_insts = Vec::new();
        let msg_id = self.data.intern_text(msg);
        let msg_ptr = self.emit_data_addr(&mut trap_insts, msg_id);
        let kind_val = self.emit_const(&mut trap_insts, Constant::I32(rt_kind));
        let import = self.imports.trap();
        self.call_rt_import_void(&mut trap_insts, import, &[msg_ptr, kind_val]);
        self.emit_cold_trap_branch(cursor, completed_blocks, cond, trap_insts, lir_kind);
    }

    /// Branch to a cold block that reports a conversion fault status through
    /// `__faber_rt_v1_trap_conversion_status([arena: ptr], status)` (exit 65).
    pub(crate) fn emit_conversion_status_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        status: ValId,
    ) {
        let mut trap_insts = Vec::new();
        let import = self.imports.trap_conversion_status();
        self.call_rt_import_void(&mut trap_insts, import, &[status]);
        self.emit_cold_trap_branch(
            cursor,
            completed_blocks,
            cond,
            trap_insts,
            TrapKind::ConversionFailed,
        );
    }

    /// Emit the cold call sequence for a baked [`StoreTrapInfo`] diagnostic.
    fn emit_store_trap_call(
        &mut self,
        trap_insts: &mut Vec<Inst>,
        val: ValId,
        val_info: ScalarInfo,
        info: &StoreTrapInfo,
    ) {
        // Unsigned `u128` values above `i128::MAX` (e.g. `u64::MAX * u64::MAX`) cannot be
        // passed to `__faber_rt_v1_trap_store_wide`, which formats `(low, high)` as signed
        // `i128`. Format via `__faber_rt_v1_text_wide(..., unsigned = 1)` + `text_concat` +
        // `__faber_rt_v1_trap(..., TRAP_KIND_PROGRAM_LOGIC)` instead.
        if val_info.ty == Ty::I128 && val_info.is_unsigned() {
            let low = self.emit_convert(trap_insts, ConvertOp::Trunc, val, Ty::I64);
            let shift = self.emit_const(trap_insts, Constant::I128(64));
            let shifted = self.emit_bit(trap_insts, BitOp::LShr, Ty::I128, val, shift);
            let high = self.emit_convert(trap_insts, ConvertOp::Trunc, shifted, Ty::I64);
            let u_flag = self.emit_const(trap_insts, Constant::I8(1));
            let num_imp = self.imports.text_wide();
            let num_txt =
                self.call_rt_import_val(trap_insts, num_imp, &[low, high, u_flag], Ty::Ptr);
            let suffix_text_id = self.data.intern_text(&info.suffix);
            let suffix_text_ptr = self.emit_data_addr(trap_insts, suffix_text_id);
            let concat_imp = self.imports.text_concat();
            let msg_ptr = self.call_rt_import_val(
                trap_insts,
                concat_imp,
                &[num_txt, suffix_text_ptr],
                Ty::Ptr,
            );
            let kind_val = self.emit_const(
                trap_insts,
                Constant::I32(radix_abi::TRAP_KIND_PROGRAM_LOGIC),
            );
            let trap_imp = self.imports.trap();
            self.call_rt_import_void(trap_insts, trap_imp, &[msg_ptr, kind_val]);
            return;
        }
        let suffix_id = self.data.intern_raw_utf8(&info.suffix);
        let suffix_ptr = self.emit_data_addr(trap_insts, suffix_id);
        let suffix_len = self.emit_const(
            trap_insts,
            Constant::I64(i64::try_from(info.suffix.len()).unwrap_or(0)),
        );
        let unsigned_flag = self.emit_const(trap_insts, Constant::I8(i8::from(info.unsigned_slot)));
        if val_info.ty == Ty::I128 {
            let low = self.emit_convert(trap_insts, ConvertOp::Trunc, val, Ty::I64);
            let shift = self.emit_const(trap_insts, Constant::I128(64));
            let shifted = self.emit_bit(trap_insts, BitOp::AShr, Ty::I128, val, shift);
            let high = self.emit_convert(trap_insts, ConvertOp::Trunc, shifted, Ty::I64);
            let import = self.imports.trap_store_wide();
            self.call_rt_import_void(
                trap_insts,
                import,
                &[low, high, suffix_ptr, suffix_len, unsigned_flag],
            );
        } else if val_info.ty == Ty::I64 && val_info.is_unsigned() {
            // Preserve unsigned values > i64::MAX without mis-rendering them as negative i64.
            let high = self.emit_const(trap_insts, Constant::I64(0));
            let import = self.imports.trap_store_wide();
            self.call_rt_import_void(
                trap_insts,
                import,
                &[val, high, suffix_ptr, suffix_len, unsigned_flag],
            );
        } else {
            let val_i64 = if val_info.ty == Ty::I64 {
                val
            } else {
                let op = if val_info.is_signed_int() {
                    ConvertOp::SExt
                } else {
                    ConvertOp::ZExt
                };
                self.emit_convert(trap_insts, op, val, Ty::I64)
            };
            let import = self.imports.trap_store();
            self.call_rt_import_void(
                trap_insts,
                import,
                &[val_i64, suffix_ptr, suffix_len, unsigned_flag],
            );
        }
    }

    /// Branch to a cold block that invokes `__faber_rt_v1_trap_store` (or `_wide`),
    /// `__faber_rt_v1_trap_conversion_status(6)`, or a bare `StoreOverflow` trap,
    /// preserving CLIF's exact diagnostic payload without perturbing hot code.
    pub(crate) fn emit_store_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        val: ValId,
        val_info: ScalarInfo,
        store_trap: ScalarOverflowTrap<'_>,
    ) {
        let info = match store_trap {
            ScalarOverflowTrap::Bare => {
                self.emit_trap_branch(cursor, completed_blocks, cond, TrapKind::StoreOverflow);
                return;
            }
            ScalarOverflowTrap::ConversionOutOfRange => {
                let mut trap_insts = Vec::new();
                let status = self.emit_const(&mut trap_insts, Constant::I32(6));
                let import = self.imports.trap_conversion_status();
                self.call_rt_import_void(&mut trap_insts, import, &[status]);
                self.emit_cold_trap_branch(
                    cursor,
                    completed_blocks,
                    cond,
                    trap_insts,
                    TrapKind::ConversionFailed,
                );
                return;
            }
            ScalarOverflowTrap::Store(info) => info,
        };
        let mut trap_insts = Vec::new();
        self.emit_store_trap_call(&mut trap_insts, val, val_info, info);
        self.emit_cold_trap_branch(
            cursor,
            completed_blocks,
            cond,
            trap_insts,
            TrapKind::StoreOverflow,
        );
    }

    /// Cold-path exact arithmetic recomputation for a fused trapping `Add`/`Sub`/`Mul`
    /// (and `Neg` expressed as `0 - src`). Zero `I128` instructions are emitted when
    /// `store_trap` is `None`.
    pub(crate) fn emit_fused_arith_store_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        op: MirBinOp,
        lhs: ValId,
        rhs: ValId,
        op_info: ScalarInfo,
        store_trap: Option<&StoreTrapInfo>,
    ) {
        let Some(info) = store_trap else {
            self.emit_trap_branch(cursor, completed_blocks, cond, TrapKind::StoreOverflow);
            return;
        };
        let mut trap_insts = Vec::new();
        let wide_ty = if op_info.ty == Ty::I64 {
            Ty::I128
        } else {
            Ty::I64
        };
        let ext_op = if op_info.is_signed_int() {
            ConvertOp::SExt
        } else {
            ConvertOp::ZExt
        };
        let w_lhs = self.emit_convert(&mut trap_insts, ext_op, lhs, wide_ty);
        let w_rhs = self.emit_convert(&mut trap_insts, ext_op, rhs, wide_ty);
        let exact_op = match op {
            MirBinOp::Add => IntBinOp::Add,
            MirBinOp::Sub => IntBinOp::Sub,
            _ => IntBinOp::Mul,
        };
        let exact = self.alloc_val();
        trap_insts.push(Inst {
            results: vec![(exact, wide_ty)],
            op: Op::IntBin {
                op: exact_op,
                lhs: w_lhs,
                rhs: w_rhs,
            },
        });
        let is_unsigned_wide_mul =
            wide_ty == Ty::I128 && !op_info.is_signed_int() && op == MirBinOp::Mul;
        let wide_info = ScalarInfo {
            ty: wide_ty,
            policy: if is_unsigned_wide_mul {
                ScalarPolicy::TrappingUnsigned
            } else {
                ScalarPolicy::TrappingSigned
            },
            bit_width: if wide_ty == Ty::I128 { 128 } else { 64 },
        };
        self.emit_store_trap_call(&mut trap_insts, exact, wide_info, info);
        self.emit_cold_trap_branch(
            cursor,
            completed_blocks,
            cond,
            trap_insts,
            TrapKind::StoreOverflow,
        );
    }

    /// Branch to a cold block that invokes `__faber_rt_v1_trap_float_store` with the
    /// pre-rounding `f64` value and compiler-baked suffix bytes.
    pub(crate) fn emit_float_store_trap_branch(
        &mut self,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
        cond: ValId,
        raw_val: ValId,
        raw_info: ScalarInfo,
        suffix: &str,
    ) {
        let mut trap_insts = Vec::new();
        let val_f64 = if raw_info.ty == Ty::F32 {
            self.emit_convert(&mut trap_insts, ConvertOp::FloatPromote, raw_val, Ty::F64)
        } else {
            raw_val
        };
        let suffix_id = self.data.intern_raw_utf8(suffix);
        let suffix_ptr = self.emit_data_addr(&mut trap_insts, suffix_id);
        let suffix_len = self.emit_const(
            &mut trap_insts,
            Constant::I64(i64::try_from(suffix.len()).unwrap_or(0)),
        );
        let import = self.imports.trap_float_store();
        self.call_rt_import_void(&mut trap_insts, import, &[val_f64, suffix_ptr, suffix_len]);
        self.emit_cold_trap_branch(
            cursor,
            completed_blocks,
            cond,
            trap_insts,
            TrapKind::StoreOverflow,
        );
    }

    /// Lower a shift count: trap negative counts where MIR semantics trap,
    /// convert the count to the shifted value's width, and pin it to zero when
    /// the caller will select an oversized outcome instead of the masked
    /// [`BitOp`].
    ///
    /// WHY (the MIR evaluator is the authority): the exact-number routes
    /// (`radix-mir-values::exact_int`) and the raw-bits route (`bits_binop`)
    /// raise the shared `negative shift count` runner error — classified as
    /// the program-logic trap at the exit axis, so [`TrapKind::ProgramLogic`]
    /// is the existing coarse kind — while wrapping words never trap: their
    /// shifts are pure math on the representative, so a negative or oversized
    /// count shifts every bit out (left) or floors at the sign bit (right).
    /// The returned flag is always `count <u width` on the original count
    /// carrier (before any truncation), so wider oversized counts are never
    /// truncated into the masked-count contract. Callers select wrapping/bits
    /// defined results or the exact family's store policy from that flag.
    fn lower_shift_count(
        &mut self,
        count: ValId,
        count_info: ScalarInfo,
        lhs_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> (ValId, ValId) {
        // Wrapping words are the only shift family without a sign trap: the
        // MIR evaluator routes their negative counts into the same defined
        // oversized results as counts at or past the width.
        let wrapping = matches!(
            dst_info.policy,
            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
        );
        if count_info.count_can_be_negative() && !wrapping {
            let zero = self.emit_const(&mut cursor.insts, zero_constant(count_info.ty));
            let negative = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(negative, Ty::I8)],
                op: Op::Cmp {
                    op: CmpOp::SLt,
                    lhs: count,
                    rhs: zero,
                },
            });
            self.emit_message_trap_branch(
                cursor,
                completed_blocks,
                negative,
                radix_runtime_contract::trap::text::NEGATIVE_SHIFT_COUNT,
                radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
        }

        // Compare on the original count carrier before any width conversion so
        // a wider oversized count (e.g. 259 into an i8 lhs) cannot Trunc into
        // the masked BitOp range. The unsigned compare also folds wrapping
        // negative counts into the oversized bucket.
        let width = i64::from(lhs_info.bit_width);
        let limit = self.emit_const(&mut cursor.insts, int_constant(count_info.ty, width));
        let within = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(within, Ty::I8)],
            op: Op::Cmp {
                op: CmpOp::ULt,
                lhs: count,
                rhs: limit,
            },
        });

        let converted = if count_info.ty == lhs_info.ty {
            count
        } else {
            // Widen a narrower count in its own sign (zero for unsigned words
            // and raw-bits patterns). Truncating a wider count is exact for
            // every value admitted through `within`; oversized counts are
            // pinned below and never observe the truncated amount.
            let op = match (
                count_info.ty.int_bits(),
                lhs_info.ty.int_bits(),
                count_info.count_can_be_negative(),
            ) {
                (Some(from), Some(to), _) if from > to => ConvertOp::Trunc,
                (Some(from), Some(to), true) if from < to => ConvertOp::SExt,
                (Some(_), Some(_), false) => ConvertOp::ZExt,
                _ => ConvertOp::Trunc,
            };
            let converted = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(converted, lhs_info.ty)],
                op: Op::Convert {
                    op,
                    src: count,
                    dst: lhs_info.ty,
                },
            });
            converted
        };

        // Pin the BitOp count to zero when oversized so a masked machine shift
        // cannot corrupt the selected oversized / store-policy result.
        let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
        let amount = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(amount, lhs_info.ty)],
            op: Op::Select {
                cond: within,
                when_true: converted,
                when_false: zero,
            },
        });
        (amount, within)
    }

    pub(crate) fn lower_constant(
        &mut self,
        c: &MirConstant,
        insts: &mut Vec<Inst>,
        expected: Option<ScalarInfo>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        match c {
            MirConstant::Int(n) => {
                let info = expected.unwrap_or(scalar(Ty::I64, ScalarPolicy::TrappingSigned, 64));
                let constant = emit::constant_in_range(
                    info,
                    i128::from(*n),
                    "int-constant-out-of-range",
                    &self.name,
                )?;
                Ok((self.emit_const(insts, constant), info))
            }
            MirConstant::UInt(n) => {
                let info = expected.unwrap_or(scalar(Ty::I64, ScalarPolicy::TrappingUnsigned, 64));
                let constant = emit::constant_in_range(
                    info,
                    i128::from(*n),
                    "uint-constant-out-of-range",
                    &self.name,
                )?;
                Ok((self.emit_const(insts, constant), info))
            }
            MirConstant::Float(f) => {
                let info = expected.unwrap_or(scalar(Ty::F64, ScalarPolicy::Float, 64));
                let constant = match info.ty {
                    // WHY: MIR carries float literals as f64; f32 constant narrowing is explicit here.
                    #[allow(clippy::cast_possible_truncation)]
                    Ty::F32 => Constant::F32(*f as f32),
                    _ => Constant::F64(*f),
                };
                Ok((self.emit_const(insts, constant), info))
            }
            MirConstant::Bool(b) => {
                let info = scalar(Ty::I8, ScalarPolicy::Bool, 1);
                Ok((self.emit_const(insts, Constant::I8(i8::from(*b))), info))
            }
            MirConstant::String(_) => Err(refuse("constant-string", &self.name)),
            MirConstant::Ascii(_) => Err(refuse("constant-ascii", &self.name)),
            MirConstant::Nil => Err(refuse("constant-nil", &self.name)),
            MirConstant::Unit => Err(refuse("constant-unit", &self.name)),
            MirConstant::Bytes(_) => Err(refuse("constant-bytes", &self.name)),
            MirConstant::Regex { .. } => Err(refuse("constant-regex", &self.name)),
            MirConstant::Function(_) => Err(refuse("constant-function", &self.name)),
            MirConstant::ShapeSize { .. } => Err(refuse("constant-shape-size", &self.name)),
            MirConstant::Magnus(digits) => {
                if let Some(info) = expected
                    && let Some(constant) = crate::wide::parse_magnus_for_i128(digits, info)
                {
                    return Ok((self.emit_const(insts, constant), info));
                }
                Err(refuse("constant-magnus", &self.name))
            }
            MirConstant::Rational { .. } => Err(refuse("constant-rational", &self.name)),
            MirConstant::Decimal { .. } => Err(refuse("constant-decimal", &self.name)),
        }
    }

    fn lower_value(
        &mut self,
        value: &MirValue,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let repr =
            classify_repr_with_channels(self.mir_ctx, value.ty, &self.name, self.channel_handles)?;
        if matches!(repr, ValueRepr::Never) {
            return Err(refuse("never-value", &self.name));
        }
        if let MirValueKind::Option(opt) = &value.kind {
            return self.lower_option_op(opt, &repr, cursor, completed_blocks);
        }
        if let MirValueKind::Closure(closure) = &value.kind {
            return self.lower_closure_value(closure, value.ty, cursor, completed_blocks);
        }
        if let MirValueKind::Unary {
            op: op @ (MirUnOp::IsNil | MirUnOp::IsNotNil),
            operand,
        } = &value.kind
        {
            let ValueRepr::Scalar(dst_info) = repr else {
                return Err(refuse("option-nil-test", &self.name));
            };
            let (v, info) = self.lower_is_nil(
                operand,
                matches!(op, MirUnOp::IsNil),
                dst_info,
                cursor,
                completed_blocks,
            )?;
            return Ok(LoweredValue::Scalar(v, info));
        }
        if let MirValueKind::Binary {
            op: MirBinOp::Coalesce,
            lhs,
            rhs,
        } = &value.kind
            && self.operand_is_nullable(lhs, &cursor.block_vals)
        {
            return self.lower_option_coalesce(lhs, rhs, &repr, cursor, completed_blocks);
        }

        let dst_info = match repr {
            ValueRepr::Void | ValueRepr::Nil => {
                return match &value.kind {
                    MirValueKind::Operand(op) => {
                        let val =
                            self.lower_typed_operand(op, cursor, completed_blocks, Some(&repr))?;
                        self.coerce_to_repr(val, &repr, cursor, completed_blocks)
                    }
                    _ => Err(refuse("void-value", &self.name)),
                };
            }
            ValueRepr::Never => return Err(refuse("never-value", &self.name)),
            ValueRepr::Physical(ref layout) => {
                if let Some(wide_val) =
                    self.try_lower_wide_value(value, layout, cursor, completed_blocks)?
                {
                    return Ok(wide_val);
                }
                return match &value.kind {
                    MirValueKind::Operand(op) => {
                        let val =
                            self.lower_typed_operand(op, cursor, completed_blocks, Some(&repr))?;
                        self.coerce_to_repr(val, &repr, cursor, completed_blocks)
                    }
                    MirValueKind::Binary { op, lhs, rhs } => {
                        self.lower_handle_binary(*op, lhs, rhs, &repr, cursor, completed_blocks)
                    }
                    MirValueKind::Closure(_) => Err(refuse("closure-value", &self.name)),
                    MirValueKind::TensorExtent { .. } => Err(refuse("tensor-extent", &self.name)),
                    _ => Err(refuse("non-scalar-value-op", &self.name)),
                };
            }
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                return match &value.kind {
                    MirValueKind::Operand(op) => {
                        let val =
                            self.lower_typed_operand(op, cursor, completed_blocks, Some(&repr))?;
                        self.coerce_to_repr(val, &repr, cursor, completed_blocks)
                    }
                    MirValueKind::Unary { op, operand } => {
                        if let ValueRepr::Handle(kind) = repr
                            && numerics::is_numeric_handle(kind)
                        {
                            self.lower_numeric_handle_unary(
                                *op,
                                operand,
                                kind,
                                cursor,
                                completed_blocks,
                            )
                        } else {
                            Err(refuse("non-scalar-value-op", &self.name))
                        }
                    }
                    MirValueKind::Binary { op, lhs, rhs } => {
                        if let ValueRepr::Handle(kind) = repr
                            && numerics::is_numeric_handle(kind)
                        {
                            self.lower_numeric_handle_binary(
                                *op,
                                lhs,
                                rhs,
                                kind,
                                value.ty,
                                cursor,
                                completed_blocks,
                            )
                        } else {
                            self.lower_handle_binary(*op, lhs, rhs, &repr, cursor, completed_blocks)
                        }
                    }
                    MirValueKind::Closure(_) => Err(refuse("closure-value", &self.name)),
                    MirValueKind::TensorExtent { .. } => Err(refuse("tensor-extent", &self.name)),
                    _ => Err(refuse("non-scalar-value-op", &self.name)),
                };
            }
            ValueRepr::Scalar(info) => info,
        };

        let (val, info) = match &value.kind {
            MirValueKind::Operand(op) => {
                let lowered = self.lower_typed_operand(
                    op,
                    cursor,
                    completed_blocks,
                    Some(&ValueRepr::Scalar(dst_info)),
                )?;
                match lowered {
                    LoweredValue::Scalar(v, src_info) => {
                        let v = self.finish_scalar_to_dst(
                            cursor,
                            completed_blocks,
                            v,
                            src_info,
                            dst_info,
                        );
                        (v, dst_info)
                    }
                    LoweredValue::Physical {
                        addr: src_ptr,
                        layout,
                        ..
                    } if crate::wide::wide_spec(&layout).is_some() && !dst_info.ty.is_float() => {
                        let v = self.narrow_wide_to_scalar(
                            src_ptr,
                            dst_info,
                            None,
                            cursor,
                            completed_blocks,
                        )?;
                        (v, dst_info)
                    }
                    other => {
                        let LoweredValue::Scalar(v, info) = self.coerce_to_repr(
                            other,
                            &ValueRepr::Scalar(dst_info),
                            cursor,
                            completed_blocks,
                        )?
                        else {
                            return Err(refuse("non-scalar-operand", &self.name));
                        };
                        (v, info)
                    }
                }
            }
            MirValueKind::Unary { op, operand } => {
                let (src, src_info) =
                    self.lower_scalar_operand(operand, cursor, completed_blocks, Some(dst_info))?;
                match op {
                    MirUnOp::Neg => {
                        let op_info = if src_info.ty.is_float() || dst_info.ty.is_float() {
                            let op_ty = if src_info.ty == Ty::F64 || dst_info.ty == Ty::F64 {
                                Ty::F64
                            } else {
                                Ty::F32
                            };
                            scalar(
                                op_ty,
                                ScalarPolicy::Float,
                                if op_ty == Ty::F64 { 64 } else { 32 },
                            )
                        } else {
                            widest_int_op_info(src_info, src_info, dst_info)
                        };
                        let src = self.widen_scalar(&mut cursor.insts, src, src_info, op_info.ty);
                        let op_ty = op_info.ty;
                        if op_info.policy == ScalarPolicy::Float {
                            let out = self.emit_float_neg(&mut cursor.insts, src, op_ty);
                            let out = self.finish_scalar_to_dst(
                                cursor,
                                completed_blocks,
                                out,
                                op_info,
                                dst_info,
                            );
                            Ok((out, dst_info))
                        } else {
                            let zero = self.emit_const(&mut cursor.insts, zero_constant(op_ty));
                            match op_info.policy {
                                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                                    let ovf_op = if op_info.is_unsigned() {
                                        IntOvfOp::USubOvf
                                    } else {
                                        IntOvfOp::SSubOvf
                                    };
                                    let out = self.alloc_val();
                                    let ovf = self.alloc_val();
                                    cursor.insts.push(Inst {
                                        results: vec![(out, op_ty), (ovf, Ty::I8)],
                                        op: Op::IntBinOvf {
                                            op: ovf_op,
                                            lhs: zero,
                                            rhs: src,
                                        },
                                    });
                                    self.emit_trap_branch(
                                        cursor,
                                        completed_blocks,
                                        ovf,
                                        TrapKind::StoreOverflow,
                                    );
                                    let out = self.finish_scalar_to_dst(
                                        cursor,
                                        completed_blocks,
                                        out,
                                        op_info,
                                        dst_info,
                                    );
                                    Ok((out, dst_info))
                                }
                                ScalarPolicy::SaturatingSigned
                                | ScalarPolicy::SaturatingUnsigned => {
                                    let sat_op = if op_info.is_unsigned() {
                                        IntSatOp::USubSat
                                    } else {
                                        IntSatOp::SSubSat
                                    };
                                    let out = self.alloc_val();
                                    cursor.insts.push(Inst {
                                        results: vec![(out, op_ty)],
                                        op: Op::IntBinSat {
                                            op: sat_op,
                                            lhs: zero,
                                            rhs: src,
                                        },
                                    });
                                    let out = self.finish_scalar_to_dst(
                                        cursor,
                                        completed_blocks,
                                        out,
                                        op_info,
                                        dst_info,
                                    );
                                    Ok((out, dst_info))
                                }
                                _ => {
                                    let out = self.alloc_val();
                                    cursor.insts.push(Inst {
                                        results: vec![(out, op_ty)],
                                        op: Op::IntBin {
                                            op: IntBinOp::Sub,
                                            lhs: zero,
                                            rhs: src,
                                        },
                                    });
                                    let out = self.finish_scalar_to_dst(
                                        cursor,
                                        completed_blocks,
                                        out,
                                        op_info,
                                        dst_info,
                                    );
                                    Ok((out, dst_info))
                                }
                            }
                        }
                    }
                    MirUnOp::Not => {
                        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                        let out = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(out, Ty::I8)],
                            op: Op::Bit {
                                op: BitOp::Xor,
                                lhs: src,
                                rhs: one,
                            },
                        });
                        Ok((out, dst_info))
                    }
                    MirUnOp::BitNot => {
                        let op_info = widest_int_op_info(src_info, src_info, dst_info);
                        let src = self.widen_scalar(&mut cursor.insts, src, src_info, op_info.ty);
                        let out = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(out, op_info.ty)],
                            op: Op::BitNot(src),
                        });
                        let out = self.finish_scalar_to_dst(
                            cursor,
                            completed_blocks,
                            out,
                            op_info,
                            dst_info,
                        );
                        Ok((out, dst_info))
                    }
                    MirUnOp::Relu => {
                        let op_info = if src_info.ty.is_float() || dst_info.ty.is_float() {
                            let op_ty = if src_info.ty == Ty::F64 || dst_info.ty == Ty::F64 {
                                Ty::F64
                            } else {
                                Ty::F32
                            };
                            scalar(
                                op_ty,
                                ScalarPolicy::Float,
                                if op_ty == Ty::F64 { 64 } else { 32 },
                            )
                        } else {
                            widest_int_op_info(src_info, src_info, dst_info)
                        };
                        let src = self.widen_scalar(&mut cursor.insts, src, src_info, op_info.ty);
                        let out = self.lower_relu(&mut cursor.insts, src, op_info)?;
                        let out = self.finish_scalar_to_dst(
                            cursor,
                            completed_blocks,
                            out,
                            op_info,
                            dst_info,
                        );
                        Ok((out, dst_info))
                    }
                    MirUnOp::IsNil | MirUnOp::IsNotNil => {
                        Err(refuse("option-nil-test", &self.name))
                    }
                    MirUnOp::Sqrt => Err(refuse("unary-math-sqrt", &self.name)),
                    MirUnOp::Gelu => Err(refuse("unary-math-gelu", &self.name)),
                    MirUnOp::Tanh => Err(refuse("unary-math-tanh", &self.name)),
                    MirUnOp::Exp => Err(refuse("unary-math-exp", &self.name)),
                    MirUnOp::Log => Err(refuse("unary-math-log", &self.name)),
                    MirUnOp::F16Round => {
                        Ok(self.lower_f16_round(src, src_info, dst_info, cursor, completed_blocks))
                    }
                }?
            }
            MirValueKind::Binary { op, lhs, rhs } => {
                self.lower_binary(*op, lhs, rhs, dst_info, cursor, completed_blocks)?
            }
            MirValueKind::Closure(_) => return Err(refuse("closure-value", &self.name)),
            MirValueKind::Option(_) => return Err(refuse("option-op", &self.name)),
            MirValueKind::TensorExtent { .. } => return Err(refuse("tensor-extent", &self.name)),
        };
        Ok(LoweredValue::Scalar(val, info))
    }

    fn lower_binary(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        self.lower_binary_with_store_trap(
            op,
            lhs_op,
            rhs_op,
            dst_info,
            None,
            cursor,
            completed_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_binary_with_store_trap(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        store_trap: Option<&StoreTrapInfo>,
        cursor: &mut BlockCursor,
        completed_blocks: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let base_op = op.without_word_route();
        if let Some(res) = self.try_lower_unit_enum_eq(
            base_op,
            lhs_op,
            rhs_op,
            dst_info,
            cursor,
            completed_blocks,
        )? {
            return Ok(res);
        }
        if let Some(res) =
            self.try_lower_wide_cmp(base_op, lhs_op, rhs_op, dst_info, cursor, completed_blocks)?
        {
            return Ok(res);
        }
        if !matches!(
            base_op,
            MirBinOp::Eq
                | MirBinOp::NotEq
                | MirBinOp::Lt
                | MirBinOp::Gt
                | MirBinOp::LtEq
                | MirBinOp::GtEq
        ) && let Some(res) = self.try_lower_wide_binary_to_scalar(
            op,
            lhs_op,
            rhs_op,
            dst_info,
            cursor,
            completed_blocks,
        )? {
            return Ok(res);
        }
        if let Some(res) =
            self.try_lower_handle_eq(base_op, lhs_op, rhs_op, dst_info, cursor, completed_blocks)?
        {
            return Ok(res);
        }
        if let Some(res) = self.try_lower_numeric_compare(
            base_op,
            lhs_op,
            rhs_op,
            dst_info,
            cursor,
            completed_blocks,
        )? {
            return Ok(res);
        }
        let is_cmp = matches!(
            base_op,
            MirBinOp::Eq
                | MirBinOp::NotEq
                | MirBinOp::Lt
                | MirBinOp::Gt
                | MirBinOp::LtEq
                | MirBinOp::GtEq
        );
        let hint = if is_cmp {
            self.peek_operand_info(lhs_op, &cursor.block_vals)
                .or_else(|| self.peek_operand_info(rhs_op, &cursor.block_vals))
        } else {
            Some(dst_info)
        };
        let (lhs, lhs_info) = self.lower_scalar_operand(lhs_op, cursor, completed_blocks, hint)?;
        let rhs_expected = if is_cmp || matches!(base_op, MirBinOp::Shl | MirBinOp::Shr) {
            None
        } else {
            Some(dst_info)
        };
        let (rhs, rhs_info) =
            self.lower_scalar_operand(rhs_op, cursor, completed_blocks, rhs_expected)?;

        if is_cmp {
            let out = self.lower_cmp(base_op, lhs, rhs, lhs_info, rhs_info, &mut cursor.insts)?;
            return Ok((out, dst_info));
        }

        if lhs_info.ty.is_float() || rhs_info.ty.is_float() {
            if !lhs_info.ty.is_float() || !rhs_info.ty.is_float() {
                return Err(refuse("mixed-int-float-cmp", &self.name));
            }
            let fop = match base_op {
                MirBinOp::Add => FloatBinOp::Add,
                MirBinOp::Sub => FloatBinOp::Sub,
                MirBinOp::Mul => FloatBinOp::Mul,
                MirBinOp::Div => FloatBinOp::Div,
                MirBinOp::Mod => return Err(refuse("float-mod", &self.name)),
                _ => return Err(refuse("float-bin-op", &self.name)),
            };
            let op_ty =
                if lhs_info.ty == Ty::F64 || rhs_info.ty == Ty::F64 || dst_info.ty == Ty::F64 {
                    Ty::F64
                } else {
                    Ty::F32
                };
            let op_info = scalar(
                op_ty,
                ScalarPolicy::Float,
                if op_ty == Ty::F64 { 64 } else { 32 },
            );
            let lhs = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, op_ty);
            let rhs = self.widen_scalar(&mut cursor.insts, rhs, rhs_info, op_ty);
            let out = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(out, op_ty)],
                op: Op::FloatBin { op: fop, lhs, rhs },
            });
            let out = self.finish_scalar_to_dst(cursor, completed_blocks, out, op_info, dst_info);
            return Ok((out, dst_info));
        }

        let is_modular_div = op.word_route_width().is_some()
            || matches!(
                lhs_info.policy,
                ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
            )
            || matches!(
                rhs_info.policy,
                ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
            )
            || matches!(
                dst_info.policy,
                ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
            );
        let (lhs, rhs, lhs_info) = if matches!(base_op, MirBinOp::Shl | MirBinOp::Shr) {
            (lhs, rhs, lhs_info)
        } else {
            let op_info = widest_int_op_info(lhs_info, rhs_info, dst_info);
            let lhs = self.widen_scalar(&mut cursor.insts, lhs, lhs_info, op_info.ty);
            let rhs = self.widen_scalar(&mut cursor.insts, rhs, rhs_info, op_info.ty);
            (lhs, rhs, op_info)
        };

        match base_op {
            MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul => match lhs_info.policy {
                ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned => {
                    let unsigned = lhs_info.is_unsigned();
                    let ovf_op = match (base_op, unsigned) {
                        (MirBinOp::Add, false) => IntOvfOp::SAddOvf,
                        (MirBinOp::Sub, false) => IntOvfOp::SSubOvf,
                        (MirBinOp::Mul, false) => IntOvfOp::SMulOvf,
                        (MirBinOp::Add, true) => IntOvfOp::UAddOvf,
                        (MirBinOp::Sub, true) => IntOvfOp::USubOvf,
                        _ => IntOvfOp::UMulOvf,
                    };
                    let (res, ovf) = if matches!(ovf_op, IntOvfOp::SMulOvf | IntOvfOp::UMulOvf) {
                        self.emit_mul_ovf(&mut cursor.insts, lhs_info.ty, lhs, rhs, unsigned)?
                    } else {
                        let res = self.alloc_val();
                        let ovf = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(res, lhs_info.ty), (ovf, Ty::I8)],
                            op: Op::IntBinOvf {
                                op: ovf_op,
                                lhs,
                                rhs,
                            },
                        });
                        (res, ovf)
                    };
                    self.emit_fused_arith_store_trap_branch(
                        cursor,
                        completed_blocks,
                        ovf,
                        base_op,
                        lhs,
                        rhs,
                        lhs_info,
                        store_trap,
                    );
                    let res = self.finish_scalar_to_dst_with_store(
                        cursor,
                        completed_blocks,
                        res,
                        lhs_info,
                        dst_info,
                        store_trap.map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store),
                    );
                    Ok((res, dst_info))
                }
                ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned => {
                    if base_op == MirBinOp::Mul {
                        let out = self.emit_sat_mul(&mut cursor.insts, lhs, rhs, lhs_info)?;
                        let out = self.finish_scalar_to_dst(
                            cursor,
                            completed_blocks,
                            out,
                            lhs_info,
                            dst_info,
                        );
                        return Ok((out, dst_info));
                    }
                    let narrow = u32::from(lhs_info.bit_width)
                        < lhs_info
                            .ty
                            .int_bits()
                            .unwrap_or(u32::from(lhs_info.bit_width));
                    if narrow {
                        let unsigned = lhs_info.is_unsigned();
                        let ovf_op = match (base_op, unsigned) {
                            (MirBinOp::Sub, false) => IntOvfOp::SSubOvf,
                            (MirBinOp::Sub, true) => IntOvfOp::USubOvf,
                            (_, true) => IntOvfOp::UAddOvf,
                            _ => IntOvfOp::SAddOvf,
                        };
                        let res = self.alloc_val();
                        let ovf = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(res, lhs_info.ty), (ovf, Ty::I8)],
                            op: Op::IntBinOvf {
                                op: ovf_op,
                                lhs,
                                rhs,
                            },
                        });
                        let extreme = if lhs_info.is_unsigned() {
                            self.emit_const(&mut cursor.insts, emit::width_max_constant(lhs_info))
                        } else {
                            let zero =
                                self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
                            let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, lhs, zero);
                            let min = self
                                .emit_const(&mut cursor.insts, emit::width_min_constant(lhs_info));
                            let max = self
                                .emit_const(&mut cursor.insts, emit::width_max_constant(lhs_info));
                            self.emit_select(&mut cursor.insts, lhs_info.ty, neg, min, max)
                        };
                        let picked =
                            self.emit_select(&mut cursor.insts, lhs_info.ty, ovf, extreme, res);
                        let out = self.finish_scalar_to_dst(
                            cursor,
                            completed_blocks,
                            picked,
                            lhs_info,
                            dst_info,
                        );
                        return Ok((out, dst_info));
                    }
                    let sop = match (base_op, lhs_info.is_unsigned()) {
                        (MirBinOp::Sub, false) => IntSatOp::SSubSat,
                        (MirBinOp::Sub, true) => IntSatOp::USubSat,
                        (_, true) => IntSatOp::UAddSat,
                        _ => IntSatOp::SAddSat,
                    };
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, lhs_info.ty)],
                        op: Op::IntBinSat { op: sop, lhs, rhs },
                    });
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed_blocks,
                        out,
                        lhs_info,
                        dst_info,
                    );
                    Ok((out, dst_info))
                }
                _ => {
                    let iop = match base_op {
                        MirBinOp::Add => IntBinOp::Add,
                        MirBinOp::Sub => IntBinOp::Sub,
                        _ => IntBinOp::Mul,
                    };
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, lhs_info.ty)],
                        op: Op::IntBin { op: iop, lhs, rhs },
                    });
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed_blocks,
                        out,
                        lhs_info,
                        dst_info,
                    );
                    Ok((out, dst_info))
                }
            },
            MirBinOp::Div | MirBinOp::Mod => {
                // Guard against division by zero with a cold trap block.
                let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
                let is_zero = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(is_zero, Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::Eq,
                        lhs: rhs,
                        rhs: zero,
                    },
                });
                if is_modular_div {
                    self.emit_message_trap_branch(
                        cursor,
                        completed_blocks,
                        is_zero,
                        radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED,
                        radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                        TrapKind::DivisionByZero,
                    );
                } else {
                    self.emit_trap_branch(
                        cursor,
                        completed_blocks,
                        is_zero,
                        TrapKind::DivisionByZero,
                    );
                }

                let iop = match (base_op, lhs_info.is_unsigned()) {
                    (MirBinOp::Div, false) => IntBinOp::SDivFloor,
                    (MirBinOp::Mod, false) => IntBinOp::SRemFloor,
                    (MirBinOp::Div, true) => IntBinOp::UDiv,
                    _ => IntBinOp::URem,
                };
                if matches!(
                    dst_info.policy,
                    ScalarPolicy::WrappingSigned | ScalarPolicy::SaturatingSigned
                ) {
                    // Guard signed `MIN / -1` (and `MIN % -1`) so wrapping yields `MIN` / `0`
                    // and saturating yields `MAX` / `0` instead of trapping in `SDivFloor`.
                    let min_val =
                        self.emit_const(&mut cursor.insts, signed_min_constant(lhs_info.ty));
                    let neg_one =
                        self.emit_const(&mut cursor.insts, signed_neg_one_constant(lhs_info.ty));
                    let is_min = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(is_min, Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::Eq,
                            lhs,
                            rhs: min_val,
                        },
                    });
                    let is_neg_one = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(is_neg_one, Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::Eq,
                            lhs: rhs,
                            rhs: neg_one,
                        },
                    });
                    let is_overflow = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(is_overflow, Ty::I8)],
                        op: Op::Bit {
                            op: BitOp::And,
                            lhs: is_min,
                            rhs: is_neg_one,
                        },
                    });

                    let ovf_bb = self.alloc_block();
                    let normal_bb = self.alloc_block();
                    let join_bb = self.alloc_block();

                    let mut ovf_insts = Vec::new();
                    let ovf_const = if base_op == MirBinOp::Mod {
                        zero_constant(lhs_info.ty)
                    } else if dst_info.policy == ScalarPolicy::WrappingSigned {
                        signed_min_constant(lhs_info.ty)
                    } else {
                        signed_max_constant(lhs_info.ty)
                    };
                    let ovf_res = self.emit_const(&mut ovf_insts, ovf_const);
                    self.extra_blocks.push(Block {
                        id: ovf_bb,
                        hint: BlockHint::Cold,
                        params: vec![],
                        insts: ovf_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![ovf_res],
                        },
                    });

                    let norm_res = self.alloc_val();
                    self.extra_blocks.push(Block {
                        id: normal_bb,
                        hint: BlockHint::Normal,
                        params: vec![],
                        insts: vec![Inst {
                            results: vec![(norm_res, lhs_info.ty)],
                            op: Op::IntBin { op: iop, lhs, rhs },
                        }],
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![norm_res],
                        },
                    });

                    completed_blocks.push(Block {
                        id: cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: std::mem::take(&mut cursor.cur_bb_params),
                        insts: std::mem::take(&mut cursor.insts),
                        term: Term::Branch {
                            cond: is_overflow,
                            then_bb: ovf_bb,
                            then_args: vec![],
                            else_bb: normal_bb,
                            else_args: vec![],
                        },
                    });

                    let joined = self.alloc_val();
                    cursor.cur_bb_id = join_bb;
                    cursor.cur_bb_params = vec![(joined, lhs_info.ty)];
                    let joined = self.finish_scalar_to_dst(
                        cursor,
                        completed_blocks,
                        joined,
                        lhs_info,
                        dst_info,
                    );
                    Ok((joined, dst_info))
                } else {
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, lhs_info.ty)],
                        op: Op::IntBin { op: iop, lhs, rhs },
                    });
                    let out = self.finish_scalar_to_dst(
                        cursor,
                        completed_blocks,
                        out,
                        lhs_info,
                        dst_info,
                    );
                    Ok((out, dst_info))
                }
            }
            MirBinOp::And | MirBinOp::BitAnd => {
                let out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out, lhs_info.ty)],
                    op: Op::Bit {
                        op: BitOp::And,
                        lhs,
                        rhs,
                    },
                });
                let out =
                    self.finish_scalar_to_dst(cursor, completed_blocks, out, lhs_info, dst_info);
                Ok((out, dst_info))
            }
            MirBinOp::Or | MirBinOp::BitOr => {
                let out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out, lhs_info.ty)],
                    op: Op::Bit {
                        op: BitOp::Or,
                        lhs,
                        rhs,
                    },
                });
                let out =
                    self.finish_scalar_to_dst(cursor, completed_blocks, out, lhs_info, dst_info);
                Ok((out, dst_info))
            }
            MirBinOp::BitXor => {
                let out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out, lhs_info.ty)],
                    op: Op::Bit {
                        op: BitOp::Xor,
                        lhs,
                        rhs,
                    },
                });
                let out =
                    self.finish_scalar_to_dst(cursor, completed_blocks, out, lhs_info, dst_info);
                Ok((out, dst_info))
            }
            MirBinOp::Shl | MirBinOp::Shr => {
                // Widen left operands before shifting, so both the count limit
                // and overflow roundtrip use the destination width.
                let (lhs, lhs_info) = if base_op == MirBinOp::Shl
                    && lhs_info.bit_width < dst_info.bit_width
                    && (lhs_info.is_signed_int() == dst_info.is_signed_int()
                        || (!lhs_info.is_signed_int() && dst_info.is_signed_int()))
                {
                    let lhs = self.fit_extend(&mut cursor.insts, lhs, lhs_info, dst_info.ty);
                    (lhs, dst_info)
                } else {
                    (lhs, lhs_info)
                };
                let shift_op = if base_op == MirBinOp::Shl {
                    BitOp::Shl
                } else if lhs_info.policy == ScalarPolicy::Bits || lhs_info.is_unsigned() {
                    BitOp::LShr
                } else {
                    BitOp::AShr
                };
                let (count, within) = self.lower_shift_count(
                    rhs,
                    rhs_info,
                    lhs_info,
                    dst_info,
                    cursor,
                    completed_blocks,
                );
                let shifted = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(shifted, lhs_info.ty)],
                    op: Op::Bit {
                        op: shift_op,
                        lhs,
                        rhs: count,
                    },
                });
                // Exact-family left shifts apply the destination store policy on
                // oversized counts: a nonzero lhs overflows the width, so trapping
                // numbers raise StoreOverflow and saturating numbers clamp to the
                // signed/unsigned extrema (zero stays zero). Right shifts and the
                // wrapping/bits families keep a defined oversized result instead.
                let exact_trapping = matches!(
                    dst_info.policy,
                    ScalarPolicy::TrappingSigned | ScalarPolicy::TrappingUnsigned
                );
                let exact_saturating = matches!(
                    dst_info.policy,
                    ScalarPolicy::SaturatingSigned | ScalarPolicy::SaturatingUnsigned
                );
                if exact_trapping && base_op == MirBinOp::Shl {
                    let zero_flag = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let oversized = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(oversized, Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::Eq,
                            lhs: within,
                            rhs: zero_flag,
                        },
                    });
                    let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
                    let nonzero = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(nonzero, Ty::I8)],
                        op: Op::Cmp {
                            op: CmpOp::Ne,
                            lhs,
                            rhs: zero,
                        },
                    });
                    let overflow_wide = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(overflow_wide, Ty::I8)],
                        op: Op::Bit {
                            op: BitOp::And,
                            lhs: oversized,
                            rhs: nonzero,
                        },
                    });
                    let round = self.shl_roundtrip_mismatch(
                        &mut cursor.insts,
                        lhs,
                        shifted,
                        count,
                        lhs_info,
                    );
                    let in_range =
                        self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, round, within);
                    let overflow = self.emit_bit(
                        &mut cursor.insts,
                        BitOp::Or,
                        Ty::I8,
                        overflow_wide,
                        in_range,
                    );
                    self.emit_trap_branch(
                        cursor,
                        completed_blocks,
                        overflow,
                        TrapKind::StoreOverflow,
                    );
                    // Carrier roundtrip only sees carrier overflow; a narrow
                    // width (e.g. signed[7] 60<<1=120 in I8) needs the width
                    // range trap. Oversized counts pin shifted to lhs, which
                    // is already in width range, so this cannot fire there.
                    self.emit_range_trap(cursor, completed_blocks, shifted, dst_info);
                    let out = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(out, lhs_info.ty)],
                        op: Op::Select {
                            cond: within,
                            when_true: shifted,
                            when_false: zero,
                        },
                    });
                    let out = self.canonicalize(&mut cursor.insts, out, dst_info);
                    return Ok((out, dst_info));
                }

                let oversized = if base_op == MirBinOp::Shr
                    && matches!(
                        lhs_info.policy,
                        ScalarPolicy::WrappingSigned
                            | ScalarPolicy::TrappingSigned
                            | ScalarPolicy::SaturatingSigned
                    ) {
                    // Arithmetic right shift floors at the sign bit once the
                    // count reaches the width; MIR's exact and wrapping routes
                    // agree on that defined result.
                    let floor = self.emit_const(
                        &mut cursor.insts,
                        int_constant(lhs_info.ty, i64::from(lhs_info.bit_width.max(1)) - 1),
                    );
                    let saturated = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(saturated, lhs_info.ty)],
                        op: Op::Bit {
                            op: BitOp::AShr,
                            lhs,
                            rhs: floor,
                        },
                    });
                    saturated
                } else if exact_saturating && base_op == MirBinOp::Shl {
                    // Clamp the mathematical overflow: negative → MIN, positive →
                    // MAX, zero → 0 (unsigned words have no negative extrema).
                    let zero = self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty));
                    if dst_info.is_unsigned() {
                        let max =
                            self.emit_const(&mut cursor.insts, unsigned_max_constant(lhs_info.ty));
                        let nonzero = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(nonzero, Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::Ne,
                                lhs,
                                rhs: zero,
                            },
                        });
                        let sat = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(sat, lhs_info.ty)],
                            op: Op::Select {
                                cond: nonzero,
                                when_true: max,
                                when_false: zero,
                            },
                        });
                        sat
                    } else {
                        let min =
                            self.emit_const(&mut cursor.insts, signed_min_constant(lhs_info.ty));
                        let max =
                            self.emit_const(&mut cursor.insts, signed_max_constant(lhs_info.ty));
                        let is_neg = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(is_neg, Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::SLt,
                                lhs,
                                rhs: zero,
                            },
                        });
                        let is_pos = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(is_pos, Ty::I8)],
                            op: Op::Cmp {
                                op: CmpOp::SGt,
                                lhs,
                                rhs: zero,
                            },
                        });
                        let pos_or_zero = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(pos_or_zero, lhs_info.ty)],
                            op: Op::Select {
                                cond: is_pos,
                                when_true: max,
                                when_false: zero,
                            },
                        });
                        let sat = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(sat, lhs_info.ty)],
                            op: Op::Select {
                                cond: is_neg,
                                when_true: min,
                                when_false: pos_or_zero,
                            },
                        });
                        sat
                    }
                } else {
                    // Wrapping words, raw bits, and unsigned exact right shifts:
                    // every bit moves out → zero.
                    self.emit_const(&mut cursor.insts, zero_constant(lhs_info.ty))
                };
                let mut cond = within;
                let mut shifted_val = shifted;
                if (dst_info.policy == ScalarPolicy::Bits && lhs_info.ty == dst_info.ty)
                    || (base_op == MirBinOp::Shl
                        && matches!(
                            dst_info.policy,
                            ScalarPolicy::WrappingSigned | ScalarPolicy::WrappingUnsigned
                        ))
                {
                    shifted_val = self.canonicalize(&mut cursor.insts, shifted, dst_info);
                }
                if exact_saturating && base_op == MirBinOp::Shl {
                    let round = self.shl_roundtrip_mismatch(
                        &mut cursor.insts,
                        lhs,
                        shifted,
                        count,
                        lhs_info,
                    );
                    let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                    let xored = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, round, one);
                    cond = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, within, xored);
                }
                let out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out, lhs_info.ty)],
                    op: Op::Select {
                        cond,
                        when_true: shifted_val,
                        when_false: oversized,
                    },
                });
                let out = if base_op == MirBinOp::Shr
                    && matches!(
                        (lhs_info.ty.int_bits(), dst_info.ty.int_bits()),
                        (Some(from), Some(to)) if from < to
                    ) {
                    // Widen the selected right-shift result in the source
                    // signedness after count classification and sign-floor
                    // have already run at the source width.
                    let widened = self.fit_extend(&mut cursor.insts, out, lhs_info, dst_info.ty);
                    if dst_info.policy == ScalarPolicy::Bits {
                        self.canonicalize(&mut cursor.insts, widened, dst_info)
                    } else {
                        widened
                    }
                } else if exact_saturating && base_op == MirBinOp::Shl {
                    // Saturating extremes above use carrier min/max and the
                    // carrier roundtrip misses narrow-width overflow
                    // (signed[7] 60<<1); clamp the final result to [MIN_w, MAX_w].
                    self.clamp_to_width(&mut cursor.insts, out, dst_info, false)
                } else {
                    out
                };
                Ok((out, dst_info))
            }
            MirBinOp::Coalesce => Err(refuse("coalesce", &self.name)),
            MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::Gt
            | MirBinOp::LtEq
            | MirBinOp::GtEq => Err(refuse("cmp-op", &self.name)),
            MirBinOp::DivWord(_) | MirBinOp::ModWord(_) => Err(refuse("mir-bin-op", &self.name)),
        }
    }
}

fn bind_entry_params(
    lowerer: &mut FnLowerer<'_>,
    func: &MirFunction,
    sig_info: &FnSigInfo,
    config: LowerConfig,
    cursor: &mut BlockCursor,
) {
    if config.thread_arena {
        let arena = lowerer.alloc_val();
        cursor.cur_bb_params.push((arena, Ty::Ptr));
        lowerer.arena_val = Some(arena);
    }
    if func.is_generator {
        let col_param = lowerer.alloc_val();
        cursor.cur_bb_params.push((col_param, Ty::Ptr));
        let col_slot = lowerer.alloc_slot(Ty::Ptr);
        lowerer.store_slot(&mut cursor.insts, col_slot, col_param);
        lowerer.lifecycle.collector_slot = Some(col_slot);
    }
    if let Some((env_local, _)) = sig_info.env_local {
        let env_param = lowerer.alloc_val();
        cursor.cur_bb_params.push((env_param, Ty::Ptr));
        if let Some(LocalStorage::Handle { slot, .. }) =
            lowerer.local_storage.get(&env_local).cloned()
        {
            lowerer.store_slot(&mut cursor.insts, slot, env_param);
        }
    }
    for (idx, param) in func.params.iter().enumerate() {
        let by_ref = sig_info.param_by_ref.get(idx).copied().unwrap_or(false);
        let storage = lowerer.local_storage[&param.local].clone();
        if by_ref {
            match storage {
                LocalStorage::Void | LocalStorage::Nil => {}
                LocalStorage::Scalar { slot, info } => {
                    let addr_val = lowerer.alloc_val();
                    cursor.cur_bb_params.push((addr_val, Ty::Ptr));
                    let addr_slot = lowerer.alloc_slot(Ty::Ptr);
                    lowerer.store_slot(&mut cursor.insts, addr_slot, addr_val);
                    lowerer.mut_ref_out_slots.push((param.local, addr_slot));
                    let init_val = lowerer.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(init_val, info.ty)],
                        op: Op::Load {
                            addr: addr_val,
                            offset: 0,
                            ty: info.ty,
                            flags: MemFlags::natural(),
                        },
                    });
                    lowerer.store_slot(&mut cursor.insts, slot, init_val);
                }
                LocalStorage::Physical { slot, layout } => {
                    let addr_val = lowerer.alloc_val();
                    cursor.cur_bb_params.push((addr_val, Ty::Ptr));
                    let addr_slot = lowerer.alloc_slot(Ty::Ptr);
                    lowerer.store_slot(&mut cursor.insts, addr_slot, addr_val);
                    lowerer.mut_ref_out_slots.push((param.local, addr_slot));
                    let dst_ptr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                    lowerer.emit_mem_copy(&mut cursor.insts, dst_ptr, addr_val, layout.size);
                }
                LocalStorage::RuntimeArray { slot, .. } | LocalStorage::Handle { slot, .. } => {
                    let addr_val = lowerer.alloc_val();
                    cursor.cur_bb_params.push((addr_val, Ty::Ptr));
                    let addr_slot = lowerer.alloc_slot(Ty::Ptr);
                    lowerer.store_slot(&mut cursor.insts, addr_slot, addr_val);
                    lowerer.mut_ref_out_slots.push((param.local, addr_slot));
                    let init_val = lowerer.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(init_val, Ty::Ptr)],
                        op: Op::Load {
                            addr: addr_val,
                            offset: 0,
                            ty: Ty::Ptr,
                            flags: MemFlags::natural(),
                        },
                    });
                    lowerer.store_slot(&mut cursor.insts, slot, init_val);
                }
            }
        } else {
            match storage {
                LocalStorage::Void | LocalStorage::Nil => {}
                LocalStorage::Scalar { slot, info } => {
                    let pv = lowerer.alloc_val();
                    cursor.cur_bb_params.push((pv, info.ty));
                    lowerer.store_slot(&mut cursor.insts, slot, pv);
                }
                LocalStorage::Physical { slot, layout } => {
                    let src_ptr = lowerer.alloc_val();
                    cursor.cur_bb_params.push((src_ptr, Ty::Ptr));
                    let dst_ptr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                    lowerer.emit_mem_copy(&mut cursor.insts, dst_ptr, src_ptr, layout.size);
                }
                LocalStorage::RuntimeArray { slot, .. } | LocalStorage::Handle { slot, .. } => {
                    let pv = lowerer.alloc_val();
                    cursor.cur_bb_params.push((pv, Ty::Ptr));
                    lowerer.store_slot(&mut cursor.insts, slot, pv);
                }
            }
        }
    }
    if sig_info.ret_out {
        let ptr = lowerer.alloc_val();
        cursor.cur_bb_params.push((ptr, Ty::Ptr));
        lowerer.ret_out_ptr = Some(ptr);
    }
    if sig_info.err_out {
        let ptr = lowerer.alloc_val();
        cursor.cur_bb_params.push((ptr, Ty::Ptr));
        lowerer.err_ptr = Some(ptr);
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    func: &MirFunction,
    name: String,
    sig_info: &FnSigInfo,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
    closure_envs: &HashMap<MirClosureEnvironmentId, &MirClosureEnvironment>,
    shim_map: &mut HashMap<MirFunctionId, FuncId>,
    pending_shims: &mut Vec<MirFunctionId>,
    producer_map: &mut HashMap<MirFunctionId, FuncId>,
    pending_producers: &mut Vec<MirFunctionId>,
    next_func_id: &mut u32,
    is_recursive: bool,
    entry_prologue: Option<EntryPrologue<'_>>,
    channel_handles: &HashSet<TypeId>,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    mir_ctx: &MirValidationContext<'_>,
    types: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    data: &mut DataTable,
    imports: &mut ImportTable,
    config: LowerConfig,
) -> Result<Function, LowerError> {
    // Diagnose unsupported operations before their operand storage is classified:
    // thread-reduce, scan, complex, and tensor-compare locals can themselves be unsupported.
    for block in &func.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                && (matches!(
                    call.intrinsic,
                    radix_mir::MirIntrinsic::ThreadReduce(_) | radix_mir::MirIntrinsic::Scan(_)
                ) || matches!(
                    &call.intrinsic,
                    radix_mir::MirIntrinsic::ShapedCompare(cmp)
                        if matches!(cmp.family, radix_types::shaped_compare::ShapedFamily::Tensor)
                ))
            {
                return Err(refuse(emit::intrinsic_family(&call.intrinsic), &name));
            }
        }
    }
    let special_slots = closures::scan_special_slots(func, sig_info.env_local);
    let mut lowerer = FnLowerer {
        name: name.clone(),
        mir_ctx,
        types,
        fn_map,
        def_index,
        closure_envs,
        shim_map,
        pending_shims,
        producer_map,
        pending_producers,
        next_func_id,
        lifecycle: lifecycle::LifecycleState {
            is_recursive,
            is_generator: func.is_generator,
            generator_ret_repr: func.is_generator.then(|| sig_info.ret_repr.clone()),
            ..lifecycle::LifecycleState::default()
        },
        lifecycle_has_error: sig_info.err_repr.is_some(),
        lifecycle_err_reg_ty: (!sig_info.err_out).then_some(match &sig_info.err_repr {
            Some(ValueRepr::Scalar(info)) => info.ty,
            Some(ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_)) => Ty::Ptr,
            _ => Ty::I64,
        }),
        ret_repr: sig_info.ret_repr.clone(),
        err_repr: sig_info.err_repr.clone(),
        err_out: sig_info.err_out,
        is_generator: func.is_generator,
        thread_arena: config.thread_arena,
        channel_handles,
        handler_targets,
        handler_routes,
        channel_handlers: HashMap::new(),
        interner,
        data,
        imports,
        arena_val: None,
        ret_out_ptr: None,
        err_ptr: None,
        mut_ref_out_slots: vec![],
        next_val: 0,
        next_block: 0,
        slots: vec![],
        local_storage: HashMap::new(),
        temp_storage: HashMap::new(),
        local_tys: HashMap::new(),
        temp_tys: HashMap::new(),
        block_val_tys: HashMap::new(),
        block_map: HashMap::new(),
        val_reprs: HashMap::new(),
        extra_blocks: vec![],
    };

    // Pre-collect referenced MirValueIds per block and analyze fusable widened arithmetic pairs.
    let referenced_per_block: HashMap<MirBlockId, std::collections::HashSet<MirValueId>> = func
        .blocks
        .iter()
        .map(|b| (b.id, collect_referenced_value_ids(b)))
        .collect();
    let fusion_plan = fusion::analyze_fusions(func, mir_ctx, &referenced_per_block);

    // Allocate stack slots for non-void MIR parameters, locals, and non-fused temporaries.
    for (param, repr) in func.params.iter().zip(&sig_info.param_reprs) {
        let storage = alloc_storage(&mut lowerer, repr, &name)?;
        lowerer.local_storage.insert(param.local, storage);
        lowerer
            .local_tys
            .insert(param.local, param.ty.semantic_id());
    }
    for local in &func.locals {
        lowerer
            .local_tys
            .entry(local.id)
            .or_insert(local.ty.semantic_id());
        if lowerer.local_storage.contains_key(&local.id) {
            continue;
        }
        let storage = closures::alloc_slot_with_override(
            &mut lowerer,
            special_slots.get_local(local.id),
            local.ty,
            &name,
        )?;
        lowerer.local_storage.insert(local.id, storage);
    }
    for temp in &func.temps {
        lowerer.temp_tys.insert(temp.id, temp.ty.semantic_id());
        if fusion_plan.fused_temps.contains(&temp.id) {
            continue;
        }
        let storage = closures::alloc_slot_with_override(
            &mut lowerer,
            special_slots.get_temp(temp.id),
            temp.ty,
            &name,
        )?;
        lowerer.temp_storage.insert(temp.id, storage);
    }

    // Reserve LIR block IDs matching MIR blocks. When an explicit `main` needs a
    // display-token or `--help` prologue, place it in a synthetic `BlockId(0)` so
    // any loop back-edge to MIR `bb0` never re-runs entry initialization.
    let prologue_bb = entry_prologue.map(|_| lowerer.alloc_block());
    for block in &func.blocks {
        let bid = lowerer.alloc_block();
        lowerer.block_map.insert(block.id, bid);
    }

    let mut completed_blocks =
        Vec::with_capacity(func.blocks.len() + usize::from(prologue_bb.is_some()));

    if let (Some(pro_id), Some(prologue)) = (prologue_bb, entry_prologue) {
        let mir_bb0 = lowerer.resolve_block(func.blocks[0].id)?;
        let mut pro_cursor = BlockCursor {
            cur_bb_id: pro_id,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: HashMap::new(),
        };
        bind_entry_params(&mut lowerer, func, sig_info, config, &mut pro_cursor);
        if let Some(tokens) = prologue.display_tokens {
            let mut tok_args = Vec::with_capacity(8);
            for word in [&tokens.true_, &tokens.false_, &tokens.none, &tokens.tuple] {
                let (ptr, len) = if word.is_empty() {
                    (
                        lowerer.emit_const(&mut pro_cursor.insts, Constant::NullPtr),
                        lowerer.emit_const(&mut pro_cursor.insts, Constant::I64(0)),
                    )
                } else {
                    let data_id = lowerer.data.intern_raw_utf8(word);
                    let ptr = lowerer.emit_data_addr(&mut pro_cursor.insts, data_id);
                    let len_val = i64::try_from(word.len()).unwrap_or(0);
                    let len = lowerer.emit_const(&mut pro_cursor.insts, Constant::I64(len_val));
                    (ptr, len)
                };
                tok_args.push(ptr);
                tok_args.push(len);
            }
            let import = lowerer.imports.set_display_tokens();
            lowerer.call_rt_import_void(&mut pro_cursor.insts, import, &tok_args);
        }
        let pro_term = if let Some(help) = prologue.cli_help {
            let (help_ptr, help_len) = if help.is_empty() {
                (
                    lowerer.emit_const(&mut pro_cursor.insts, Constant::NullPtr),
                    lowerer.emit_const(&mut pro_cursor.insts, Constant::I64(0)),
                )
            } else {
                let data_id = lowerer.data.intern_raw_utf8(help);
                let ptr = lowerer.emit_data_addr(&mut pro_cursor.insts, data_id);
                let len_val = i64::try_from(help.len()).unwrap_or(0);
                let len = lowerer.emit_const(&mut pro_cursor.insts, Constant::I64(len_val));
                (ptr, len)
            };
            let import = lowerer.imports.cli_help();
            let printed = lowerer.call_rt_import_val(
                &mut pro_cursor.insts,
                import,
                &[help_ptr, help_len],
                Ty::I32,
            );
            let zero32 = lowerer.emit_const(&mut pro_cursor.insts, Constant::I32(0));
            let is_help = lowerer.emit_cmp(&mut pro_cursor.insts, CmpOp::Ne, printed, zero32);
            let help_exit_bb = lowerer.alloc_block();
            let mut exit_insts = Vec::new();
            let mut ret_vals = Vec::with_capacity(sig_info.sig.rets.len());
            for &ty in &sig_info.sig.rets {
                ret_vals.push(lowerer.emit_const(&mut exit_insts, zero_constant(ty)));
            }
            lowerer.extra_blocks.push(Block {
                id: help_exit_bb,
                params: Vec::new(),
                hint: BlockHint::Cold,
                insts: exit_insts,
                term: Term::Return { vals: ret_vals },
            });
            Term::Branch {
                cond: is_help,
                then_bb: help_exit_bb,
                then_args: Vec::new(),
                else_bb: mir_bb0,
                else_args: Vec::new(),
            }
        } else {
            Term::Jump {
                target: mir_bb0,
                args: Vec::new(),
            }
        };
        completed_blocks.push(Block {
            id: pro_cursor.cur_bb_id,
            params: pro_cursor.cur_bb_params,
            hint: BlockHint::Normal,
            insts: pro_cursor.insts,
            term: pro_term,
        });
    }

    for (block_idx, mir_block) in func.blocks.iter().enumerate() {
        lowerer.block_val_tys.clear();
        let referenced_vals = &referenced_per_block[&mir_block.id];
        let mut cursor = BlockCursor {
            cur_bb_id: lowerer.resolve_block(mir_block.id)?,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: HashMap::new(),
        };

        if block_idx == 0 {
            if prologue_bb.is_none() {
                bind_entry_params(&mut lowerer, func, sig_info, config, &mut cursor);
            }
            lowerer.emit_lifecycle_prologue(func, &mut cursor)?;
        }

        let mut stmt_idx = 0;
        while stmt_idx < mir_block.statements.len() {
            if let Some(pair) = fusion_plan.pairs.get(&(mir_block.id, stmt_idx)) {
                lowerer.lower_fused_wide_op(
                    &mir_block.statements[stmt_idx],
                    &mir_block.statements[stmt_idx + 1],
                    pair,
                    &mut cursor,
                    &mut completed_blocks,
                )?;
                stmt_idx += 2;
                continue;
            }
            let stmt = &mir_block.statements[stmt_idx];
            stmt_idx += 1;
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    let lowered = lowerer.lower_value(value, &mut cursor, &mut completed_blocks)?;
                    let recorded = if referenced_vals.contains(&value.id) {
                        match &lowered {
                            LoweredValue::Physical {
                                addr,
                                layout,
                                base_place: Some(_),
                            } => {
                                let snap =
                                    lowerer.snapshot_physical(&mut cursor.insts, *addr, layout);
                                LoweredValue::Physical {
                                    addr: snap,
                                    layout: layout.clone(),
                                    base_place: None,
                                }
                            }
                            _ => lowered.clone(),
                        }
                    } else {
                        lowered.clone()
                    };
                    cursor.block_vals.insert(value.id, recorded);
                    if let Ok(vr) = classify_repr_with_channels(
                        lowerer.mir_ctx,
                        value.ty,
                        &lowerer.name,
                        lowerer.channel_handles,
                    ) {
                        lowerer.val_reprs.insert(value.id, vr);
                    }
                    lowerer
                        .block_val_tys
                        .insert(value.id, value.ty.semantic_id());
                    if lowerer.try_write_complex_part(
                        place,
                        &lowered,
                        &mut cursor,
                        &mut completed_blocks,
                    )? {
                        continue;
                    }
                    let dest =
                        lowerer.resolve_place_typed(place, &mut cursor, &mut completed_blocks)?;
                    lowerer.write_resolved_place(
                        dest,
                        lowered,
                        &mut cursor,
                        &mut completed_blocks,
                    )?;
                    if let Some(dst_slot) = ChannelSlot::from_place(place) {
                        let copied_handler = match &value.kind {
                            MirValueKind::Operand(op) => {
                                ChannelSlot::from_operand(op).and_then(|src_slot| {
                                    lowerer.channel_handlers.get(&src_slot).copied()
                                })
                            }
                            _ => None,
                        };
                        if let Some(handler_id) = copied_handler {
                            lowerer.channel_handlers.insert(dst_slot, handler_id);
                        } else {
                            lowerer.channel_handlers.remove(&dst_slot);
                        }
                    }
                }
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    let callee_id = match callee {
                        MirCallee::Closure(closure) => {
                            lowerer.lower_closure_call(
                                destination.as_ref(),
                                closure,
                                args,
                                &mut cursor,
                                &mut completed_blocks,
                            )?;
                            continue;
                        }
                        MirCallee::Value(callee_op) => {
                            lowerer.lower_indirect_call(
                                destination.as_ref(),
                                callee_op,
                                args,
                                &mut cursor,
                                &mut completed_blocks,
                            )?;
                            continue;
                        }
                        MirCallee::Function(id) => *id,
                        MirCallee::Definition { source, type_args } => {
                            closures::resolve_definition_callee(
                                *source,
                                type_args,
                                args,
                                lowerer.def_index,
                                lowerer.fn_map,
                                &lowerer,
                            )?
                        }
                    };
                    let callee_sig = lowerer
                        .fn_map
                        .get(&callee_id)
                        .ok_or(LowerError::UnknownFunction(callee_id))?
                        .clone();
                    if callee_sig.err_repr.is_some() {
                        return Err(LowerError::Unsupported {
                            feature: "direct-call-to-fallible-fn",
                            context: lowerer.name.clone(),
                        });
                    }
                    let (mut lir_args, writebacks) = lower_call_args(
                        &mut lowerer,
                        args,
                        &callee_sig.param_reprs,
                        &callee_sig.param_by_ref,
                        &mut cursor,
                        &mut completed_blocks,
                    )?;
                    let out_slot = match &callee_sig.ret_repr {
                        ValueRepr::Physical(layout) => {
                            let slot = lowerer.alloc_out_layout_slot(layout.size, layout.align);
                            let addr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                            lir_args.push(addr);
                            Some((slot, layout.clone()))
                        }
                        _ => None,
                    };
                    let mut results = Vec::new();
                    match &callee_sig.ret_repr {
                        ValueRepr::Scalar(r) => results.push((lowerer.alloc_val(), r.ty)),
                        ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                            results.push((lowerer.alloc_val(), Ty::Ptr));
                        }
                        ValueRepr::Void
                        | ValueRepr::Nil
                        | ValueRepr::Never
                        | ValueRepr::Physical(_) => {}
                    }
                    let ret_val = results.first().map(|(v, _)| *v);
                    cursor.insts.push(Inst {
                        results,
                        op: Op::Call {
                            func: callee_sig.lir_id,
                            args: lir_args,
                        },
                    });
                    lowerer.apply_mut_ref_writebacks(
                        &writebacks,
                        &mut cursor,
                        &mut completed_blocks,
                    )?;
                    if let Some(dest_place) = destination {
                        match (&callee_sig.ret_repr, ret_val, out_slot) {
                            (ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never, _, _) => {}
                            (ValueRepr::Scalar(info), Some(rv), _) => {
                                let dest = lowerer.resolve_place_typed(
                                    dest_place,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                                lowerer.write_resolved_place(
                                    dest,
                                    LoweredValue::Scalar(rv, *info),
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                            (ValueRepr::RuntimeArray(_), Some(rv), _) => {
                                let dest = lowerer.resolve_place_typed(
                                    dest_place,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                                lowerer.write_resolved_place(
                                    dest,
                                    LoweredValue::RuntimeArray { handle: rv },
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                            (ValueRepr::Handle(kind), Some(rv), _) => {
                                let dest = lowerer.resolve_place_typed(
                                    dest_place,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                                lowerer.write_resolved_place(
                                    dest,
                                    LoweredValue::Handle {
                                        ptr: rv,
                                        kind: *kind,
                                    },
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                            (ValueRepr::Physical(_), _, Some((slot, layout))) => {
                                let src_addr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                                let dest = lowerer.resolve_place_typed(
                                    dest_place,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                                lowerer.write_resolved_place(
                                    dest,
                                    LoweredValue::Physical {
                                        addr: src_addr,
                                        layout,
                                        base_place: None,
                                    },
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                            _ => {}
                        }
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    lowerer.lower_runtime(destination, call, &mut cursor, &mut completed_blocks)?;
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    lowerer.lower_construct(
                        destination,
                        aggregate,
                        &mut cursor,
                        &mut completed_blocks,
                    )?;
                }
            }
        }

        let term = match &mir_block.terminator.kind {
            MirTerminatorKind::Return(opt_op) => {
                let mut vals = Vec::new();
                let child;
                if func.is_generator {
                    child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                } else {
                    match (&sig_info.ret_repr, opt_op) {
                        (ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never, _) => {
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                        }
                        (ValueRepr::Scalar(info), Some(op)) => {
                            let (v, v_info) = lowerer.lower_scalar_operand(
                                op,
                                &mut cursor,
                                &mut completed_blocks,
                                Some(*info),
                            )?;
                            let v = lowerer.widen_scalar(&mut cursor.insts, v, v_info, info.ty);
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                            vals.push(v);
                        }
                        (ValueRepr::RuntimeArray(_), Some(op)) => {
                            let raw = lowerer.lower_typed_operand(
                                op,
                                &mut cursor,
                                &mut completed_blocks,
                                Some(&sig_info.ret_repr),
                            )?;
                            let coerced = lowerer.coerce_to_repr(
                                raw,
                                &sig_info.ret_repr,
                                &mut cursor,
                                &mut completed_blocks,
                            )?;
                            let LoweredValue::RuntimeArray { handle } = coerced else {
                                return Err(refuse("return-repr-mismatch", &lowerer.name));
                            };
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                            let handle = match child {
                                Some(c) => lowerer.emit_arena_promote_ptr(
                                    &mut cursor.insts,
                                    c,
                                    handle,
                                    &sig_info.ret_repr,
                                )?,
                                None => handle,
                            };
                            vals.push(handle);
                        }
                        (ValueRepr::Handle(kind), Some(op)) => {
                            let raw = lowerer.lower_typed_operand(
                                op,
                                &mut cursor,
                                &mut completed_blocks,
                                Some(&sig_info.ret_repr),
                            )?;
                            let coerced = lowerer.coerce_to_repr(
                                raw,
                                &sig_info.ret_repr,
                                &mut cursor,
                                &mut completed_blocks,
                            )?;
                            let LoweredValue::Handle {
                                ptr,
                                kind: val_kind,
                            } = coerced
                            else {
                                return Err(refuse("return-repr-mismatch", &lowerer.name));
                            };
                            if val_kind != *kind {
                                return Err(refuse("return-repr-mismatch", &lowerer.name));
                            }
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                            let ptr = match child {
                                Some(c) => lowerer.emit_arena_promote_ptr(
                                    &mut cursor.insts,
                                    c,
                                    ptr,
                                    &sig_info.ret_repr,
                                )?,
                                None => ptr,
                            };
                            vals.push(ptr);
                        }
                        (ValueRepr::Physical(layout), Some(op)) => {
                            let raw = lowerer.lower_typed_operand(
                                op,
                                &mut cursor,
                                &mut completed_blocks,
                                Some(&sig_info.ret_repr),
                            )?;
                            if let Some(out_ptr) = lowerer.ret_out_ptr {
                                if matches!(layout.kind, AggregateLayoutKind::Option { .. }) {
                                    lowerer.write_option_into_addr(
                                        out_ptr,
                                        None,
                                        layout,
                                        raw,
                                        &mut cursor,
                                        &mut completed_blocks,
                                    )?;
                                } else if matches!(layout.kind, AggregateLayoutKind::Union { .. }) {
                                    lowerer.write_union_into_addr(
                                        out_ptr,
                                        None,
                                        layout,
                                        raw,
                                        &mut cursor,
                                        &mut completed_blocks,
                                    )?;
                                } else {
                                    let coerced = lowerer.coerce_to_repr(
                                        raw,
                                        &sig_info.ret_repr,
                                        &mut cursor,
                                        &mut completed_blocks,
                                    )?;
                                    let LoweredValue::Physical { addr: src_addr, .. } = coerced
                                    else {
                                        return Err(refuse("return-repr-mismatch", &lowerer.name));
                                    };
                                    lowerer.emit_mem_copy(
                                        &mut cursor.insts,
                                        out_ptr,
                                        src_addr,
                                        layout.size,
                                    );
                                }
                            }
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                            if let (Some(c), Some(out_ptr)) = (child, lowerer.ret_out_ptr) {
                                lowerer.emit_arena_promote_physical_in_place(
                                    c,
                                    out_ptr,
                                    layout,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                        }
                        (_, None) => {
                            child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                        }
                    }
                }
                if let Some(err_repr) = &sig_info.err_repr {
                    if !sig_info.err_out {
                        let ok_err = match err_repr {
                            ValueRepr::Scalar(err_info) => {
                                lowerer.emit_const(&mut cursor.insts, zero_constant(err_info.ty))
                            }
                            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                                lowerer.emit_const(&mut cursor.insts, Constant::NullPtr)
                            }
                            ValueRepr::Physical(_)
                            | ValueRepr::Void
                            | ValueRepr::Nil
                            | ValueRepr::Never => {
                                return Err(refuse("return-error-repr-mismatch", &lowerer.name));
                            }
                        };
                        vals.push(ok_err);
                    }
                    let tag = lowerer.emit_const(&mut cursor.insts, Constant::I8(0));
                    vals.push(tag);
                }
                lowerer.emit_mut_ref_writebacks(child, &mut cursor, &mut completed_blocks)?;
                lowerer.emit_lifecycle_epilogue_finish(&mut cursor.insts, child)?;
                Term::Return { vals }
            }
            MirTerminatorKind::ReturnError(err_op) => {
                let mut vals = Vec::new();
                let Some(err_repr) = &sig_info.err_repr else {
                    return Err(refuse("return-error-without-error-ty", &lowerer.name));
                };
                if !func.is_generator {
                    match &sig_info.ret_repr {
                        ValueRepr::Scalar(ret_info) => {
                            let dummy =
                                lowerer.emit_const(&mut cursor.insts, zero_constant(ret_info.ty));
                            vals.push(dummy);
                        }
                        ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                            let dummy = lowerer.emit_const(&mut cursor.insts, Constant::NullPtr);
                            vals.push(dummy);
                        }
                        ValueRepr::Void
                        | ValueRepr::Nil
                        | ValueRepr::Never
                        | ValueRepr::Physical(_) => {}
                    }
                }
                let mut err_child = None;
                match err_repr {
                    ValueRepr::Scalar(err_info) => {
                        let (ev, ev_info) = lowerer.lower_scalar_operand(
                            err_op,
                            &mut cursor,
                            &mut completed_blocks,
                            Some(*err_info),
                        )?;
                        let ev = lowerer.widen_scalar(&mut cursor.insts, ev, ev_info, err_info.ty);
                        if sig_info.err_out {
                            if let Some(ptr) = lowerer.err_ptr {
                                lowerer.store_through(&mut cursor.insts, ptr, ev);
                            }
                        } else {
                            vals.push(ev);
                        }
                    }
                    ValueRepr::RuntimeArray(_) => {
                        let raw = lowerer.lower_typed_operand(
                            err_op,
                            &mut cursor,
                            &mut completed_blocks,
                            Some(err_repr),
                        )?;
                        let coerced = lowerer.coerce_to_repr(
                            raw,
                            err_repr,
                            &mut cursor,
                            &mut completed_blocks,
                        )?;
                        let LoweredValue::RuntimeArray { handle } = coerced else {
                            return Err(refuse("return-error-repr-mismatch", &lowerer.name));
                        };
                        err_child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                        let handle = match err_child {
                            Some(c) => lowerer.emit_arena_promote_ptr(
                                &mut cursor.insts,
                                c,
                                handle,
                                err_repr,
                            )?,
                            None => handle,
                        };
                        if sig_info.err_out {
                            if let Some(ptr) = lowerer.err_ptr {
                                lowerer.store_through(&mut cursor.insts, ptr, handle);
                            }
                        } else {
                            vals.push(handle);
                        }
                    }
                    ValueRepr::Handle(kind) => {
                        let raw = lowerer.lower_typed_operand(
                            err_op,
                            &mut cursor,
                            &mut completed_blocks,
                            Some(err_repr),
                        )?;
                        let coerced = lowerer.coerce_to_repr(
                            raw,
                            err_repr,
                            &mut cursor,
                            &mut completed_blocks,
                        )?;
                        let LoweredValue::Handle {
                            ptr: handle,
                            kind: val_kind,
                        } = coerced
                        else {
                            return Err(refuse("return-error-repr-mismatch", &lowerer.name));
                        };
                        if val_kind != *kind {
                            return Err(refuse("return-error-repr-mismatch", &lowerer.name));
                        }
                        err_child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                        let handle = match err_child {
                            Some(c) => lowerer.emit_arena_promote_ptr(
                                &mut cursor.insts,
                                c,
                                handle,
                                err_repr,
                            )?,
                            None => handle,
                        };
                        if sig_info.err_out {
                            if let Some(ptr) = lowerer.err_ptr {
                                lowerer.store_through(&mut cursor.insts, ptr, handle);
                            }
                        } else {
                            vals.push(handle);
                        }
                    }
                    ValueRepr::Physical(layout) => {
                        let raw = lowerer.lower_typed_operand(
                            err_op,
                            &mut cursor,
                            &mut completed_blocks,
                            Some(err_repr),
                        )?;
                        if let Some(err_ptr) = lowerer.err_ptr {
                            if matches!(layout.kind, AggregateLayoutKind::Option { .. }) {
                                lowerer.write_option_into_addr(
                                    err_ptr,
                                    None,
                                    layout,
                                    raw,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            } else if matches!(layout.kind, AggregateLayoutKind::Union { .. }) {
                                lowerer.write_union_into_addr(
                                    err_ptr,
                                    None,
                                    layout,
                                    raw,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            } else {
                                let coerced = lowerer.coerce_to_repr(
                                    raw,
                                    err_repr,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                                let LoweredValue::Physical { addr: src_addr, .. } = coerced else {
                                    return Err(refuse(
                                        "return-error-repr-mismatch",
                                        &lowerer.name,
                                    ));
                                };
                                lowerer.emit_mem_copy(
                                    &mut cursor.insts,
                                    err_ptr,
                                    src_addr,
                                    layout.size,
                                );
                            }
                            err_child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                            if let Some(c) = err_child {
                                lowerer.emit_arena_promote_physical_in_place(
                                    c,
                                    err_ptr,
                                    layout,
                                    &mut cursor,
                                    &mut completed_blocks,
                                )?;
                            }
                        }
                    }
                    ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                        return Err(refuse("return-error-repr-mismatch", &lowerer.name));
                    }
                }
                let tag = lowerer.emit_const(&mut cursor.insts, Constant::I8(1));
                vals.push(tag);
                if err_child.is_none() {
                    err_child = lowerer.emit_arena_detach(&mut cursor.insts)?;
                }
                lowerer.emit_mut_ref_writebacks(err_child, &mut cursor, &mut completed_blocks)?;
                lowerer.emit_lifecycle_epilogue_finish(&mut cursor.insts, err_child)?;
                Term::Return { vals }
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                ok_block,
                error_place,
                error_block,
            } => {
                let callee_id = match callee {
                    MirCallee::Closure(closure) => {
                        let term = lowerer.lower_closure_try_call(
                            destination.as_ref(),
                            closure,
                            args,
                            *ok_block,
                            error_place,
                            *error_block,
                            &mut cursor,
                            &mut completed_blocks,
                        )?;
                        completed_blocks.push(Block {
                            id: cursor.cur_bb_id,
                            hint: BlockHint::Normal,
                            params: cursor.cur_bb_params,
                            insts: cursor.insts,
                            term,
                        });
                        continue;
                    }
                    MirCallee::Value(callee_op) => {
                        let term = match lowerer.try_lower_stepped_settle(
                            callee_op,
                            args,
                            *ok_block,
                            error_place,
                            *error_block,
                            &mut cursor,
                            &mut completed_blocks,
                        )? {
                            Some(term) => term,
                            None => lowerer.lower_indirect_try_call(
                                destination.as_ref(),
                                callee_op,
                                args,
                                *ok_block,
                                error_place,
                                *error_block,
                                &mut cursor,
                                &mut completed_blocks,
                            )?,
                        };
                        completed_blocks.push(Block {
                            id: cursor.cur_bb_id,
                            hint: BlockHint::Normal,
                            params: cursor.cur_bb_params,
                            insts: cursor.insts,
                            term,
                        });
                        continue;
                    }
                    MirCallee::Function(id) => *id,
                    MirCallee::Definition { source, type_args } => {
                        closures::resolve_definition_callee(
                            *source,
                            type_args,
                            args,
                            lowerer.def_index,
                            lowerer.fn_map,
                            &lowerer,
                        )?
                    }
                };
                let callee_sig = lowerer
                    .fn_map
                    .get(&callee_id)
                    .ok_or(LowerError::UnknownFunction(callee_id))?
                    .clone();
                let (mut lir_args, writebacks) = lower_call_args(
                    &mut lowerer,
                    args,
                    &callee_sig.param_reprs,
                    &callee_sig.param_by_ref,
                    &mut cursor,
                    &mut completed_blocks,
                )?;
                let out_slot = match &callee_sig.ret_repr {
                    ValueRepr::Physical(layout) => {
                        let slot = lowerer.alloc_out_layout_slot(layout.size, layout.align);
                        let addr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                        lir_args.push(addr);
                        Some((slot, layout.clone()))
                    }
                    _ => None,
                };
                let mut results = Vec::new();
                let payload_val = match &callee_sig.ret_repr {
                    ValueRepr::Scalar(r) => {
                        let v = lowerer.alloc_val();
                        results.push((v, r.ty));
                        Some(v)
                    }
                    ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                        let v = lowerer.alloc_val();
                        results.push((v, Ty::Ptr));
                        Some(v)
                    }
                    ValueRepr::Void
                    | ValueRepr::Nil
                    | ValueRepr::Never
                    | ValueRepr::Physical(_) => None,
                };
                let Some(err_repr) = &callee_sig.err_repr else {
                    return Err(LowerError::Unsupported {
                        feature: "try-call-without-error-ty",
                        context: lowerer.name.clone(),
                    });
                };
                let err_slot = if callee_sig.err_out {
                    let slot = match err_repr {
                        ValueRepr::Scalar(err_info) => lowerer.alloc_out_slot(err_info.ty),
                        ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                            lowerer.alloc_out_slot(Ty::Ptr)
                        }
                        ValueRepr::Physical(layout) => {
                            lowerer.alloc_out_layout_slot(layout.size, layout.align)
                        }
                        ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                            return Err(refuse("try-call-without-error-ty", &lowerer.name));
                        }
                    };
                    let addr = lowerer.emit_stack_addr(&mut cursor.insts, slot);
                    lir_args.push(addr);
                    Some(slot)
                } else {
                    None
                };
                let err_payload = if callee_sig.err_out {
                    None
                } else {
                    let err_ty = match err_repr {
                        ValueRepr::Scalar(err_info) => err_info.ty,
                        ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => Ty::Ptr,
                        ValueRepr::Physical(_)
                        | ValueRepr::Void
                        | ValueRepr::Nil
                        | ValueRepr::Never => {
                            return Err(refuse("try-call-without-error-ty", &lowerer.name));
                        }
                    };
                    let v = lowerer.alloc_val();
                    results.push((v, err_ty));
                    Some(v)
                };
                let err_tag = lowerer.alloc_val();
                results.push((err_tag, Ty::I8));

                cursor.insts.push(Inst {
                    results,
                    op: Op::Call {
                        func: callee_sig.lir_id,
                        args: lir_args,
                    },
                });
                lowerer.apply_mut_ref_writebacks(
                    &writebacks,
                    &mut cursor,
                    &mut completed_blocks,
                )?;

                let zero_tag = lowerer.emit_const(&mut cursor.insts, Constant::I8(0));
                let is_err = lowerer.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(is_err, Ty::I8)],
                    op: Op::Cmp {
                        op: CmpOp::Ne,
                        lhs: err_tag,
                        rhs: zero_tag,
                    },
                });

                let ok_store_bb = lowerer.alloc_block();
                let mut ok_cursor = BlockCursor {
                    cur_bb_id: ok_store_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                if let Some(dest_place) = destination {
                    match (&callee_sig.ret_repr, payload_val, out_slot) {
                        (ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never, _, _) => {}
                        (ValueRepr::Scalar(info), Some(pv), _) => {
                            let dest = lowerer.resolve_place_typed(
                                dest_place,
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                            lowerer.write_resolved_place(
                                dest,
                                LoweredValue::Scalar(pv, *info),
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                        }
                        (ValueRepr::RuntimeArray(_), Some(pv), _) => {
                            let dest = lowerer.resolve_place_typed(
                                dest_place,
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                            lowerer.write_resolved_place(
                                dest,
                                LoweredValue::RuntimeArray { handle: pv },
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                        }
                        (ValueRepr::Handle(kind), Some(pv), _) => {
                            let dest = lowerer.resolve_place_typed(
                                dest_place,
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                            lowerer.write_resolved_place(
                                dest,
                                LoweredValue::Handle {
                                    ptr: pv,
                                    kind: *kind,
                                },
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                        }
                        (ValueRepr::Physical(_), _, Some((slot, layout))) => {
                            let src_addr = lowerer.emit_stack_addr(&mut ok_cursor.insts, slot);
                            let dest = lowerer.resolve_place_typed(
                                dest_place,
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                            lowerer.write_resolved_place(
                                dest,
                                LoweredValue::Physical {
                                    addr: src_addr,
                                    layout,
                                    base_place: None,
                                },
                                &mut ok_cursor,
                                &mut completed_blocks,
                            )?;
                        }
                        _ => {}
                    }
                }
                let ok_target = lowerer.resolve_block(*ok_block)?;
                lowerer.extra_blocks.push(Block {
                    id: ok_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: ok_cursor.cur_bb_params,
                    insts: ok_cursor.insts,
                    term: Term::Jump {
                        target: ok_target,
                        args: vec![],
                    },
                });

                let err_store_bb = lowerer.alloc_block();
                let mut err_cursor = BlockCursor {
                    cur_bb_id: err_store_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let err_val = match err_repr {
                    ValueRepr::Scalar(err_info) => {
                        let v = if let Some(slot) = err_slot {
                            lowerer.load_slot(&mut err_cursor.insts, slot, err_info.ty)
                        } else {
                            err_payload
                                .ok_or_else(|| refuse("try-call-without-error-ty", &lowerer.name))?
                        };
                        LoweredValue::Scalar(v, *err_info)
                    }
                    ValueRepr::RuntimeArray(_) => {
                        let handle = if let Some(slot) = err_slot {
                            lowerer.load_slot(&mut err_cursor.insts, slot, Ty::Ptr)
                        } else {
                            err_payload
                                .ok_or_else(|| refuse("try-call-without-error-ty", &lowerer.name))?
                        };
                        LoweredValue::RuntimeArray { handle }
                    }
                    ValueRepr::Handle(kind) => {
                        let ptr = if let Some(slot) = err_slot {
                            lowerer.load_slot(&mut err_cursor.insts, slot, Ty::Ptr)
                        } else {
                            err_payload
                                .ok_or_else(|| refuse("try-call-without-error-ty", &lowerer.name))?
                        };
                        LoweredValue::Handle { ptr, kind: *kind }
                    }
                    ValueRepr::Physical(layout) => {
                        let slot = err_slot
                            .ok_or_else(|| refuse("try-call-without-error-ty", &lowerer.name))?;
                        let addr = lowerer.emit_stack_addr(&mut err_cursor.insts, slot);
                        LoweredValue::Physical {
                            addr,
                            layout: layout.clone(),
                            base_place: None,
                        }
                    }
                    ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                        return Err(refuse("try-call-without-error-ty", &lowerer.name));
                    }
                };
                let err_dest = lowerer.resolve_place_typed(
                    error_place,
                    &mut err_cursor,
                    &mut completed_blocks,
                )?;
                lowerer.write_resolved_place(
                    err_dest,
                    err_val,
                    &mut err_cursor,
                    &mut completed_blocks,
                )?;
                let err_target = lowerer.resolve_block(*error_block)?;
                lowerer.extra_blocks.push(Block {
                    id: err_cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: err_cursor.cur_bb_params,
                    insts: err_cursor.insts,
                    term: Term::Jump {
                        target: err_target,
                        args: vec![],
                    },
                });

                Term::Branch {
                    cond: is_err,
                    then_bb: err_store_bb,
                    then_args: vec![],
                    else_bb: ok_store_bb,
                    else_args: vec![],
                }
            }
            MirTerminatorKind::Goto(target_bb) => Term::Jump {
                target: lowerer.resolve_block(*target_bb)?,
                args: vec![],
            },
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => {
                let (cond, _) = lowerer.lower_scalar_operand(
                    condition,
                    &mut cursor,
                    &mut completed_blocks,
                    None,
                )?;
                Term::Branch {
                    cond,
                    then_bb: lowerer.resolve_block(*then_block)?,
                    then_args: vec![],
                    else_bb: lowerer.resolve_block(*else_block)?,
                    else_args: vec![],
                }
            }
            MirTerminatorKind::Switch {
                value,
                cases,
                default,
            } => {
                lowerer.lower_switch(value, cases, *default, &mut cursor, &mut completed_blocks)?
            }
            MirTerminatorKind::Unreachable => Term::Unreachable,
        };

        completed_blocks.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cursor.cur_bb_params,
            insts: cursor.insts,
            term,
        });
    }

    completed_blocks.extend(lowerer.extra_blocks);

    Ok(Function {
        id: sig_info.lir_id,
        name,
        sig: sig_info.sig.clone(),
        section: None,
        slots: lowerer.slots,
        blocks: completed_blocks,
    })
}

pub(crate) fn alloc_storage(
    lowerer: &mut FnLowerer<'_>,
    repr: &ValueRepr,
    context: &str,
) -> Result<LocalStorage, LowerError> {
    match repr {
        ValueRepr::Void => Ok(LocalStorage::Void),
        ValueRepr::Nil => Ok(LocalStorage::Nil),
        ValueRepr::Never => Err(refuse("never-local", context)),
        ValueRepr::Scalar(info) => {
            let slot = lowerer.alloc_slot(info.ty);
            Ok(LocalStorage::Scalar { slot, info: *info })
        }
        ValueRepr::Physical(layout) => {
            let slot = lowerer.alloc_layout_slot(layout.size, layout.align);
            Ok(LocalStorage::Physical {
                slot,
                layout: layout.clone(),
            })
        }
        ValueRepr::RuntimeArray(info) => {
            let slot = lowerer.alloc_slot(Ty::Ptr);
            Ok(LocalStorage::RuntimeArray {
                slot,
                info: info.clone(),
            })
        }
        ValueRepr::Handle(kind) => {
            let slot = lowerer.alloc_slot(Ty::Ptr);
            Ok(LocalStorage::Handle { slot, kind: *kind })
        }
    }
}

/// Pending caller copy-out record for a `MutRef` call argument.
///
/// The destination [`ResolvedPlace`] is resolved strictly before the call so an
/// earlier write-back cannot mutate an index or handle referenced by a later
/// projected destination (e.g. `f(mut i, mut xs[i])`).
#[derive(Debug, Clone)]
pub(crate) struct MutRefWriteback {
    pub(crate) dest: ResolvedPlace,
    pub(crate) cell_slot: SlotId,
    pub(crate) repr: ValueRepr,
}

/// Lower MIR call arguments aligned to the unfiltered `param_reprs` list so
/// erased `Void` parameters never drift subsequent argument indices.
pub(crate) fn lower_call_args(
    lowerer: &mut FnLowerer<'_>,
    args: &[MirOperand],
    param_reprs: &[ValueRepr],
    param_by_ref: &[bool],
    cursor: &mut BlockCursor,
    completed: &mut Vec<Block>,
) -> Result<(Vec<ValId>, Vec<MutRefWriteback>), LowerError> {
    if args.len() != param_reprs.len() {
        return Err(refuse("call-arg-arity-mismatch", &lowerer.name));
    }
    let mut lir_args = Vec::with_capacity(args.len() + usize::from(lowerer.arena_val.is_some()));
    let mut writebacks = Vec::new();
    if let Some(arena) = lowerer.arena_val {
        lir_args.push(arena);
    }
    for (arg_idx, (arg, repr)) in args.iter().zip(param_reprs).enumerate() {
        let by_ref = param_by_ref.get(arg_idx).copied().unwrap_or(false);
        let resolved_dest =
            if by_ref && !matches!(repr, ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never) {
                let place = match arg {
                    MirOperand::Place(p) => Some(p.clone()),
                    MirOperand::Temp(id) => Some(MirPlace::temp(*id)),
                    _ => None,
                };
                match place {
                    Some(p) => Some(lowerer.resolve_place_typed(&p, cursor, completed)?),
                    None => None,
                }
            } else {
                None
            };
        match repr {
            ValueRepr::Void => {
                // Validate the operand cleanly without emitting any LIR argument lane.
                if !matches!(
                    lowerer.lower_typed_operand(arg, cursor, completed, Some(repr))?,
                    LoweredValue::Void
                ) {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                }
            }
            ValueRepr::Nil => {
                if !matches!(
                    lowerer.lower_typed_operand(arg, cursor, completed, Some(repr))?,
                    LoweredValue::Nil
                ) {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                }
            }
            ValueRepr::Never => return Err(refuse("never-arg", &lowerer.name)),
            ValueRepr::Scalar(info) => {
                let (v, v_info) = match &resolved_dest {
                    Some(dest) => {
                        let raw = lowerer.read_resolved_place(dest.clone(), cursor);
                        match raw {
                            LoweredValue::Scalar(v, v_info) => (v, v_info),
                            other => {
                                match lowerer.coerce_to_repr(other, repr, cursor, completed)? {
                                    LoweredValue::Scalar(v, v_info) => (v, v_info),
                                    _ => {
                                        return Err(refuse(
                                            "call-arg-repr-mismatch",
                                            &lowerer.name,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    None => lowerer.lower_scalar_operand(arg, cursor, completed, Some(*info))?,
                };
                let v = lowerer.widen_scalar(&mut cursor.insts, v, v_info, info.ty);
                if by_ref {
                    let cell_slot = lowerer.alloc_slot(info.ty);
                    lowerer.store_slot(&mut cursor.insts, cell_slot, v);
                    let cell_addr = lowerer.emit_stack_addr(&mut cursor.insts, cell_slot);
                    lir_args.push(cell_addr);
                    if let Some(dest) = resolved_dest {
                        writebacks.push(MutRefWriteback {
                            dest,
                            cell_slot,
                            repr: repr.clone(),
                        });
                    }
                } else {
                    lir_args.push(v);
                }
            }
            ValueRepr::RuntimeArray(_) => {
                let raw = match &resolved_dest {
                    Some(dest) => lowerer.read_resolved_place(dest.clone(), cursor),
                    None => lowerer.lower_typed_operand(arg, cursor, completed, Some(repr))?,
                };
                let coerced = lowerer.coerce_to_repr(raw, repr, cursor, completed)?;
                let LoweredValue::RuntimeArray { handle, .. } = coerced else {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                };
                if by_ref {
                    let cell_slot = lowerer.alloc_slot(Ty::Ptr);
                    lowerer.store_slot(&mut cursor.insts, cell_slot, handle);
                    let cell_addr = lowerer.emit_stack_addr(&mut cursor.insts, cell_slot);
                    lir_args.push(cell_addr);
                    if let Some(dest) = resolved_dest {
                        writebacks.push(MutRefWriteback {
                            dest,
                            cell_slot,
                            repr: repr.clone(),
                        });
                    }
                } else {
                    lir_args.push(handle);
                }
            }
            ValueRepr::Handle(kind) => {
                let raw = match &resolved_dest {
                    Some(dest) => lowerer.read_resolved_place(dest.clone(), cursor),
                    None => lowerer.lower_typed_operand(arg, cursor, completed, Some(repr))?,
                };
                let coerced = lowerer.coerce_to_repr(raw, repr, cursor, completed)?;
                let LoweredValue::Handle {
                    ptr,
                    kind: val_kind,
                } = coerced
                else {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                };
                if val_kind != *kind {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                }
                if by_ref {
                    let cell_slot = lowerer.alloc_slot(Ty::Ptr);
                    lowerer.store_slot(&mut cursor.insts, cell_slot, ptr);
                    let cell_addr = lowerer.emit_stack_addr(&mut cursor.insts, cell_slot);
                    lir_args.push(cell_addr);
                    if let Some(dest) = resolved_dest {
                        writebacks.push(MutRefWriteback {
                            dest,
                            cell_slot,
                            repr: repr.clone(),
                        });
                    }
                } else {
                    lir_args.push(ptr);
                }
            }
            ValueRepr::Physical(layout) => {
                let raw = match &resolved_dest {
                    Some(dest) => lowerer.read_resolved_place(dest.clone(), cursor),
                    None => lowerer.lower_typed_operand(arg, cursor, completed, Some(repr))?,
                };
                let coerced = lowerer.coerce_to_repr(raw, repr, cursor, completed)?;
                let LoweredValue::Physical { addr, .. } = coerced else {
                    return Err(refuse("call-arg-repr-mismatch", &lowerer.name));
                };
                if by_ref {
                    let cell_slot = lowerer.alloc_layout_slot(layout.size, layout.align);
                    let cell_addr = lowerer.emit_stack_addr(&mut cursor.insts, cell_slot);
                    lowerer.emit_mem_copy(&mut cursor.insts, cell_addr, addr, layout.size);
                    lir_args.push(cell_addr);
                    if let Some(dest) = resolved_dest {
                        writebacks.push(MutRefWriteback {
                            dest,
                            cell_slot,
                            repr: repr.clone(),
                        });
                    }
                } else {
                    // Snapshot into caller-owned argument storage to preserve by-value semantics
                    // even if callee accesses aliases or caller passes overlapping storage.
                    let arg_addr = lowerer.snapshot_physical(&mut cursor.insts, addr, layout);
                    lir_args.push(arg_addr);
                }
            }
        }
    }
    Ok((lir_args, writebacks))
}

mod adt;
mod aggregate;
mod closures;
mod collections;
mod containers;
mod emit;
mod fusion;
mod layout;
mod lifecycle;
mod numerics;
mod option;
mod provider;
mod runtime;
mod wide;

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;

#[cfg(test)]
#[path = "parity_test.rs"]
mod parity_tests;

#[cfg(test)]
#[path = "store_trap_test.rs"]
mod store_trap_tests;
