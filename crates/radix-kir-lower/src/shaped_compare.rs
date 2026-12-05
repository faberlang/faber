//! Fused whole-shape comparison reduction through KIR.
//!
//! Lowers [`MirIntrinsic::ShapedCompare`] (or a direct [`ShapedCompareSpec`]) to
//! a single-stage KIR [`Program`] whose sole reduction is a [`FoldOp::All`] over
//! indexed element comparisons, writing one scalar `bool` to the output buffer.
//!
//! No boolean mask buffer is allocated: `Program.scratch` is empty, broadcast
//! scalars travel as [`radix_kir::ParamKind::Scalar`] values hoisted into
//! registers before the fold loop, CPU execution in `radix-kir-clif`
//! short-circuits on the first failing element, and GPU execution on Metal
//! (`radix-kir-msl`) and CUDA (`radix-kir-ptx`) lowers to fused subgroup or
//! workgroup all-reduction kernels (`simd_all` on Metal, `vote.sync.all.pred` /
//! `bar.red.and.pred` on CUDA). Empty shapes fold over a zero-length domain and
//! return the `All` identity (`true`); IEEE-754 ordered float comparisons yield
//! `false` for any `NaN` operand.

use crate::LowerError;
use crate::grid_reduce::GRID_LANES;
use radix_kir::build::expr::{convert, eq, lit_u32, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::CompareOp;
use radix_kir::target::TargetKind;
use radix_kir::{
    Access, Determinism, Expr, Feature, KernelTier, Launch, Program, ScalarType, Size, Target,
};
use radix_mir::{
    MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirShapedCompare, MirStatementKind, MirTempId, MirTerminatorKind, MirType,
    MirValidationContext, MirValueKind, ValidatedMir,
};
pub use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};
use std::collections::HashMap;

/// Everything a fused shaped-comparison KIR program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedCompareSpec {
    /// Kernel and program stem name.
    pub name: String,
    /// Ordered element predicate (`<`, `<=`, `>`, `>=`).
    pub op: ShapedCompareOp,
    /// Operand layout preserving source evaluation and comparison order.
    pub broadcast: ShapedCompareBroadcast,
    /// Element storage type for shaped buffers (and broadcast scalar type; `f16`/`bf16`
    /// storage converts to `f32` for comparison and takes an `f32` scalar parameter).
    pub elem: ScalarType,
    /// Total element count (product of extents; `Size::lit(0)` for empty shapes).
    pub count: Size,
    /// Left operand parameter name (buffer for `Shapes`/`ShapeScalar`, scalar for `ScalarShape`).
    pub left: String,
    /// Right operand parameter name (buffer for `Shapes`/`ScalarShape`, scalar for `ShapeScalar`).
    pub right: String,
    /// Single-element boolean output buffer parameter name.
    pub output: String,
    /// Runtime extents declared when `count` references buffer extents.
    pub extents: Vec<(String, u8)>,
    /// Program determinism setting.
    pub determinism: Determinism,
}

/// Map a [`ShapedCompareOp`] to its ordered KIR [`CompareOp`].
#[must_use]
pub const fn kir_compare_op(op: ShapedCompareOp) -> CompareOp {
    match op {
        ShapedCompareOp::Below => CompareOp::Lt,
        ShapedCompareOp::BelowEq => CompareOp::Le,
        ShapedCompareOp::Above => CompareOp::Gt,
        ShapedCompareOp::AboveEq => CompareOp::Ge,
    }
}

fn resolve_type(types: &radix_types::TypeTable, ty: MirType) -> radix_types::TypeId {
    let mut id = types.peel_access_marker(ty.semantic_id()).1;
    while let Type::Alias(_, target) = types.get(id) {
        id = *target;
    }
    id
}

/// Map a MIR numeric element type to its KIR [`ScalarType`].
///
/// # Errors
///
/// Returns [`LowerError::NotYet`] for element types outside the supported KIR numeric set.
pub fn kir_numeric_scalar(
    types: &radix_types::TypeTable,
    ty: MirType,
) -> Result<ScalarType, LowerError> {
    match types.get(resolve_type(types, ty)) {
        Type::Primitive(Primitive::Float) => Ok(ScalarType::F64),
        Type::Primitive(Primitive::Int | Primitive::Signed) => Ok(ScalarType::I64),
        Type::Primitive(Primitive::Unsigned) => Ok(ScalarType::U64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => Ok(ScalarType::F16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => Ok(ScalarType::Bf16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Ok(ScalarType::F32),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Ok(ScalarType::F64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => Ok(ScalarType::I8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16) => Ok(ScalarType::I16),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Ok(ScalarType::I32),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => Ok(ScalarType::I64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => Ok(ScalarType::U8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16) => Ok(ScalarType::U16),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => Ok(ScalarType::U32),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => Ok(ScalarType::U64),
        _ => Err(LowerError::NotYet {
            recipe: "shaped compare over unsupported numeric element type",
        }),
    }
}

fn is_numeric_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::F32
            | ScalarType::F64
            | ScalarType::F16
            | ScalarType::Bf16
            | ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::I64
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
    )
}

fn storage_to_compute(expr: Expr, elem: ScalarType) -> Expr {
    if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
        convert(expr, ScalarType::F32)
    } else {
        expr
    }
}

fn scalar_param_type(elem: ScalarType) -> ScalarType {
    if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
        ScalarType::F32
    } else {
        elem
    }
}

fn gpu_reduction_plan(count: &Size, target: &Target) -> (FoldScope, u32) {
    let subgroup = target.subgroup_width.max(1);
    if let Size::Literal(n) = count
        && *n <= u64::from(subgroup)
    {
        return (FoldScope::Subgroup, subgroup);
    }
    let workgroup = GRID_LANES.min(target.max_workgroup).max(subgroup);
    (FoldScope::Workgroup, workgroup)
}

/// Build a fused shaped-comparison KIR [`Program`] for `target` at `tier`.
///
/// Lowers to a serial lane fold on CPU (`TargetKind::Cranelift`) and to a fused
/// single-stage subgroup/workgroup `FoldOp::All` kernel on Metal
/// (`TargetKind::Metal`) and CUDA (`TargetKind::Nvptx`), with broadcast scalars
/// hoisted into registers and zero scratch or intermediate mask allocation.
/// Unsupported GPU targets (`Amdgcn`, `Wgsl`) remain refused by name.
///
/// # Errors
///
/// Returns [`LowerError::NotYet`] for unsupported targets or `f64` on targets
/// without [`Feature::Float64`], and [`LowerError::Shape`] for non-numeric
/// element types.
pub fn build(
    spec: &ShapedCompareSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let is_gpu = match target.kind {
        TargetKind::Cranelift => false,
        TargetKind::Metal | TargetKind::Nvptx => true,
        TargetKind::Amdgcn(_) | TargetKind::Wgsl => {
            return Err(LowerError::NotYet {
                recipe: "shaped compare on unsupported GPU targets",
            });
        }
    };
    if !is_numeric_scalar(spec.elem) {
        return Err(LowerError::Shape {
            reason: "shaped compare requires a numeric element type",
            class: crate::RefusalClass::Impossible,
        });
    }
    if spec.elem == ScalarType::F64 && !target.supports(Feature::Float64) {
        return Err(LowerError::NotYet {
            recipe: "f64 shaped compare on targets without float64",
        });
    }
    let stage_name = format!("{}.shaped_compare", spec.name);
    let mut k = KernelBuilder::new(&stage_name);
    if !is_gpu {
        k.lane_domain();
    }

    enum SideSource {
        Buffer(radix_kir::build::BufferRef),
        Scalar(Expr),
    }

    let scalar_ty = scalar_param_type(spec.elem);
    let (left_src, right_src) = match spec.broadcast {
        ShapedCompareBroadcast::Shapes => (
            SideSource::Buffer(k.buffer(&spec.left, spec.elem, Access::Read)),
            SideSource::Buffer(k.buffer(&spec.right, spec.elem, Access::Read)),
        ),
        ShapedCompareBroadcast::ShapeScalar => {
            let left = SideSource::Buffer(k.buffer(&spec.left, spec.elem, Access::Read));
            let scalar = k.scalar(&spec.right, scalar_ty);
            // Hoist broadcast scalar into a local register before the fold loop.
            let right = SideSource::Scalar(if is_gpu { k.bind(scalar) } else { scalar });
            (left, right)
        }
        ShapedCompareBroadcast::ScalarShape => {
            let scalar = k.scalar(&spec.left, scalar_ty);
            let left = SideSource::Scalar(if is_gpu { k.bind(scalar) } else { scalar });
            let right = SideSource::Buffer(k.buffer(&spec.right, spec.elem, Access::Read));
            (left, right)
        }
    };
    let output = k.buffer(&spec.output, ScalarType::Bool, Access::Write);
    for (buffer, axis) in &spec.extents {
        k.extent(buffer, *axis);
    }

    let (fold_scope, launch_lanes) = if is_gpu {
        gpu_reduction_plan(&spec.count, target)
    } else {
        (FoldScope::Serial, 1)
    };
    let cmp_op = kir_compare_op(spec.op);
    let elem = spec.elem;
    let verdict = k.fold(
        FoldOp::All,
        ScalarType::Bool,
        fold_scope,
        FoldOrder::Target,
        spec.count.clone(),
        |index| {
            let lhs = match &left_src {
                SideSource::Buffer(buf) => storage_to_compute(buf.load(index.clone()), elem),
                SideSource::Scalar(scalar) => scalar.clone(),
            };
            let rhs = match &right_src {
                SideSource::Buffer(buf) => storage_to_compute(buf.load(index), elem),
                SideSource::Scalar(scalar) => scalar.clone(),
            };
            Expr::compare(cmp_op, lhs, rhs)
        },
    );
    if is_gpu {
        k.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.store(output.at(lit_u32(0)), verdict);
        });
    } else {
        k.store(output.at(thread_x()), verdict);
    }

    let mut program = ProgramBuilder::new(&stage_name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(u64::from(launch_lanes)), Size::lit(1)),
    );
    Ok(program.build())
}

/// Resolve a concrete static shape index into its total element count.
///
/// Any zero extent yields `Some(0)` even if other extents would overflow, matching
/// [`radix_types::shaped_compare::shaped_compare_all`].
fn static_shape_count(types: &radix_types::TypeTable, shape: radix_types::IndexId) -> Option<u64> {
    match types.get_index(shape) {
        IndexExpr::Literal(n) => Some(*n),
        IndexExpr::Tuple(dims) => {
            let mut extents = Vec::with_capacity(dims.len());
            for dim in dims {
                let IndexExpr::Literal(n) = types.get_index(*dim) else {
                    return None;
                };
                extents.push(*n);
            }
            if extents.contains(&0) {
                return Some(0);
            }
            extents
                .into_iter()
                .try_fold(1u64, |acc, extent| acc.checked_mul(extent))
        }
        _ => None,
    }
}

/// Trace an operand through straight-line temp/local copies back to a function parameter local.
fn trace_param_local(
    operand: &MirOperand,
    temp_copies: &HashMap<MirTempId, MirLocalId>,
    local_copies: &HashMap<MirLocalId, MirLocalId>,
    param_locals: &[MirLocalId],
) -> Option<MirLocalId> {
    let mut current = match operand {
        MirOperand::Temp(temp) => *temp_copies.get(temp)?,
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => local,
            MirPlaceBase::Temp(temp) => *temp_copies.get(&temp)?,
        },
        _ => return None,
    };
    for _ in 0..=local_copies.len() {
        if param_locals.contains(&current) {
            return Some(current);
        }
        let Some(&next) = local_copies.get(&current) else {
            return None;
        };
        current = next;
    }
    None
}

fn param_name(
    function: &MirFunction,
    local: MirLocalId,
    fallback: &str,
    context: &MirValidationContext<'_>,
) -> String {
    function
        .params
        .iter()
        .find(|param| param.local == local)
        .and_then(|param| {
            let sym = param.name?;
            context
                .interner
                .as_interner()
                .map(|interner| interner.resolve(sym).to_owned())
        })
        .unwrap_or_else(|| fallback.to_owned())
}

/// Lower a validated standalone straight-line MIR function performing one
/// [`MirIntrinsic::ShapedCompare`] on its parameters into a fused KIR [`Program`].
///
/// The function must belong to `validated` and contain a single block with one
/// `MirIntrinsic::ShapedCompare` call whose operands come directly (or via
/// trivial local/temp copies) from the function's two parameters and whose
/// scalar boolean result is returned.
///
/// # Errors
///
/// Returns [`LowerError::NotYet`] when the target is unsupported (only
/// Cranelift, Metal, and CUDA NVPTX are lowered), when `f64` is requested on a
/// target without [`Feature::Float64`], or when the element type/shape is
/// unsupported; returns [`LowerError::Shape`] when `function_id` is absent or
/// the MIR body does not match the single shaped-compare form.
pub fn lower_mir_function(
    validated: &ValidatedMir<'_>,
    function_id: MirFunctionId,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Program, LowerError> {
    let shape_err = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let function = validated
        .program()
        .functions
        .iter()
        .find(|func| func.id == function_id)
        .ok_or_else(|| shape_err("shaped compare MIR function id not found in validated MIR"))?;
    let context = validated.validation();
    let [block] = function.blocks.as_slice() else {
        return Err(shape_err("shaped compare MIR function must have one block"));
    };
    let param_locals: Vec<MirLocalId> = function.params.iter().map(|p| p.local).collect();
    let mut temp_copies: HashMap<MirTempId, MirLocalId> = HashMap::new();
    let mut local_copies: HashMap<MirLocalId, MirLocalId> = HashMap::new();
    let mut found: Option<(MirShapedCompare, MirPlace, Vec<MirOperand>)> = None;

    for stmt in &block.statements {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } if place.projections.is_empty() => {
                if let MirValueKind::Operand(src) = &value.kind
                    && let Some(param) =
                        trace_param_local(src, &temp_copies, &local_copies, &param_locals)
                {
                    match place.base {
                        MirPlaceBase::Temp(temp) => {
                            temp_copies.insert(temp, param);
                        }
                        MirPlaceBase::Local(local) => {
                            local_copies.insert(local, param);
                        }
                    }
                }
            }
            MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } => {
                if let MirIntrinsic::ShapedCompare(compare) = call.intrinsic {
                    if found
                        .replace((compare, dest.clone(), call.args.clone()))
                        .is_some()
                    {
                        return Err(shape_err(
                            "shaped compare MIR function contains multiple shaped_compare calls",
                        ));
                    }
                } else {
                    return Err(shape_err(
                        "shaped compare MIR function contains another runtime call",
                    ));
                }
            }
            MirStatementKind::RuntimeCall { .. } => {
                return Err(shape_err(
                    "shaped compare MIR function has a destinationless runtime call",
                ));
            }
            _ => {
                return Err(shape_err(
                    "shaped compare MIR function contains unsupported statements",
                ));
            }
        }
    }

    let Some((compare, dest, args)) = found else {
        return Err(shape_err(
            "shaped compare MIR function has no shaped_compare call",
        ));
    };
    let [left_arg, right_arg] = args.as_slice() else {
        return Err(shape_err("shaped compare MIR call must have two arguments"));
    };
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return Err(shape_err("shaped compare MIR function must return bool"));
    };
    let returns_dest = match returned {
        MirOperand::Place(place) => place == &dest,
        MirOperand::Temp(temp) => {
            dest.projections.is_empty() && dest.base == MirPlaceBase::Temp(*temp)
        }
        MirOperand::Constant(_) | MirOperand::Value(_) => false,
    };
    if !returns_dest {
        return Err(shape_err(
            "shaped compare MIR function must return the shaped_compare result",
        ));
    }

    let left_local = trace_param_local(left_arg, &temp_copies, &local_copies, &param_locals)
        .ok_or_else(|| shape_err("shaped compare left operand must come from a parameter"))?;
    let right_local = trace_param_local(right_arg, &temp_copies, &local_copies, &param_locals)
        .ok_or_else(|| shape_err("shaped compare right operand must come from a parameter"))?;
    let left_name = param_name(function, left_local, "left", context);
    let right_name = param_name(function, right_local, "right", context);

    let elem = kir_numeric_scalar(&context.types, compare.element)?;
    let (count, extents) = match static_shape_count(&context.types, compare.shape) {
        Some(n) => (Size::lit(n), Vec::new()),
        None => {
            // Symbolic/runtime shape: derive total element count from the shaped operand's extents.
            let shaped_name = match compare.broadcast {
                ShapedCompareBroadcast::Shapes | ShapedCompareBroadcast::ShapeScalar => &left_name,
                ShapedCompareBroadcast::ScalarShape => &right_name,
            };
            let rank = match context.types.get_index(compare.shape) {
                IndexExpr::Tuple(dims) => dims.len(),
                _ => 1,
            };
            let mut extents = Vec::with_capacity(rank);
            let mut count = Size::lit(1);
            for axis in 0..rank {
                let axis_u8 =
                    u8::try_from(axis).map_err(|_| shape_err("shaped compare rank exceeds u8"))?;
                extents.push((shaped_name.clone(), axis_u8));
                let ext = Size::extent(shaped_name, axis_u8);
                count = if axis == 0 {
                    ext
                } else {
                    Size::Mul(Box::new(count), Box::new(ext))
                };
            }
            (count, extents)
        }
    };

    let name = function
        .name
        .and_then(|sym| {
            context
                .interner
                .as_interner()
                .map(|interner| interner.resolve(sym).to_owned())
        })
        .unwrap_or_else(|| format!("fn_{}", function.id.0));

    let spec = ShapedCompareSpec {
        name,
        op: compare.op,
        broadcast: compare.broadcast,
        elem,
        count,
        left: left_name,
        right: right_name,
        output: "out".to_owned(),
        extents,
        determinism,
    };
    build(&spec, target, tier)
}
