//! Extract dominating KIR assumptions from kernel signatures and host prelaunch bodies.

use super::LaneKernel;
use super::body::Bindings;
use radix_kir::ScalarType;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, UnaryOp};
use radix_mir::{
    MirBinOp, MirBlockId, MirConstant, MirFunction, MirIntrinsic, MirLocalId, MirOperand,
    MirParamMode, MirPlaceBase, MirShapeExpr, MirStatementKind, MirTempId, MirTerminatorKind,
    MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_types::{IndexExpr, IndexId, RuntimeExtentId, Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PlaceBaseKey {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl PlaceBaseKey {
    const fn of(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(id) => Self::Local(*id),
            MirPlaceBase::Temp(id) => Self::Temp(*id),
        }
    }
}

/// Build KIR-level assumptions dominating every lane of `kernel`:
/// 1. Declared range bounds on ranged scalar parameters (`Type::RangedInt` / `WitnessRangedInt`).
/// 2. Shape axis equalities across tensor resources and scalar size parameters.
/// 3. Predicates proven on the host prelaunch path (`assert` and `require ... throw`), when present.
///
/// An assumption may name only extents the kernel declares as `Param::Extent`
/// parameters: the printer lowers only declared extents, so a fact about any
/// other extent names an atom no printed body reads. Such a fact is dropped
/// in [`extract_assumptions_for_params`] instead of failing validation.
pub(super) fn extract_kernel_assumptions(
    kernel: &LaneKernel<'_>,
    bindings: &Bindings,
    prelaunch: Option<&MirFunction>,
) -> Vec<Expr> {
    let types = kernel.context.types.as_table();
    let non_lane_params: Vec<_> = kernel
        .function
        .params
        .iter()
        .filter(|param| param.mode != MirParamMode::Lane)
        .collect();

    let mut arg_buffers: Vec<Option<String>> = Vec::with_capacity(non_lane_params.len());
    let mut arg_scalars: Vec<Option<(String, ScalarType)>> =
        Vec::with_capacity(non_lane_params.len());
    for param in &non_lane_params {
        arg_buffers.push(
            bindings
                .buffers
                .map
                .get(&(param.local, None))
                .filter(|b| {
                    let Type::Tensor(_, shape) = peel_type(types, param.ty.semantic_id()) else {
                        return false;
                    };
                    let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
                        return false;
                    };
                    dims.iter().enumerate().all(|(axis, _)| {
                        u8::try_from(axis).ok().is_some_and(|axis| {
                            bindings.buffers.extents.contains(&(b.name.clone(), axis))
                        })
                    })
                })
                .map(|b| b.name.clone()),
        );
        arg_scalars.push(
            bindings
                .params
                .scalars
                .get(&param.local)
                .map(|s| (s.name.clone(), s.scalar)),
        );
    }
    extract_assumptions_for_params(
        kernel.function,
        types,
        &arg_buffers,
        &arg_scalars,
        prelaunch,
        &bindings.buffers.extents,
    )
}

pub(super) fn extract_tensor_assumptions(
    kernel: &LaneKernel<'_>,
    params: &[radix_kir::Param],
    prelaunch: Option<&MirFunction>,
) -> Vec<Expr> {
    let types = kernel.context.types.as_table();
    let mut buf_by_local: HashMap<MirLocalId, String> = HashMap::new();
    let mut scalar_by_local: HashMap<MirLocalId, (String, ScalarType)> = HashMap::new();
    for resource in kernel.signature.resources_by_binding() {
        let Some(local) = resource.source_local else {
            continue;
        };
        let name = super::param_name(resource.binding);
        if matches!(
            resource.kind,
            radix_mir::abi::MirKernelResourceKind::StorageBuffer
        ) {
            if resource.source_field().is_none() {
                buf_by_local.insert(local, name);
            }
        } else if let Some(param) = params
            .iter()
            .find(|p| matches!(p, radix_kir::Param::Scalar { name: n, .. } if n == &name))
            && let radix_kir::Param::Scalar { ty, .. } = param
            && let radix_kir::Type::Scalar(scalar) = ty
        {
            scalar_by_local.insert(local, (name, *scalar));
        }
    }
    let non_lane_params: Vec<_> = kernel
        .function
        .params
        .iter()
        .filter(|param| param.mode != MirParamMode::Lane)
        .collect();
    let arg_buffers = non_lane_params
        .iter()
        .map(|param| buf_by_local.get(&param.local).cloned())
        .collect::<Vec<_>>();
    let arg_scalars = non_lane_params
        .iter()
        .map(|param| scalar_by_local.get(&param.local).cloned())
        .collect::<Vec<_>>();
    // The extent parameters this kernel declares: the assumption set may name
    // only these, exactly as the lane route's bindings do.
    let declared_extents: HashSet<(String, u8)> = params
        .iter()
        .filter_map(|param| match param {
            radix_kir::Param::Extent { buffer, axis } => Some((buffer.clone(), *axis)),
            _ => None,
        })
        .collect();
    extract_assumptions_for_params(
        kernel.function,
        types,
        &arg_buffers,
        &arg_scalars,
        prelaunch,
        &declared_extents,
    )
}

fn extract_assumptions_for_params(
    function: &MirFunction,
    types: &TypeTable,
    arg_buffers: &[Option<String>],
    arg_scalars: &[Option<(String, ScalarType)>],
    prelaunch: Option<&MirFunction>,
    declared_extents: &HashSet<(String, u8)>,
) -> Vec<Expr> {
    let non_lane_params: Vec<_> = function
        .params
        .iter()
        .filter(|param| param.mode != MirParamMode::Lane)
        .collect();
    let scalar_names: Vec<Option<String>> = arg_scalars
        .iter()
        .map(|entry| entry.as_ref().map(|(name, _)| name.clone()))
        .collect();

    let mut assumptions = Vec::new();
    let mut first_by_index: HashMap<IndexId, Expr> = HashMap::new();

    // 1. Declared ranged scalar parameters.
    for (idx, _param) in non_lane_params.iter().enumerate() {
        let Some(Some((scalar_name, scalar_ty))) = arg_scalars.get(idx) else {
            continue;
        };
        let scalar_expr = Expr::ScalarOf(scalar_name.clone());
        let param_ty = non_lane_params[idx].ty.semantic_id();
        match peel_type(types, param_ty) {
            Type::RangedInt { lo, hi, .. } => {
                assumptions.push(Expr::Compare(
                    CompareOp::Ge,
                    Box::new(scalar_expr.clone()),
                    Box::new(Expr::Const(Constant::Int {
                        value: *lo,
                        ty: *scalar_ty,
                    })),
                ));
                assumptions.push(Expr::Compare(
                    CompareOp::Le,
                    Box::new(scalar_expr),
                    Box::new(Expr::Const(Constant::Int {
                        value: *hi,
                        ty: *scalar_ty,
                    })),
                ));
            }
            Type::WitnessRangedInt { lo, hi, .. } => {
                if let Some(lo_expr) = index_to_kir_expr(types, *lo, arg_buffers, &scalar_names, 0)
                {
                    assumptions.push(Expr::Compare(
                        CompareOp::Ge,
                        Box::new(scalar_expr.clone()),
                        Box::new(lo_expr),
                    ));
                }
                if let Some(hi_expr) = index_to_kir_expr(types, *hi, arg_buffers, &scalar_names, 0)
                {
                    assumptions.push(Expr::Compare(
                        CompareOp::Le,
                        Box::new(scalar_expr),
                        Box::new(hi_expr),
                    ));
                }
            }
            _ => {}
        }
    }

    // 2. Tensor axis shape equalities (same IndexId, static lengths, scalar/axis witnesses).
    for (arg_idx, param) in non_lane_params.iter().enumerate() {
        let Some(buf_name) = arg_buffers.get(arg_idx).and_then(Option::as_ref) else {
            continue;
        };
        let Type::Tensor(_, shape_id) = peel_type(types, param.ty.semantic_id()) else {
            continue;
        };
        let IndexExpr::Tuple(dims) = types.get_index(*shape_id) else {
            continue;
        };
        for (axis, &dim_id) in dims.iter().enumerate() {
            let Ok(axis_u8) = u8::try_from(axis) else {
                continue;
            };
            let extent_expr = Expr::ExtentOf {
                buffer: buf_name.clone(),
                axis: axis_u8,
            };
            match types.get_index(dim_id) {
                IndexExpr::LengthRange {
                    min,
                    max,
                    inclusive,
                } => {
                    assumptions.push(Expr::Compare(
                        CompareOp::Ge,
                        Box::new(extent_expr.clone()),
                        Box::new(i64_const(i128::from(*min))),
                    ));
                    if let Some(max) = max {
                        let op = if *inclusive {
                            CompareOp::Le
                        } else {
                            CompareOp::Lt
                        };
                        assumptions.push(Expr::Compare(
                            op,
                            Box::new(extent_expr.clone()),
                            Box::new(i64_const(i128::from(*max))),
                        ));
                    }
                }
                _ => {
                    if let Some(resolved) =
                        index_to_kir_expr(types, dim_id, arg_buffers, &scalar_names, 0)
                        && resolved != extent_expr
                    {
                        assumptions.push(Expr::Compare(
                            CompareOp::Eq,
                            Box::new(extent_expr.clone()),
                            Box::new(resolved),
                        ));
                    }
                }
            }
            if let Some(prev) = first_by_index.get(&dim_id) {
                if prev != &extent_expr {
                    assumptions.push(Expr::Compare(
                        CompareOp::Eq,
                        Box::new(extent_expr),
                        Box::new(prev.clone()),
                    ));
                }
            } else if declared_extents.contains(&(buf_name.clone(), axis_u8)) {
                // Only a declared extent can anchor a later buffer's equality:
                // an undeclared one would tie a usable fact to a dead atom.
                first_by_index.insert(dim_id, extent_expr);
            }
        }
    }

    // 3. Host prelaunch `assert` and `require ... throw` predicates.
    if let Some(prelaunch) = prelaunch {
        collect_prelaunch_assumptions(prelaunch, arg_buffers, &scalar_names, &mut assumptions);
    }

    // A fact naming an extent the kernel does not declare as a parameter is a
    // fact about an atom no printed body reads (bodies lower only declared
    // extents), so it is dropped here rather than refused by program
    // validation, which requires every `ExtentOf` an assumption names to be a
    // declared extent parameter.
    assumptions.retain(|expr| !mentions_undeclared_extent(expr, declared_extents));
    assumptions
}

/// Whether `expr` names an `ExtentOf` the kernel has not declared as a
/// parameter, directly or inside an arithmetic term.
fn mentions_undeclared_extent(expr: &Expr, declared: &HashSet<(String, u8)>) -> bool {
    let mut undeclared = false;
    radix_kir::for_each_expr(expr, &mut |node| {
        if let Expr::ExtentOf { buffer, axis } = node
            && !declared.contains(&(buffer.clone(), *axis))
        {
            undeclared = true;
        }
    });
    undeclared
}

fn peel_type(types: &TypeTable, mut ty: TypeId) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            other => return other,
        }
    }
}

fn i64_const(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        value,
        ty: ScalarType::I64,
    })
}

fn index_to_kir_expr(
    types: &TypeTable,
    id: IndexId,
    arg_buffers: &[Option<String>],
    arg_scalars: &[Option<String>],
    depth: usize,
) -> Option<Expr> {
    if depth >= 16 {
        return None;
    }
    match types.get_index(id) {
        IndexExpr::Literal(value) => Some(i64_const(i128::from(*value))),
        IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter }) => arg_scalars
            .get(*parameter as usize)
            .and_then(Option::as_ref)
            .map(|name| Expr::ScalarOf(name.clone())),
        IndexExpr::Runtime(
            RuntimeExtentId::FunctionParameterAxis { parameter, axis }
            | RuntimeExtentId::CallArgumentAxis {
                argument: parameter,
                axis,
            },
        ) => {
            let buffer = arg_buffers.get(*parameter as usize)?.as_ref()?.clone();
            let axis = u8::try_from(*axis).ok()?;
            Some(Expr::ExtentOf { buffer, axis })
        }
        IndexExpr::Affine { base, offset } => {
            let base = index_to_kir_expr(types, *base, arg_buffers, arg_scalars, depth + 1)?;
            Some(Expr::Arith(
                ArithOp::Add,
                Box::new(base),
                Box::new(i64_const(*offset)),
            ))
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numer = index_to_kir_expr(types, *numerator, arg_buffers, arg_scalars, depth + 1)?;
            Some(Expr::Arith(
                ArithOp::Div,
                Box::new(numer),
                Box::new(i64_const(i128::from(*divisor))),
            ))
        }
        _ => None,
    }
}

fn collect_prelaunch_assumptions(
    prelaunch: &MirFunction,
    arg_buffers: &[Option<String>],
    arg_scalars: &[Option<String>],
    assumptions: &mut Vec<Expr>,
) {
    let mut env: HashMap<PlaceBaseKey, Expr> = HashMap::new();
    let mut values: HashMap<MirValueId, Expr> = HashMap::new();
    let mut buf_locals: HashMap<MirLocalId, String> = HashMap::new();
    let mut scalar_locals: HashMap<MirLocalId, String> = HashMap::new();
    let mut prelaunch_idx = 0usize;
    for param in &prelaunch.params {
        if param.mode == MirParamMode::Lane {
            continue;
        }
        if let Some(Some(buf_name)) = arg_buffers.get(prelaunch_idx) {
            buf_locals.insert(param.local, buf_name.clone());
        }
        if let Some(Some(scalar_name)) = arg_scalars.get(prelaunch_idx) {
            scalar_locals.insert(param.local, scalar_name.clone());
            env.insert(
                PlaceBaseKey::Local(param.local),
                Expr::ScalarOf(scalar_name.clone()),
            );
        }
        prelaunch_idx += 1;
    }

    let mut visited = HashSet::new();
    let mut current = MirBlockId(0);
    while visited.insert(current) {
        let Some(block) = prelaunch.blocks.get(current.0 as usize) else {
            break;
        };
        values.clear();
        for stmt in &block.statements {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    let evaluated = eval_mir_value(value, &env, &values, &buf_locals);
                    if let Some(ref expr) = evaluated {
                        values.insert(value.id, expr.clone());
                    }
                    if place.projections.is_empty() {
                        if let Some(expr) = evaluated {
                            env.insert(PlaceBaseKey::of(&place.base), expr);
                        } else {
                            env.remove(&PlaceBaseKey::of(&place.base));
                        }
                    } else {
                        env.remove(&PlaceBaseKey::of(&place.base));
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    let result = match &call.intrinsic {
                        MirIntrinsic::TensorShapeSize(shape_expr) => {
                            mir_shape_to_kir(shape_expr, &call.args, &buf_locals, &scalar_locals)
                        }
                        MirIntrinsic::Convert(_) if call.args.len() == 1 => {
                            eval_mir_operand(&call.args[0], &env, &values)
                        }
                        MirIntrinsic::Assert => {
                            if let Some(arg) = call.args.first()
                                && let Some(cond) = eval_mir_operand(arg, &env, &values)
                            {
                                assumptions.push(cond);
                            }
                            None
                        }
                        _ => None,
                    };
                    if let Some(dest) = destination {
                        if dest.projections.is_empty()
                            && let Some(expr) = result
                        {
                            env.insert(PlaceBaseKey::of(&dest.base), expr);
                        } else {
                            env.remove(&PlaceBaseKey::of(&dest.base));
                        }
                    }
                }
                MirStatementKind::Call { destination, .. } => {
                    if let Some(dest) = destination {
                        env.remove(&PlaceBaseKey::of(&dest.base));
                    }
                }
                MirStatementKind::Construct { destination, .. } => {
                    env.remove(&PlaceBaseKey::of(&destination.base));
                }
            }
        }
        match &block.terminator.kind {
            MirTerminatorKind::Goto(next) => {
                current = *next;
            }
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => {
                let then_div = block_diverges(prelaunch, *then_block);
                let else_div = block_diverges(prelaunch, *else_block);
                let cond_expr = eval_mir_operand(condition, &env, &values);
                if then_div && !else_div {
                    if let Some(cond) = cond_expr {
                        assumptions.push(Expr::Unary(UnaryOp::Not, Box::new(cond)));
                    }
                    current = *else_block;
                } else if else_div && !then_div {
                    if let Some(cond) = cond_expr {
                        assumptions.push(cond);
                    }
                    current = *then_block;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
}

fn block_diverges(function: &MirFunction, start: MirBlockId) -> bool {
    let mut visited = HashSet::new();
    let mut current = start;
    for _ in 0..8 {
        if !visited.insert(current) {
            return false;
        }
        let Some(block) = function.blocks.get(current.0 as usize) else {
            return false;
        };
        if block.statements.iter().any(|stmt| {
            matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Panic | MirIntrinsic::Abort)
            )
        }) {
            return true;
        }
        match &block.terminator.kind {
            MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::ReturnThread
            | MirTerminatorKind::Unreachable => return true,
            MirTerminatorKind::Goto(next) => current = *next,
            _ => return false,
        }
    }
    false
}

fn eval_mir_operand(
    operand: &MirOperand,
    env: &HashMap<PlaceBaseKey, Expr>,
    values: &HashMap<MirValueId, Expr>,
) -> Option<Expr> {
    match operand {
        MirOperand::Constant(constant) => eval_mir_constant(constant),
        MirOperand::Place(place) if place.projections.is_empty() => {
            env.get(&PlaceBaseKey::of(&place.base)).cloned()
        }
        MirOperand::Temp(temp) => env.get(&PlaceBaseKey::Temp(*temp)).cloned(),
        MirOperand::Value(id) => values.get(id).cloned(),
        MirOperand::Place(_) => None,
    }
}

fn eval_mir_constant(constant: &MirConstant) -> Option<Expr> {
    match constant {
        MirConstant::Int(v) => Some(i64_const(i128::from(*v))),
        MirConstant::UInt(v) => Some(i64_const(i128::from(*v))),
        MirConstant::Bool(b) => Some(Expr::Const(Constant::Bool(*b))),
        MirConstant::Float(f) if f.is_finite() && f.fract() == 0.0 => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "integral finite shape constant checked with fract() == 0.0 and i64 bounds"
            )]
            if *f >= -9_223_372_036_854_775_808.0 && *f <= 9_223_372_036_854_775_807.0 {
                Some(i64_const(i128::from(*f as i64)))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_mir_value(
    value: &MirValue,
    env: &HashMap<PlaceBaseKey, Expr>,
    values: &HashMap<MirValueId, Expr>,
    buf_locals: &HashMap<MirLocalId, String>,
) -> Option<Expr> {
    match &value.kind {
        MirValueKind::Operand(operand) => eval_mir_operand(operand, env, values),
        MirValueKind::Unary { op, operand } => {
            let inner = eval_mir_operand(operand, env, values)?;
            let kir_op = match op {
                MirUnOp::Neg => UnaryOp::Neg,
                MirUnOp::Not => UnaryOp::Not,
                MirUnOp::BitNot => UnaryOp::BitNot,
                _ => return None,
            };
            Some(Expr::Unary(kir_op, Box::new(inner)))
        }
        MirValueKind::Binary { op, lhs, rhs } => {
            let l = eval_mir_operand(lhs, env, values)?;
            let r = eval_mir_operand(rhs, env, values)?;
            match op {
                MirBinOp::Add => Some(Expr::Arith(ArithOp::Add, Box::new(l), Box::new(r))),
                MirBinOp::Sub => Some(Expr::Arith(ArithOp::Sub, Box::new(l), Box::new(r))),
                MirBinOp::Mul => Some(Expr::Arith(ArithOp::Mul, Box::new(l), Box::new(r))),
                MirBinOp::Div | MirBinOp::DivWord(_) => {
                    Some(Expr::Arith(ArithOp::Div, Box::new(l), Box::new(r)))
                }
                MirBinOp::Mod | MirBinOp::ModWord(_) => {
                    Some(Expr::Arith(ArithOp::Rem, Box::new(l), Box::new(r)))
                }
                MirBinOp::And => Some(Expr::Arith(ArithOp::And, Box::new(l), Box::new(r))),
                MirBinOp::Or => Some(Expr::Arith(ArithOp::Or, Box::new(l), Box::new(r))),
                MirBinOp::BitAnd => Some(Expr::Arith(ArithOp::BitAnd, Box::new(l), Box::new(r))),
                MirBinOp::BitOr => Some(Expr::Arith(ArithOp::BitOr, Box::new(l), Box::new(r))),
                MirBinOp::BitXor => Some(Expr::Arith(ArithOp::BitXor, Box::new(l), Box::new(r))),
                MirBinOp::Shl => Some(Expr::Arith(ArithOp::Shl, Box::new(l), Box::new(r))),
                MirBinOp::Shr => Some(Expr::Arith(ArithOp::Shr, Box::new(l), Box::new(r))),
                MirBinOp::Eq => Some(Expr::Compare(CompareOp::Eq, Box::new(l), Box::new(r))),
                MirBinOp::NotEq => Some(Expr::Compare(CompareOp::Ne, Box::new(l), Box::new(r))),
                MirBinOp::Lt => Some(Expr::Compare(CompareOp::Lt, Box::new(l), Box::new(r))),
                MirBinOp::LtEq => Some(Expr::Compare(CompareOp::Le, Box::new(l), Box::new(r))),
                MirBinOp::Gt => Some(Expr::Compare(CompareOp::Gt, Box::new(l), Box::new(r))),
                MirBinOp::GtEq => Some(Expr::Compare(CompareOp::Ge, Box::new(l), Box::new(r))),
                MirBinOp::Coalesce => None,
            }
        }
        MirValueKind::TensorExtent { tensor, axis } => {
            let MirOperand::Place(place) = tensor else {
                return None;
            };
            if !place.projections.is_empty() {
                return None;
            }
            let MirPlaceBase::Local(local) = place.base else {
                return None;
            };
            let buffer = buf_locals.get(&local)?.clone();
            let axis = u8::try_from(*axis).ok()?;
            Some(Expr::ExtentOf { buffer, axis })
        }
        MirValueKind::Closure(_) | MirValueKind::Option(_) => None,
    }
}

fn mir_shape_to_kir(
    shape: &MirShapeExpr,
    args: &[MirOperand],
    buf_locals: &HashMap<MirLocalId, String>,
    scalar_locals: &HashMap<MirLocalId, String>,
) -> Option<Expr> {
    match shape {
        MirShapeExpr::Literal(value) => Some(i64_const(i128::from(*value))),
        MirShapeExpr::Product(items) => {
            let mut iter = items.iter();
            let first = iter.next()?;
            let mut acc = mir_shape_to_kir(first, args, buf_locals, scalar_locals)?;
            for item in iter {
                let next = mir_shape_to_kir(item, args, buf_locals, scalar_locals)?;
                acc = Expr::Arith(ArithOp::Mul, Box::new(acc), Box::new(next));
            }
            Some(acc)
        }
        MirShapeExpr::ScalarArgument { argument } => {
            if let Some(MirOperand::Place(place)) = args.get(*argument as usize)
                && place.projections.is_empty()
                && let MirPlaceBase::Local(local) = place.base
                && let Some(scalar_name) = scalar_locals.get(&local)
            {
                return Some(Expr::ScalarOf(scalar_name.clone()));
            }
            None
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            let axis_u8 = u8::try_from(*axis).ok()?;
            if let Some(MirOperand::Place(place)) = args.get(*argument as usize)
                && place.projections.is_empty()
                && let MirPlaceBase::Local(local) = place.base
                && let Some(buf) = buf_locals.get(&local)
            {
                return Some(Expr::ExtentOf {
                    buffer: buf.clone(),
                    axis: axis_u8,
                });
            }
            None
        }
        MirShapeExpr::Affine { base, offset } => {
            let base = mir_shape_to_kir(base, args, buf_locals, scalar_locals)?;
            Some(Expr::Arith(
                ArithOp::Add,
                Box::new(base),
                Box::new(i64_const(*offset)),
            ))
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            let numer = mir_shape_to_kir(numerator, args, buf_locals, scalar_locals)?;
            Some(Expr::Arith(
                ArithOp::Div,
                Box::new(numer),
                Box::new(i64_const(i128::from(*divisor))),
            ))
        }
        MirShapeExpr::TensorFieldAxis { .. } => None,
    }
}

#[cfg(test)]
#[path = "assumptions_test.rs"]
mod tests;
