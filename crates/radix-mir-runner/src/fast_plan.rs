//! Prepare-time decoding for the runner's conservative scalar and fused-read fast plan.
//! Keeping the plan builder and its compact operation descriptions separate preserves the
//! interpreter's semantics while keeping the main execution module below its size gate.

use super::*;

/// PERF: one pre-decoded scalar assignment, the fast-path twin of an
/// `MirStatementKind::Assign` whose value is a move or one of the numeric
/// binops. All type-ladder decisions (width, decimal/bits/modular policy,
/// store rounding) are resolved once at prepare time; the executor reads
/// slots and calls the same arithmetic helpers the generic path calls.
pub(super) struct FastOp {
    /// Source span for the identical error reports the generic path produces.
    pub(super) span: Span,
    /// `true` stores into a local, `false` into a temp.
    pub(super) dest_local: bool,
    /// Destination slot id.
    pub(super) dest: u32,
    /// `MirValueId` recorded when the frame's function reads value operands;
    /// `None` for statements the generic path never records (fused reads).
    pub(super) value_id: Option<MirValueId>,
    pub(super) kind: FastOpKind,
}

/// PERF: the decoded statement shapes. Every variant executes with the
/// generic path's exact semantics; the ladder decisions were resolved at
/// decode time.
pub(super) enum FastOpKind {
    /// Move `operand` to the destination.
    Move { operand: FastOperand },
    /// Apply one numeric binop; a float result rounds at `result_float_width`
    /// exactly as `apply_declared_float_width` does.
    Binop {
        op: MirBinOp,
        width: NumericWidth,
        lhs: FastOperand,
        rhs: FastOperand,
        result_float_width: Option<NumericWidth>,
    },
    /// Fused `construct [coords…]` + `tensor_get`: read one element of a
    /// tensor slot without materializing the index list. `checked` mirrors
    /// the intrinsic's optional/strict miss contract.
    TensorGet {
        tensor: FastOperand,
        coords: Box<[FastOperand]>,
        checked: bool,
    },
    /// A float-to-f64 runtime conversion: the runner's `Value::Float` already
    /// carries the widened value, so the conversion is an identity for a
    /// float carrier. Any non-float runtime value falls back to the generic
    /// conversion statement.
    IdentityConvert { operand: FastOperand },
}

/// PERF: a decoded scalar operand: a slot read or an immediate constant.
#[derive(Clone, Copy)]
pub(super) enum FastOperand {
    Temp(u32),
    Local(u32),
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Nil,
    Unit,
}

/// PERF: a leading run of pre-decoded scalar assignments in one block. The
/// executor runs `ops` and then the generic statement loop continues at
/// `len` (the remainder was not decodable). `None` per block when no
/// statement decoded.
pub(super) struct FastBlock {
    /// PERF: per-statement execution plan, parallel to `MirBlock::statements`.
    /// `Op` runs a decoded fast operation, `Consumed` belongs to a fused
    /// two-statement read, `Generic` keeps the generic executor. A block
    /// plans greedily so fast and generic statements interleave.
    pub(super) plan: Vec<PlanSlot>,
}

pub(super) enum PlanSlot {
    Op(FastOp),
    /// The second statement of a fused construct+read pair; the plan entry at
    /// the construct's index carries the operation.
    Consumed,
    Generic,
}

/// PERF: prepare-time static type of a decodable fast operand (temps and
/// projection-free places). Mirrors the `MirOperand::Temp`/`Place` arms of
/// `operand_static_type` (param-only locals stay untyped); constants and
/// value-id operands answer `None`, which leaves the statement to the
/// generic executor.
fn fast_operand_type(slots: &FunctionSlots, operand: &MirOperand) -> Option<TypeId> {
    match operand {
        MirOperand::Temp(id) => slots.temp_ty(*id),
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Temp(id) if place.projections.is_empty() => slots.temp_ty(id),
            MirPlaceBase::Local(id)
                if place.projections.is_empty() && !slots.local_param_only(id) =>
            {
                slots.local_ty(id)
            }
            _ => None,
        },
        MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// PERF: decode `dest = runtime convert runtime T -> f64(operand)` when the
/// source's effective width is a float: the runner widens float elements to
/// `Value::Float` at read, so an f64-target conversion is the identity.
/// Every other conversion shape (recovery fallback, implicit store site,
/// parameters, structured or shaped sources) stays generic.
fn decode_identity_convert(
    statement: &MirStatement,
    slots: &FunctionSlots,
    types: &TypeTable,
    facts: &WidthFacts,
) -> Option<FastOp> {
    let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
        return None;
    };
    let radix_mir::MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return None;
    };
    if conversion.flavor != radix_mir::MirConversionFlavor::Runtime
        || conversion.recovery.is_some()
        || conversion.store.is_some()
        || !conversion.params.is_empty()
        || !conversion.struct_defaults.is_empty()
    {
        return None;
    }
    let [operand] = call.args.as_slice() else {
        return None;
    };
    let operand = fast_operand(operand)?;
    let source_ty = fast_operand_type(slots, &call.args[0])?;
    if has_policy_float(types, source_ty)
        || has_policy_float(types, conversion.target_ty.semantic_id())
    {
        return None;
    }
    let source_width = facts.effective(types, source_ty)?;
    if !source_width.is_float() {
        return None;
    }
    let target_width = facts.effective(types, conversion.target_ty.semantic_id())?;
    if target_width != NumericWidth::F64 {
        return None;
    }
    let (dest_local, dest) = match destination.as_ref()?.base {
        MirPlaceBase::Local(id) => (true, id.0),
        MirPlaceBase::Temp(id) => (false, id.0),
    };
    if destination
        .as_ref()
        .is_some_and(|place| !place.projections.is_empty())
    {
        return None;
    }
    Some(FastOp {
        span: statement.span,
        dest_local,
        dest,
        value_id: None,
        kind: FastOpKind::IdentityConvert { operand },
    })
}

/// PERF: decode the `construct [coords…]` + `runtime collection tensor_get`
/// pair into one fused read. Requires the construct's destination temp to be
/// consumed only by this tensor_get (single use, later in the same block),
/// the receiver operand's declared type to be a tensor (matrices keep the
/// generic matrix ladder), and every coordinate to be a decodable scalar
/// operand. Returns the op and how many statements it consumed (0 signals
/// no fusion at this position).
fn decode_fused_tensor_get(
    statement: &MirStatement,
    block: &MirBlock,
    index: usize,
    function: &MirFunction,
    slots: &FunctionSlots,
    types: &TypeTable,
) -> Option<(FastOp, usize)> {
    let statements = &block.statements;
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &statement.kind
    else {
        return None;
    };
    let MirAggregateFields::Ordered(items) = &aggregate.fields else {
        return None;
    };
    let mut coords = Vec::with_capacity(items.len());
    for item in items {
        let MirAggregateItem::Operand(operand) = item else {
            return None;
        };
        coords.push(fast_operand(operand)?);
    }
    let MirPlaceBase::Temp(index_temp) = destination.base else {
        return None;
    };
    if !destination.projections.is_empty() {
        return None;
    }
    let next = statements.get(index + 1)?;
    let MirStatementKind::RuntimeCall { destination, call } = &next.kind else {
        return None;
    };
    let radix_mir::MirIntrinsic::Collection(MirCollectionOp::TensorGet) = call.intrinsic else {
        return None;
    };
    let [receiver, index_operand] = call.args.as_slice() else {
        return None;
    };
    let MirOperand::Temp(read_temp) = index_operand else {
        return None;
    };
    if *read_temp != index_temp {
        return None;
    }
    let tensor_operand = fast_operand(receiver)?;
    let tensor_ty = fast_operand_type(slots, receiver)?;
    let mut peeled = tensor_ty;
    let is_tensor = loop {
        match types.get(peeled) {
            Type::Tensor(..) => break true,
            Type::Alias(_, inner) => peeled = *inner,
            _ => break false,
        }
    };
    // Matrices and non-tensor receivers keep the generic ladder.
    if !is_tensor {
        return None;
    }
    // The coordinate temp must not feed anything else anywhere: temps are
    // frame-wide slots, so a later block may legitimately reuse the list.
    // Scan the whole function (every block, every terminator) beyond this
    // construct's own consumer.
    let mut uses = TempReads {
        temp: index_temp,
        found: false,
    };
    for other in &function.blocks {
        for (other_index, later) in other.statements.iter().enumerate() {
            if other.id == block.id && (other_index == index || other_index == index + 1) {
                continue;
            }
            radix_mir::visit::walk_stmt(&mut uses, later);
        }
        radix_mir::visit::walk_terminator(&mut uses, &other.terminator);
    }
    if uses.found {
        return None;
    }
    let checked = !matches!(types.get(call.return_ty.semantic_id()), Type::Option(_));
    let (dest_local, dest) = match destination.as_ref()?.base {
        MirPlaceBase::Local(id) => (true, id.0),
        MirPlaceBase::Temp(id) => (false, id.0),
    };
    if destination
        .as_ref()
        .is_some_and(|place| !place.projections.is_empty())
    {
        return None;
    }
    Some((
        FastOp {
            span: next.span,
            dest_local,
            dest,
            value_id: None,
            kind: FastOpKind::TensorGet {
                tensor: tensor_operand,
                coords: coords.into_boxed_slice(),
                checked,
            },
        },
        2,
    ))
}

/// PERF: decode one block's leading scalar assignments. A statement decodes
/// when it is an `Assign` to an unprojected local or temp whose value is a
/// move between decodable operands or one of the numeric binops whose whole
/// type ladder resolves conservatively at prepare time: decimal anywhere,
/// raw-bits results, modular results, and (for the operators whose probes
/// matter) modular-origin operands all decline to the generic executor, so
/// the fast path and the generic path agree by construction.
pub(super) fn decode_fast_block(
    function: &MirFunction,
    block: &MirBlock,
    slots: &FunctionSlots,
    types: &TypeTable,
    facts: &WidthFacts,
) -> Option<Box<FastBlock>> {
    let mut plan = Vec::with_capacity(block.statements.len());
    let mut decoded_any = false;
    let mut statement_index = 0;
    let statements = &block.statements;
    while statement_index < statements.len() {
        let statement = &statements[statement_index];
        // Fused index-list construct + tensor_get: one element read without
        // materializing the coordinate list.
        if let Some((op, fused_statements)) =
            decode_fused_tensor_get(statement, block, statement_index, function, slots, types)
        {
            plan.push(PlanSlot::Op(op));
            plan.push(PlanSlot::Consumed);
            decoded_any = true;
            statement_index += fused_statements;
            continue;
        }
        // A float-to-f64 runtime conversion of one operand: identity for the
        // f64 carrier. Only the provably benign conversion shape decodes (no
        // recovery, no implicit store site, no parameters, one argument, and
        // float source width under an f64 target).
        if let Some(op) = decode_identity_convert(statement, slots, types, facts) {
            plan.push(PlanSlot::Op(op));
            decoded_any = true;
            statement_index += 1;
            continue;
        }
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            plan.push(PlanSlot::Generic);
            statement_index += 1;
            continue;
        };
        if !place.projections.is_empty() {
            plan.push(PlanSlot::Generic);
            statement_index += 1;
            continue;
        }
        let (dest_local, dest) = match place.base {
            MirPlaceBase::Local(id) => (true, id.0),
            MirPlaceBase::Temp(id) => (false, id.0),
        };
        let mut binop = None;
        let mut result_float_width = None;
        let mut decoded_lhs = None;
        let mut decoded_rhs = None;
        let decoded = 'decoded: {
            match &value.kind {
                MirValueKind::Operand(operand) => {
                    decoded_lhs = fast_operand(operand);
                    decoded_rhs = None;
                }
                MirValueKind::Binary { op, lhs, rhs } => {
                    let op = *op;
                    if !matches!(
                        op,
                        MirBinOp::Add
                            | MirBinOp::Sub
                            | MirBinOp::Mul
                            | MirBinOp::Div
                            | MirBinOp::Mod
                            | MirBinOp::Eq
                            | MirBinOp::NotEq
                            | MirBinOp::Lt
                            | MirBinOp::Gt
                            | MirBinOp::LtEq
                            | MirBinOp::GtEq
                    ) {
                        break 'decoded false;
                    }
                    let (Some(lhs_operand), Some(rhs_operand)) =
                        (fast_operand(lhs), fast_operand(rhs))
                    else {
                        break 'decoded false;
                    };
                    // Decimal anywhere keeps the generic ladder. A slot operand's
                    // declared type must resolve and be non-decimal; a scalar
                    // constant is never a decimal side or a modular origin at run
                    // time (its type resolution is `None` there too), so constants
                    // pass by construction.
                    let operand_ladder = |operand: &MirOperand| match operand {
                        MirOperand::Constant(_) => None,
                        other => fast_operand_type(slots, other),
                    };
                    let operand_decimal = |operand: &MirOperand| match operand_ladder(operand) {
                        None => false,
                        Some(ty) => facts
                            .effective(types, ty)
                            .is_some_and(NumericWidth::is_decimal),
                    };
                    let operand_unresolved = |operand: &MirOperand| {
                        !matches!(operand, MirOperand::Constant(_))
                            && fast_operand_type(slots, operand).is_none()
                    };
                    if operand_decimal(lhs)
                        || operand_decimal(rhs)
                        || operand_unresolved(lhs)
                        || operand_unresolved(rhs)
                    {
                        break 'decoded false;
                    }
                    let width = facts.effective(types, value.ty.semantic_id());
                    if width.is_some_and(NumericWidth::is_decimal)
                        || facts.bits(types, value.ty.semantic_id()).is_some()
                        || facts.modular(types, value.ty.semantic_id()).is_some()
                    {
                        break 'decoded false;
                    }
                    // The modular-origin probes: statically resolvable here. For
                    // Mul/Div/Mod under an integer result width, a slot operand
                    // that is a modular word declines; constants and float result
                    // widths never probe (see eval_binop's gate).
                    let operand_modular = |operand: &MirOperand| match operand_ladder(operand) {
                        None => false,
                        Some(ty) => facts.modular(types, ty).is_some(),
                    };
                    if matches!(op, MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod)
                        && width.is_none_or(|width| !width.is_float())
                        && (operand_modular(lhs) || operand_modular(rhs))
                    {
                        break 'decoded false;
                    }
                    binop = Some((op, width.unwrap_or(NumericWidth::I64)));
                    // `apply_declared_float_width` rounds float results at the
                    // declared width; other widths round nothing.
                    result_float_width = width.filter(|width| width.is_float());
                    decoded_lhs = Some(lhs_operand);
                    decoded_rhs = Some(rhs_operand);
                }
                _ => break 'decoded false,
            }
            true
        };
        if !decoded || decoded_lhs.is_none() {
            plan.push(PlanSlot::Generic);
            statement_index += 1;
            continue;
        }
        plan.push(PlanSlot::Op(FastOp {
            span: statement.span,
            dest_local,
            dest,
            value_id: Some(value.id),
            kind: match binop {
                None => FastOpKind::Move {
                    operand: decoded_lhs.unwrap_or(FastOperand::Unit),
                },
                Some((op, width)) => FastOpKind::Binop {
                    op,
                    width,
                    lhs: decoded_lhs.unwrap_or(FastOperand::Unit),
                    rhs: decoded_rhs.unwrap_or(FastOperand::Unit),
                    result_float_width,
                },
            },
        }));
        decoded_any = true;
        statement_index += 1;
    }
    decoded_any.then(|| Box::new(FastBlock { plan }))
}

/// Whether `ty` or an alias of it is a policy float, whose conversion/store
/// semantics cannot be inferred from its bare numeric width.
fn has_policy_float(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::PolicyFloat(..) => return true,
            _ => return false,
        }
    }
}

/// Decode a constant or slot operand; `None` when the operand needs the
/// generic evaluator (projected place, value id, structured constant).
fn fast_operand(operand: &MirOperand) -> Option<FastOperand> {
    match operand {
        MirOperand::Temp(id) => Some(FastOperand::Temp(id.0)),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(id) => Some(FastOperand::Temp(id.0)),
            MirPlaceBase::Local(id) => Some(FastOperand::Local(id.0)),
        },
        MirOperand::Place(_) => None,
        MirOperand::Value(_) => None,
        MirOperand::Constant(constant) => match constant {
            MirConstant::Int(value) => Some(FastOperand::Int(*value)),
            MirConstant::UInt(value) => Some(FastOperand::UInt(*value)),
            MirConstant::Float(value) => Some(FastOperand::Float(*value)),
            MirConstant::Bool(value) => Some(FastOperand::Bool(*value)),
            MirConstant::Nil => Some(FastOperand::Nil),
            MirConstant::Unit => Some(FastOperand::Unit),
            _ => None,
        },
    }
}
