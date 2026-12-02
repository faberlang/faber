//! Prepare-time selection of scalar operations and fused tensor reads for the MIR interpreter.
//!
//! `RunnerPrepared::new` supplies a function, one of its blocks, its `FunctionSlots`, and width
//! facts from the same immutable type table. This module builds an optional `FastBlock` parallel
//! to every statement in that block; it neither rewrites MIR nor executes it. Local/temp numbers
//! remain function-local slot IDs. Rebuild the plan whenever its MIR or companion tables change.
//!
//! Fast and generic entries may interleave. Fusion replaces an adjacent coordinate construction
//! and tensor read only when a whole-function read scan permits dropping the coordinate temp.
//! Unsupported operands or type-policy cases remain generic, not errors. `None` means no operation
//! was selected, including for an empty block. Valid MIR and well-founded type aliases are assumed;
//! this is an optimization selector, not an independent validation boundary.
//!
//! `run_until_depth` in `lib.rs` consults these plans only from a block's beginning, without a
//! dispatcher or statistics collector. `run_fast_op` still owns runtime reads, arithmetic, value-ID
//! recording, destination stores and their failures; mutable-reference locals use its usual alias
//! resolution. Moves retain runtime decimal normalization and float rounding. No host effects or
//! diagnostics occur during decoding; execution and any tensor-residency synchronization happen
//! later through the ordinary runner helpers.

use super::{
    FunctionSlots, MirAggregateFields, MirAggregateItem, MirBinOp, MirBlock, MirCollectionOp,
    MirConstant, MirFunction, MirOperand, MirPlaceBase, MirStatement, MirStatementKind, MirValueId,
    MirValueKind, NumericWidth, Span, TempReads, Type, TypeId, TypeTable, WidthFacts,
};

/// One selected operation with the destination and diagnostic context needed by `run_fast_op`.
///
/// Most numeric dispatch choices are resolved here; runtime helpers still check carriers and
/// perform storage conversion. A fused operation occupies its first statement's plan position.
pub(super) struct FastOp {
    /// Assignment/conversion span, or the tensor-read span for a fused pair.
    pub(super) span: Span,
    /// `true` selects a local destination (possibly aliased); `false` selects a temporary.
    pub(super) dest_local: bool,
    /// Unprojected destination slot ID in the owning function, not a vector position in MIR.
    pub(super) dest: u32,
    /// Assignment value ID, recorded only in frames that read value operands.
    /// `None` for fused reads and conversions, which do not define assignment value IDs.
    pub(super) value_id: Option<MirValueId>,
    /// Operation-specific operands and precomputed dispatch choices.
    pub(super) kind: FastOpKind,
}

/// Statement shapes whose dispatch can bypass the generic statement/type ladder.
///
/// The executor uses the ordinary arithmetic and storage helpers; selection here must retain
/// every type-policy distinction those helpers need or leave the statement generic.
pub(super) enum FastOpKind {
    /// Read `operand`, normalize it at the assignment value's decimal/float type, then store it.
    Move { operand: FastOperand },
    /// Apply arithmetic, bitwise or comparison; float results round at `result_float_width`.
    Binop {
        /// One of the arithmetic, bitwise, equality or ordering operators admitted by the decoder.
        op: MirBinOp,
        /// Effective result width, defaulting to `I64` when no effective width is available.
        width: NumericWidth,
        /// Left input, evaluated before the right input.
        lhs: FastOperand,
        /// Right input; constants carry no independent static type here.
        rhs: FastOperand,
        /// Float rounding width; `None` leaves the computed carrier unchanged before storage.
        result_float_width: Option<NumericWidth>,
    },
    /// Arithmetic or bitwise operation with a statically resolved `wrapping<W>` result.
    ModularBinop {
        /// Selected operator; decoding admits only arithmetic, bitwise and shift operations.
        op: MirBinOp,
        /// Ring width from the result type, alias-peeled at preparation time.
        width: NumericWidth,
        /// Left input, evaluated before the right input.
        lhs: FastOperand,
        /// Right input; constants carry no independent static type here.
        rhs: FastOperand,
    },
    /// Fused coordinate construction and tensor read without storing an intermediate list.
    TensorGet {
        /// Receiver with a declared tensor type after alias peeling; matrices remain generic.
        tensor: FastOperand,
        /// Coordinates in source order; runtime index-cell checks still apply to every entry.
        coords: Box<[FastOperand]>,
        /// `true` requests strict bounds failure; `false` requests the optional-miss result.
        /// Invalid coordinate carriers fail in either mode.
        checked: bool,
    },
    /// Runtime conversion to bare `f64` from a statically floating `operand`.
    ///
    /// `Value::Float` already has the widened carrier. A non-float runtime carrier instead
    /// re-executes the original conversion statement, which owns its destination write.
    IdentityConvert { operand: FastOperand },
}

/// Slot reference or immediate scalar, with no borrowed MIR or allocated runtime container.
#[derive(Clone, Copy)]
pub(super) enum FastOperand {
    /// Temporary slot ID in the current function; execution still rejects an uninitialized slot.
    Temp(u32),
    /// Local slot ID in the current function; execution follows mutable-reference aliases.
    Local(u32),
    /// Signed integer constant, carried as `Value::Int` without a type lookup.
    Int(i64),
    /// Unsigned integer constant, carried as `Value::UInt` without a type lookup.
    UInt(u64),
    /// Binary64 carrier for a float constant; assignment/store rounding happens at execution.
    Float(f64),
    /// Boolean constant.
    Bool(bool),
    /// Absent optional payload (`Value::Nil`), not an uninitialized slot.
    Nil,
    /// Unit result (`Value::Unit`).
    Unit,
}

/// Per-statement execution choices for a block containing at least one selected operation.
///
/// A nondecodable statement does not end selection: later statements may still use fast helpers.
pub(super) struct FastBlock {
    /// Exactly one entry per original statement, preserving statement order and indices.
    /// Every `Consumed` entry follows the `Op` that performs its fused pair's work.
    pub(super) plan: Vec<PlanSlot>,
}

/// Treatment of the corresponding original statement in a prepared block.
pub(super) enum PlanSlot {
    /// Execute this decoded operation in place of the original statement (or fused pair).
    Op(FastOp),
    /// Skip the second statement of a fused construct/read pair; the preceding entry owns it.
    Consumed,
    /// Execute the original statement through the generic interpreter.
    Generic,
}

/// Resolve a slot operand's static type without inspecting runtime values.
///
/// Projection-free locals/temps use the owning function's slot table. Parameter-only locals
/// deliberately return `None`, matching `operand_static_type`; constants, value IDs and projected
/// places also have no type here. Callers decide whether that absence permits a move/immediate or
/// requires generic dispatch for a type-dependent operation.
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

/// Select a runtime float-to-`f64` conversion that needs no representation change.
///
/// Requires one decodable slot operand and an unprojected destination. Policy floats on either
/// side, recovery, store metadata, hint parameters and struct defaults all require the generic
/// conversion path. `None` is a selection decline, not a conversion failure; a selected operation
/// still falls back at execution if the operand's runtime carrier is not `Value::Float`.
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

/// Fuse an ordered coordinate construction and the immediately following tensor read.
///
/// The construction must target an unprojected temp referenced by the next `TensorGet`, with
/// decodable coordinates/receiver and an unprojected read destination. The receiver's declared
/// type must peel to a tensor. Any other read or projected write of the coordinate temp anywhere
/// in the function refuses fusion, since dropping the list write could change a later iteration.
/// Success returns the read operation and a consumed-statement count of two; `None` leaves both
/// statements available to ordinary selection. No zero-count success is returned.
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

/// Build a greedy, statement-aligned execution plan using this function's slots and type facts.
///
/// Fusion is attempted before identity conversion, then ordinary assignment decoding. Assignments
/// require an unprojected destination and decodable inputs. Decimal and raw-bits operations,
/// unresolved slot types, and modular-origin exact operations whose runtime probes matter remain
/// generic; exact-integer bitwise operations and direct wrapping-word operations are decoded
/// alongside the existing arithmetic and comparisons. Moves retain runtime normalization. These
/// declines leave individual entries generic and do not prevent selection later in the block.
///
/// All inputs must describe the same immutable function/program snapshot. The returned plan owns
/// its decoded data but remains meaningful only with that MIR and its slot/type metadata. `None`
/// means every statement stayed generic (also true for an empty block); no diagnostics are emitted.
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
        // Try fusion before ordinary decoding: only an adjacent read can absorb the construct
        // without moving computation across another statement or retaining its temporary list.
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
        let mut modular_width = None;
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
                    let (Some(lhs_operand), Some(rhs_operand)) =
                        (fast_operand(lhs), fast_operand(rhs))
                    else {
                        break 'decoded false;
                    };
                    // Decimal anywhere keeps the generic ladder. A slot operand's
                    // declared type must resolve and be non-decimal; constants have
                    // no independent decimal or modular type here.
                    let operand_ladder = |operand: &MirOperand| match operand {
                        MirOperand::Constant(_) => None,
                        other => fast_operand_type(slots, other),
                    };
                    let operand_decimal = |operand: &MirOperand| match operand {
                        MirOperand::Constant(radix_mir::MirConstant::Decimal { .. }) => true,
                        _ => match operand_ladder(operand) {
                            None => false,
                            Some(ty) => facts
                                .effective(types, ty)
                                .is_some_and(NumericWidth::is_decimal),
                        },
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
                    let modular_result = facts.modular(types, value.ty.semantic_id());
                    let modular_operator = matches!(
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
                    );
                    let exact_operator = matches!(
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
                            | MirBinOp::BitAnd
                            | MirBinOp::BitOr
                            | MirBinOp::BitXor
                            | MirBinOp::Shl
                            | MirBinOp::Shr
                    );
                    if let Some(width) = modular_result {
                        if !modular_operator {
                            break 'decoded false;
                        }
                        modular_width = Some(width);
                        binop = Some((op, width));
                    } else {
                        if !exact_operator {
                            break 'decoded false;
                        }
                        let width = facts.effective(types, value.ty.semantic_id());
                        if width.is_some_and(NumericWidth::is_decimal)
                            || facts.bits(types, value.ty.semantic_id()).is_some()
                        {
                            break 'decoded false;
                        }
                        // Exact arithmetic needs the generic ladder for modular-origin
                        // multiplication/division/remainder and for u64 addition, whose
                        // exact sum can exceed the bounded carrier before a wrapping store.
                        // Subtraction remains exact until its result is stored, preserving
                        // range traps for standalone expressions.
                        let operand_modular_width = |operand: &MirOperand| {
                            operand_ladder(operand).and_then(|ty| facts.modular(types, ty))
                        };
                        let has_modular_origin = operand_modular_width(lhs).is_some()
                            || operand_modular_width(rhs).is_some();
                        let u64_add_origin = op == MirBinOp::Add
                            && [lhs, rhs].into_iter().any(|operand| {
                                operand_modular_width(operand) == Some(NumericWidth::U64)
                            });
                        if (matches!(op, MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod)
                            && has_modular_origin
                            || u64_add_origin)
                            && width.is_none_or(|width| !width.is_float())
                        {
                            break 'decoded false;
                        }
                        binop = Some((op, width.unwrap_or(NumericWidth::I64)));
                        // `apply_declared_float_width` rounds float results at the
                        // declared width; other widths round nothing.
                        result_float_width = width.filter(|width| width.is_float());
                    }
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
            kind: match (binop, modular_width) {
                (None, _) => FastOpKind::Move {
                    operand: decoded_lhs.unwrap_or(FastOperand::Unit),
                },
                (Some((op, _)), Some(width)) => FastOpKind::ModularBinop {
                    op,
                    width,
                    lhs: decoded_lhs.unwrap_or(FastOperand::Unit),
                    rhs: decoded_rhs.unwrap_or(FastOperand::Unit),
                },
                (Some((op, width)), None) => FastOpKind::Binop {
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
/// semantics cannot be inferred from its bare numeric width. Aliases must be well founded.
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
        MirOperand::Place(_) | MirOperand::Value(_) => None,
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
