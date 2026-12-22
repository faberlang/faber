//! Bounded specialization of device control flow before recipe decomposition.
//!
//! Only integer/bool control that can be evaluated without device inputs is followed. Every
//! surviving definition gets fresh storage: reusing a loop body's local across launches would
//! alias different iterations and destroy the producer/consumer edges. No runtime loop is moved
//! to the host. Unsupported operations and expansion exhaustion fail closed.

use super::{
    BTreeMap, BTreeSet, MirBlock, MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValueKind, PlanMappingError, Type,
};
use radix_mir::{MirBinOp, MirConstant, MirIntrinsic, MirLocal, MirUnOp, MirValue, MirValueId};

const MAX_EXPANSION: usize = 4096;

fn refusal(detail: &str) -> PlanMappingError {
    PlanMappingError::mapping(format!(
        "device function range loop/control flow cannot decompose into subchain kernels: \
         {detail}; use statically bounded integer ranges or express iteration in a lane-form kernel"
    ))
    .with_arg("issue", "kernel_range_control_flow_unsupported")
}

fn expansion_limit(detail: &str) -> PlanMappingError {
    refusal(detail)
        .with_arg("reason", "expansion_limit")
        .with_arg("limit", MAX_EXPANSION.to_string())
}

/// Trace constant control flow into one block, preserving execution order and versioning writes.
pub(super) fn expand(
    source: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<MirFunction, PlanMappingError> {
    let mut trace = Trace {
        source,
        result: source.clone(),
        bindings: BTreeMap::new(),
        values: BTreeMap::new(),
        next_value: 0,
        validation,
    };
    let first = source
        .blocks
        .first()
        .ok_or_else(|| refusal("missing entry block"))?;
    let mut current = first.id;
    let mut statements = Vec::new();
    for _ in 0..MAX_EXPANSION {
        let block = source
            .blocks
            .iter()
            .find(|block| block.id == current)
            .ok_or_else(|| refusal("missing control-flow target"))?;
        // Value IDs are block-local, unlike temp and local storage.
        trace.values.clear();
        for statement in &block.statements {
            if statements.len() >= MAX_EXPANSION {
                return Err(expansion_limit("static expansion exceeds 4096 statements"));
            }
            if let Some(statement) = trace.statement(statement)? {
                statements.push(statement);
            }
        }
        match &block.terminator.kind {
            MirTerminatorKind::Goto(target) => current = *target,
            MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } => {
                current = match trace.operand(condition)? {
                    MirOperand::Constant(MirConstant::Bool(true)) => *then_block,
                    MirOperand::Constant(MirConstant::Bool(false)) => *else_block,
                    _ => {
                        return Err(refusal("branch condition depends on runtime data")
                            .with_arg("reason", "runtime_condition"));
                    }
                };
            }
            MirTerminatorKind::Return(value) => {
                let mut returned = value
                    .as_ref()
                    .map(|value| trace.operand(value))
                    .transpose()?;
                // A zero-trip body returning its input still needs a materialized copy kernel.
                if statements.is_empty()
                    && let Some(operand) = returned.take()
                {
                    let max = trace
                        .result
                        .locals
                        .iter()
                        .map(|local| local.id.0)
                        .chain(source.params.iter().map(|param| param.local.0))
                        .max()
                        .unwrap_or(0);
                    let local = MirLocalId(
                        max.checked_add(1)
                            .ok_or_else(|| refusal("local ID exhaustion"))?,
                    );
                    trace.result.locals.push(MirLocal {
                        id: local,
                        name: None,
                        ty: source.return_ty,
                        mutable: false,
                        span: source.span,
                    });
                    statements.push(MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(local),
                            value: MirValue {
                                id: MirValueId(trace.next_value),
                                kind: MirValueKind::Operand(operand),
                                ty: source.return_ty,
                                span: source.span,
                            },
                        },
                        span: source.span,
                    });
                    returned = Some(MirOperand::Place(MirPlace::local(local)));
                }
                let kind = MirTerminatorKind::Return(returned);
                // Discard compile-time counter/guard declarations, including wide integer temps.
                let mut used = BTreeSet::new();
                for statement in &statements {
                    used.extend(radix_mir::read_analysis::statement_read_locals(statement));
                    used.extend(radix_mir::read_analysis::statement_destination(statement));
                }
                used.extend(radix_mir::read_analysis::terminator_return_local(&kind));
                trace.result.locals.retain(|local| used.contains(&local.id));
                trace.result.temps.clear();
                trace.result.blocks = vec![MirBlock {
                    id: first.id,
                    statements,
                    terminator: MirTerminator {
                        kind,
                        span: block.terminator.span,
                    },
                    span: source.span,
                }];
                return Ok(trace.result);
            }
            _ => return Err(refusal("unsupported exit on the static execution path")),
        }
    }
    Err(expansion_limit(
        "static expansion exceeds 4096 block visits",
    ))
}

struct Trace<'a, 'v> {
    source: &'a MirFunction,
    result: MirFunction,
    // Separate numeric keys avoid requiring ordering on MirPlaceBase.
    bindings: BTreeMap<(bool, u32), MirOperand>,
    values: BTreeMap<MirValueId, MirOperand>,
    next_value: u32,
    validation: &'a MirValidationContext<'v>,
}

fn key(base: &MirPlaceBase) -> (bool, u32) {
    match base {
        MirPlaceBase::Local(local) => (false, local.0),
        MirPlaceBase::Temp(temp) => (true, temp.0),
    }
}

impl Trace<'_, '_> {
    fn operand(&self, operand: &MirOperand) -> Result<MirOperand, PlanMappingError> {
        let place = match operand {
            MirOperand::Place(place) => place,
            MirOperand::Temp(temp) => {
                return self.operand(&MirOperand::Place(MirPlace::temp(*temp)));
            }
            MirOperand::Value(value) => {
                return self
                    .values
                    .get(value)
                    .cloned()
                    .ok_or_else(|| refusal("unresolved block-local value"));
            }
            MirOperand::Constant(_) => return Ok(operand.clone()),
        };
        // Indexed mutation/reads need alias analysis beyond value-versioned recipe bodies.
        if !place.projections.is_empty() {
            return Err(refusal("projected storage in a decomposed loop")
                .with_arg("reason", "projected_read"));
        }
        if let Some(value) = self.bindings.get(&key(&place.base)) {
            return Ok(value.clone());
        }
        if matches!(place.base, MirPlaceBase::Local(local)
            if self.source.params.iter().any(|param| param.local == local))
        {
            return Ok(operand.clone());
        }
        Err(refusal("read before a static-path definition"))
    }

    fn destination(&mut self, place: &MirPlace) -> Result<MirPlace, PlanMappingError> {
        if !place.projections.is_empty()
            || matches!(place.base, MirPlaceBase::Local(local)
            if self.source.params.iter().any(|param| param.local == local))
        {
            return Err(
                refusal("mutation of parameter or projected storage in a decomposed loop")
                    .with_arg("reason", "parameter_or_projected_mutation"),
            );
        }
        let max = self
            .result
            .locals
            .iter()
            .map(|decl| decl.id.0)
            .chain(self.result.params.iter().map(|param| param.local.0))
            .max()
            .unwrap_or(0);
        let id = MirLocalId(
            max.checked_add(1)
                .ok_or_else(|| refusal("local ID exhaustion"))?,
        );
        let decl = match place.base {
            MirPlaceBase::Local(local) => {
                let mut decl = self
                    .source
                    .locals
                    .iter()
                    .find(|decl| decl.id == local)
                    .cloned()
                    .ok_or_else(|| refusal("missing local declaration"))?;
                decl.id = id;
                decl
            }
            MirPlaceBase::Temp(temp) => {
                let decl = self
                    .source
                    .temps
                    .iter()
                    .find(|decl| decl.id == temp)
                    .ok_or_else(|| refusal("missing temp declaration"))?;
                // Decomposition edges are local-based, so promote temps to fresh locals too.
                MirLocal {
                    id,
                    name: None,
                    ty: decl.ty,
                    mutable: false,
                    span: decl.span,
                }
            }
        };
        let fresh = MirPlace::local(id);
        self.result.locals.push(decl);
        self.bindings
            .insert(key(&place.base), MirOperand::Place(fresh.clone()));
        Ok(fresh)
    }

    fn statement(
        &mut self,
        statement: &MirStatement,
    ) -> Result<Option<MirStatement>, PlanMappingError> {
        let kind = match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let kind = match &value.kind {
                    MirValueKind::Operand(operand) => MirValueKind::Operand(self.operand(operand)?),
                    MirValueKind::Unary { op, operand } => MirValueKind::Unary {
                        op: *op,
                        operand: self.operand(operand)?,
                    },
                    MirValueKind::Binary { op, lhs, rhs } => MirValueKind::Binary {
                        op: *op,
                        lhs: self.operand(lhs)?,
                        rhs: self.operand(rhs)?,
                    },
                    _ => {
                        return Err(refusal("unsupported value in a decomposed loop")
                            .with_arg("reason", "unsupported_value"));
                    }
                };
                let folded = fold(&kind, value.ty, self.validation);
                // Operand copies are value aliases, not new cross-launch buffers.
                let replacement = folded.map(MirOperand::Constant).or_else(|| match &kind {
                    MirValueKind::Operand(operand) => Some(operand.clone()),
                    _ => None,
                });
                if let Some(replacement) = replacement {
                    // Validate destinations even when no statement survives.
                    self.destination(place)?;
                    self.bindings.insert(key(&place.base), replacement.clone());
                    self.values.insert(value.id, replacement);
                    return Ok(None);
                }
                let destination = self.destination(place)?;
                let mut fresh_value = value.clone();
                fresh_value.id = MirValueId(self.next_value);
                self.next_value += 1;
                fresh_value.kind = kind;
                self.values
                    .insert(value.id, MirOperand::Place(destination.clone()));
                MirStatementKind::Assign {
                    place: destination,
                    value: fresh_value,
                }
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } if aggregate.kind == radix_mir::MirAggregateKind::Tuple => {
                let radix_mir::MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(refusal("unsupported tuple fields in a decomposed loop"));
                };
                let mut aggregate = aggregate.clone();
                aggregate.fields = radix_mir::MirAggregateFields::Ordered(
                    items
                        .iter()
                        .map(|item| match item {
                            radix_mir::MirAggregateItem::Operand(operand) => self
                                .operand(operand)
                                .map(radix_mir::MirAggregateItem::Operand),
                            radix_mir::MirAggregateItem::Spread(_) => {
                                Err(refusal("tuple spread in a decomposed loop"))
                            }
                        })
                        .collect::<Result<_, _>>()?,
                );
                MirStatementKind::Construct {
                    destination: self.destination(destination)?,
                    aggregate,
                }
            }
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } if matches!(
                call.intrinsic,
                MirIntrinsic::Collection(_) | MirIntrinsic::TensorPermute(_)
            ) || matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                if conversion.flavor == radix_mir::MirConversionFlavor::Shaped
                    && conversion.store.is_none() && conversion.struct_defaults.is_empty()
                    && conversion.params.is_empty() && conversion.recovery.is_none()
                    && conversion.recovery_block.is_none()) =>
            {
                let mut call = call.clone();
                call.args = call
                    .args
                    .iter()
                    .map(|arg| self.operand(arg))
                    .collect::<Result<_, _>>()?;
                MirStatementKind::RuntimeCall {
                    destination: Some(self.destination(destination)?),
                    call,
                }
            }
            _ => {
                return Err(refusal(
                    "only value computations and collection or permutation recipes are supported in decomposed loops",
                ));
            }
        };
        Ok(Some(MirStatement {
            kind,
            span: statement.span,
        }))
    }
}

fn fold(
    kind: &MirValueKind,
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Option<MirConstant> {
    let constant = |operand: &MirOperand| match operand {
        MirOperand::Constant(value) => Some(value.clone()),
        _ => None,
    };
    let integer = |operand: &MirOperand| match constant(operand)? {
        MirConstant::Int(value) => Some(i128::from(value)),
        MirConstant::UInt(value) => Some(i128::from(value)),
        _ => None,
    };
    let number = match kind {
        MirValueKind::Operand(operand) => return constant(operand),
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand,
        } => integer(operand)?.checked_neg()?,
        MirValueKind::Binary { op, lhs, rhs } => {
            let lhs = integer(lhs)?;
            let rhs = integer(rhs)?;
            match op {
                MirBinOp::Add => lhs.checked_add(rhs)?,
                MirBinOp::Sub => lhs.checked_sub(rhs)?,
                MirBinOp::Mul => lhs.checked_mul(rhs)?,
                MirBinOp::Lt => return Some(MirConstant::Bool(lhs < rhs)),
                MirBinOp::LtEq => return Some(MirConstant::Bool(lhs <= rhs)),
                MirBinOp::Gt => return Some(MirConstant::Bool(lhs > rhs)),
                MirBinOp::GtEq => return Some(MirConstant::Bool(lhs >= rhs)),
                MirBinOp::Eq => return Some(MirConstant::Bool(lhs == rhs)),
                MirBinOp::NotEq => return Some(MirConstant::Bool(lhs != rhs)),
                _ => return None,
            }
        }
        _ => return None,
    };
    let (_, ty) = validation.types.peel_access_marker(ty.semantic_id());
    let (min, max, unsigned) = match validation.types.get(ty) {
        Type::SizedNumeric(radix_types::Primitive::Int, width) => {
            let (min, max) = width.integer_range()?;
            (min, max, width.is_unsigned_int())
        }
        Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed) => {
            (i128::from(i64::MIN), i128::from(i64::MAX), false)
        }
        _ => return None,
    };
    if !(min..=max).contains(&number) {
        return None;
    }
    if unsigned {
        Some(MirConstant::UInt(u64::try_from(number).ok()?))
    } else {
        Some(MirConstant::Int(i64::try_from(number).ok()?))
    }
}
