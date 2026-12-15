//! Build the private emission body for structural training endpoints. Physical
//! outputs are tensor producers, not ABI slots of the original returned record.

use super::TrainingLeafPath;
use super::leaf_trace::{LeafValue, result_path, return_value, tensor_paths, trace_leaf};
use radix_lexer::Interner;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCallee, MirFunction,
    MirLocal, MirLocalId, MirOperand, MirOptionOp, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminatorKind, MirType,
    MirValueKind,
};
use radix_types::{Type, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

pub(super) type OutputEndpoint = (u32, TrainingLeafPath);
pub(super) type InputEndpoint = (u32, MirLocalId, TrainingLeafPath);

pub(super) enum RecordEmissionError {
    Body,
    /// The failed logical output, not its flattened resource index.
    Output(OutputEndpoint),
}

pub(super) struct RecordEmission {
    pub(super) function: MirFunction,
    pub(super) types: TypeTable,
    /// Physical locals map back to original argument position and typed field path.
    pub(super) inputs: BTreeMap<MirLocalId, InputEndpoint>,
    /// Actual tensor-producing locals map to original result slot and typed field path.
    pub(super) outputs: BTreeMap<MirLocalId, OutputEndpoint>,
}

pub(super) fn structural_result(function: &MirFunction, types: &TypeTable) -> bool {
    let is_record = |ty| matches!(types.get(types.peel_access_marker(ty).1), Type::Record(_));
    match types.get(types.peel_access_marker(function.return_ty.semantic_id()).1) {
        Type::Tuple(elements) => elements.iter().copied().any(is_record),
        _ => is_record(function.return_ty.semantic_id()),
    }
}

impl RecordEmission {
    pub(super) fn project(
        source: &MirFunction,
        types: &TypeTable,
        interner: &Interner,
        requested: &BTreeSet<OutputEndpoint>,
        update_inputs: &BTreeSet<(MirLocalId, TrainingLeafPath)>,
    ) -> Result<Self, RecordEmissionError> {
        let (at, returned) = return_value(source).ok_or(RecordEmissionError::Body)?;
        let mut types =
            TypeTable::from_snapshot(types.snapshot()).map_err(|_| RecordEmissionError::Body)?;
        let mut function = source.clone();
        let mut next_local = function
            .locals
            .iter()
            .map(|local| local.id.0)
            .chain(function.params.iter().map(|param| param.local.0))
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(RecordEmissionError::Body)?;
        let mut inputs = BTreeMap::new();
        let mut fields = BTreeMap::new();
        let mut replaced = BTreeSet::new();
        function.params.clear();
        for (index, param) in source.params.iter().enumerate() {
            if !matches!(
                types.get(types.peel_access_marker(param.ty.semantic_id()).1),
                Type::Record(_)
            ) {
                function.params.push(param.clone());
                continue;
            }
            if !matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref) {
                return Err(RecordEmissionError::Body);
            }
            replaced.insert(param.local);
            for (path, ty) in tensor_paths(param.ty.semantic_id(), &types, interner) {
                let Some(label) = path.0.last() else {
                    return Err(RecordEmissionError::Body);
                };
                let local = MirLocalId(next_local);
                next_local = next_local.checked_add(1).ok_or(RecordEmissionError::Body)?;
                let ty = MirType::semantic(ty);
                fields.insert((param.local, path.clone()), local);
                inputs.insert(
                    local,
                    (
                        u32::try_from(index).map_err(|_| RecordEmissionError::Body)?,
                        param.local,
                        path.clone(),
                    ),
                );
                function.params.push(MirParam {
                    local,
                    ty,
                    name: Some(*label),
                    ..param.clone()
                });
                function.locals.push(MirLocal {
                    id: local,
                    ty,
                    name: Some(*label),
                    mutable: false,
                    span: param.span,
                });
            }
        }

        let mut outputs = BTreeMap::new();
        let mut flattened = Vec::new();
        let mut promoted = BTreeMap::new();
        // Keep ordinary tensor slots of a mixed result as well. Record metadata and unselected
        // fields do not acquire device storage. The requested keys retain the original slot.
        let slots: Vec<_> =
            match types.get(types.peel_access_marker(source.return_ty.semantic_id()).1) {
                Type::Tuple(elements) => elements.clone(),
                _ => vec![source.return_ty.semantic_id()],
            };
        let mut expected = requested.clone();
        for (slot, ty) in slots.into_iter().enumerate() {
            let slot = u32::try_from(slot).map_err(|_| RecordEmissionError::Body)?;
            for (path, ty) in tensor_paths(ty, &types, interner) {
                let endpoint = (slot, path);
                if !expected.remove(&endpoint) && !endpoint.1.0.is_empty() {
                    continue;
                }
                let origin = result_path(source, &types, slot, &endpoint.1.0)
                    .and_then(|path| trace_leaf(source, at, &BTreeMap::new(), returned, &path));
                let Some(LeafValue {
                    base,
                    path,
                    definition: Some(_),
                }) = origin
                else {
                    return Err(RecordEmissionError::Output(endpoint));
                };
                if !path.is_empty()
                    || source.blocks[0]
                        .statements
                        .iter()
                        .filter(|stmt| {
                            radix_mir::read_analysis::statement_destination_place(stmt)
                                .is_some_and(|place| place.base == base)
                        })
                        .count()
                        != 1
                {
                    return Err(RecordEmissionError::Output(endpoint));
                }
                let ty = MirType::semantic(ty);
                let local = match base {
                    MirPlaceBase::Local(local) => local,
                    MirPlaceBase::Temp(temp) => {
                        let local = MirLocalId(next_local);
                        next_local = next_local.checked_add(1).ok_or(RecordEmissionError::Body)?;
                        if promoted.insert(temp, local).is_some() {
                            return Err(RecordEmissionError::Output(endpoint));
                        }
                        function.locals.push(MirLocal {
                            id: local,
                            ty,
                            name: None,
                            mutable: true,
                            span: source.span,
                        });
                        local
                    }
                };
                if outputs.contains_key(&local) {
                    return Err(RecordEmissionError::Output(endpoint));
                }
                outputs.insert(local, endpoint);
                flattened.push((local, ty));
            }
        }
        if let Some(endpoint) = expected.into_iter().next() {
            return Err(RecordEmissionError::Output(endpoint));
        }
        if flattened.is_empty() {
            return Err(RecordEmissionError::Body);
        }

        let block = &mut function.blocks[0];
        let mut live: Vec<_> = flattened
            .iter()
            .map(|(local, _)| MirPlaceBase::Local(*local))
            .collect();
        // Remove dead result assembly and forwarding copies. A record still read as a
        // whole value after this pruning will fail rather than receive a packed buffer.
        let mut statements = Vec::new();
        for mut stmt in std::mem::take(&mut block.statements).into_iter().rev() {
            promote_statement(&mut stmt, &promoted, &fields);
            let destination = radix_mir::read_analysis::statement_destination_place(&stmt);
            if destination
                .is_some_and(|place| place.projections.is_empty() && !live.contains(&place.base))
                && matches!(
                    &stmt.kind,
                    MirStatementKind::Construct {
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Record | MirAggregateKind::Tuple,
                            ..
                        },
                        ..
                    } | MirStatementKind::Assign {
                        value: radix_mir::MirValue {
                            kind: MirValueKind::Operand(_),
                            ..
                        },
                        ..
                    }
                )
                && !matches!(&stmt.kind, MirStatementKind::Assign { value, .. } if block_value_is_used(source, value.id))
            {
                continue;
            }
            let reads = radix_mir::read_analysis::statement_read_slots(&stmt);
            if destination.is_some_and(|place| matches!(place.base, MirPlaceBase::Local(local) if replaced.contains(&local)))
                || reads.iter().any(|base| matches!(base, MirPlaceBase::Local(local) if replaced.contains(local)))
            {
                return Err(RecordEmissionError::Body);
            }
            live.extend(reads);
            statements.push(stmt);
        }
        statements.reverse();
        // Retain read inputs and update targets, whose resident buffers must be
        // registered even when the projected body never reads their old values.
        // Other forwarded fields do not acquire a device buffer.
        let used: BTreeSet<_> = statements
            .iter()
            .flat_map(radix_mir::read_analysis::statement_read_slots)
            .filter_map(|base| match base {
                MirPlaceBase::Local(local) => Some(local),
                MirPlaceBase::Temp(_) => None,
            })
            .collect();
        inputs.retain(|local, (_, original, path)| {
            used.contains(local) || update_inputs.contains(&(*original, path.clone()))
        });
        function.params.retain(|param| {
            !fields.values().any(|local| *local == param.local) || inputs.contains_key(&param.local)
        });
        // This private tuple describes physical outputs for the existing decomposer.
        // Its indices never become training endpoints (those live in `outputs`).
        let tuple = MirType::semantic(types.intern(Type::Tuple(
            flattened.iter().map(|(_, ty)| ty.semantic_id()).collect(),
        )));
        let temp = MirTempId(
            function
                .temps
                .iter()
                .map(|item| item.id.0)
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or(RecordEmissionError::Body)?,
        );
        function.temps.push(MirTemp {
            id: temp,
            ty: tuple,
            span: source.span,
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty: tuple,
                    fields: MirAggregateFields::Ordered(
                        flattened
                            .into_iter()
                            .map(|(local, _)| {
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(local)))
                            })
                            .collect(),
                    ),
                },
            },
            span: source.span,
        });
        block.statements = statements;
        block.terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(temp)));
        function.return_ty = tuple;
        Ok(Self {
            function,
            types,
            inputs,
            outputs,
        })
    }
}

fn block_value_is_used(function: &MirFunction, id: radix_mir::MirValueId) -> bool {
    struct Used(radix_mir::MirValueId, bool);
    impl radix_mir::visit::MirVisitor for Used {
        fn visit_operand(&mut self, operand: &MirOperand) {
            self.1 |= matches!(operand, MirOperand::Value(value) if *value == self.0);
            radix_mir::walk_operand(self, operand);
        }
    }
    let mut used = Used(id, false);
    radix_mir::visit::MirVisitor::visit_function(&mut used, function);
    used.1
}

fn promote_statement(
    stmt: &mut MirStatement,
    temps: &BTreeMap<MirTempId, MirLocalId>,
    fields: &BTreeMap<(MirLocalId, TrainingLeafPath), MirLocalId>,
) {
    fn place(
        place: &mut MirPlace,
        temps: &BTreeMap<MirTempId, MirLocalId>,
        fields: &BTreeMap<(MirLocalId, TrainingLeafPath), MirLocalId>,
    ) {
        if let MirPlaceBase::Temp(temp) = place.base
            && let Some(&local) = temps.get(&temp)
        {
            place.base = MirPlaceBase::Local(local);
        }
        if let MirPlaceBase::Local(local) = place.base {
            let path = TrainingLeafPath(
                place
                    .projections
                    .iter()
                    .take_while(|p| matches!(p, MirProjection::Field(_)))
                    .filter_map(|p| match p {
                        MirProjection::Field(label) => Some(*label),
                        _ => None,
                    })
                    .collect(),
            );
            if let Some(&physical) = fields.get(&(local, path.clone())) {
                place.base = MirPlaceBase::Local(physical);
                place.projections.drain(..path.0.len());
            }
        }
        for projection in &mut place.projections {
            if let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = projection {
                operand(index, temps, fields);
            }
        }
    }
    fn operand(
        op: &mut MirOperand,
        temps: &BTreeMap<MirTempId, MirLocalId>,
        fields: &BTreeMap<(MirLocalId, TrainingLeafPath), MirLocalId>,
    ) {
        match op {
            MirOperand::Place(p) => place(p, temps, fields),
            MirOperand::Temp(temp) if temps.contains_key(temp) => {
                *op = MirOperand::Place(MirPlace::local(temps[temp]))
            }
            _ => {}
        }
    }
    let op = |value: &mut MirOperand| operand(value, temps, fields);
    // Destinations cannot be rewritten as flattened input reads.
    let dest = |p: &mut MirPlace| place(p, temps, &BTreeMap::new());
    match &mut stmt.kind {
        MirStatementKind::Assign { place, value } => {
            dest(place);
            match &mut value.kind {
                MirValueKind::Operand(value) | MirValueKind::Unary { operand: value, .. } => {
                    op(value)
                }
                MirValueKind::Binary { lhs, rhs, .. } => {
                    op(lhs);
                    op(rhs);
                }
                MirValueKind::TensorExtent { tensor, .. } => op(tensor),
                MirValueKind::Option(MirOptionOp::Unwrap { value, .. }) => op(value),
                _ => {}
            }
        }
        MirStatementKind::Call {
            destination,
            args,
            callee,
        } => {
            if let Some(p) = destination {
                dest(p);
            }
            if let MirCallee::Value(value) = callee {
                op(value);
            }
            args.iter_mut().for_each(op);
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(p) = destination {
                dest(p);
            }
            call.args.iter_mut().for_each(op);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            dest(destination);
            match &mut aggregate.fields {
                MirAggregateFields::Ordered(items) => {
                    items.iter_mut().for_each(|item| match item {
                        MirAggregateItem::Operand(value) | MirAggregateItem::Spread(value) => {
                            op(value)
                        }
                    })
                }
                MirAggregateFields::Named(fields) => {
                    fields.iter_mut().for_each(|field| op(&mut field.value))
                }
                MirAggregateFields::Keyed(entries) => entries.iter_mut().for_each(|entry| {
                    op(&mut entry.key);
                    op(&mut entry.value);
                }),
            }
        }
    }
}
