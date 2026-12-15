//! Admission for record selections in one bounded range-carried training fold.

use super::{GradientLink, RecordSelection, StepSource, TrainableParam, TrainingPlanFacts};
use crate::device_program::leaf_trace::{
    LeafMember, LeafSite, LeafValue, return_value, tensor_paths, trace_leaf,
};
use crate::device_program::{DeviceCarriedTrace, TrainingLeafPath};
use radix_lexer::Interner;
use radix_mir::device::{MirCompanionMap, MirCompanionSelectedInput};
use radix_mir::validate::MirCarriedRange;
use radix_mir::{
    MirBlockId, MirCallee, MirConstant, MirFunction, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirStatement, MirStatementKind, MirTerminatorKind,
    MirValueKind, ValidatedMir, terminator_successors,
};
use radix_types::companion_abi::gradient_plan;
use radix_types::record_projection::RecordLeafSchema;
use radix_types::{Type, TypeId, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

/// Check each reachable record selection independently. Nothing from a partial selection is
/// returned. The range marker identifies the iteration boundary and next-state store; it
/// does not establish leaf coverage, dominance, or any choice of step function.
pub fn record_carried_training(
    entry: &MirFunction,
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
) -> Result<Option<TrainingPlanFacts>, RecordSelection> {
    let program = validated.program();
    let types = validated.validation().types.as_table();
    let reachable = reachable_blocks(entry, MirBlockId(0), &[]);
    // An unresolved or ambiguous definition call is still a called selection. It must
    // not disappear merely because there is no usable producer body for its gradient.
    for block in entry
        .blocks
        .iter()
        .filter(|block| reachable.contains(&block.id))
    {
        let terminator = match &block.terminator.kind {
            MirTerminatorKind::TryCall { callee, .. } => Some(callee),
            _ => None,
        };
        for callee in block
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .chain(terminator)
        {
            if let MirCallee::Definition { source, .. } = callee
                && resolve_function(callee, program).is_none()
                && let Some(selected) = companions
                    .iter()
                    .filter(|relation| relation.device_resident && relation.companion == *source)
                    .flat_map(|relation| &relation.selected_inputs)
                    .find(|selected| {
                        matches!(
                            types.get(types.peel_access_marker(selected.ty).1),
                            Type::Record(_)
                        )
                    })
            {
                return Err(RecordSelection {
                    companion: *source,
                    param: selected.param,
                    slot: selected.gradient_slot,
                });
            }
        }
    }
    let calls = entry_calls(entry, program, &reachable);
    let mut facts: Option<TrainingPlanFacts> = None;
    for call in &calls {
        let Some(relation) = companions.iter().find(|relation| {
            relation.device_resident && Some(relation.companion) == call.function.source
        }) else {
            continue;
        };
        for selected in &relation.selected_inputs {
            if !matches!(
                types.get(types.peel_access_marker(selected.ty).1),
                Type::Record(_)
            ) {
                continue;
            }
            let selection = RecordSelection {
                companion: relation.companion,
                param: selected.param,
                slot: selected.gradient_slot,
            };
            // Constructor endpoints are declaration-keyed. A second occurrence of a linked
            // declaration cannot share the first occurrence's operand provenance.
            if calls
                .iter()
                .filter(|other| other.function.id == call.function.id)
                .count()
                != 1
            {
                return Err(selection);
            }
            let mut candidates = validated
                .validation()
                .carried_ranges
                .iter()
                .filter_map(|range| {
                    (range.entry == entry.id)
                        .then(|| Fold::new(entry, range, types, interner, &calls))?
                        .filter(|fold| fold.contains(call.site))
                });
            let fold = candidates.next().ok_or(selection)?;
            if candidates.next().is_some()
                || facts
                    .as_ref()
                    .is_some_and(|facts| facts.range.as_ref() != Some(fold.range))
            {
                return Err(selection);
            }
            let rows = fold.selection(call, selected).ok_or(selection)?;
            let facts = facts.get_or_insert_with(|| TrainingPlanFacts {
                trainable: Vec::new(),
                gradients: Vec::new(),
                sources: Vec::new(),
                range: Some(fold.range.clone()),
                traces: fold.traces(),
                record_selections: Vec::new(),
            });
            for (param, gradient) in rows {
                if facts.trainable.iter().any(|other| {
                    other.carried_path == param.carried_path
                        || (other.step_function == param.step_function
                            && (other.param_position == param.param_position
                                && other.param_path == param.param_path
                                || other.update_output == param.update_output
                                    && other.update_path == param.update_path))
                }) || facts.gradients.iter().any(|other| {
                    other.step_function == gradient.step_function
                        && other.gradient_position == gradient.gradient_position
                        && other.consumer_path == gradient.consumer_path
                }) {
                    return Err(selection);
                }
                facts.trainable.push(param);
                facts.gradients.push(gradient);
            }
            facts.record_selections.push(selection);
            facts.sources.extend(fold.sources(&facts.trainable));
        }
    }
    if let Some(facts) = &mut facts {
        facts.trainable.sort_by_key(|row| {
            (
                row.step_function,
                row.param_position,
                row.param_path.clone(),
            )
        });
        facts.gradients.sort_by_key(|row| {
            (
                row.step_function,
                row.gradient_position,
                row.consumer_path.clone(),
            )
        });
        facts
            .sources
            .sort_by_key(|row| (row.step_function, row.source_position));
        facts.sources.dedup();
    }
    Ok(facts)
}

struct Call<'a> {
    site: LeafSite,
    function: &'a MirFunction,
    args: &'a [MirOperand],
}

fn resolve_function<'a>(callee: &MirCallee, program: &'a MirProgram) -> Option<&'a MirFunction> {
    program.functions.iter().find(|function| match callee {
        MirCallee::Definition { source, .. } => {
            function.source == Some(*source)
                && program
                    .functions
                    .iter()
                    .filter(|other| other.source == Some(*source))
                    .count()
                    == 1
        }
        MirCallee::Function(id)
        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => function.id == *id,
        _ => false,
    })
}

fn entry_calls<'a>(
    entry: &'a MirFunction,
    program: &'a MirProgram,
    reachable: &BTreeSet<MirBlockId>,
) -> Vec<Call<'a>> {
    let mut calls = Vec::new();
    for block in &entry.blocks {
        if !reachable.contains(&block.id) {
            continue;
        }
        for (index, statement) in block.statements.iter().enumerate() {
            if let MirStatementKind::Call { callee, args, .. } = &statement.kind
                && let Some(function) = resolve_function(callee, program)
            {
                calls.push(Call {
                    site: LeafSite(block.id, index),
                    function,
                    args,
                });
            }
        }
        // Count fallible calls too: their result edge is not a statement definition and thus
        // cannot supply a proven record gradient, but must not evade selection refusal.
        if let MirTerminatorKind::TryCall { callee, args, .. } = &block.terminator.kind
            && let Some(function) = resolve_function(callee, program)
        {
            calls.push(Call {
                site: LeafSite(block.id, block.statements.len()),
                function,
                args,
            });
        }
    }
    calls
}

fn reachable_blocks(
    entry: &MirFunction,
    start: MirBlockId,
    cut: &[MirBlockId],
) -> BTreeSet<MirBlockId> {
    let mut seen = BTreeSet::new();
    let mut pending = vec![start];
    while let Some(id) = pending.pop() {
        if cut.contains(&id) || !seen.insert(id) {
            continue;
        }
        if let Some(block) = entry.blocks.iter().find(|block| block.id == id) {
            pending.extend(terminator_successors(&block.terminator.kind));
        }
    }
    seen
}

struct Fold<'a> {
    function: &'a MirFunction,
    range: &'a MirCarriedRange,
    predecessors: BTreeMap<MirBlockId, MirBlockId>,
    next: LeafSite,
    state_ty: TypeId,
    types: &'a TypeTable,
    interner: &'a Interner,
    calls: &'a [Call<'a>],
}

impl<'a> Fold<'a> {
    fn new(
        function: &'a MirFunction,
        range: &'a MirCarriedRange,
        types: &'a TypeTable,
        interner: &'a Interner,
        calls: &'a [Call<'a>],
    ) -> Option<Self> {
        let [replacement] = range.replacements.as_slice() else {
            return None;
        };
        let region = reachable_blocks(function, range.body, &[range.latch, range.exit]);
        if !region.contains(replacement) {
            return None;
        }
        // Trace along the unique path from body entry to the replacement. Alternate exits
        // such as stop are fine. A join, internal cycle, or terminator writer is not a proof.
        let mut predecessors = BTreeMap::new();
        let mut current = *replacement;
        while current != range.body {
            let mut incoming = function.blocks.iter().filter(|block| {
                region.contains(&block.id)
                    && terminator_successors(&block.terminator.kind).contains(&current)
            });
            let pred = incoming.next()?;
            if incoming.next().is_some()
                || matches!(pred.terminator.kind, MirTerminatorKind::TryCall { .. })
                || predecessors.insert(current, pred.id).is_some()
            {
                return None;
            }
            current = pred.id;
        }
        let state = MirPlaceBase::Local(range.state);
        let mut writes = function
            .blocks
            .iter()
            .filter(|block| region.contains(&block.id))
            .flat_map(|block| {
                let state = &state;
                block
                    .statements
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, statement)| {
                        let place =
                            radix_mir::read_analysis::statement_destination_place(statement)?;
                        (place.base == *state).then_some((LeafSite(block.id, index), place))
                    })
            });
        let (site, place) = writes.next()?;
        if site.0 != *replacement || !place.projections.is_empty() || writes.next().is_some() {
            return None;
        }
        let state_ty = function
            .locals
            .iter()
            .find(|local| local.id == range.state)?
            .ty
            .semantic_id();
        Some(Self {
            function,
            range,
            predecessors,
            next: LeafSite(site.0, site.1 + 1),
            state_ty,
            types,
            interner,
            calls,
        })
    }

    fn contains(&self, site: LeafSite) -> bool {
        (site.0 == self.range.body || self.predecessors.contains_key(&site.0))
            && (site.0 != self.next.0 || site.1 < self.next.1)
    }

    fn leaf(&self, site: LeafSite, operand: &MirOperand, path: &[LeafMember]) -> Option<LeafValue> {
        trace_leaf(self.function, site, &self.predecessors, operand, path)
    }

    fn selection(
        &self,
        call: &Call<'_>,
        selected: &MirCompanionSelectedInput,
    ) -> Option<Vec<(TrainableParam, GradientLink)>> {
        let source = call.function.source?;
        let schema =
            RecordLeafSchema::extract(selected.param, selected.ty, self.types, self.interner)
                .ok()?;
        let paths = selected
            .gradient_plan
            .as_ref()
            .map_or_else(|| vec![Vec::new()], |plan| plan.selected.clone());
        let projection = schema.select(&paths, self.types).ok()?;
        if let Some(plan) = &selected.gradient_plan
            && gradient_plan(&projection, self.types).ok()? != *plan
        {
            return None;
        }
        // Same exact slot contract as AIR's RecordGradientSlotsV1: no shape-only substitution.
        let expected = projection.find_gradient_type(self.types).ok()??;
        let Type::Tuple(slots) = self.types.get(
            self.types
                .peel_access_marker(call.function.return_ty.semantic_id())
                .1,
        ) else {
            return None;
        };
        if !self
            .types
            .equals(expected, *slots.get(selected.gradient_slot as usize)?)
        {
            return None;
        }
        let (returned_at, returned) = return_value(call.function)?;
        let target = call.args.get(selected.position as usize)?;
        // A frozen leaf is not an update: prove it is forwarded unchanged, either
        // directly by the fold or through the record-returning step.
        if let Some(plan) = &selected.gradient_plan {
            for path in &plan.frozen {
                let leaf = schema.leaves().iter().find(|leaf| leaf.key.path == *path)?;
                let incoming = self.leaf(call.site, target, &fields(path))?;
                let carried = self.carried_path(&incoming, leaf.ty)?;
                let replacement = self.leaf(
                    self.next,
                    &local_operand(self.range.state),
                    &fields(&carried.0),
                )?;
                if replacement == incoming {
                    continue;
                }
                let step = self
                    .calls
                    .iter()
                    .find(|step| Some(step.site) == replacement.definition)?;
                let (site, returned) = return_value(step.function)?;
                let forwarded = trace_leaf(
                    step.function,
                    site,
                    &BTreeMap::new(),
                    returned,
                    &replacement.path,
                )?;
                if forwarded.definition.is_some() {
                    return None;
                }
                let position = step
                    .function
                    .params
                    .iter()
                    .position(|param| forwarded.base == MirPlaceBase::Local(param.local))?;
                if self.leaf(step.site, step.args.get(position)?, &forwarded.path)? != incoming {
                    return None;
                }
            }
        }
        let mut rows = Vec::new();
        for leaf in projection.leaves() {
            let path = fields(&leaf.key.path);
            let incoming = self.leaf(call.site, target, &path)?;
            let carried_path = self.carried_path(&incoming, leaf.ty)?;
            let replacement = self.leaf(
                self.next,
                &local_operand(self.range.state),
                &fields(&carried_path.0),
            )?;
            let step_site = replacement.definition?;
            let step = self
                .calls
                .iter()
                .find(|candidate| candidate.site == step_site)?;
            if step.function.id == call.function.id
                || !self.contains(step_site)
                || self
                    .calls
                    .iter()
                    .filter(|candidate| candidate.function.id == step.function.id)
                    .count()
                    != 1
            {
                return None;
            }
            let (update_output, update_path) = result_endpoint(
                step.function,
                &replacement.path,
                leaf.ty,
                self.types,
                self.interner,
            )?;
            let (param_position, param_path) = self.unique_input(step, &incoming, leaf.ty)?;
            let mut gradient_path = vec![LeafMember::Slot(selected.gradient_slot)];
            gradient_path.extend(path);
            let producer = trace_leaf(
                call.function,
                returned_at,
                &BTreeMap::new(),
                returned,
                &gradient_path,
            )?;
            if producer.definition.is_none() || !producer.path.is_empty() {
                return None;
            }
            let call_statement = statement(self.function, call.site)?;
            let destination =
                radix_mir::read_analysis::statement_destination_place(call_statement)?;
            let gradient = LeafValue {
                base: destination.base.clone(),
                path: gradient_path,
                definition: Some(call.site),
            };
            let (gradient_position, consumer_path) = self.unique_input(step, &gradient, leaf.ty)?;
            if self
                .calls
                .iter()
                .filter(|candidate| self.contains(candidate.site) && candidate.site != step_site)
                .any(|other| self.inputs(other, &gradient, leaf.ty).next().is_some())
            {
                return None;
            }
            let (at, value) = return_value(step.function)?;
            let reads = dependencies(
                step.function,
                at,
                value,
                &replacement.path,
                &BTreeMap::new(),
            );
            for (position, path) in [
                (param_position, &param_path),
                (gradient_position, &consumer_path),
            ] {
                let local = step.function.params.get(position as usize)?.local;
                if !reads.iter().any(|read| {
                    read.definition.is_none()
                        && read.base == MirPlaceBase::Local(local)
                        && read.path == fields(&path.0)
                }) {
                    return None;
                }
            }
            rows.push((
                TrainableParam {
                    step_function: step.function.id,
                    param_position,
                    update_output,
                    entry_local: self.range.state,
                    carried_path,
                    param_path,
                    update_path,
                    selected_by: Some(RecordSelection {
                        companion: source,
                        param: selected.param,
                        slot: selected.gradient_slot,
                    }),
                    companion_input: Some((
                        selected.position,
                        TrainingLeafPath(leaf.key.path.clone()),
                    )),
                },
                GradientLink {
                    step_function: step.function.id,
                    gradient_position,
                    companion: source,
                    gradient_slot: selected.gradient_slot,
                    producer_path: TrainingLeafPath(leaf.key.path.clone()),
                    consumer_path,
                },
            ));
        }
        (!rows.is_empty()).then_some(rows)
    }

    fn carried_path(&self, value: &LeafValue, ty: TypeId) -> Option<TrainingLeafPath> {
        if value.definition.is_some() || value.base != MirPlaceBase::Local(self.range.state) {
            return None;
        }
        let path = field_path(&value.path)?;
        let actual = field_type(self.types, self.state_ty, &path.0)?;
        (!path.0.is_empty() && self.types.equals(actual, ty)).then_some(path)
    }

    fn inputs<'b>(
        &'b self,
        call: &'b Call<'_>,
        origin: &'b LeafValue,
        ty: TypeId,
    ) -> impl Iterator<Item = (u32, TrainingLeafPath)> + 'b {
        call.function
            .params
            .iter()
            .zip(call.args)
            .enumerate()
            .flat_map(move |(position, (param, arg))| {
                tensor_paths(param.ty.semantic_id(), self.types, self.interner)
                    .into_iter()
                    .filter_map(move |(path, actual)| {
                        let position = u32::try_from(position).ok()?;
                        (self.types.equals(actual, ty)
                            && self.leaf(call.site, arg, &fields(&path.0)).as_ref() == Some(origin))
                        .then_some((position, path))
                    })
            })
    }

    fn unique_input(
        &self,
        call: &Call<'_>,
        origin: &LeafValue,
        ty: TypeId,
    ) -> Option<(u32, TrainingLeafPath)> {
        let mut inputs = self.inputs(call, origin, ty);
        let result = inputs.next()?;
        inputs.next().is_none().then_some(result)
    }

    fn traces(&self) -> Vec<DeviceCarriedTrace> {
        fn visit(
            ty: TypeId,
            types: &TypeTable,
            path: &mut Vec<radix_lexer::Symbol>,
            out: &mut Vec<TrainingLeafPath>,
        ) {
            if let Type::Record(record) = types.get(types.peel_access_marker(ty).1) {
                for (&label, &field) in record {
                    path.push(label);
                    visit(field, types, path, out);
                    path.pop();
                }
            } else if types.is_bounded_buffer(ty) && !path.is_empty() {
                out.push(TrainingLeafPath(path.clone()));
            }
        }
        let mut paths = Vec::new();
        visit(self.state_ty, self.types, &mut Vec::new(), &mut paths);
        paths.sort();
        paths
            .into_iter()
            .map(|path| DeviceCarriedTrace {
                state: self.range.state,
                path,
            })
            .collect()
    }

    fn sources(&self, trainable: &[TrainableParam]) -> Vec<StepSource> {
        self.calls
            .iter()
            .filter(|call| {
                trainable
                    .iter()
                    .any(|param| param.step_function == call.function.id)
            })
            .flat_map(|call| {
                call.args
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, operand)| {
                        let reads = dependencies(
                            self.function,
                            call.site,
                            operand,
                            &[],
                            &self.predecessors,
                        );
                        // A genuine source is derived from the current range counter, not just an
                        // unselected argument. Do not relabel a gradient or carried value as a source.
                        if !reads.iter().any(|value| {
                            value.definition.is_none()
                                && value.base == MirPlaceBase::Local(self.range.counter)
                        }) || reads.iter().any(|value| {
                            value.definition.is_none()
                                && value.base == MirPlaceBase::Local(self.range.state)
                        }) {
                            return None;
                        }
                        let MirOperand::Place(place) = operand else {
                            return None;
                        };
                        let entry_local = radix_mir::read_analysis::place_local_base(place)?;
                        Some(StepSource {
                            step_function: call.function.id,
                            source_position: u32::try_from(index).ok()?,
                            entry_local,
                        })
                    })
            })
            .collect()
    }
}

fn statement(function: &MirFunction, site: LeafSite) -> Option<&MirStatement> {
    function
        .blocks
        .iter()
        .find(|block| block.id == site.0)?
        .statements
        .get(site.1)
}

fn local_operand(local: MirLocalId) -> MirOperand {
    MirOperand::Place(MirPlace::local(local))
}

fn fields(path: &[radix_lexer::Symbol]) -> Vec<LeafMember> {
    path.iter().copied().map(LeafMember::Field).collect()
}

fn field_path(path: &[LeafMember]) -> Option<TrainingLeafPath> {
    path.iter()
        .map(|member| match member {
            LeafMember::Field(label) => Some(*label),
            LeafMember::Slot(_) => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(TrainingLeafPath)
}

fn field_type(types: &TypeTable, mut ty: TypeId, path: &[radix_lexer::Symbol]) -> Option<TypeId> {
    for field in path {
        let Type::Record(record) = types.get(types.peel_access_marker(ty).1) else {
            return None;
        };
        ty = *record.get(field)?;
    }
    Some(ty)
}

fn result_endpoint(
    function: &MirFunction,
    path: &[LeafMember],
    expected: TypeId,
    types: &TypeTable,
    interner: &Interner,
) -> Option<(u32, TrainingLeafPath)> {
    let ty = types.peel_access_marker(function.return_ty.semantic_id()).1;
    let (slot, ty, fields) = match types.get(ty) {
        Type::Tuple(elements) => {
            let (LeafMember::Slot(slot), rest) = path.split_first()? else {
                return None;
            };
            (*slot, *elements.get(*slot as usize)?, rest)
        }
        _ => (0, ty, path),
    };
    let path = field_path(fields)?;
    (tensor_paths(ty, types, interner)
        .iter()
        .any(|(candidate, ty)| candidate == &path && types.equals(*ty, expected)))
    .then_some((slot, path))
}

/// Collect dependency leaves through known data operations, not through opaque calls or
/// unrelated sibling fields. Statement operands are interpreted before the producer write.
fn dependencies(
    function: &MirFunction,
    site: LeafSite,
    value: &MirOperand,
    path: &[LeafMember],
    predecessors: &BTreeMap<MirBlockId, MirBlockId>,
) -> Vec<LeafValue> {
    let mut pending = vec![(site, value.clone(), path.to_vec())];
    let mut leaves = Vec::new();
    let mut expanded = BTreeSet::new();
    while let Some((site, mut operand, path)) = pending.pop() {
        if let MirOperand::Place(place) = &mut operand {
            // Tensor/list indexing reads both the container and the index. Preserve tuple
            // element selection for provenance; only peel indexing when it cannot be traced.
            if trace_leaf(
                function,
                site,
                predecessors,
                &MirOperand::Place(place.clone()),
                &path,
            )
            .is_none()
                && let Some(last) = place.projections.last()
                && let MirProjection::Index(index) | MirProjection::ProvenIndex(index) = last
            {
                pending.push((site, index.clone(), Vec::new()));
                place.projections.pop();
            }
        }
        let Some(origin) = trace_leaf(function, site, predecessors, &operand, &path) else {
            continue;
        };
        let Some(definition) = origin.definition else {
            leaves.push(origin);
            continue;
        };
        if !origin.path.is_empty() || !expanded.insert(definition) {
            continue;
        }
        let Some(stmt) = statement(function, definition) else {
            continue;
        };
        let operands: &[MirOperand] = match &stmt.kind {
            MirStatementKind::Assign { value, .. } => match &value.kind {
                MirValueKind::Unary { operand, .. } => std::slice::from_ref(operand),
                MirValueKind::Binary { lhs, rhs, .. } => {
                    pending.push((definition, lhs.clone(), Vec::new()));
                    std::slice::from_ref(rhs)
                }
                _ => &[],
            },
            MirStatementKind::RuntimeCall { call, .. } => &call.args,
            MirStatementKind::Construct { aggregate, .. } => {
                pending.extend(
                    aggregate
                        .fields
                        .operands()
                        .into_iter()
                        .cloned()
                        .map(|op| (definition, op, Vec::new())),
                );
                &[]
            }
            _ => &[],
        };
        pending.extend(
            operands
                .iter()
                .cloned()
                .map(|op| (definition, op, Vec::new())),
        );
    }
    leaves
}
