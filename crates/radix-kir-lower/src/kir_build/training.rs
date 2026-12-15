//! Recognize persistent training parameters and gradient edges in lowered package MIR.
//!
//! `program.rs` supplies validated MIR with its matching interner and backward-companion metadata.
//! This module relates companion-selected primal locals to tuple-return step calls that rebind
//! those same entry-function locals and verifies a limited read-before-update pattern.
//! `program.rs` translates the resulting facts into the shared device-program constructor's
//! training carrier; buffer allocation, alias materialization,
//! device legality, and wire serialization are owned elsewhere.
//!
//! Function/definition IDs are package-local, locals and temps are function-local, and tuple
//! slots/parameter positions are zero-based. Recognition assumes the conventional lowered
//! tuple/copy shapes and local-valued call arguments. Tuple origins are joined over reachable
//! control flow; other identity checks do not prove general control-flow equivalence.
//!
//! If no training identity is recognized, analysis returns `Ok(None)`. A recognized identity
//! whose update cannot be checked returns device descriptor diagnostics and prevents construction.
//! Missing gradient links are omitted; ambiguous links are refused.
//! All analysis is read-only and in memory: no device launch, files, processes, printing, or exit.

// Explicit sibling imports keep this analysis independent of wildcard imports from its parent.
use super::device_diag;
use super::training_provenance::{FlowTrace, Origin, Origins, tuple_flow};
use crate::device_program::TrainingLeafPath;
use crate::device_program::training_facts::record_carried_training;
pub use crate::device_program::training_facts::{
    GradientLink, RecordSelection, StepSource, TrainableParam, TrainingPlanFacts, admit_training,
};
use radix_diagnostics::Diagnostic;
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_mir::names::MirNames;
use radix_mir::{
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirKernelShaderStage, MirLocalId,
    MirOperand, MirPlace, MirPlaceBase, MirProgram, MirStatementKind, MirTempId, MirTerminatorKind,
    MirValueKind, ValidatedMir,
};
use radix_types::Type;

use std::collections::{BTreeMap, BTreeSet};

/// Find the package entry according to `MirNames`, or return `None` if none is selected.
///
/// The interner and validation type table must match the program. Entry naming/selection belongs
/// to `MirNames`; this analysis does not independently choose a function by a training-step name.
fn entry_function<'a>(
    validated: &'a ValidatedMir<'_>,
    interner: &'a Interner,
) -> Option<&'a MirFunction> {
    MirNames::new(
        validated.program(),
        validated.validation().types.as_table(),
        interner,
    )
    .entry_function()
}

/// Return the local base of a `Place` operand, ignoring any projections.
///
/// Temps, constants, and other operand forms return `None`. Callers that require a whole local
/// must establish that shape separately; this helper alone does not prove an unprojected read.
fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    let MirOperand::Place(place) = operand else {
        return None;
    };
    let MirPlaceBase::Local(local) = place.base else {
        return None;
    };
    Some(local)
}

/// Match an entire local for identity and ABI-slot tracing. A projected leaf is not its base.
fn whole_operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    let MirOperand::Place(place) = operand else {
        return None;
    };
    if !place.projections.is_empty() {
        return None;
    }
    operand_local(operand)
}

/// Entry-function locals associated with selected primals and extracted companion gradients.
///
/// Gradient provenance retains the producing call destination so repeated invocations of the
/// same companion cannot exchange their extracted results.
struct CompanionCalls {
    /// Definition IDs of called companions selecting inputs, including untraceable arguments.
    /// Only these companions reach record-slot refusal.
    selected_calls: BTreeSet<u32>,
    /// Selected-input locals: the entry-loop local passed at a selected
    /// primal parameter position.
    selected_locals: BTreeSet<MirLocalId>,
    /// Selected local → producing companion, gradient slot and call destination.
    selected_gradient_slots: BTreeMap<MirLocalId, Vec<(u32, u32, MirTempId)>>,
}

/// Recover a package definition identity from a definition callee or resolvable function ID.
///
/// Accepts direct function callees and constant-function value callees by looking up their source
/// in `program`. Dynamic values, closures, missing functions, and functions without a source yield
/// `None`. The returned `DefId` belongs to this package, not a source-independent global namespace.
fn callee_definition_source(callee: &MirCallee, program: &MirProgram) -> Option<DefId> {
    match callee {
        MirCallee::Definition { source, .. } => Some(*source),
        MirCallee::Function(id)
        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => program
            .functions
            .iter()
            .find(|function| function.id == *id)
            .and_then(|function| function.source),
        MirCallee::Closure(_) | MirCallee::Value(_) => None,
    }
}

/// Collect selected primal locals and call destinations for device-resident companions.
///
/// Only statement calls are scanned, not `TryCall` terminators. Selection uses definition IDs
/// from the companion map; a missing/unrecognized argument is skipped. Result extraction needs
/// a plain temp destination. Missing pieces do not emit diagnostics.
fn companion_calls(
    entry: &MirFunction,
    program: &MirProgram,
    companions: &radix_mir::device::MirCompanionMap,
    reachable: &BTreeMap<radix_mir::MirBlockId, FlowTrace>,
    validated: &ValidatedMir<'_>,
) -> CompanionCalls {
    let mut selected_calls = BTreeSet::new();
    let mut selected_locals: BTreeSet<MirLocalId> = BTreeSet::new();
    let mut selected_gradient_slots: BTreeMap<MirLocalId, Vec<(u32, u32, MirTempId)>> =
        BTreeMap::new();
    for block in &entry.blocks {
        if !reachable.contains_key(&block.id) {
            continue;
        }
        for statement in &block.statements {
            let MirStatementKind::Call {
                destination,
                callee,
                args,
            } = &statement.kind
            else {
                continue;
            };
            let Some(source) = callee_definition_source(callee, program) else {
                continue;
            };
            let Some(companion) = companions
                .iter()
                .find(|candidate| candidate.device_resident && candidate.companion == source)
            else {
                continue;
            };
            if !companion.selected_inputs.is_empty() {
                selected_calls.insert(source.0);
            }
            for selected_input in &companion.selected_inputs {
                // Record selections are handled by the leaf-aware recognizer, not the
                // whole-tensor route. Treating their root as a tensor duplicates identity.
                let types = validated.validation().types.as_table();
                if matches!(
                    types.get(types.peel_access_marker(selected_input.ty).1),
                    Type::Record(_)
                ) {
                    continue;
                }
                if let Some(arg) = args.get(selected_input.position as usize)
                    && let Some(local) = whole_operand_local(arg)
                {
                    selected_locals.insert(local);
                    if let Some(destination) = destination
                        && destination.projections.is_empty()
                        && let MirPlaceBase::Temp(temp) = destination.base
                    {
                        selected_gradient_slots.entry(local).or_default().push((
                            source.0,
                            selected_input.gradient_slot,
                            temp,
                        ));
                    }
                }
            }
        }
    }
    CompanionCalls {
        selected_calls,
        selected_locals,
        selected_gradient_slots,
    }
}

/// Whether the declared semantic return type is a nonempty tuple in this validation context.
///
/// This admits a step-call candidate; it does not prove that its returned aggregate is traceable.
fn is_tuple_return(function: &MirFunction, validated: &ValidatedMir<'_>) -> bool {
    matches!(
        validated.validation().types.get(function.return_ty.semantic_id()),
        Type::Tuple(elements) if !elements.is_empty()
    )
}

/// One recognized entry-function call to a package-local tuple-return step candidate.
/// Arguments retain only local bases; they are not a complete positional record for mixed operands.
struct StepCall {
    /// Package-local step function selected by source definition identity.
    function: MirFunctionId,
    /// Plain entry-function temp receiving the tuple result.
    destination: MirTempId,
    /// Local-valued operands paired with their original argument positions. Nonlocal operands are
    /// omitted without shifting the positions of later locals.
    args: Vec<(usize, MirLocalId)>,
    provenance: BTreeMap<usize, Origins>,
}

/// Recognize training identities and admit their updates for device-program construction.
///
/// `validated`, `interner`, and `companions` must belong to the same lowered package. An identity
/// is an entry local both selected by a device-resident companion and passed into a non-kernel,
/// non-companion, package-local tuple-return call whose result is rebound into that local. No
/// function spelling identifies an optimizer; recognition uses definition IDs and tuple flow.
///
/// Only statement calls and conventional tuple/local assignment forms participate. Positional
/// tracing preserves original argument indices while matching only local-valued arguments, and
/// returned tuple fields must be local-valued. Gradient extraction is call-destination-sensitive,
/// and may-joins reject ambiguous reaching tuple origins.
/// `Ok(None)` means no entry, selected companion locals, or trainable intersection was recognized;
/// it is not a proof that no training behavior exists. Unrecognized step calls are skipped.
///
/// `Ok(Some(_))` establishes the
/// limited step-write check only; missing gradient links are omitted, while ambiguous links
/// prevent construction.
///
/// # Errors
/// Returns device descriptor diagnostics if a recognized identity's function/parameter/update
/// slot is missing or untraceable, its first recognized update does not read the pre-update local
/// directly or through one temp producer, or if its gradient edge is ambiguous. An entry
/// holding both an admitted record selection and a tensor identity is refused by name rather
/// than admitting either alone.
/// Unsupported calls that never become identities do not themselves cause an error.
pub fn training_plan_facts(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &radix_mir::device::MirCompanionMap,
) -> Result<Option<TrainingPlanFacts>, Vec<Diagnostic>> {
    scoped_training_plan_facts(validated, interner, companions, None)
}

/// Recognize training identities across either the entry function or a set of reached functions.
///
/// # Errors
/// Returns device descriptor diagnostics if multiple reached entries contain training identities
/// or if any recognized identity fails admission checks.
pub fn scoped_training_plan_facts(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &radix_mir::device::MirCompanionMap,
    reached: Option<&std::collections::HashSet<MirFunctionId>>,
) -> Result<Option<TrainingPlanFacts>, Vec<Diagnostic>> {
    let program = validated.program();
    if !companions
        .iter()
        .any(|companion| companion.device_resident && !companion.selected_inputs.is_empty())
    {
        return Ok(None);
    }
    let entries: Vec<&MirFunction> = match reached {
        Some(ids) => program
            .functions
            .iter()
            .filter(|function| ids.contains(&function.id) && function.shader_stage.is_none())
            .collect(),
        None => entry_function(validated, interner).into_iter().collect(),
    };
    let mut result = None;
    for entry in entries {
        let record = record_carried_training(entry, validated, interner, companions);
        // Both recognizers must agree: accepting one would drop identities found by the other.
        let facts = admit_training(
            record.map_err(RecordSelection::diagnostic),
            tuple_training(entry, program, companions, validated),
        )?;
        if let Some(facts) = facts {
            if result.is_some() {
                return Err(vec![device_diag(
                    "training identity",
                    "multiple reached entries contain training identities; build separate images"
                        .to_owned(),
                )]);
            }
            result = Some(facts);
        }
    }
    Ok(result)
}

/// Recognize whole-tensor training identities bound for a `RepeatingStep` device program.
///
/// # Errors
/// Returns device descriptor diagnostics for an identity whose tuple provenance, call
/// destination, or gradient edge is ambiguous, or whose update does not read its parameter.
fn tuple_training(
    entry: &MirFunction,
    program: &MirProgram,
    companions: &radix_mir::device::MirCompanionMap,
    validated: &ValidatedMir<'_>,
) -> Result<Option<TrainingPlanFacts>, Vec<Diagnostic>> {
    // Companion selection supplies gradient-to-primal identity. Equal names or shapes would
    // conflate distinct parameters, so only these selected locals can become persistent inputs.
    let flow = tuple_flow(entry);
    let companion_calls = companion_calls(entry, program, companions, &flow, validated);
    if companion_calls.selected_calls.is_empty() {
        return Ok(None);
    }

    if companion_calls.selected_locals.is_empty() {
        return Ok(None);
    }

    // Tuple-return host functions are only candidates. The result-to-input rebind below is
    // what distinguishes an update from an unrelated helper with the same return shape.
    let (step_calls, step_call_dests) =
        entry_step_calls(entry, program, companions, validated, &flow);

    // The loop's re-bindings: which result-tuple index re-binds which
    // entry-loop local (the def-use chain through the extraction temp).
    // key: (step function, tuple index) → entry local.
    let step_arg_locals: BTreeSet<MirLocalId> = step_calls
        .iter()
        .flat_map(|call| call.args.iter().map(|(_, local)| *local))
        .collect();
    let mut tuple_candidates: BTreeMap<(MirFunctionId, u32), BTreeSet<MirLocalId>> =
        BTreeMap::new();
    for block in &entry.blocks {
        let Some(mut trace) = flow.get(&block.id).cloned() else {
            continue;
        };
        for statement in &block.statements {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && let MirPlaceBase::Local(local) = place.base
                && place.projections.is_empty()
                && let MirValueKind::Operand(operand) = &value.kind
            {
                let origins = trace.operand(operand);
                for origin in &origins {
                    if let Origin::Element(temp, index) = origin
                        && let Some(step_function) = step_call_dests.get(temp)
                    {
                        if origins.len() != 1 && !step_arg_locals.contains(&local) {
                            continue;
                        }
                        if origins.len() != 1 {
                            return Err(vec![device_diag(
                                "training identity",
                                "ambiguous tuple provenance at update".to_string(),
                            )]);
                        }
                        tuple_candidates
                            .entry((*step_function, *index))
                            .or_default()
                            .insert(local);
                    }
                }
            }
            trace.statement(statement);
        }
    }
    // A trainable parameter is the pre-update entry local: it is rebound from the step result
    // and passed into a step call. Without the call-input intersection, fresh extraction
    // intermediates would also look like persistent parameters merely because they copy a result.
    let mut tuple_to_entry = BTreeMap::new();
    for (slot, locals) in tuple_candidates {
        let matches: Vec<_> = locals.intersection(&step_arg_locals).copied().collect();
        if matches.len() > 1 {
            return Err(vec![device_diag(
                "training identity",
                "ambiguous tuple update locals".to_string(),
            )]);
        }
        if let Some(local) = matches.first() {
            tuple_to_entry.insert(slot, *local);
        }
    }

    // Intersect selection with the rebind: neither a backward input alone nor a tuple update
    // alone is enough to establish the persistent parameter identity needed by the constructor.
    let mut trainable: Vec<TrainableParam> = Vec::new();
    for call in &step_calls {
        for (position, entry_local) in &call.args {
            if !companion_calls.selected_locals.contains(entry_local) {
                continue;
            }
            let Some(update_output) = tuple_to_entry
                .iter()
                .find(|((function, _), local)| {
                    *function == call.function && **local == *entry_local
                })
                .map(|((_, index), _)| *index)
            else {
                continue;
            };
            trainable.push(TrainableParam {
                step_function: call.function,
                param_position: u32::try_from(*position).unwrap_or(u32::MAX),
                update_output,
                entry_local: *entry_local,
                carried_path: TrainingLeafPath::default(),
                param_path: TrainingLeafPath::default(),
                update_path: TrainingLeafPath::default(),
                selected_by: None,
                companion_input: None,
            });
        }
    }
    if trainable.is_empty() {
        return Ok(None);
    }
    trainable.sort_by_key(|param| (param.step_function.0, param.param_position));
    trainable.dedup();

    // Temp IDs can be overwritten. A reused call destination is not a call identity.
    let mut writes = BTreeMap::<MirTempId, usize>::new();
    for block in &entry.blocks {
        if !flow.contains_key(&block.id) {
            continue;
        }
        for statement in &block.statements {
            let place = match &statement.kind {
                MirStatementKind::Assign { place, .. } => Some(place),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                MirStatementKind::Construct { destination, .. } => Some(destination),
            };
            if let Some(place) = place
                && let MirPlaceBase::Temp(temp) = place.base
            {
                *writes.entry(temp).or_default() += 1;
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            for place in destination.iter().chain(std::iter::once(error_place)) {
                if let MirPlaceBase::Temp(temp) = place.base {
                    *writes.entry(temp).or_default() += 1;
                }
            }
        }
    }
    if trainable.iter().any(|param| {
        companion_calls
            .selected_gradient_slots
            .get(&param.entry_local)
            .into_iter()
            .flatten()
            .any(|(_, _, temp)| writes.get(temp).copied().unwrap_or(0) != 1)
    }) || step_calls
        .iter()
        .filter(|call| {
            trainable
                .iter()
                .any(|param| param.step_function == call.function)
        })
        .any(|call| writes.get(&call.destination).copied().unwrap_or(0) != 1)
    {
        return Err(vec![device_diag(
            "training identity",
            "reused tuple call destination".to_string(),
        )]);
    }

    // Gradient-flow links: for each trainable param, the companion
    // result-tuple slot carrying its gradient (the selected input's
    // `gradient_slot`), and the train_step input position consuming the
    // extracted gradient local. The backward → train_step edge is explicit
    // only through this graph connection — never a name/shape coincidence.
    let gradients = gradient_links(&trainable, &companion_calls, &step_calls)?;

    // Per-step source rows: plain-local step-call args that are neither trainable parameters
    // (recognized by selection and rebinding), gradient consumers, nor locals rebound from a step result
    // (loop-carried state). Every remaining local arg is re-supplied each step, so it is a
    // source even when a host analysis could prove it loop-invariant. A step function whose
    // args are all parameters keeps no rows; that is not a refusal.
    let gradient_positions: BTreeSet<(MirFunctionId, u32)> = gradients
        .iter()
        .map(|link| (link.step_function, link.gradient_position))
        .collect();
    let mut sources: Vec<StepSource> = Vec::new();
    for call in &step_calls {
        for (position, entry_local) in &call.args {
            if trainable.iter().any(|param| {
                param.step_function == call.function
                    && param.param_position == u32::try_from(*position).unwrap_or(u32::MAX)
            }) || tuple_to_entry.values().any(|local| local == entry_local)
            {
                continue;
            }
            let position = u32::try_from(*position).unwrap_or(u32::MAX);
            if gradient_positions.contains(&(call.function, position)) {
                continue;
            }
            sources.push(StepSource {
                step_function: call.function,
                source_position: position,
                entry_local: *entry_local,
            });
        }
    }
    sources.sort_by_key(|source| (source.step_function.0, source.source_position));
    sources.dedup();

    // Rebinding alone could replace a parameter with an unrelated value. Require the limited
    // pre-update read pattern before advertising an input/output alias to the constructor.
    verify_step_writes(&trainable, program)?;

    Ok(Some(TrainingPlanFacts {
        trainable,
        gradients,
        sources,
        range: None,
        traces: Vec::new(),
        record_selections: Vec::new(),
    }))
}

/// Collect package-local, non-compute, non-companion calls with nonempty tuple returns.
/// Only statement calls with plain temp destinations participate. Unsupported/external callees,
/// missing definitions, and untraceable destinations are skipped, not rejected. Argument locals
/// are matched with their original positions; nonlocal operands are omitted from identity matching
/// without shifting later positions. Projected operands are not whole-local identities.
/// Returns calls in traversal order and a destination-temp-to-function map (later entries win).
fn entry_step_calls(
    entry: &MirFunction,
    program: &MirProgram,
    companions: &radix_mir::device::MirCompanionMap,
    validated: &ValidatedMir<'_>,
    flow: &BTreeMap<radix_mir::MirBlockId, FlowTrace>,
) -> (Vec<StepCall>, BTreeMap<MirTempId, MirFunctionId>) {
    let mut step_calls: Vec<StepCall> = Vec::new();
    for block in &entry.blocks {
        let Some(mut trace) = flow.get(&block.id).cloned() else {
            continue;
        };
        for statement in &block.statements {
            let provenance = match &statement.kind {
                MirStatementKind::Call { args, .. } => args
                    .iter()
                    .enumerate()
                    .filter_map(|(position, operand)| {
                        whole_operand_local(operand)?;
                        Some((position, trace.operand(operand)))
                    })
                    .collect(),
                _ => BTreeMap::new(),
            };
            trace.statement(statement);
            let MirStatementKind::Call {
                destination,
                callee,
                args,
            } = &statement.kind
            else {
                continue;
            };
            let Some(source) = callee_definition_source(callee, program) else {
                continue;
            };
            let Some(step_function) = program
                .functions
                .iter()
                .find(|function| function.source == Some(source))
            else {
                continue;
            };
            if step_function.shader_stage == Some(MirKernelShaderStage::Compute) {
                continue;
            }
            if companions
                .iter()
                .any(|companion| companion.companion == source)
            {
                continue;
            }
            if !is_tuple_return(step_function, validated) {
                continue;
            }
            let Some(destination) = destination else {
                continue;
            };
            let MirPlaceBase::Temp(temp) = destination.base else {
                continue;
            };
            if !destination.projections.is_empty() {
                continue;
            }
            step_calls.push(StepCall {
                function: step_function.id,
                destination: temp,
                provenance,
                args: args
                    .iter()
                    .enumerate()
                    .filter_map(|(position, operand)| {
                        whole_operand_local(operand).map(|local| (position, local))
                    })
                    .collect(),
            });
        }
    }
    let step_call_dests: BTreeMap<MirTempId, MirFunctionId> = step_calls
        .iter()
        .map(|call| (call.destination, call.function))
        .collect();
    (step_calls, step_call_dests)
}

/// Reject a recognized update unless its returned local reads the parameter it claims to update.
///
/// The step function, parameter position, and tuple slot must resolve in this program. Tuple
/// returns use `tuple_return_locals`' restricted first-block aggregate form; dependency uses
/// `statement_defining_reads`' direct/one-temp test, not transitive data flow or arithmetic checks.
/// Returns the first failure as a device descriptor diagnostic batch. Empty input succeeds.
fn verify_step_writes(
    trainable: &[TrainableParam],
    program: &MirProgram,
) -> Result<(), Vec<Diagnostic>> {
    for param in trainable {
        let step_function = program
            .functions
            .iter()
            .find(|function| function.id == param.step_function)
            .ok_or_else(|| {
                vec![device_diag(
                    "training step",
                    format!(
                        "train_step function DefId({}) is missing from the lowered MIR",
                        param.step_function.0
                    ),
                )]
            })?;
        let param_local = step_function
            .params
            .get(param.param_position as usize)
            .map(|param| param.local)
            .ok_or_else(|| {
                vec![device_diag(
                    "training step",
                    format!(
                        "train_step DefId({}) has no parameter at position {}",
                        param.step_function.0, param.param_position
                    ),
                )]
            })?;
        let update_local = tuple_return_locals(step_function)
            .and_then(|locals| locals.get(param.update_output as usize).copied())
            .ok_or_else(|| {
                vec![device_diag(
                    "training step",
                    format!(
                        "train_step DefId({}) result tuple has no element at slot {}",
                        param.step_function.0, param.update_output
                    ),
                )]
            })?;
        if !statement_defining_reads(step_function, update_local, param_local) {
            return Err(vec![device_diag(
                "param identity",
                format!(
                    "train_step DefId({}) writes update local l{} at tuple slot {} without reading the parameter local l{} it claims to update; in-place param identity requires the write path to read the pre-update parameter (param' = param − lr·grad)",
                    param.step_function.0, update_local.0, param.update_output, param_local.0
                ),
            )]);
        }
    }
    Ok(())
}

/// Join selected-primal metadata, companion tuple extractions, and step-call argument locals.
///
/// Missing selected-slot or extraction rows are skipped. A link is emitted only when the
/// producing call and its extracted gradient identify one unambiguous step input. Arguments
/// retain their original call positions while nonlocal operands are ignored for matching. Rows are sorted by function/input position and exact adjacent duplicates
/// removed. Missing links are omitted, but multiple producer/consumer call pairs are refused
/// before source classification.
fn gradient_links(
    trainable: &[TrainableParam],
    companion_calls: &CompanionCalls,
    step_calls: &[StepCall],
) -> Result<Vec<GradientLink>, Vec<Diagnostic>> {
    let mut gradients: Vec<GradientLink> = Vec::new();
    for param in trainable {
        let Some(producers) = companion_calls
            .selected_gradient_slots
            .get(&param.entry_local)
        else {
            continue;
        };
        let mut matches = BTreeSet::new();
        for &(companion, gradient_slot, temp) in producers {
            for call in step_calls
                .iter()
                .filter(|call| call.function == param.step_function)
            {
                for (position, _) in &call.args {
                    let Some(origins) = call.provenance.get(position) else {
                        continue;
                    };
                    if origins.contains(&Origin::Element(temp, gradient_slot)) {
                        if origins.len() != 1 {
                            return Err(vec![
                                device_diag(
                                    "gradient identity",
                                    "ambiguous gradient provenance at step call".to_string(),
                                )
                                .with_arg("issue", "ambiguous_gradient_provenance"),
                            ]);
                        }
                        matches.insert((
                            temp,
                            call.destination,
                            *position,
                            companion,
                            gradient_slot,
                        ));
                    }
                }
            }
        }
        if matches.len() > 1 {
            return Err(vec![device_diag(
                "gradient identity",
                format!(
                    "ambiguous gradient producer or consumer for entry local l{} in step DefId({})",
                    param.entry_local.0, param.step_function.0
                ),
            )]);
        }
        if let Some((temp, destination, position, companion, gradient_slot)) =
            matches.into_iter().next()
        {
            if step_calls
                .iter()
                .filter(|call| {
                    call.function == param.step_function && call.destination != destination
                })
                .any(|call| {
                    call.args
                        .iter()
                        .any(|(arg_position, _)| *arg_position == position)
                        && call.provenance.get(&position)
                            != Some(&[Origin::Element(temp, gradient_slot)].into())
                })
            {
                return Err(vec![
                    device_diag(
                        "gradient identity",
                        "inconsistent gradient at step calls".to_string(),
                    )
                    .with_arg("issue", "inconsistent_gradient_calls"),
                ]);
            }
            gradients.push(GradientLink {
                step_function: param.step_function,
                gradient_position: u32::try_from(position).unwrap_or(u32::MAX),
                companion: DefId(companion),
                gradient_slot,
                producer_path: TrainingLeafPath::default(),
                consumer_path: TrainingLeafPath::default(),
            });
        }
    }
    gradients.sort_by_key(|link| (link.step_function.0, link.gradient_position));
    gradients.dedup();
    Ok(gradients)
}

/// Recover local bases from the first block's directly returned aggregate, in operand order.
///
/// Requires that block to end in `Return(Some(_))` of a temp or unprojected place, and scans for
/// the first `Construct` with that exact destination. Other blocks, copy chains, and tuple type
/// checks are outside this helper. Every field must be an unprojected local: rejecting the entire
/// aggregate preserves ABI positions when an unsupported field precedes a recognized one.
///
/// `None` means no first block, unsupported return/construction, or no retained local fields.
/// A successful vector is nonempty and its local IDs belong only to `function`. No diagnostic
/// is emitted; callers decide whether an untraceable return invalidates an identity.
fn tuple_return_locals(function: &MirFunction) -> Option<Vec<MirLocalId>> {
    let block = function.blocks.first()?;
    let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return None;
    };
    // The returned value: a plain temp or a plain local place.
    let returned = match operand {
        MirOperand::Temp(temp) => MirPlace::temp(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
        _ => return None,
    };
    for statement in &block.statements {
        let MirStatementKind::Construct {
            destination,
            aggregate,
        } = &statement.kind
        else {
            continue;
        };
        if destination != &returned {
            continue;
        }
        let locals: Vec<MirLocalId> = aggregate
            .fields
            .operands()
            .iter()
            .map(|operand| whole_operand_local(operand))
            .collect::<Option<Vec<_>>>()?;
        if locals.is_empty() {
            return None;
        }
        return Some(locals);
    }
    None
}

/// Test the first recognized whole-local write to `destination_local` for a read of `source`.
///
/// A direct supported operand read succeeds. Otherwise a plain temp copy may name a producer
/// anywhere in the function whose supported operands read `source`; only one temp hop is followed.
/// Traversal order chooses the destination definition, with no dominance, reachability, or
/// reaching-definition proof. Later destination writes are not considered once one is found.
/// No matching write, unsupported read form, or a longer dependency chain returns `false`.
fn statement_defining_reads(
    function: &MirFunction,
    destination_local: MirLocalId,
    source: MirLocalId,
) -> bool {
    for block in &function.blocks {
        for statement in &block.statements {
            let writes = match &statement.kind {
                MirStatementKind::Assign { place, .. }
                | MirStatementKind::Construct {
                    destination: place, ..
                } => {
                    matches!(
                        place.base,
                        MirPlaceBase::Local(local) if local == destination_local
                    ) && place.projections.is_empty()
                }
                MirStatementKind::RuntimeCall { destination, .. }
                | MirStatementKind::Call { destination, .. } => {
                    destination.as_ref().is_some_and(|place| {
                        matches!(
                            place.base,
                            MirPlaceBase::Local(local) if local == destination_local
                        ) && place.projections.is_empty()
                    })
                }
            };
            if !writes {
                continue;
            }
            if statement_reads_local(statement, source) {
                return true;
            }
            // Recognized lowered updates may copy an arithmetic temp into the returned local.
            // This bounded producer search accepts that form without claiming transitive
            // dependence or dominance across blocks.
            if let Some(temp) = statement_value_temp(statement)
                && function
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                    .any(|producer| {
                        statement_dest_temp(producer) == Some(temp)
                            && statement_reads_local(producer, source)
                    })
            {
                return true;
            }
            return false;
        }
    }
    false
}

/// Return the temp copied by an operand assignment, directly or as an unprojected temp place.
///
/// Computed values, projected reads, calls, and aggregate constructions return `None`; this bounds
/// the step-write check to one plain temp hop rather than a general dependency search.
fn statement_value_temp(statement: &radix_mir::MirStatement) -> Option<MirTempId> {
    let MirStatementKind::Assign { value, .. } = &statement.kind else {
        return None;
    };
    match &value.kind {
        MirValueKind::Operand(MirOperand::Temp(temp)) => Some(*temp),
        MirValueKind::Operand(MirOperand::Place(place)) => match place.base {
            MirPlaceBase::Temp(temp) if place.projections.is_empty() => Some(temp),
            _ => None,
        },
        _ => None,
    }
}

/// Return a statement's unprojected temp destination across assignment, construction, and calls.
///
/// A missing call destination, local destination, or projected temp yields `None`. The temp ID is
/// function-local; callers must compare it only against statements from that same function.
fn statement_dest_temp(statement: &radix_mir::MirStatement) -> Option<MirTempId> {
    let destination = match &statement.kind {
        MirStatementKind::Assign { place, .. }
        | MirStatementKind::Construct {
            destination: place, ..
        } => Some(place),
        MirStatementKind::RuntimeCall { destination, .. }
        | MirStatementKind::Call { destination, .. } => destination.as_ref(),
    };
    destination.and_then(|place| match place.base {
        MirPlaceBase::Temp(temp) if place.projections.is_empty() => Some(temp),
        _ => None,
    })
}

/// Recognize local-base reads in operand/unary/binary assignments, call args, or aggregate fields.
///
/// Other value kinds are not traversed. Uses `operand_local`, so a projected local operand counts
/// as a read of its base, but index operands within projections are not searched. This is the
/// bounded read predicate for update identity, not an exhaustive MIR operand visitor.
fn statement_reads_local(statement: &radix_mir::MirStatement, local: MirLocalId) -> bool {
    match &statement.kind {
        MirStatementKind::Assign { value, .. } => match &value.kind {
            MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
                operand_local(operand) == Some(local)
            }
            MirValueKind::Binary { lhs, rhs, .. } => {
                operand_local(lhs) == Some(local) || operand_local(rhs) == Some(local)
            }
            _ => false,
        },
        MirStatementKind::RuntimeCall { call, .. } => call
            .args
            .iter()
            .any(|operand| operand_local(operand) == Some(local)),
        MirStatementKind::Call { args, .. } => args
            .iter()
            .any(|operand| operand_local(operand) == Some(local)),
        MirStatementKind::Construct { aggregate, .. } => aggregate
            .fields
            .operands()
            .iter()
            .any(|operand| operand_local(operand) == Some(local)),
    }
}

#[cfg(test)]
#[path = "training_test.rs"]
mod training_test;
