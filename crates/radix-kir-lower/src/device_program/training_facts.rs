//! MIR identities shared by package training recognition and construction.

use super::{DeviceCarriedTrace, TrainingLeafPath};
use radix_mir::{MirFunctionId, MirLocalId};
use radix_types::DefId;

#[path = "training_record.rs"]
mod record;
pub use record::record_carried_training;

/// Admit the record and whole-tensor identities recognized in one entry function.
///
/// The two routes read the same lowered package independently. An entry carrying both
/// trains distinct selected locals, and admitting one route alone would select a repeating
/// program that silently drops the other's parameter and gradient links, so the mixed entry
/// is refused by name. A refusal from either route is returned unchanged.
pub fn admit_training(
    record: Result<Option<TrainingPlanFacts>, radix_diagnostics::Diagnostic>,
    tensor: Result<Option<TrainingPlanFacts>, Vec<radix_diagnostics::Diagnostic>>,
) -> Result<Option<TrainingPlanFacts>, Vec<radix_diagnostics::Diagnostic>> {
    let record = record.map_err(|selection| vec![selection])?;
    let Some(record) = record else {
        return tensor;
    };
    match tensor {
        Ok(None) => Ok(Some(record)),
        Ok(Some(_)) => Err(vec![
            radix_diagnostics::Diagnostic::from_id_bridged_with_message(
                radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid,
                "device program training identity: record and tensor training identities share one entry function; train them in separate entry functions",
            )
            .with_arg("issue", "mixed_record_tensor_training"),
        ]),
        Err(diagnostics) => Err(diagnostics),
    }
}

/// Original companion selection, used to refuse incomplete endpoints by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordSelection {
    pub companion: DefId,
    pub param: DefId,
    pub slot: u32,
}

impl RecordSelection {
    pub fn diagnostic(self) -> radix_diagnostics::Diagnostic {
        let selection = self;
        radix_diagnostics::Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::TrainingRecordGradientSlotNotYet,
        format!(
            "device program record gradient slot {}: companion DefId({}) selects primal parameter DefId({}) without a complete, unambiguous device leaf mapping",
            selection.slot, selection.companion.0, selection.param.0,
        ),
    )
    .with_arg("companion", selection.companion.0.to_string())
    .with_arg("parameter", selection.param.0.to_string())
    .with_arg("slot", selection.slot.to_string())
    }
}

/// Identity connecting a pre-update entry local to a step input and updated tuple output.
///
/// Recognition requires the entry local both to be selected by a device-resident backward
/// companion and to be rebound from a step result while also being passed into a step call.
/// Names and equal shapes do not establish this identity. `program` translates these positions
/// into persistent input/output aliases for the device-program constructor; this row itself
/// neither allocates storage nor proves arbitrary control-flow data dependence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainableParam {
    /// The training-step MIR function that updates this parameter.
    pub step_function: MirFunctionId,
    /// Zero-based position in the step signature, preserving the original call-argument index.
    /// Nonlocal arguments are ignored for identity matching, not removed from positional indexing.
    /// Conversion overflow uses `u32::MAX`.
    pub param_position: u32,
    /// Zero-based result-tuple slot carrying the updated parameter. The constructor uses this
    /// position to alias an output to persistent input storage; this row does not create the alias.
    pub update_output: u32,
    /// Pre-update local in the entry function, not a package-wide definition or source identity.
    pub entry_local: MirLocalId,
    pub carried_path: TrainingLeafPath,
    pub param_path: TrainingLeafPath,
    pub update_path: TrainingLeafPath,
    pub selected_by: Option<RecordSelection>,
    /// The companion parameter leaf reading this incoming state, when selected as a record.
    pub companion_input: Option<(u32, TrainingLeafPath)>,
}

/// Recognized training identities and gradient edges.
///
/// Produced from one validated package and its companion map. A successful row set has at least
/// one trainable identity and passes the limited step-write check. It does not prove
/// that every gradient edge was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingPlanFacts {
    /// Nonempty identities sorted by step-function ID and parameter position; exact adjacent
    /// duplicates are removed. All entry locals belong to the selected entry function.
    pub trainable: Vec<TrainableParam>,
    /// The gradient-flow links: which companion result-tuple slot carries
    /// each trainable param's gradient and which `train_step` input position
    /// consumes it (the backward-to-step data flow). Sorted by step function and input position;
    /// may be empty or incomplete when the restricted tuple/local trace finds no connection.
    pub gradients: Vec<GradientLink>,
    /// Per-step source inputs: plain step-call args that are neither trainable parameters,
    /// gradient consumers, nor locals rebound from a step result. Sorted by step function and
    /// argument position, adjacent duplicates removed. May be empty: a pure-parameter loop
    /// stays legal.
    pub sources: Vec<StepSource>,
    pub range: Option<radix_mir::validate::MirCarriedRange>,
    pub traces: Vec<DeviceCarriedTrace>,
    pub record_selections: Vec<RecordSelection>,
}

/// One per-step source input of the training step: a plain entry local the entry loop
/// re-supplies to its step call each iteration (each carried fold element).
///
/// Recognition is deliberately conservative: any unselected, non-gradient, non-rebound
/// plain-local step arg is a source, so a loop-invariant local is re-uploaded per step.
/// Invariance pruning is later optimization, not part of this recognition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepSource {
    /// Package-local step function consuming the source.
    pub step_function: MirFunctionId,
    /// Zero-based position in the step call's original argument list; nonlocal operands retain
    /// their positions. Overflow is `u32::MAX`.
    pub source_position: u32,
    /// Entry local holding the current source element, not a package-wide definition.
    pub entry_local: MirLocalId,
}

/// Recognized data-flow edge from a backward companion's gradient tuple slot to a step input.
///
/// The slot comes from companion selected-input metadata; the consumer is found by matching the
/// entry local holding that tuple extraction. IDs belong to the same package as the training
/// facts. The device constructor uses these rows to connect buffers rather than guessing by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradientLink {
    /// The training-step MIR function consuming the gradient.
    pub step_function: MirFunctionId,
    /// Zero-based position in the step call's original argument list; nonlocal operands retain
    /// their positions. Overflow is `u32::MAX`.
    pub gradient_position: u32,
    /// Package-local definition identity of the companion producing the gradient.
    pub companion: DefId,
    /// Zero-based companion result-tuple slot carrying this gradient, copied from selected-input
    /// metadata rather than inferred from the gradient's name or shape.
    pub gradient_slot: u32,
    pub producer_path: TrainingLeafPath,
    pub consumer_path: TrainingLeafPath,
}

/// Ordinary training or extracted carried-step facts select a repeating device program.
pub fn training_lifetime(
    facts: Option<&super::DeviceTrainingFacts>,
) -> super::DeviceProgramLifetime {
    if facts.is_some() {
        super::DeviceProgramLifetime::RepeatingStep
    } else {
        super::DeviceProgramLifetime::SingleRun
    }
}

impl TrainingPlanFacts {
    /// Translate authored positions using the original signatures, before decomposition.
    pub fn device_facts(
        &self,
        program: &radix_mir::MirProgram,
    ) -> Result<super::DeviceTrainingFacts, (MirFunctionId, u32)> {
        let formal = |id, position: u32| {
            program
                .functions
                .iter()
                .find(|function| function.id == id)
                .and_then(|f| f.params.get(position as usize))
                .map(|param| param.local)
                .ok_or((id, position))
        };
        let persistent_buffers = self
            .trainable
            .iter()
            .map(|row| {
                Ok((
                    row.step_function,
                    formal(row.step_function, row.param_position)?,
                    row.param_path.clone(),
                ))
            })
            .collect::<Result<_, _>>()?;
        Ok(super::DeviceTrainingFacts {
            device_function_ids: program
                .functions
                .iter()
                .filter(|function| {
                    self.trainable
                        .iter()
                        .any(|row| row.step_function == function.id)
                })
                .map(|function| function.id)
                .collect(),
            persistent_buffers,
            trainable: self
                .trainable
                .iter()
                .map(|row| super::DeviceTrainableParam {
                    step_function: row.step_function,
                    param_position: row.param_position,
                    update_output: row.update_output,
                    param_path: row.param_path.clone(),
                    update_path: row.update_path.clone(),
                    selected_by: row.selected_by,
                    companion_input: row.companion_input.clone(),
                })
                .collect(),
            gradients: self
                .gradients
                .iter()
                .map(|row| super::DeviceGradientLink {
                    step_function: row.step_function,
                    gradient_position: row.gradient_position,
                    companion: row.companion,
                    gradient_slot: row.gradient_slot,
                    producer_path: row.producer_path.clone(),
                    consumer_path: row.consumer_path.clone(),
                })
                .collect(),
            sources: self
                .sources
                .iter()
                .map(|row| {
                    Ok(super::DeviceStepSource {
                        step_function: row.step_function,
                        source_position: row.source_position,
                        source_local: formal(row.step_function, row.source_position)?,
                    })
                })
                .collect::<Result<_, _>>()?,
            range: self.range.clone(),
            resident_bounds: Vec::new(),
            traces: self.traces.clone(),
            record_selections: self.record_selections.clone(),
        })
    }
}

#[cfg(test)]
#[path = "training_facts_test.rs"]
mod test;
