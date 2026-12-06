//! Translate package facts into shared device construction and product diagnostics.
//!
//! Translate training facts to the shared constructor, which owns shape folding,
//! launch order and validation. The product effect gate rejects hostile direct
//! runtime calls in launched kernel bodies before any result is returned.
//!
//! Construction is read-only and in memory. Dependency cycles keep structured
//! call-site spans; other construction failures become descriptor diagnostics.

// Import product policy explicitly; ABI, identity, and launch construction stay in shared MIR.
use super::training::training_plan_facts;
use radix::module::diagnostics::Diagnostic;
use radix::module::lexer::Interner;
use radix_kir_lower::device_program::{
    CycleCallSite, DependencyCycleWitness, DeviceGradientLink, DeviceProgramBuildOptions,
    DeviceStepSource, DeviceTrainableParam, DeviceTrainingFacts, TrainingLeafPath,
};
use radix_kir_lower::device_program::{DeviceProgram, DeviceProgramLifetime, LaunchId};
use radix_kir_lower::device_semantics::DeviceSemantics;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::{
    MirFunction, MirFunctionId, MirIntrinsic, MirKernelShaderStage, MirLocalId, MirStatementKind,
    ValidatedMir,
};
use std::collections::BTreeSet;
// The device-effect legality record is a radix-owned surface: the
// materializer populates and enforces it, never re-decides it.
use radix_kir_lower::device_semantics::{
    DeviceEffectBoundaryKind, DeviceEffectFact, DeviceLegalityFacts,
};

// ---------------------------------------------------------------------------
// Device-effect legality: the product-side gate that keeps host-only
// effects out of device functions.
// ---------------------------------------------------------------------------

/// Reject forbidden direct runtime-call effects in each launched kernel's MIR body.
///
/// `program` and `functions` must share function IDs; construction is expected to have made
/// every launch's kernel index and function lookup valid. Missing rows are skipped defensively,
/// not diagnosed here. Records the intrinsic classes recognized by `device_hostile_effect_kind`
/// and delegates their legality to `DeviceLegalityFacts::validate`. Unlaunched host functions
/// contribute no facts. The scan does not follow helper calls; transitive device-effect legality
/// is not verified here.
///
/// # Errors
/// Returns one `E_DEVICE_HOSTILE_EFFECT` diagnostic if the collected facts fail validation.
/// Does not mutate MIR, print diagnostics, or execute either host or device functions.
fn enforce_device_legality(
    program: &DeviceProgram,
    functions: &[MirFunction],
) -> Result<(), Vec<Diagnostic>> {
    // Only launched kernels are scanned: an effect no launch reaches cannot
    // reach a device. A launch whose kernel row or MIR function is missing
    // contributes no facts; the constructor guarantees both lookups, so the
    // guards are defensive.
    let launches: Vec<LaunchId> = program.launches.iter().map(|launch| launch.id).collect();
    let mut facts = DeviceLegalityFacts::default();
    for launch in &program.launches {
        let Some(kernel) = program.kernels.get(launch.kernel_index) else {
            continue;
        };
        let Some(function) = functions
            .iter()
            .find(|function| function.id == kernel.function)
        else {
            continue;
        };
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if let Some(kind) = device_hostile_effect_kind(&call.intrinsic) {
                    facts.device_effects.push(DeviceEffectFact {
                        launch: launch.id,
                        kind,
                    });
                }
            }
        }
    }
    facts.validate(&launches).map_err(|error| {
        vec![device_legality_diag(format!(
            "device function fails the device/AIR legality gate: {error}"
        ))]
    })
}

/// Classify the forbidden intrinsic subset recorded by this product gate.
///
/// `SermoOpen` represents `ad`; other Sermo operations, cancellation, and direct line/all-input
/// reads get their corresponding boundary kinds. `None` means the intrinsic is not recorded by
/// this match, not a proof that it has a device lowering. Other capability gates remain necessary.
fn device_hostile_effect_kind(intrinsic: &MirIntrinsic) -> Option<DeviceEffectBoundaryKind> {
    match intrinsic {
        MirIntrinsic::ChannelOpen => Some(DeviceEffectBoundaryKind::Ad),
        MirIntrinsic::ChannelSetOpener | MirIntrinsic::Channel(_) => {
            Some(DeviceEffectBoundaryKind::Sermo)
        }
        MirIntrinsic::Suspend => Some(DeviceEffectBoundaryKind::Cancellation),
        MirIntrinsic::ReadLine | MirIntrinsic::ReadAll => {
            Some(DeviceEffectBoundaryKind::UnresolvedHostEffect)
        }
        _ => None,
    }
}

/// Stable structured diagnostic for the device-effect legality gate: a
/// device function carrying a device-hostile effect (`ad`/Sermo/cancellation/
/// unresolved host effect) rejects with the named issue — never an ad-hoc
/// error.
fn device_legality_diag(message: impl Into<String>) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        radix::module::diagnostics::DiagnosticId::DeviceHostileEffect,
        format!("device program device legality: {}", message.into()),
    )
}

pub(crate) type BuiltDeviceProgram = (
    DeviceProgram,
    DeviceSemantics,
    Vec<MirFunctionId>,
    Vec<radix_kir_lower::KernelEmission>,
);

/// Construct a target-neutral device program with its semantic sidecar, recognized
/// training steps and emitted kernel bodies, in kernel order. `None` indicates no
/// compute-stage bodies; `Some` may still contain no admitted kernel entries.
/// The observer measures each source kernel's construction window.
pub(crate) fn device_program_with_emissions(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &radix_mir::device::MirCompanionMap,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
    observer: Option<&mut dyn FnMut(MirFunctionId, std::time::Duration)>,
) -> Result<Option<BuiltDeviceProgram>, Vec<Diagnostic>> {
    let training = training_plan_facts(validated, interner, companions)?;
    let mir_program = validated.program();
    // Cheap pre-check before the constructor: no function carries the
    // compute shader stage, so there is no device payload. The finer
    // admission questions (public `@ nucleum` entry vs. host-launched
    // synthetic closure) are the constructor's own scan.
    let has_device_body = mir_program
        .functions
        .iter()
        .any(|function| function.shader_stage == Some(MirKernelShaderStage::Compute));
    if !has_device_body {
        return Ok(None);
    }

    // The recognized step functions, in program order: the third result slot
    // and the constructor's additional selections.
    let recognized_step_ids: Vec<MirFunctionId> = training
        .as_ref()
        .map(|facts| {
            mir_program
                .functions
                .iter()
                .filter(|function| {
                    facts
                        .trainable
                        .iter()
                        .any(|param| param.step_function == function.id)
                })
                .map(|function| function.id)
                .collect()
        })
        .unwrap_or_default();
    let training_facts = training
        .as_ref()
        .map(|facts| -> Result<_, Vec<Diagnostic>> {
            let persistent_buffers: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)> = facts
                .trainable
                .iter()
                .filter_map(|param| {
                    let function = mir_program
                        .functions
                        .iter()
                        .find(|function| function.id == param.step_function)?;
                    function
                        .params
                        .get(param.param_position as usize)
                        .map(|signature| {
                            (
                                param.step_function,
                                signature.local,
                                TrainingLeafPath::default(),
                            )
                        })
                })
                .collect();
            Ok(DeviceTrainingFacts {
                device_function_ids: recognized_step_ids.clone(),
                persistent_buffers,
                // Leaf paths stay empty on the tuple route: the projection-aware
                // record-leaf recognizer that populates them is not admitted yet, so the
                // translator never invents a leaf the analysis did not establish.
                trainable: facts
                    .trainable
                    .iter()
                    .map(|param| DeviceTrainableParam {
                        step_function: param.step_function,
                        param_position: param.param_position,
                        update_output: param.update_output,
                        leaf_path: TrainingLeafPath::default(),
                    })
                    .collect(),
                gradients: facts
                    .gradients
                    .iter()
                    .map(|link| DeviceGradientLink {
                        step_function: link.step_function,
                        gradient_position: link.gradient_position,
                        companion: link.companion,
                        gradient_slot: link.gradient_slot,
                        leaf_path: TrainingLeafPath::default(),
                    })
                    .collect(),
                sources: facts
                    .sources
                    .iter()
                    .map(|source| {
                        let signature = mir_program
                            .functions
                            .iter()
                            .find(|function| function.id == source.step_function)
                            .and_then(|function| {
                                function.params.get(source.source_position as usize)
                            })
                            .ok_or_else(|| {
                                let message = format!(
                                    "device program: unresolved step source {:?} at position {}",
                                    source.step_function, source.source_position
                                );
                                vec![
                                    Diagnostic::from_id_bridged_with_message(
                                        radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid,
                                        message,
                                    ),
                                ]
                            })?;
                        Ok(DeviceStepSource {
                            step_function: source.step_function,
                            source_position: source.source_position,
                            source_local: signature.local,
                        })
                    })
                    .collect::<Result<Vec<_>, Vec<Diagnostic>>>()?,
            })
        })
        .transpose()?;
    let lifetime = if training_facts.is_some() {
        DeviceProgramLifetime::RepeatingStep
    } else {
        DeviceProgramLifetime::SingleRun
    };

    let (program, semantics, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            validated,
            interner,
            companions,
            training_facts.as_ref(),
            lifetime,
            device_function_metadata,
            options,
            observer,
        )
        .map_err(constructor_diag)?;
    enforce_device_legality(&program, &mir_program.functions)?;
    Ok(Some((program, semantics, recognized_step_ids, emissions)))
}

/// The constructor failure as a typed diagnostic: a dependency cycle keeps
/// its structured witness (the localized `device_dependency_cycle` issue
/// family), every other failure keeps the stable `E_DEVICE_DESCRIPTOR`
/// identity.
fn constructor_diag(
    error: radix_kir_lower::device_program::DeviceProgramBuildError,
) -> Vec<Diagnostic> {
    match error {
        radix_kir_lower::device_program::DeviceProgramBuildError::LaunchOrder { witness } => {
            vec![dependency_cycle_diag(&witness)]
        }
        radix_kir_lower::device_program::DeviceProgramBuildError::Decomposition {
            function,
            detail,
        } => {
            vec![
                super::device_diag(
                    "constructor",
                    format!("kernel {} decomposition failed: {detail}", function.0),
                )
                .with_arg("detail", detail),
            ]
        }
        other => vec![super::device_diag("constructor", other.to_string())],
    }
}

/// The source-language sentence of a device dependency cycle: the buffer and
/// the writing and reading kernel calls. Byte spans ride along as args only
/// for calls proven to sit in the package entry function (the MIR names no
/// file, so an imported span is never attached to the entry file); a route
/// that knows the entry file turns them into `file:line` args and the
/// primary location through `attach_dependency_cycle_locations`.
fn dependency_cycle_diag(witness: &DependencyCycleWitness) -> Diagnostic {
    let name = |call: &CycleCallSite| {
        call.function_name
            .clone()
            .unwrap_or_else(|| format!("kernel {}", call.function.0))
    };
    let (writer, reader) = (name(&witness.writer), name(&witness.reader));
    let message = match &witness.buffer {
        Some((_, buffer)) => format!(
            "these kernels depend on each other: `{writer}` writes `{buffer}` and `{reader}` reads it"
        ),
        None => format!(
            "these kernels depend on each other: `{writer}` writes and `{reader}` reads the same data"
        ),
    };
    let mut diagnostic = crate::package_diagnostic_error(message)
        .with_arg("issue", "device_dependency_cycle")
        .with_arg("writer", writer)
        .with_arg("reader", reader);
    if let Some((_, buffer)) = &witness.buffer {
        diagnostic = diagnostic.with_arg("buffer", buffer.clone());
    }
    let span_args = [
        (
            "writer_span_start",
            "writer_span_end",
            witness.writer.host_call,
        ),
        (
            "reader_span_start",
            "reader_span_end",
            witness.reader.host_call,
        ),
    ];
    for (start_name, end_name, host_call) in span_args {
        let Some(host_call) = host_call.filter(|call| call.in_entry_function) else {
            continue;
        };
        diagnostic = diagnostic
            .with_arg(start_name, host_call.span.start.to_string())
            .with_arg(end_name, host_call.span.end.to_string());
    }
    diagnostic
}
