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
use radix_kir_lower::device_program::training_facts::training_lifetime;
use radix_kir_lower::device_program::{
    CycleCallSite, DependencyCycleWitness, DeviceProgramBuildOptions, with_resident_carried_facts,
};
use radix_kir_lower::device_program::{DeviceProgram, LaunchId};
use radix_kir_lower::device_semantics::DeviceSemantics;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::{
    MirFunction, MirFunctionId, MirIntrinsic, MirKernelShaderStage, MirStatementKind, ValidatedMir,
};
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
            Some(DeviceEffectBoundaryKind::Channel)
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
    // Compute bodies may supply launches; extracted carried steps can supply a
    // declaration even without any launchable body. The constructor checks admission.
    let has_device_body = mir_program
        .functions
        .iter()
        .any(|function| function.shader_stage == Some(MirKernelShaderStage::Compute));
    if !has_device_body
        && !validated
            .validation()
            .carried_ranges
            .iter()
            .any(|range| range.step.is_some())
    {
        return Ok(None);
    }
    // The recognized step functions, in program order: the third result slot
    // and the constructor's additional selections.
    let training_facts = training
        .as_ref()
        .map(|facts| {
            facts
                .device_facts(mir_program)
                .map_err(|(function, position)| {
                    vec![super::device_diag(
                        "training endpoint",
                        format!("unresolved step parameter {function:?} at position {position}"),
                    )]
                })
        })
        .transpose()?;
    let recognized_step_ids = training_facts
        .as_ref()
        .map(|facts| facts.device_function_ids.clone())
        .unwrap_or_default();
    let training_facts =
        with_resident_carried_facts(validated, training_facts).map_err(constructor_diag)?;
    let lifetime = training_lifetime(training_facts.as_ref());

    // Record companions are selected by actual calls, not merely by the presence of
    // their annotations. An uncalled record ABI must not obstruct unrelated training.
    let mut called_companions = radix_mir::device::MirCompanionMap::default();
    let types = validated.validation().types.as_table();
    for relation in companions.iter() {
        let record = relation.selected_inputs.iter().any(|input| {
            matches!(
                types.get(types.peel_access_marker(input.ty).1),
                radix_types::Type::Record(_),
            )
        });
        if !relation.device_resident
            || !record
            || training_facts.as_ref().is_some_and(|facts| {
                facts
                    .record_selections
                    .iter()
                    .any(|row| row.companion == relation.companion)
            })
        {
            called_companions.insert(relation.clone());
        }
    }
    let (program, semantics, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            validated,
            interner,
            &called_companions,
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
        radix_kir_lower::device_program::DeviceProgramBuildError::UnresolvedRecordSelection {
            selection,
        } => {
            vec![selection.diagnostic()]
        }
        radix_kir_lower::device_program::DeviceProgramBuildError::UnresolvedResidentStep {
            function,
            issue,
        } => vec![
            super::device_diag(issue, format!("carried step {}", function.0))
                .with_arg("issue", issue),
        ],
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
