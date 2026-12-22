use crate::test_support::with_lowered_package_mir;
use radix::module::diagnostics::Diagnostic;
use radix::module::hir::DefId;
use radix::module::lexer::{Interner, Span};
use radix::module::semantic::TypeTable;
use radix_kir_lower::device_program::training_facts::record_carried_training;
use radix_kir_lower::kir_build::program::device_program_with_emissions;
use radix_kir_lower::kir_build::training::{
    StepSource, TrainingPlanFacts, scoped_training_plan_facts, training_plan_facts,
};
use radix_mir::device::{
    LosslessMirCompanionEntry, MirCompanionDerivativeKind, MirCompanionMap,
    MirCompanionSelectedInput, MirCompanionSelectedOutput,
};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirProgram, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive};

#[test]
fn refuses_device_resident_record_gradient_slot_by_name() {
    let mut interner = Interner::new();
    let w = interner.intern("w");
    let main_sym = interner.intern("main");

    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(element, shape);
    let record_ty = types.record([(w, tensor_ty)]);
    let int_ty = types.primitive(Primitive::Int);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: Some(DefId(1)),
            name: Some(main_sym),
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(radix_mir::MirOperand::Constant(
                        radix_mir::MirConstant::Int(0),
                    ))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(int_ty),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };

    let validated = ValidatedMir::new(program, MirValidationContext::new(&types))
        .expect("minimal MIR program should validate");

    let mut companions = MirCompanionMap::default();
    companions.insert(LosslessMirCompanionEntry {
        primal: DefId(10),
        companion: DefId(11),
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: vec![MirCompanionSelectedInput {
            param: DefId(12),
            position: 0,
            ty: record_ty,
            gradient_slot: 0,
            gradient_plan: None,
        }],
        selected_outputs: vec![MirCompanionSelectedOutput {
            position: 0,
            ty: element,
            upstream_gradient_ty: element,
        }],
        device_resident: true,
    });

    let mut entry = validated.program().functions[0].clone();
    entry.blocks[0].statements.push(radix_mir::MirStatement {
        span: Span::default(),
        kind: radix_mir::MirStatementKind::Call {
            destination: None,
            callee: radix_mir::MirCallee::definition(DefId(11)),
            args: Vec::new(),
        },
    });
    let selection = record_carried_training(&entry, &validated, &interner, &companions)
        .expect_err("device-resident record gradient slot must be refused");
    let diagnostics = [selection.diagnostic()];

    assert!(
        diagnostics.iter().any(|diag| {
            diag.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::TrainingRecordGradientSlotNotYet)
        }),
        "expected training_record_gradient_slot_not_yet, got {diagnostics:?}"
    );
    assert_eq!(
        crate::test_support::status_for_run_diagnostics(&diagnostics),
        crate::exit_status::DATA_ERROR,
        "E1750 device record-gradient capability refusal must exit 65, not generic 1"
    );
}

/// The per-step-sources training package: the V-01 step loop whose per-step
/// learning rates are the current elements of a lockstep source pair. The
/// loop body calls the backward companion and the tuple-return step, and
/// rebinds `w` from the step result, so the current element `sx` is a plain
/// step-call arg that is neither the selected parameter nor the linked
/// gradient. (A carried fold body is a pure expression form and refuses the
/// step call by name, so the loop shape is the admissible carrier of the
/// per-step sources the fold would feed.)
const CARRIED_SOURCES_PACKAGE: &str = r#"+++ toml
locale = "en"

+++ faber
@ radix { lane = "air" }
@ radix backward "loss_backward"
@ public
kernel loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> b) → f32 {
    let _ product ← x ⋅ w
    let _ shifted ← product + b
    return shifted.mean()
}


fn step<size K, size N>(tensor<f32, [K, N]> p, tensor<f32, [K, N]> g, f32 lr) → tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> {
    let tensor<f32, [K, N]> updated ← p - g * lr
    return tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> [updated, g]
}

main {
    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x ← values ↦ tensor<f32, [4, 4]>
    mut tensor<f32, [4, 4]> w ← values ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> b ← values ↦ tensor<f32, [4, 4]>
    let list<f32> scales ← [0.5, 1.0, 1.5]
    let list<f32> rates ← [1.0, 2.0, 4.0]

    # A carried fold cannot host the step call (SEM010.reducta_body_effect:
    # the fold body is a pure expression form), so the training loop is a
    # plain counted loop whose per-step sources are the current elements of
    # the two lockstep lists. The element locals play the fold's `from`
    # role: each step sees its own element.
    let f32 total ← reduce from scales with rates carry 0.0 as acc let sx with sy {
        return acc + sx * sy
    }
    let signed steps ← scales.length()
    for exclusive steps let s {
        let f32 sx ← scales[s]
        let f32 sy ← rates[s]
        let _ gradients ← loss_backward(x, w, b, null, 1.0)
        let [dx, dw, db] ← gradients
        let _ updated ← step(w, dw, sx)
        let [w_next, dw_next] ← updated
        w ← w_next
        print dx[[0, 0]] coalesce 0.0
        print db[[3, 3]] coalesce 0.0
    }
    print total
    print loss(x, w, b)
    print w[[0, 0]] coalesce 0.0
}
"#;

/// A scratch package directory holding `source` as `src/main.fab`.
fn carried_sources_package(tag: &str, source: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("training-sources-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("src")).expect("scratch dirs");
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"training-carried-sources\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [build]\ntarget = \"clif\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(root.join("src/main.fab"), source).expect("source");
    root
}

/// Recognize the step-source rows: the lockstep element `sx` at the
/// step's third position, beside the trainable parameter and its linked
/// gradient.
#[test]
fn step_sources_are_recognized_rows() {
    let package = carried_sources_package("facts", CARRIED_SOURCES_PACKAGE);
    let facts: TrainingPlanFacts = with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .unwrap_or_else(|diagnostics| panic!("training facts: {diagnostics:?}"))
                .expect("the carried-fold package is a training plan")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("package lowers: {diagnostics:?}"));

    assert_eq!(facts.trainable.len(), 1, "the parameter is trainable");
    assert_eq!(facts.gradients.len(), 1, "the gradient link is recognized");
    assert_eq!(
        facts.sources,
        vec![StepSource {
            // The exact row set: one source per admitted step arg that is
            // neither the selected parameter nor the linked gradient. The
            // second lockstep element `sy` never reaches the step call, so
            // it carries no row.
            step_function: facts.trainable[0].step_function,
            source_position: 2,
            entry_local: facts.sources[0].entry_local,
        }],
        "the fold element is the one per-step source"
    );
}

/// Source comparisons must not reject an otherwise recognized training plan.
#[test]
fn training_recognition_does_not_admit_source_loop_counts() {
    let source = CARRIED_SOURCES_PACKAGE
        .replace("let signed steps ← scales.length()", "let signed steps ← 3");
    let package = carried_sources_package("independent-count", &source);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let facts =
                training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                    .expect("source bounds must not refuse training")
                    .expect("training plan");
            assert_eq!(facts.trainable.len(), 1);
            let (program, _, _, _) = device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("source bounds must not refuse packaging")
            .expect("device program");
            program.validate().expect("device program validates");
        },
    )
    .expect("package lowers");
}

/// Both lockstep elements retain distinct identities when both reach the step.
#[test]
fn lockstep_elements_are_distinct_step_sources() {
    let source = CARRIED_SOURCES_PACKAGE
        .replace("f32 lr) → tuple", "f32 lr, f32 scale) → tuple")
        .replace("p - g * lr", "p - g * lr * scale")
        .replace("step(w, dw, sx)", "step(w, dw, sx, sy)");
    let package = carried_sources_package("lockstep-sources", &source);
    let facts = with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .expect("training analysis")
                .expect("training plan")
        },
    )
    .expect("package lowers");
    assert_eq!(facts.trainable.len(), 1);
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(facts.sources.len(), 2);
    assert_eq!(facts.sources[0].source_position, 2);
    assert_eq!(facts.sources[1].source_position, 3);
    assert_eq!(
        facts.sources[0].step_function,
        facts.trainable[0].step_function
    );
    assert_eq!(
        facts.sources[1].step_function,
        facts.trainable[0].step_function
    );
    assert_ne!(facts.sources[0].entry_local, facts.sources[1].entry_local);
}

/// Distinct calls to the same step retain their entry locals but share its input slot.
#[test]
fn distinct_call_sites_keep_their_source_rows() {
    use radix_kir_lower::device_program::{BufferLifetime, DeviceProgramBuildOptions};
    use std::collections::HashSet;

    let loop_start = CARRIED_SOURCES_PACKAGE
        .find("    for exclusive steps let s {")
        .unwrap();
    let loop_end = CARRIED_SOURCES_PACKAGE[loop_start..]
        .find("    print total")
        .unwrap()
        + loop_start;
    let first = &CARRIED_SOURCES_PACKAGE[loop_start..loop_end];
    let second = first
        .replace("let f32 sx ← scales[s]", "let f32 other ← rates[s]")
        .replace("step(w, dw, sx)", "step(w, dw, other)");
    let source = CARRIED_SOURCES_PACKAGE.replace(first, &format!("{first}{second}"));
    let package = carried_sources_package("two-calls", &source);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let facts =
                training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                    .expect("training analysis")
                    .expect("training plan");
            assert_eq!(facts.sources.len(), 2, "two distinct call-site rows");
            assert!(
                facts
                    .sources
                    .iter()
                    .all(|row| row.step_function == facts.trainable[0].step_function
                        && row.source_position == 2)
            );
            assert_ne!(facts.sources[0].entry_local, facts.sources[1].entry_local);
            let (program, _, _, _) = device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("device program")
            .expect("training image");
            program.validate().expect("image validates");
            let resources: Vec<_> = program
                .kernels
                .iter()
                .flat_map(|kernel| &kernel.resources)
                .collect();
            let sources: Vec<_> = resources.iter().filter(|r| r.buffer.name == "lr").collect();
            assert!(!sources.is_empty());
            assert!(
                sources
                    .iter()
                    .all(|r| r.buffer.lifetime == BufferLifetime::PerStep)
            );
            assert_eq!(
                sources
                    .iter()
                    .map(|r| r.buffer.id)
                    .collect::<HashSet<_>>()
                    .len(),
                1
            );
            let params: Vec<_> = resources.iter().filter(|r| r.buffer.name == "w").collect();
            assert!(!params.is_empty());
            assert!(
                params
                    .iter()
                    .all(|r| r.buffer.lifetime == BufferLifetime::PerProgram)
            );
        },
    )
    .expect("package lowers");
}

/// A backward-selected input is still a source when the step does not rebind it.
#[test]
fn companion_selected_non_parameter_is_a_step_source() {
    let source = CARRIED_SOURCES_PACKAGE
        .replace(
            "f32 lr) → tuple",
            "f32 lr, tensor<f32, [K, N]> example) → tuple",
        )
        .replace("p - g * lr", "p - g * lr + example")
        .replace("step(w, dw, sx)", "step(w, dw, sx, x)");
    let package = carried_sources_package("selected-source", &source);
    let facts = with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .expect("training analysis")
                .expect("training plan")
        },
    )
    .expect("package lowers");
    assert_eq!(facts.trainable.len(), 1);
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(
        facts
            .sources
            .iter()
            .map(|source| source.source_position)
            .collect::<Vec<_>>(),
        vec![2, 3]
    );
}

/// The built device image keeps the parameter resident and gives the fold's
/// source buffers per-step lifetime.
#[test]
fn step_source_buffers_are_step_scoped_in_the_device_image() {
    use radix_kir_lower::device_program::DeviceProgramBuildOptions;

    let package = carried_sources_package("image", CARRIED_SOURCES_PACKAGE);
    let (source_lifetimes, param_lifetimes): (Vec<_>, Vec<_>) = with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let (program, _semantics, step_ids, _emissions) = device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &DeviceProgramBuildOptions::default(),
                None,
            )
            .unwrap_or_else(|diagnostics| panic!("device program: {diagnostics:?}"))
            .expect("the training image builds");
            program.validate().expect("the image validates");
            // The third slot carries the recognized step functions: nonempty
            // for a recognized training plan and the step's own MIR identity.
            let facts =
                training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                    .expect("training analysis")
                    .expect("training plan");
            assert!(
                !step_ids.is_empty(),
                "a recognized plan selects its step functions"
            );
            assert_eq!(
                step_ids,
                vec![facts.trainable[0].step_function],
                "the recognized step function ID is the trainable param's step"
            );
            let sources: Vec<_> = program
                .kernels
                .iter()
                .flat_map(|kernel| kernel.resources.iter())
                .filter(|resource| resource.buffer.name == "lr")
                .map(|resource| resource.buffer.lifetime)
                .collect();
            let params: Vec<_> = program
                .kernels
                .iter()
                .flat_map(|kernel| kernel.resources.iter())
                .filter(|resource| resource.buffer.name == "w")
                .map(|resource| resource.buffer.lifetime)
                .collect();
            (sources, params)
        },
    )
    .unwrap_or_else(|diagnostics| panic!("package lowers: {diagnostics:?}"));

    assert!(
        !source_lifetimes.is_empty(),
        "the step's source input has a buffer"
    );
    assert!(
        source_lifetimes
            .iter()
            .all(|lifetime| *lifetime == radix_kir_lower::device_program::BufferLifetime::PerStep),
        "every source slot is per-step, got {source_lifetimes:?}"
    );
    assert!(!param_lifetimes.is_empty(), "the parameter has a buffer");
    assert!(
        param_lifetimes.iter().all(
            |lifetime| *lifetime == radix_kir_lower::device_program::BufferLifetime::PerProgram
        ),
        "every parameter slot stays resident, got {param_lifetimes:?}"
    );
}

#[cfg(all(feature = "run", feature = "device-runtime"))]
#[test]
fn training_image_identity_claims_exclude_compute_and_inferred_entries() {
    let package = carried_sources_package("claims", CARRIED_SOURCES_PACKAGE);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let facts =
                training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                    .expect("training analysis")
                    .expect("training plan");
            let (program, _, _, _) = device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("device program")
            .expect("training image");
            let inferred: Vec<_> = lowered
                .device_function_metadata
                .iter()
                .filter_map(|(id, row)| {
                    (row.origin == radix_mir::MirFunctionOrigin::InferredKernelEntry)
                        .then_some((row.identity.parent, *id))
                })
                .collect();
            let ids: Vec<_> = program.kernels.iter().map(|unit| unit.function).collect();
            let step = facts.trainable[0].step_function;
            let claims = crate::session::identity_kernel_claims(
                lowered.validated.program(),
                ids.iter().copied(),
                &inferred,
            );
            assert_eq!(claims, vec![(step, step)]);
            // Repeated image units for the same function still need only one claim.
            assert_eq!(
                crate::session::identity_kernel_claims(
                    lowered.validated.program(),
                    ids.iter().copied().chain(std::iter::once(step)),
                    &inferred,
                ),
                vec![(step, step)]
            );
            // A function already used as an inferred variant must not be claimed
            // independently, even when its source is a different function.
            let mut variant_mapping = inferred.clone();
            let other = ids
                .iter()
                .copied()
                .find(|id| *id != step)
                .expect("companion unit");
            variant_mapping.push((other, step));
            assert!(
                crate::session::identity_kernel_claims(
                    lowered.validated.program(),
                    ids.iter().copied(),
                    &variant_mapping,
                )
                .is_empty()
            );
            // Existing source mappings must not be replaced by identity rows.
            let mut mapped = inferred;
            mapped.push((step, step));
            assert!(
                crate::session::identity_kernel_claims(lowered.validated.program(), ids, &mapped,)
                    .is_empty()
            );
        },
    )
    .expect("package lowers");
}

#[test]
fn repeated_companion_calls_trace_consumed_gradient() {
    let source = CARRIED_SOURCES_PACKAGE.replace(
        "        let _ updated ← step(w, dw, sx)",
        "        let _ other ← loss_backward(x, w, b, null, 1.0)\n        let [dx2, dw2, db2] ← other\n        print dw2[[0, 0]] coalesce 0.0\n        let _ updated ← step(w, dw, sx)",
    );
    let package = carried_sources_package("repeated-companion", &source);
    let facts = with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .unwrap_or_else(|diagnostics| panic!("training facts: {diagnostics:?}"))
                .expect("training plan")
        },
    )
    .unwrap_or_else(|diagnostics| panic!("package lowers: {diagnostics:?}"));
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(facts.gradients[0].gradient_position, 1);
    assert_eq!(facts.sources.len(), 1);
    assert_eq!(facts.sources[0].source_position, 2);
}

#[test]
fn ambiguous_gradient_consumers_refuse_device_program() {
    let source = CARRIED_SOURCES_PACKAGE.replace(
        "        let _ updated ← step(w, dw, sx)",
        "        let _ unused ← step(w, dw, sx)\n        let _ updated ← step(w, dw, sx)",
    );
    let package = carried_sources_package("ambiguous-consumers", &source);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let diagnostics = device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                &lowered.device_function_metadata,
                &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .expect_err("ambiguous gradient consumers must not become sources");
            assert_eq!(
                diagnostics[0].diagnostic_id,
                Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
            );
        },
    )
    .expect("package lowers");
}

/// One entry holding both a carried record fold and a plain tensor training loop.
/// Each fragment is a proven training shape on its own; together they select two
/// distinct identities in the same entry function.
const MIXED_TRAINING_PACKAGE: &str = r#"+++ toml
locale = "en"

+++ faber
@ radix { lane = "air" }
@ radix backward "loss_backward"
kernel loss(record<a: tf32[2], b: tf32[2]> weights) → f32 {
    return weights.a.sum() + weights.b.sum()
}

@ radix { lane = "air" }
@ radix backward "tensor_loss_backward"
@ public
kernel tensor_loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> c) → f32 {
    let _ product ← x ⋅ w
    let _ shifted ← product + c
    return shifted.mean()
}


fn step(record<a: tf32[2], b: tf32[2]> weights, f32 rate, record<x: tf32[2], y: tf32[2]> gradients) → record<left: tf32[2], right: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.x * rate
    let tf32[2] b ← weights.b - gradients.y * rate
    return { left = a, right = b }
}

fn tensor_step<size K, size N>(tensor<f32, [K, N]> p, tensor<f32, [K, N]> g, f32 lr) → tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> {
    let tensor<f32, [K, N]> updated ← p - g * lr
    return tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> [updated, g]
}

main {
    let tf32[2] a ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[2] b ← [3.0, 4.0] ↦ tensor<f32, [2]>
    let record<a: tf32[2], b: tf32[2]> weights ← { a = a, b = b }
    let record<weights: record<a: tf32[2], b: tf32[2]>, history: list<signed, [1 … 4]>> initial ← { weights = weights, history = [0] }
    let _ result ← reduce exclusive 3 carry initial as state let i {
        let _ backward ← loss_backward(state.weights, null, 1.0)
        let _ gradients ← backward[0]
        let f32 rate ← i ↦ f32
        let _ next ← step(state.weights, rate, { x = gradients.a, y = gradients.b })
        return { weights = { a = next.left, b = next.right }, history = [i] }
    }

    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x ← values ↦ tensor<f32, [4, 4]>
    mut tensor<f32, [4, 4]> w ← values ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> c ← values ↦ tensor<f32, [4, 4]>
    let list<f32> scales ← [0.5, 1.0, 1.5]
    let list<f32> rates ← [1.0, 2.0, 4.0]
    let f32 total ← reduce from scales with rates carry 0.0 as acc let sx with sy {
        return acc + sx * sy
    }
    let signed steps ← scales.length()
    for exclusive steps let s {
        let f32 sx ← scales[s]
        let f32 sy ← rates[s]
        let _ gradients ← tensor_loss_backward(x, w, c, null, 1.0)
        let [dx, dw, dc] ← gradients
        let _ updated ← tensor_step(w, dw, sx)
        let [w_next, dw_next] ← updated
        w ← w_next
        print dx[[0, 0]]
        print dc[[3, 3]]
    }
    print total
    print tensor_loss(x, w, c)
}
"#;

/// A record fold and a tensor loop in one entry are two training identities. Admitting
/// only the record would select a repeating program without the tensor's parameter and
/// gradient links, so the mixed entry is refused by name rather than half-admitted.
#[test]
fn record_fold_and_tensor_loop_in_one_entry_are_refused() {
    let package = carried_sources_package("mixed-record-tensor", MIXED_TRAINING_PACKAGE);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let diagnostics =
                training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                    .expect_err("a mixed entry must not be admitted on the record alone");
            assert_eq!(
                diagnostics[0].diagnostic_id,
                Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
            );
            assert_eq!(
                radix::module::diagnostics::parse_arg_value(&diagnostics[0].args, "issue"),
                Some("mixed_record_tensor_training".to_string())
            );
        },
    )
    .expect("package lowers");
}

#[path = "training_provenance_test.rs"]
mod provenance_test;

#[test]
fn scoped_training_facts_follow_reached_non_main_entry() {
    let source = CARRIED_SOURCES_PACKAGE.replace("main {", "fn training_entry() → void {");
    let source = format!("{source}\nmain {{}}\n");
    let package = carried_sources_package("scoped-entry", &source);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let entry = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|n| lowered.interner.resolve(n) == "training_entry")
                })
                .unwrap()
                .id;
            let scoped = |ids: &std::collections::HashSet<_>| {
                scoped_training_plan_facts(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    Some(ids),
                )
            };
            assert!(scoped(&std::collections::HashSet::new()).unwrap().is_none());
            assert!(
                scoped(&std::collections::HashSet::from([entry]))
                    .unwrap()
                    .is_some()
            );
        },
    )
    .expect("package lowers");
}

#[test]
fn scoped_training_keeps_refusal_in_reached_entry() {
    let source = CARRIED_SOURCES_PACKAGE
        .replace(
            "        let _ updated ← step(w, dw, sx)",
            "        let _ unused ← step(w, dw, sx)\n        let _ updated ← step(w, dw, sx)",
        )
        .replace("main {", "fn training_entry() → void {");
    let package = carried_sources_package("scoped-refusal", &format!("{source}\nmain {{}}\n"));
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            let entry = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name
                        .is_some_and(|n| lowered.interner.resolve(n) == "training_entry")
                })
                .unwrap()
                .id;
            let scoped = |ids: &std::collections::HashSet<_>| {
                scoped_training_plan_facts(
                    &lowered.validated,
                    &lowered.interner,
                    &lowered.companions,
                    Some(ids),
                )
            };
            assert!(scoped(&std::collections::HashSet::new()).unwrap().is_none());
            assert!(scoped(&std::collections::HashSet::from([entry])).is_err());
        },
    )
    .expect("package lowers");
}
