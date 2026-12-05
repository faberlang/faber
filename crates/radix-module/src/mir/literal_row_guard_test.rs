//! The MIR form a literal top-of-kernel guard before a row operation lowers to.
//!
//! `radix_kir_lower::recipes::prelaunch_guard_prefix_len` admits a device guard
//! only when the host prelaunch companion asserts the same literal
//! unconditionally. This pins the two statements it reads from a real source
//! kernel: the device body's leading literal assert and the companion's copy of
//! the same constant.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use radix_mir::{MirConstant, MirIntrinsic, MirOperand, MirStatementKind};

fn analyze(source: &str) -> AnalyzedModule {
    crate::driver::analyze_source(
        &Session::new(Config::default().with_target(Target::MirClif)),
        "literal-row-guard.fab",
        source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

fn source(guard: &str) -> String {
    format!(
        r#"
@ kernel
@ public
fn guarded<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o) → void {{
    {guard}
    o ⇇ x.rms_norm(axis 1, 0.00001, g)
}}

main {{
    mut tensor<f32, [2, 4]> x ← tf32[2, 4] {{}}
    mut tensor<f32, [4]> g ← tf32[4] {{}}
    mut tensor<f32, [2, 4]> o ← tf32[2, 4] {{}}
    guarded(x, g, mut o)
    print o[[0, 0]]
}}
"#
    )
}

/// The literal constant an unconditional assert of a bare constant carries.
fn literal_assert(statement: &radix_mir::MirStatement) -> Option<bool> {
    let MirStatementKind::RuntimeCall { destination: None, call } = &statement.kind else {
        return None;
    };
    if !matches!(call.intrinsic, MirIntrinsic::Assert) {
        return None;
    }
    match call.args.as_slice() {
        [MirOperand::Constant(MirConstant::Bool(value))] => Some(*value),
        _ => None,
    }
}

/// The guarded kernel and its prelaunch companion, from the lowered program.
fn guarded_and_companion(guard: &str) -> (radix_mir::MirFunction, radix_mir::MirFunction) {
    let unit = analyze(&source(guard));
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let program = lowered.validated.program();
    let kernel = program
        .functions
        .iter()
        .find(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
        .expect("the guarded kernel is a device function");
    let companion_id = lowered
        .device_function_metadata
        .get(&kernel.id)
        .and_then(|metadata| metadata.prelaunch)
        .expect("the guarded kernel has a prelaunch companion");
    let companion = program
        .functions
        .iter()
        .find(|function| function.id == companion_id)
        .expect("the prelaunch companion is in the program");
    (kernel.clone(), companion.clone())
}

/// `assert true` lowers to a literal assert in both the device body and the
/// host companion, which is the pair the row recipe admits.
#[test]
fn a_literal_guard_lowers_to_the_same_constant_on_both_sides() {
    let (kernel, companion) = guarded_and_companion("assert true");
    assert_eq!(
        literal_assert(&kernel.blocks[0].statements[0]),
        Some(true),
        "the device body keeps the literal guard: {:#?}",
        kernel.blocks[0].statements[0].kind
    );
    let [host] = companion.blocks.as_slice() else {
        panic!("the prelaunch companion has one block");
    };
    assert_eq!(literal_assert(&host.statements[0]), Some(true));
}

/// The neighbouring case: a guard over the row shape lowers to a computed
/// predicate, so neither side carries a literal assert the companion repeats.
#[test]
fn a_shape_dependent_guard_does_not_lower_to_a_literal_assert() {
    let (kernel, companion) = guarded_and_companion("assert C ≽ 1");
    assert_eq!(literal_assert(&kernel.blocks[0].statements[0]), None);
    assert!(
        !companion.blocks[0]
            .statements
            .iter()
            .any(|statement| literal_assert(statement).is_some()),
        "a shape-dependent guard is not a literal check"
    );
}

/// Both row recipes a literal guard can precede keep their plan and their
/// prelaunch-admitted operands once the guard stops staging the row's epsilon
/// constant into an earlier group.
#[test]
fn a_literal_guard_before_each_row_recipe_keeps_its_plan_and_operands() {
    let source = r#"
@ kernel
@ public
fn rms<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o) → void {
    assert true
    o ⇇ x.rms_norm(axis 1, 0.00001, g)
}

@ kernel
@ public
fn layer<size R, size C>(tensor<f32, [R, C]> x, tensor<f32, [C]> g, mut tensor<f32, [R, C]> o) → void {
    assert true
    o ⇇ x.layer_norm(axis 1, 0.00001, g)
}

main {
    mut tensor<f32, [2, 4]> x ← tf32[2, 4] {}
    mut tensor<f32, [4]> g ← tf32[4] {}
    mut tensor<f32, [2, 4]> o ← tf32[2, 4] {}
    rms(x, g, mut o)
    layer(x, g, mut o)
    print o[[0, 0]]
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let options =
        radix_kir_lower::device_program::DeviceProgramBuildOptions { split_recipes: true, ..Default::default() };
    let (program, semantics, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &options,
        None,
    )
    .expect("the guarded row kernels build");
    program
        .validate_with_semantics(&semantics)
        .expect("the built program validates");
    assert_eq!(program.kernels.len(), 2, "one kernel per row recipe");
    for (kernel, emission) in program.kernels.iter().zip(&emissions) {
        assert!(
            matches!(
                kernel.plan,
                radix_kir_lower::CollectionKernelPlan::RmsNormalization(_)
                    | radix_kir_lower::CollectionKernelPlan::LayerNormalization(_)
            ),
            "{} keeps its row plan: {:?}",
            kernel.entry,
            kernel.plan
        );
        assert_eq!(
            literal_assert(&emission.function.blocks[0].statements[0]),
            Some(true),
            "{} keeps the device guard the host companion skips",
            kernel.entry
        );
        let prelaunch = lowered
            .device_function_metadata
            .get(&kernel.function)
            .and_then(|metadata| metadata.prelaunch)
            .and_then(|id| {
                lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| function.id == id)
            });
        assert!(
            matches!(
                radix_kir_lower::recipes::row_operands(emission, &kernel.plan),
                Err(radix_kir_lower::LowerError::NotYet { .. })
            ),
            "{} refuses the guard without the companion",
            kernel.entry
        );
        assert!(
            radix_kir_lower::recipes::row_operands_with_prelaunch(emission, &kernel.plan, prelaunch,).is_ok(),
            "{} admits the literal guard through its companion",
            kernel.entry
        );
    }
}

/// The neighbouring shape-dependent guard is still a computation, so it stages
/// before the row recipe and the unsupported body is refused rather than admitted.
#[test]
fn a_shape_dependent_guard_still_stages_before_the_row_recipe() {
    let unit = analyze(&source("assert C ≽ 1"));
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let kernel = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
        .expect("the guarded kernel is a device function");
    let error = radix_kir_lower::decompose_kernel_function_split(
        kernel,
        lowered.validated.validation(),
        radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
        false,
        true,
    )
    .expect_err("the shape-dependent guard keeps the row body unsupported");
    assert!(
        error
            .to_string()
            .contains("TensorRmsNorm has no kernel plan"),
        "{error}"
    );
}
