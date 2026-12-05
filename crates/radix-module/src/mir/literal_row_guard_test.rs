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
