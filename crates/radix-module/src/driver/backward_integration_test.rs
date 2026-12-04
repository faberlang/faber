//! Driver-level backward generation integration tests.
//! Verifies companions, retained primals, no-backward behavior, MIR growth, and unique function IDs.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, DeviceMode, analyze_source, lower_mir_with_context_for_target};
use crate::mir::{MirFunctionId, MirProgram};
use crate::test_support::test_session_la;

/// Names of every lowered MIR function, resolved through the lowering interner.
fn mir_function_names(program: &MirProgram, interner: &crate::lexer::Interner) -> Vec<String> {
    program
        .functions
        .iter()
        .filter_map(|function| {
            function
                .name
                .map(|symbol| interner.resolve(symbol).to_owned())
        })
        .collect()
}

/// Lower an AIR source through the driver and return each function's identity,
/// name, and statement count. This observes the validated MIR before emission.
fn lower_functions(source: &str) -> Vec<(MirFunctionId, String, usize)> {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "backward.fab", source, AnalyzeRequest::default())
        .expect("AIR source should analyze successfully");
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("AIR source should lower successfully: {}", error.message));
    let program = lowered.validated.program();
    let names = mir_function_names(program, &lowered.interner);
    let functions: Vec<_> = program
        .functions
        .iter()
        .filter_map(|function| {
            let name = function
                .name
                .map(|symbol| lowered.interner.resolve(symbol).to_owned())?;
            let statements = function
                .blocks
                .iter()
                .map(|block| block.statements.len())
                .sum();
            Some((function.id, name, statements))
        })
        .collect();
    assert_eq!(
        names,
        functions
            .iter()
            .map(|(_, name, _)| name.clone())
            .collect::<Vec<_>>(),
        "MIR function names must resolve through the lowering interner"
    );
    functions
}

fn names(functions: &[(MirFunctionId, String, usize)]) -> Vec<&str> {
    functions.iter().map(|(_, name, _)| name.as_str()).collect()
}

#[test]
fn air_lane_backward_handles_two_backward_functions() {
    let source = r#"
@ radix lane "air"
@ radix backward "loss_a_backward"
functio loss_a(tf32[5] x, tf32[5] y) → fractus {
    redde (x + y).mean()
}

@ radix lane "air"
@ radix backward "loss_b_backward"
functio loss_b(tf32[5] a, tf32[5] b) → fractus {
    redde (a ⊙ b).mean()
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    for name in ["loss_a_backward", "loss_b_backward", "loss_a", "loss_b"] {
        assert!(names.contains(&name), "expected MIR function {name:?}, got {names:?}");
    }
}

#[test]
fn air_lane_program_without_backward_is_noop() {
    let source = r#"
@ radix lane "air"
functio forward(tf32[5] x, tf32[5] y) → tf32[5] {
    redde x + y
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    assert!(names.contains(&"forward"), "the primal must remain in MIR: {names:?}");
    assert!(
        !names.contains(&"forward_backward"),
        "a source without @ radix backward must not add a companion: {names:?}"
    );
}

#[test]
fn air_lane_mixed_backward_and_non_backward() {
    let source = r#"
@ radix lane "air"
@ radix backward "diff_backward"
functio diff(tf32[5] x, tf32[5] y) → fractus {
    redde (x + y).mean()
}

@ radix lane "air"
functio plain(tf32[5] x) → tf32[5] {
    redde x
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    assert!(names.contains(&"diff_backward"), "annotated companion must exist: {names:?}");
    assert!(
        !names.contains(&"plain_backward"),
        "unannotated primal gains no companion: {names:?}"
    );
    assert!(
        names.contains(&"diff") && names.contains(&"plain"),
        "both primals must remain: {names:?}"
    );
}

#[test]
fn air_lane_backward_companion_has_unique_function_id() {
    let source = r#"
@ radix lane "air"
@ radix backward "mean_backward"
functio mean(tf32[5] x, tf32[5] y) → fractus {
    redde (x + y).mean()
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    assert!(names.contains(&"mean"), "the primal must be in MIR: {names:?}");
    assert!(names.contains(&"mean_backward"), "the companion must be in MIR: {names:?}");
    let ids: std::collections::HashSet<_> = functions.iter().map(|(id, _, _)| *id).collect();
    assert_eq!(ids.len(), functions.len(), "every lowered function must have a unique MIR ID");
}

#[test]
fn air_lane_backward_companion_preserves_bindings_in_mir() {
    let source = r#"
@ radix lane "air"
@ radix backward "single_backward"
functio single(tf32[5] x, tf32[5] y) → tf32[5] {
    redde x + y
}

@ radix lane "air"
@ radix backward "multi_backward"
functio multi(tf32[5] x, tf32[5] y) → fractus {
    redde ((x + y) ⊙ x).mean()
}
"#;
    let functions = lower_functions(source);
    let single = functions
        .iter()
        .find(|(_, name, _)| name == "single_backward")
        .expect("single_backward companion must exist");
    let multi = functions
        .iter()
        .find(|(_, name, _)| name == "multi_backward")
        .expect("multi_backward companion must exist");
    assert!(
        multi.2 > single.2 * 2,
        "multi-op MIR companion has {} statements; expected >2x the single-op companion's {}",
        multi.2,
        single.2
    );
}

#[test]
fn companion_name_call_completes_through_driver() {
    let source = r#"
@ radix lane "air"
@ radix backward "mean_backward"
functio mean(tf32[5] x, tf32[5] y) → fractus {
    redde (x + y).mean()
}

functio nil() → vacuum {
    tacet
}

incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0]
    sit tf32[5] x ← flat ↦ tf32[5]
    sit tf32[5] y ← flat ↦ tf32[5]
    sit fractus upstream ← 1.0
    sit _ grads ← mean_backward(x, y, nil(), upstream)
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    assert!(names.contains(&"mean"), "the primal must be in MIR: {names:?}");
    assert!(
        names.contains(&"mean_backward"),
        "the callable companion must be in MIR: {names:?}"
    );
}

#[test]
fn interprocedural_call_emits_both_companions_through_driver() {
    let source = r#"
@ radix lane "air"
@ radix backward "caller_backward"
functio caller(tf32[5] x, tf32[5] w) → tf32[5] {
    redde x + callee(x, w)
}

@ radix lane "air"
functio callee(tf32[5] a, tf32[5] b) → tf32[5] {
    redde a + b
}
"#;
    let functions = lower_functions(source);
    let names = names(&functions);
    assert!(names.contains(&"caller_backward"), "annotated companion must exist: {names:?}");
    assert!(
        names.contains(&"caller") && names.contains(&"callee"),
        "both primals must remain: {names:?}"
    );
    assert!(
        functions.len() >= 4,
        "expected caller, callee, caller companion and callee companion in MIR; got {names:?}"
    );
}

/// Pin the MIR validator's underlying issues for the current decoder fixture,
/// before the driver folds them into its message-only diagnostic envelope.
#[test]
fn monolithic_decoder_backward_validation_issues() {
    use crate::air::reverse_ad_callgraph::generate_companions_bottom_up;
    use crate::driver::{Config, Session, prepare_air_backward_bundle};
    use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_air_bridge::{AirToMirContext, to_mir_program};
    use radix_mir::validate::{MirValidationContext, validate_program as validate_mir_program};

    let source = include_str!("../mir/runner/monolithic_decoder_backward_current.fab");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut analysis = analyze_source(&session, "mini-layer.fab", source, AnalyzeRequest::default())
        .expect("current decoder should analyze");
    let bundle = prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|error| panic!("bundle preparation: {}", error.message))
        .expect("decoder should produce a bundle");
    let primals = super::air_backward::backward_primal_metadata(&analysis, &bundle.air_program)
        .unwrap_or_else(|error| panic!("primal metadata: {}", error.message));
    assert_eq!(primals.len(), 1);
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("decoder should lower to MIR");
    let lowered = super::replace_air_lane_mir(lowered, bundle.air_mir)
        .unwrap_or_else(|error| panic!("AIR lane replacement: {}", error.message));
    let mut interner = lowered.interner;
    let types = lowered.validated.validation().types.as_table();
    let ids = primals.iter().map(|p| p.primal_def_id).collect::<Vec<_>>();
    let names = primals
        .iter()
        .map(|p| (p.primal_def_id, p.companion_name))
        .collect();
    let declared = primals
        .iter()
        .map(|p| (p.primal_def_id, p.companion_def_id))
        .collect();
    let generated = generate_companions_bottom_up(
        &bundle.air_program,
        &ids,
        &names,
        &declared,
        &mut crate::air::AirNameAllocator::new(),
        types,
        &bundle.matmul_transpose_types,
        &mut interner,
    )
    .expect("decoder companion should generate");
    assert_eq!(generated.annotated_companions.len(), 1);
    let companion = generated.annotated_companions.into_iter().next().unwrap();
    let (body, fusion) = crate::air::fusion::fuse_companion(companion.body, false);
    let companion = crate::air::AirFunction { body, ..companion };
    let context = AirToMirContext {
        interner: None,
        types: Some(types),
        fusion_table: if fusion.is_empty() { None } else { Some(&fusion) },
    };
    let mir = to_mir_program(&crate::air::AirProgram { functions: vec![companion] }, &context)
        .expect("companion should relower");
    let errors = validate_mir_program(&mir, &MirValidationContext::new(types))
        .expect_err("decoder companion currently fails validation");
    let issues = errors.iter().map(|e| e.issue.as_str()).collect::<Vec<_>>();
    assert_eq!(issues, vec!["mir_validation_tensor_intrinsic_receiver_is_not_tensor"; 2]);
}

/// Regression gate for the mixed-output backward companion package
/// (`corpus/product/kernel-mixed-output-backward`): its entry-unit MIR
/// lowering must not refuse the host replay's computed list indexes.
#[test]
fn mixed_output_backward_lowers() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let path = format!("{manifest}/../../corpus/product/kernel-mixed-output-backward/src/main.fab");
    let raw = std::fs::read_to_string(&path).expect("corpus case source");
    let body = raw
        .split("+++ faber\n")
        .nth(1)
        .expect("faber section")
        .lines()
        .filter(|line| !line.contains("norma:kernel"))
        .map(|line| {
            line.replace("kernel.ATOL", "1.0e-5")
                .replace("kernel.RTOL", "1.0e-5")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let session = crate::test_support::test_session(Target::MirClif);
    let mut analysis = analyze_source(&session, "mixed.fab", &body, AnalyzeRequest::default())
        .expect("mixed-output backward source should analyze");
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("mixed-output backward: {:?}", error.args));
    let names: Vec<String> = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|f| f.name.map(|s| lowered.interner.resolve(s).to_owned()))
        .collect();
    assert!(names.contains(&"mlp_backward".to_owned()), "missing companion: {names:?}");
}

#[test]
fn computed_list_indexes_lower() {
    // Keep the single-width neighbour separate from the widening arithmetic: a
    // fix for wide indexes must not break ordinary list indexing.
    for index in ["i", "i * k", "i * k + q"] {
        let source = format!(
            r#"
fn lookup(list<f32> a, int i, int k, int q) → f32 {{
    return a[{index}]
}}
"#
        );
        let session = crate::test_support::test_session(Target::MirClif);
        let mut analysis = analyze_source(&session, "index.fab", &source, AnalyzeRequest::default())
            .expect("index fixture should analyze");
        lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
            .unwrap_or_else(|error| panic!("{index}: {:?}", error.args));
    }
}

#[test]
fn sparse_record_fixture_refuses_with_structured_issue() {
    use crate::driver::{Config, Session, prepare_air_backward_bundle};
    let source = include_str!("../../../../corpus/behavior/ad-record-gradient/sparse-record-gradient-rejects/main.fab");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut analysis = analyze_source(&session, "main.fab", source, AnalyzeRequest::default())
        .expect("sparse fixture must reach backward preparation");
    let error = match prepare_air_backward_bundle(&mut analysis) {
        Err(error) => error,
        Ok(_) => panic!("sparse record gradient must be refused"),
    };
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "record_gradient_sparse_unsettled"),
        "unexpected structured arguments: {:?}",
        error.args
    );
}

#[test]
fn dense_record_fixture_reaches_backward_preparation() {
    use crate::driver::{Config, Session, prepare_air_backward_bundle};
    let source = include_str!(
        "../../../../corpus/behavior/ad-record-gradient/record-backward-forwards-non-tensor-fields/main.fab"
    );
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut analysis =
        analyze_source(&session, "main.fab", source, AnalyzeRequest::default()).expect("dense fixture must analyze");
    match prepare_air_backward_bundle(&mut analysis) {
        Ok(Some(_)) => {}
        Ok(None) => panic!("dense fixture must prepare a backward bundle"),
        Err(error) => panic!("dense fixture refused: {}", error.message),
    }
}

#[test]
fn cross_entropy_corpus_companions_lower() {
    use crate::driver::{Config, Session};
    for source in [
        include_str!("../../../../corpus/behavior/ad-activation/cross-entropy-backward-gradients/main.fab"),
        include_str!("../../../../corpus/behavior/ad-activation/cross-entropy-rank-one-backward/main.fab"),
    ] {
        let session = Session::new(Config::default().with_target(Target::MirClif));
        let mut analysis = analyze_source(&session, "main.fab", source, AnalyzeRequest::default())
            .unwrap_or_else(|diagnostics| panic!("corpus fixture analysis: {diagnostics:?}"));
        lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
            .unwrap_or_else(|error| panic!("corpus fixture lowering: {}", error.message));
    }
}

#[test]
fn forward_scatter_prepares_only_reachable_air_functions() {
    use crate::driver::prepare_air_backward_bundle;
    let source = r#"
@ radix lane "air"
functio helper(tf32[2, 3] x) → tf32[2, 3] { redde x }
@ radix lane "air"
functio update(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {
    redde helper(x).scatter<via summa>(axis 1, ids, values)
}
@ radix lane "air"
functio unrelated(f32 a, tf32[2, 3] x) → tf32[2, 3] { redde a - x }
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "scatter.fab", source, AnalyzeRequest::default()).expect("analysis");
    let bundle = prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|e| panic!("preparation: {}", e.message))
        .expect("scatter bundle");
    let air_names: Vec<_> = bundle
        .air_program
        .functions
        .iter()
        .map(|f| analysis.interner.resolve(f.name))
        .collect();
    assert!(air_names.contains(&"update") && air_names.contains(&"helper"), "{air_names:?}");
    assert!(!air_names.contains(&"unrelated"), "{air_names:?}");
    let functions = lower_functions(source);
    assert!(names(&functions).contains(&"unrelated"));

    // A required dependency must still be lowered and fail closed if it is
    // outside AIR's subset, unlike the unrelated function above.
    let unsupported = source.replace(
        "functio helper(tf32[2, 3] x) → tf32[2, 3] { redde x }",
        "functio helper(tf32[2, 3] x) → tf32[2, 3] { redde 1.0 - x }",
    );
    let mut analysis = analyze_source(&session, "dependency.fab", &unsupported, AnalyzeRequest::default())
        .expect("dependency analysis");
    let error = match prepare_air_backward_bundle(&mut analysis) {
        Err(error) => error,
        Ok(_) => panic!("required unsupported dependency must fail"),
    };
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "unsupported_air_lowering_scalar_first_subtraction"),
        "{:?}",
        error.args
    );
}
