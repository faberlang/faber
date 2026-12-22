#![cfg(feature = "private-tests")]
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

incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0]
    sit tf32[5] x ← flat ↦ tf32[5]
    sit tf32[5] y ← flat ↦ tf32[5]
    sit fractus upstream ← 1.0
    sit _ grads ← mean_backward(x, y, nulla, upstream)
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

/// The current decoder's generated backward companion must validate as MIR.
#[test]
fn monolithic_decoder_backward_validation_issues() {
    use crate::air::reverse_ad_callgraph::generate_companions_bottom_up;
    use crate::driver::{Config, Session, prepare_air_backward_bundle};
    use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_air_bridge::{AirToMirContext, to_mir_program};
    use radix_mir::validate::{MirValidationContext, validate_program as validate_mir_program};

    let source = include_str!("../mir/monolithic_decoder_backward_current.fab");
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
    validate_mir_program(&mir, &MirValidationContext::new(types)).expect("decoder companion should validate");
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
fn lookup(list<f32> a, signed i, signed k, signed q) → f32 {{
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

#[test]
fn nested_type_alias_record_backward_lowers_and_compiles_for_clif() {
    use crate::driver::{Config, ModuleCompileRequest, Session, compile};
    let source =
        include_str!("../../../../corpus/behavior/ad-record-gradient/nested-type-alias-record-backward/main.fab");
    let body = source
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ ")
        .expect("stdout section")
        .0
        .lines()
        .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let mut analysis = analyze_source(&session, "main.fab", &body, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("nested alias fixture analysis: {diagnostics:?}"));
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("nested alias fixture lowering: {}", error.message));
    // The installed MIR relation must retain the exact AIR record plan, including
    // nested selected leaves and forwarded metadata, rather than discarding it.
    let mut plans: Vec<_> = lowered
        .companions
        .iter()
        .flat_map(|entry| &entry.selected_inputs)
        .filter_map(|input| input.gradient_plan.as_ref())
        .collect();
    plans.sort_by_key(|plan| plan.selected.len());
    assert_eq!(plans.len(), 2);
    assert_eq!(plans[0].selected.iter().map(Vec::len).collect::<Vec<_>>(), vec![2]);
    let names = |paths: &[Vec<crate::lexer::Symbol>]| {
        paths
            .iter()
            .map(|path| {
                path.iter()
                    .map(|symbol| lowered.interner.resolve(*symbol))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(&plans[1].selected),
        vec![
            vec!["enc", "leaf", "unused"],
            vec!["enc", "leaf", "w"],
            vec!["inline", "v"]
        ]
    );
    assert_eq!(names(&plans[1].forwarded), vec![vec!["step"]]);
    assert!(
        plans
            .iter()
            .all(|plan| plan.frozen.is_empty() && plan.forwarded.len() == 1)
    );
    let names: Vec<String> = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|f| f.name.map(|s| lowered.interner.resolve(s).to_owned()))
        .collect();
    assert!(names.contains(&"loss_bwd".to_owned()), "missing loss_bwd: {names:?}");
    assert!(names.contains(&"deep_loss_bwd".to_owned()), "missing deep_loss_bwd: {names:?}");

    // Also verify the exact minimal prior work reproducer compiles cleanly to CLIF.
    let reproducer = r#"
type Weights = record<w: tf32[2]>
type Model = record<enc: Weights, step: int>

@ faber { lane = "air" }
@ faber backward "loss_bwd"
fn loss(Model m) → f32 {
    return m.enc.w.sum()
}

main {
    let tf32[2] w ← [1.0, 2.0] ↦ tf32[2]
    let Model m ← { enc = { w = w }, step = 3 }
    let _ grads ← loss_bwd(m, null, 2.0)
    let _ grad ← grads[0]
    let _ s ← grad.step
}
"#;
    let compiled = compile(
        &Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root(),
        ),
        "reproducer.fab",
        reproducer,
        ModuleCompileRequest::default(),
    );
    assert!(
        compiled.success(),
        "nested alias reproducer clif compile failed: {:?}",
        compiled.diagnostics
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn nested_type_alias_record_backward_runs_on_clif_jit_with_exact_gradients() {
    const CHILD: &str = "FABER_NESTED_ALIAS_RECORD_BWD_CHILD";
    const CASE: &str = "corpus/behavior/ad-record-gradient/nested-type-alias-record-backward/main.fab";
    if std::env::var(CHILD).is_ok() {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(CASE);
        let case = std::fs::read_to_string(path).unwrap();
        let body = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        std::fs::write(&entry, body).unwrap();
        let analysis = faber_cli::package::config_with_locale(Target::HirTypeScript, &entry, Some("en"), None).unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "driver::backward_integration_tests::nested_type_alias_record_backward_runs_on_clif_jit_with_exact_gradients",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "nested alias CLIF-JIT run failed (status {:?}): stdout={stdout:?} stderr={stderr:?}",
        output.status.code()
    );
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(CASE);
    let fixture = std::fs::read_to_string(path).unwrap();
    let expected = fixture.split_once("+++ text stdout\n").unwrap().1;
    let actual = stdout
        .split_once("running 1 test\n")
        .map_or(stdout.as_ref(), |(_, rest)| rest);
    assert_eq!(actual, expected, "unexpected CLIF-JIT stdout; stderr={stderr:?}");
}

#[test]
fn tensor_wrt_on_record_carrying_primal_matches_signature_and_companion() {
    let source = r#"
@ radix { lane = "air", backward = "loss_backward", wrt = ["x"] }
functio loss(tf32[2] x, ratio<a: tf32[2]> p) → fractus {
    redde (x ⊙ p.a).mean()
}
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "wrt_record.fab", source, AnalyzeRequest::default())
        .expect("wrt with tensor+record params should analyze");

    let (primal_def_id, _primal) = analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(func) if analysis.interner.resolve(func.name) == "loss" => {
                Some((item.def_id, func))
            }
            _ => None,
        })
        .expect("primal function must exist");
    let backward = analysis
        .radix_lanes
        .backward_for(primal_def_id)
        .expect("backward metadata must exist");
    let companion_sym = analysis
        .resolver
        .get_symbol(backward.companion_def_id)
        .expect("companion symbol must exist");
    let (sig_x_ty, sig_ret) = match analysis
        .types
        .get(companion_sym.ty.expect("companion symbol must have type"))
    {
        crate::semantic::Type::Func(sig) => (sig.params[0].ty, analysis.types.get(sig.ret)),
        other => panic!("expected companion function type, got {other:?}"),
    };
    let crate::semantic::Type::Tuple(sig_slots) = sig_ret else {
        panic!("expected tuple return type, got {sig_ret:?}");
    };
    assert_eq!(
        sig_slots.len(),
        1,
        "semantic signature return type must have exactly 1 slot, got {sig_slots:?}"
    );
    assert_eq!(
        analysis.types.get(sig_slots[0]),
        analysis.types.get(sig_x_ty),
        "semantic signature return slot must match x's type"
    );

    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("lowering should succeed: {}", error.message));
    let program = lowered.validated.program();
    let mir_companion = program
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|sym| lowered.interner.resolve(sym) == "loss_backward")
        })
        .expect("MIR companion must exist");
    let mir_x_ty = mir_companion.params[0].ty.semantic_id();
    let mir_ret_id = mir_companion.return_ty.semantic_id();
    let mir_ret = lowered.validated.validation().types.get(mir_ret_id);
    assert_eq!(
        mir_ret,
        &crate::semantic::Type::Tuple(vec![mir_x_ty]),
        "lowered companion return type must have exactly the x slot"
    );
}

/// Target-to-source maps of every permutation binding in an AIR body, in binding order.
fn air_permute_maps(function: &crate::air::AirFunction, interner: &crate::lexer::Interner) -> Vec<String> {
    use crate::air::{AirExpr, AirTensorOp};
    let _ = interner;
    function
        .body
        .bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op, .. } => match op {
                AirTensorOp::Permute(map) => Some(format!("{:?}", map.as_slice())),
                AirTensorOp::Transpose => Some("transpose".to_owned()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// Maps of every `TensorPermute` in a lowered MIR function, in statement order.
fn mir_permute_maps(function: &crate::mir::MirFunction) -> Vec<String> {
    use crate::mir::{MirIntrinsic, MirStatementKind};
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::TensorPermute(map) => Some(format!("{:?}", map.as_slice())),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// Authored `.permute<T>()` and `.transpose(axis i, axis j)` views reach AIR backward
/// lowering with the checker's pre-specialization map, reverse in order through the
/// inverse, and keep their payloads in validated MIR; the zero-argument `.transpose()`
/// keeps the legacy op.
#[test]
fn source_permute_backward() {
    use crate::air::reverse_ad_callgraph::generate_companions_bottom_up;
    use crate::driver::prepare_air_backward_bundle;
    use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_air_bridge::{AirToMirContext, to_mir_program};
    use radix_mir::validate::{MirValidationContext, validate_program as validate_mir_program};

    let source = r#"
@ radix lane "air"
@ radix backward "cycle_backward"
fn cycle(tf32[2, 3, 4] x) → f32 {
    return x.permute<tf32[4, 2, 3]>().transpose(axis 1, axis 2).mean()
}

@ radix lane "air"
@ radix backward "swap_backward"
fn swap<size M, size N>(tf32[M, N] x) → f32 {
    return x.permute<tf32[N, M]>().mean()
}

@ radix lane "air"
@ radix backward "ends_backward"
fn ends(tf32[2, 3, 2] x) → f32 {
    return x.transpose(axis 0, axis 2).mean()
}

@ radix lane "air"
@ radix backward "tail_backward"
fn tail(tf32[2, 3] x) → f32 {
    return x.transpose().mean()
}

fn driver(tf32[2, 2] w) → f32 {
    return swap<size 2, size 2>(w) + swap<size 2, size 2>(w)
}
"#;
    let session = crate::test_support::test_session(Target::MirClif);
    let mut analysis = analyze_source(&session, "permute.fab", source, AnalyzeRequest::default())
        .expect("permutation source should analyze");
    let bundle = prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|error| panic!("bundle preparation: {}", error.message))
        .expect("permutation source should produce a bundle");
    let names = |function: &crate::air::AirFunction| analysis.interner.resolve(function.name).to_owned();
    let primal = |name: &str| {
        bundle
            .air_program
            .functions
            .iter()
            .find(|function| names(function) == name)
            .unwrap_or_else(|| panic!("primal {name} missing from AIR"))
    };
    // Forward maps: result axis 0 (extent 4) reads source axis 2, so the cycle is
    // [2, 0, 1]; then an explicit swap of the trailing pair.
    assert_eq!(
        air_permute_maps(primal("cycle"), &analysis.interner),
        ["[2, 0, 1]", "[0, 2, 1]"]
    );
    // Distinct symbolic axes specialized to equal extents keep the checked swap.
    for instance in bundle
        .air_program
        .functions
        .iter()
        .filter(|function| names(function) == "swap")
    {
        assert_eq!(air_permute_maps(instance, &analysis.interner), ["[1, 0]"]);
    }
    // An explicit equal-extent swap outside the trailing pair is its own map.
    assert_eq!(air_permute_maps(primal("ends"), &analysis.interner), ["[2, 1, 0]"]);
    assert_eq!(air_permute_maps(primal("tail"), &analysis.interner), ["transpose"]);

    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("permutation source should lower to MIR");
    let lowered = super::replace_air_lane_mir(lowered, bundle.air_mir.clone())
        .unwrap_or_else(|error| panic!("AIR lane replacement: {}", error.message));
    let mut interner = lowered.interner;
    let types = lowered.validated.validation().types.as_table();
    let primals = super::air_backward::backward_primal_metadata(&analysis, &bundle.air_program)
        .unwrap_or_else(|error| panic!("primal metadata: {}", error.message));
    let ids = primals.iter().map(|p| p.primal_def_id).collect::<Vec<_>>();
    let companion_names = primals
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
        &companion_names,
        &declared,
        &mut crate::air::AirNameAllocator::new(),
        types,
        &bundle.matmul_transpose_types,
        &mut interner,
    )
    .expect("permutation companions should generate");
    let companion = |name: &str| {
        generated
            .annotated_companions
            .iter()
            .find(|function| interner.resolve(function.name) == name)
            .unwrap_or_else(|| panic!("companion {name} missing"))
    };
    // The primal views replay with their maps, then each is undone by its inverse in
    // reverse order: [0, 2, 1] then [1, 2, 0].
    assert_eq!(
        air_permute_maps(companion("cycle_backward"), &interner),
        ["[2, 0, 1]", "[0, 2, 1]", "[0, 2, 1]", "[1, 2, 0]"]
    );
    for instance in generated
        .annotated_companions
        .iter()
        .filter(|function| interner.resolve(function.name) == "swap_backward")
    {
        // Replay then inverse: the swap is its own inverse.
        assert_eq!(air_permute_maps(instance, &interner), ["[1, 0]", "[1, 0]"]);
    }
    assert_eq!(
        air_permute_maps(companion("ends_backward"), &interner),
        ["[2, 1, 0]", "[2, 1, 0]"]
    );
    // The zero-argument transpose keeps the legacy op in both directions.
    assert_eq!(
        air_permute_maps(companion("tail_backward"), &interner),
        ["transpose", "transpose"]
    );

    let cycle = companion("cycle_backward").clone();
    let (body, fusion) = crate::air::fusion::fuse_companion(cycle.body.clone(), false);
    let fused = crate::air::AirFunction { body, ..cycle };
    let context = AirToMirContext {
        interner: None,
        types: Some(types),
        fusion_table: if fusion.is_empty() { None } else { Some(&fusion) },
    };
    let mir = to_mir_program(&crate::air::AirProgram { functions: vec![fused] }, &context)
        .expect("permutation companion should relower");
    validate_mir_program(&mir, &MirValidationContext::new(types)).expect("permutation companion should validate");
    assert_eq!(
        mir_permute_maps(&mir.functions[0]),
        ["[2, 0, 1]", "[0, 2, 1]", "[0, 2, 1]", "[1, 2, 0]"]
    );
    // The forward AIR-lane MIR carries the same maps the primal bindings do.
    let forward = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| interner.resolve(symbol) == "cycle")
        })
        .expect("forward cycle in MIR");
    assert_eq!(mir_permute_maps(forward), ["[2, 0, 1]", "[0, 2, 1]"]);
}
