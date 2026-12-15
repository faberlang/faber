//! End-to-end tests for staged `forward_saved` + `backward(..., Saves, upstream)`
//! companions: MIR lowering without forward replay in `backward`, `wrt` pruning of
//! saved intermediates, plain forward zero-overhead, and CLIF-JIT execution of
//! `corpus/behavior/ad-saved-intermediates/main.fab`.

use super::{AnalyzeRequest, DeviceMode, Target, analyze_source, lower_mir_with_context_for_target};
use crate::test_support::test_session_la;

#[test]
fn saved_companion_lowers_without_forward_replay_and_plain_forward_has_no_saves() {
    let source = r#"
@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = "LossSaves" }
functio loss(tf32[2] a, tf32[2] b) → fractus {
    sit tf32[2] ea ← a.exp()
    sit tf32[2] eb ← b.exp()
    redde (ea + eb).summa()
}

incipit {
    sit lista<f32> flat ← [0.5, 1.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit fractus plain ← loss(a, b)
    sit [staged, s] ← loss_forward_saved(a, b)
    sit _ grads ← loss_backward(a, b, s, 1.0)
    nota plain
    nota staged
    nota grads[0]
}
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "saved_plain.fab", source, AnalyzeRequest::default())
        .expect("saved companion source should analyze");
    let (_, backward) = analysis
        .radix_lanes
        .iter_backward()
        .next()
        .expect("backward metadata");
    let saves_def_id = backward
        .forward_saved
        .as_ref()
        .expect("forward_saved metadata")
        .saves_def_id;
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|err| panic!("lowering failed: {}", err.message));
    let program = lowered.validated.program();

    let plain_fn = program
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|s| lowered.interner.resolve(s) == "loss")
        })
        .expect("plain loss function");
    assert!(
        matches!(
            lowered
                .validated
                .validation()
                .types
                .get(plain_fn.return_ty.semantic_id()),
            crate::semantic::Type::Primitive(_)
        ),
        "plain forward must return scalar without Saves"
    );

    let fwd_saved_fn = program
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|s| lowered.interner.resolve(s) == "loss_forward_saved")
        })
        .expect("loss_forward_saved must be installed");
    assert!(
        matches!(
            lowered.validated.validation().types.get(fwd_saved_fn.return_ty.semantic_id()),
            crate::semantic::Type::Tuple(elems) if elems.len() == 2
        ),
        "forward_saved must return (Y, Saves)"
    );

    let bwd_fn = program
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|s| lowered.interner.resolve(s) == "loss_backward")
        })
        .expect("loss_backward must be installed");
    assert_eq!(bwd_fn.params.len(), 4, "backward(a, b, Saves, upstream)");
    // The lowered pair keeps the `SavedBackwardAbi` contract the semantic signatures
    // were laid out from, the one a Phase 3 `custom_vjp` pair must match:
    // `forward_saved(primals...) -> (Y, Saves)` and `backward(primals..., Saves, upstream)`.
    let semantic = |ty: crate::mir::MirType| {
        lowered
            .validated
            .validation()
            .types
            .get(ty.semantic_id())
            .clone()
    };
    let param_types = |params: &[crate::mir::MirParam]| {
        params
            .iter()
            .map(|param| param.ty.semantic_id())
            .collect::<Vec<_>>()
    };
    let primal_params = param_types(&plain_fn.params);
    assert_eq!(param_types(&fwd_saved_fn.params), primal_params);
    assert_eq!(param_types(&bwd_fn.params[..2]), primal_params);
    assert_eq!(
        semantic(bwd_fn.params[3].ty),
        semantic(plain_fn.return_ty),
        "the upstream cotangent is the primal result Y"
    );
    let saves_ty = bwd_fn.params[2].ty.semantic_id();
    assert!(
        matches!(semantic(bwd_fn.params[2].ty), crate::semantic::Type::Struct(def) if def == saves_def_id),
        "the slot before the upstream cotangent is the primal's own Saves bundle"
    );
    match semantic(fwd_saved_fn.return_ty) {
        crate::semantic::Type::Tuple(pair) => {
            assert_eq!(pair.len(), 2);
            assert_eq!(pair[0], plain_fn.return_ty.semantic_id(), "Y first");
            assert_eq!(pair[1], saves_ty, "Saves second, the backward companion's bundle");
        }
        other => panic!("forward_saved must return (Y, Saves), got {other:?}"),
    }
    let exp_calls_in_bwd = bwd_fn
        .blocks
        .iter()
        .flat_map(|b| &b.statements)
        .filter(|stmt| format!("{stmt:?}").contains("Exp"))
        .count();
    assert_eq!(
        exp_calls_in_bwd, 0,
        "backward companion must reuse Saves instead of replaying Exp"
    );
}

/// A saved-annotated callee (`inner`) called by another saved-annotated primal
/// (`outer`): `walk_call` must hand `inner_backward` its `Saves` argument, and
/// the outer `forward_saved` must materialize it into the outer `Saves` struct.
#[test]
fn nested_saved_callee_receives_its_saves_argument_in_the_backward_call() {
    let source = r#"
@ radix { lane = "air", backward = "inner_backward", forward_saved = "inner_forward_saved", saves_type = "InnerSaves" }
@ public
fn inner(tensor<f32, [2]> x, tensor<f32, [2]> w) → tensor<f32, [2]> {
    let tensor<f32, [2]> h ← (x ⊙ w).exp()
    return h
}

@ radix { lane = "air", backward = "outer_backward", forward_saved = "outer_forward_saved", saves_type = "OuterSaves" }
@ public
fn outer(tensor<f32, [2]> x0, tensor<f32, [2]> x1, tensor<f32, [2]> w) → f32 {
    let tensor<f32, [2]> h0 ← inner(x0, w)
    let tensor<f32, [2]> h1 ← inner(x1, w)
    return h0.sum() + h1.sum()
}

main {
    let tensor<f32, [2]> w ← [0.5, 0.25] ↦ tensor<f32, [2]>
    let tensor<f32, [2]> x0 ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tensor<f32, [2]> x1 ← [0.5, 1.5] ↦ tensor<f32, [2]>
    let [?, s] ← outer_forward_saved(x0, x1, w)
    let _ ? ← outer_backward(x0, x1, w, s, 1.0)
}
"#;
    let session = crate::test_support::test_session(Target::MirClif);
    let mut analysis = analyze_source(&session, "saved_nested.fab", source, AnalyzeRequest::default())
        .expect("nested saved companion source should analyze");
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|err| panic!("lowering failed: {}", err.message));
    let program = lowered.validated.program();

    let name_of = |program: &crate::mir::MirProgram, callee: &crate::mir::MirCallee| match callee {
        crate::mir::MirCallee::Function(id) => program
            .functions
            .iter()
            .find(|f| f.id == *id)
            .and_then(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned())),
        crate::mir::MirCallee::Definition { source, .. } => program
            .functions
            .iter()
            .find(|f| f.source == Some(*source))
            .and_then(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned())),
        _ => None,
    };
    let calls = |program: &crate::mir::MirProgram, function_name: &str| {
        let function = program
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|s| lowered.interner.resolve(s) == function_name)
            })
            .unwrap_or_else(|| panic!("{function_name} must be installed"));
        function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                crate::mir::MirStatementKind::Call { callee, args, .. } => {
                    name_of(program, callee).map(|name| (name, args.len()))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };

    // outer_backward(x0, x1, w, OuterSaves, upstream)
    let bwd_fn = program
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|s| lowered.interner.resolve(s) == "outer_backward")
        })
        .expect("outer_backward must be installed");
    assert_eq!(bwd_fn.params.len(), 5, "backward(x0, x1, w, Saves, upstream)");

    // Each nested call must pass the callee's Saves slot:
    // inner_backward(x, w, InnerSaves, upstream).
    let nested_calls = calls(program, "outer_backward");
    let inner_backward_calls = nested_calls
        .iter()
        .filter(|(name, _)| name == "inner_backward")
        .count();
    assert_eq!(
        inner_backward_calls, 2,
        "outer_backward must call inner_backward once per inner(...) site, got {nested_calls:?}"
    );
    assert!(
        nested_calls
            .iter()
            .all(|(name, args)| name != "inner_backward" || *args == 4),
        "inner_backward takes (x, w, Saves, upstream), got {nested_calls:?}"
    );

    // The outer forward_saved materializes the callee's Saves: it must call
    // inner_forward_saved instead of replaying inner's Exp in place.
    let fwd_saved_calls = calls(program, "outer_forward_saved");
    assert!(
        fwd_saved_calls
            .iter()
            .any(|(name, _)| name == "inner_forward_saved"),
        "outer_forward_saved must materialize the callee Saves via inner_forward_saved, got {fwd_saved_calls:?}"
    );
}

/// The nested-saved composition runs on the CLIF JIT: the staged outer pair
/// drives a staged callee's pair through `walk_call`, and the gradients match
/// the closed-form reference checked inside the case.
#[test]
fn nested_saved_composition_corpus_case_runs_on_clif_jit() {
    const CHILD: &str = "FABER_SAVED_NESTED_CHILD";
    const CASE: &str = "corpus/behavior/ad-saved-nested/main.fab";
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
            "driver::saved_backward_integration_tests::nested_saved_composition_corpus_case_runs_on_clif_jit",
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
        "nested saved CLIF-JIT run failed (status {:?}): stdout={stdout:?} stderr={stderr:?}",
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
fn saved_wrt_prunes_dead_intermediates_from_saves_struct() {
    let source = r#"
@ radix { lane = "air", backward = "loss_backward", wrt = ["a"], forward_saved = "loss_forward_saved", saves_type = "LossSaves" }
functio loss(tf32[2] a, tf32[2] b) → fractus {
    sit tf32[2] ea ← a.exp()
    sit tf32[2] eb ← b.exp()
    redde (ea + eb).summa()
}

incipit {
    sit lista<f32> flat ← [0.5, 1.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit [staged, s] ← loss_forward_saved(a, b)
    sit _ grads ← loss_backward(a, b, s, 1.0)
    nota staged
    nota grads[0]
}
"#;
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "saved_wrt.fab", source, AnalyzeRequest::default())
        .expect("saved wrt source should analyze");
    let (_, backward) = analysis
        .radix_lanes
        .iter_backward()
        .next()
        .expect("backward metadata");
    let saves_def_id = backward
        .forward_saved
        .as_ref()
        .expect("forward_saved metadata")
        .saves_def_id;
    let lowered = lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::Explicit)
        .unwrap_or_else(|err| panic!("lowering failed: {}", err.message));
    let saves_order = lowered
        .validated
        .validation()
        .struct_field_order
        .get(&saves_def_id)
        .expect("Saves struct must be registered in MIR validation context");
    assert_eq!(
        saves_order.len(),
        2,
        "wrt=[a] must save only exp(a) and sum-shape operand (ea+eb), excluding exp(b), got {saves_order:?}"
    );
}

#[test]
fn staged_saved_intermediates_corpus_case_runs_on_clif_jit() {
    const CHILD: &str = "FABER_SAVED_INTERMEDIATES_CHILD";
    const CASE: &str = "corpus/behavior/ad-saved-intermediates/main.fab";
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
            "driver::saved_backward_integration_tests::staged_saved_intermediates_corpus_case_runs_on_clif_jit",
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
        "saved intermediates CLIF-JIT run failed (status {:?}): stdout={stdout:?} stderr={stderr:?}",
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
