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
    redde (x + y).media()
}

@ radix lane "air"
@ radix backward "loss_b_backward"
functio loss_b(tf32[5] a, tf32[5] b) → fractus {
    redde (a ⊙ b).media()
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
    redde (x + y).media()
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
    redde (x + y).media()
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
    redde ((x + y) ⊙ x).media()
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
    redde (x + y).media()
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
