//! Verification tests for backward-generation skip predicates.
//!
//! These guard against regressions in the scalar AIR backward skip: functions
//! with non-tensor params should not attempt backward generation.
//!
//! The Transpose/Fill skip is tested via unit tests in
//! `driver::backward_skip_unit_tests` because those methods are rejected by
//! the AIR lane's semantic analysis before reaching `detect_backward_op`.

// Lane-gated: exercises AIR backward generation (`device`) and MIR lowering
// (`mir-clif`); a core-only build excludes both.
#![cfg(all(feature = "device", feature = "mir-clif"))]

use radix_module::Target;
use radix_module::driver::{
    AnalyzeRequest, Config, Session, analyze_source, apply_air_backward_bundle, prepare_air_backward_bundle,
};
use radix_module::mir::{MirFunctionId, MirLoweringOptions, MirProgram, lower_analyzed_unit};

#[derive(Debug)]
struct FunctionFact {
    id: MirFunctionId,
    name: String,
}

fn mir_function_names(program: &MirProgram, interner: &radix_module::lexer::Interner) -> Vec<String> {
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

fn lower_source(source: &str) -> Vec<FunctionFact> {
    let session = Session::new(
        Config::new()
            .with_latin_locale()
            .with_target(Target::MirClif),
    );
    let mut analysis = analyze_source(&session, "backward.fab", source, AnalyzeRequest::default())
        .expect("backward test source should analyze");
    let bundle = prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|error| panic!("backward bundle preparation should succeed: {}", error.message));
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("source should lower to MIR: {errors:?}"));
    let lowered = if let Some(bundle) = bundle {
        apply_air_backward_bundle(lowered, bundle, &analysis, false)
            .unwrap_or_else(|error| panic!("backward bundle should apply: {}", error.message))
    } else {
        lowered
    };
    let names = mir_function_names(lowered.validated.program(), &lowered.interner);
    lowered
        .validated
        .program()
        .functions
        .iter()
        .zip(names)
        .map(|(function, name)| FunctionFact { id: function.id, name })
        .collect()
}

/// Scalar AIR functions should not trigger backward generation even when
/// annotated with `@ radix backward`. Compilation must succeed (no crash,
/// no spurious Mul-default diagnostics), and the backward companion must be
/// absent from validated MIR.
#[test]
fn scalar_air_skips_backward_generation() {
    let source = r#"
@ radix lane "air"
@ radix backward "scalar_backward"
functio add_numeri(i32 a, i32 b) → signatus {
    redde a + b
}
"#;
    let functions = lower_source(source);
    assert!(
        functions
            .iter()
            .any(|function| function.name == "add_numeri"),
        "scalar primal must remain in MIR: {functions:?}"
    );
    assert!(
        !functions
            .iter()
            .any(|function| function.name == "scalar_backward"),
        "scalar AIR backward companion must not be generated: {functions:?}"
    );
    let ids: std::collections::HashSet<_> = functions.iter().map(|function| function.id).collect();
    assert_eq!(ids.len(), functions.len(), "each MIR function must have a unique ID");
}
