//! Verification test for backward-generation lowering.
//!
//! Confirms that a tensor AIR function annotated with `@ radix backward`
//! produces a backward companion in validated MIR with its primal retained.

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
    param_count: usize,
}

/// Names of every lowered MIR function, resolved through the lowering interner.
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
        .map(|(function, name)| FunctionFact { id: function.id, name, param_count: function.params.len() })
        .collect()
}

/// Tensor AIR functions annotated with `@ radix backward` must lower to a
/// backward companion with the three tensor parameters represented by the
/// old pointer-based emission check.
#[test]
fn tensor_air_emits_backward() {
    let source = r#"
@ radix lane "air"
@ radix backward "multiplica_backward"
functio multiplica(tf32[2] a, tf32[2] b) → tf32[2] {
    redde a ⊙ b
}
"#;
    let functions = lower_source(source);
    let companion = functions
        .iter()
        .find(|function| function.name == "multiplica_backward")
        .expect("tensor AIR backward companion must exist in MIR");
    assert_eq!(
        companion.param_count, 4,
        "MIR companion retains both tensor inputs, vacuum residual and upstream gradient"
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "multiplica"),
        "the primal must remain in MIR: {functions:?}"
    );
    let ids: std::collections::HashSet<_> = functions.iter().map(|function| function.id).collect();
    assert_eq!(ids.len(), functions.len(), "each MIR function must have a unique ID");
}
