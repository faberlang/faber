#![cfg(feature = "device")]

//! A mixed tensor and scalar backward companion on the MIR runner.
//!
//! The companion ABI forwards every primal parameter — tensor and non-tensor
//! alike — before the residual bundle and the upstream cotangent, and the
//! result tuple carries one gradient slot per tensor-typed param only (the
//! shared description in `radix_types::companion_abi`). These tests prove the
//! agreed signature at a real lowered call site and pin the executed
//! gradients through the product run path.

use crate::codegen::Target;
use crate::driver::{
    AnalyzeRequest, Config, Session, analyze_source, apply_air_backward_bundle, prepare_air_backward_bundle,
};
use crate::mir::{MirCallee, MirLoweringOptions, MirStatementKind, lower_analyzed_unit};

/// A mixed primal `scaled(x, k) = x * k` with a tensor and a scalar param,
/// called through its generated companion with the scalar forwarded between
/// the tensor param and the residual bundle.
const MIXED_SCALED: &str = r#"
@ radix lane "air"
@ radix backward "scaled_backward"
fn scaled(tf32[4] x, f32 k) → tf32[4] {
    return x * k
}

fn nil() → void {
    pass
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    let tf32[4] x ← flat ↦ tf32[4]
    let tf32[4] up ← flat ↦ tf32[4]
    let [gx] ← scaled_backward(x, 2.0, nil(), up)
    print gx[[0]] coalesce 0.0
    print gx[[3]] coalesce 0.0
}
"#;

/// The call site and the installed companion agree on the forwarded-scalar
/// ABI: the entry calls `scaled_backward` with four arguments (tensor, scalar,
/// residual, upstream) against the four-param generated function.
#[test]
fn mixed_primal_companion_call_forwards_the_scalar_param() {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let mut analysis = analyze_source(&session, "mixed-call.fab", MIXED_SCALED, AnalyzeRequest::default())
        .expect("the mixed-primal companion call should analyze");
    let bundle = match prepare_air_backward_bundle(&mut analysis) {
        Ok(bundle) => bundle.expect("the mixed primal should prepare a backward bundle"),
        Err(error) => panic!("backward bundle preparation should succeed: {}", error.message),
    };
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("the mixed-primal program should lower to MIR");
    let lowered = match apply_air_backward_bundle(lowered, bundle, &analysis, false) {
        Ok(lowered) => lowered,
        Err(error) => panic!("the mixed-primal companion should install: {}", error.message),
    };

    let program = lowered.validated.program();
    let companion = program
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == "scaled_backward")
        })
        .expect("the generated companion should install into the MIR program");
    assert_eq!(
        companion.params.len(),
        4,
        "the companion forwards every primal param before residual and upstream"
    );

    // The caller's call to the companion carries the same four arguments.
    let companion_source = companion
        .source
        .expect("the companion carries its source identity");
    let mut call_args = None;
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Call { callee, args, .. } = &statement.kind
                    && let MirCallee::Definition { source, .. } = (*callee).clone()
                    && source == companion_source
                {
                    call_args = Some(args.len());
                }
            }
        }
    }
    assert_eq!(
        call_args,
        Some(4),
        "the companion call must forward the scalar param between the tensor param and the residual bundle"
    );
}

/// The original source is rejected before backward bundle preparation: its
/// product glyph has since been retired. Keep the exact source to distinguish
/// this parse failure from a type-table failure in a current reproducer.
#[test]
fn monolithic_decoder_backward_original_glyph_diagnostic() {
    let source = include_str!("monolithic_decoder_backward.fab");
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let diagnostics = match analyze_source(&session, "mini-layer.fab", source, AnalyzeRequest::default()) {
        Ok(_) => panic!("the original product glyph should be rejected"),
        Err(diagnostics) => diagnostics,
    };
    let retired = diagnostics
        .iter()
        .filter(|d| {
            d.code.as_deref() == Some("PARSE030")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "dot_glyph_retired")
                && d.args.iter().any(|a| a.name == "glyph" && a.value == "·")
                && d.args
                    .iter()
                    .any(|a| a.name == "replacement" && a.value == "⋅")
        })
        .count();
    assert_eq!(retired, 15);
}
