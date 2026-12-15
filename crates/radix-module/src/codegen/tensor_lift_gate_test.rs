//! Tensor lifts are gated per emitter: Swift owns a subset, Haskell refuses
//! these forms, and TypeScript checks its own lowering subset with named issues.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;
use radix_codegen_shared::{CodegenError, reject_tensor_lift, reject_tensor_lift_with_emitter_policy};
use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

const PRELUDE: &str = "sit tensor<f32, [2]> a ← [1.0, 2.0] ↦ tensor<f32, [2]>
sit tensor<f32, [2]> b ← [2.0, 1.0] ↦ tensor<f32, [2]>
";

// The shared gate builds through `CodegenError::not_yet`, so each emitted issue
// carries the gap suffix.
const TENSOR_ISSUE: &str = "tensor_lift_unsupported_on_target_not_yet";
const EQUALITY_ISSUE: &str = "tensor_equality_unsupported_on_target_not_yet";

fn diagnostics(target: Target, body: &str) -> Vec<crate::Diagnostic> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default()).diagnostics
}

fn has_codegen_gap(found: &[crate::Diagnostic], gap: &str) -> bool {
    found.iter().any(|diag| {
        diag.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet) && diagnostic_arg_eq(diag, "issue", gap)
    })
}

fn assert_rejected(target: Target, body: &str) {
    let found = diagnostics(target, body);
    assert!(
        has_codegen_gap(&found, TENSOR_ISSUE),
        "{target:?} `{body}` was not rejected with the shared tensor-lift issue: {found:?}"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_the_lifted_forms() {
    let found = diagnostics(Target::HirFaber, "sit tensor<bivalens, [2]> r ← a > b");
    assert!(!has_codegen_gap(&found, TENSOR_ISSUE), "{found:?}");
}

/// `≡ ≢` between two tensors compare whole values; the runner, the
/// TypeScript and Go emitters and the Rust runtime are their executors, so
/// every other HIR-backed target names `tensor_equality_unsupported_on_target_not_yet`.
const WHOLE_EQUALITY: &[&str] = &[
    "sit bivalens r ← a ≡ b",
    "sit bivalens r ← a ≢ b",
    "sit bivalens r ← a ≡ a",
];

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_whole_tensor_equality() {
    for body in WHOLE_EQUALITY {
        let found = diagnostics(Target::HirFaber, body);
        assert!(!has_codegen_gap(&found, EQUALITY_ISSUE), "`{body}`: {found:?}");
    }
}
