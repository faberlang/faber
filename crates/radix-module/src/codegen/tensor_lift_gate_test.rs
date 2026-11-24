//! The shared gate rejects shaped forms only for targets whose emitters do not
//! own that policy; TypeScript checks its own lowering subset and uses the same
//! diagnostic identities for forms it cannot emit.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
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

#[cfg(feature = "hir-ts")]
fn emits(target: Target, body: &str) -> bool {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default())
        .output
        .is_some()
}

#[cfg(feature = "hir-ts")]
fn reject_tensor_lift_gate_module(expression: HirExpression) -> HirModule {
    let statement = HirStatement { id: HirId(2), kind: HirStatementKind::Expr(expression), span: Span::new(0, 0) };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[cfg(feature = "hir-ts")]
fn issue_of(error: &CodegenError) -> Option<&str> {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

#[cfg(feature = "hir-ts")]
#[test]
fn shared_gate_defers_tensor_policy_to_owned_emitters_and_keeps_others_gated() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Fractus);
    let shape = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = types.tensor_with_shape(element, shape);
    let expression = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(radix_hir::DefId(1)),
                ty: Some(tensor),
                span: Span::new(0, 0),
            }),
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(radix_hir::DefId(2)),
                ty: Some(tensor),
                span: Span::new(0, 0),
            }),
        ),
        ty: Some(tensor),
        span: Span::new(0, 0),
    };
    let hir = reject_tensor_lift_gate_module(expression);
    let interner = Interner::new();

    reject_tensor_lift(&hir, &types, &interner, Target::HirTypeScript)
        .expect("the TypeScript emitter owns its shaped-lift policy");
    reject_tensor_lift_with_emitter_policy(&hir, &types, &interner, Target::HirC, |_| true)
        .expect("the C emitter owns its shaped-lift policy");
    reject_tensor_lift_with_emitter_policy(&hir, &types, &interner, Target::HirSwift, |_| true)
        .expect("the Swift emitter owns its shaped-lift policy");
    let error = reject_tensor_lift(&hir, &types, &interner, Target::HirHaskell)
        .expect_err("the shared gate still decides for other source emitters");
    assert_eq!(issue_of(&error), Some(TENSOR_ISSUE));
}

fn issues(target: Target, body: &str) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .flat_map(|diagnostic| diagnostic.args.iter())
        .filter(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .collect()
}

fn assert_rejected(target: Target, body: &str) {
    let found = issues(target, body);
    assert!(
        found.iter().any(|issue| issue == TENSOR_ISSUE),
        "{target:?} `{body}` was not rejected with the shared tensor-lift issue: {found:?}"
    );
}

const LIFTED: &[&str] = &[
    "sit tensor<f32, [2]> r ← a * 0.5",
    "sit tensor<f32, [2]> r ← -a",
    "sit tensor<bivalens, [2]> r ← a ≻ b",
    "sit tensor<f32, [2]> r ← a ⤒ b",
    "sit tensor<f32, [2]> r ← (a ≻ b) ✓ a ✗ b",
    "sit tensor<f32, [2]> r ← a ÷ b",
];

/// The forms the TypeScript carrier lifts itself (`Tensor.lift`, `map`,
/// `select`): every entry of `LIFTED` plus the remaining scalar, logic and
/// `vel` forms.
#[cfg(any(feature = "hir-ts", feature = "hir-go"))]
const TS_LIFTED: &[&str] = &[
    "sit tensor<f32, [2]> r ← a * 0.5",
    "sit tensor<f32, [2]> r ← 10.0 - a",
    "sit tensor<f32, [2]> r ← a + 1.0",
    "sit tensor<f32, [2]> r ← a / 4.0",
    "sit tensor<f32, [2]> r ← a % 3.0",
    "sit tensor<f32, [2]> r ← -a",
    "sit tensor<bivalens, [2]> r ← a ≻ b",
    "sit tensor<f32, [2]> r ← a ⤒ b",
    "sit tensor<f32, [2]> r ← a ⤓ b",
    "sit tensor<f32, [2]> r ← (a ≻ b) ✓ a ✗ b",
    "sit tensor<f32, [2]> r ← (a ≻ b) ✓ 1.0 ✗ 0.0",
    "sit tensor<bivalens, [2]> r ← non (a ≻ b)",
    "sit tensor<bivalens, [2]> r ← (a ≺ 2.0) aut (a ≻ 3.0)",
    "sit tensor<bivalens, [2]> r ← (a ≻ 1.0) et (a ≤ b)",
    "sit tensor<f32, [2]> r ← a ÷ b",
    "sit tensor<bivalens, [2]> r ← a ≅ b",
    "sit tensor<bivalens, [2]> r ← a ≇ 2.0",
    "sit tensor<bivalens, [2]> r ← a ≤ b",
];

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_admits_the_whole_tensor_lift() {
    for body in LIFTED.iter().chain(TS_LIFTED) {
        let found = issues(Target::HirTypeScript, body);
        assert!(
            !found.iter().any(|issue| issue == TENSOR_ISSUE),
            "TypeScript `{body}` is gated: {found:?}"
        );
        assert!(emits(Target::HirTypeScript, body), "TypeScript `{body}` did not emit");
    }
}

/// The Go carrier spells the tensor arithmetic, comparison, fuzzy, remainder
/// and extrema rows; the select and boolean-logic lifts stay gated by name.
#[cfg(feature = "hir-go")]
const GO_GATED: &[&str] = &[
    "sit tensor<f32, [2]> r ← (a ≻ b) ✓ a ✗ b",
    "sit tensor<f32, [2]> r ← (a ≻ b) ✓ 1.0 ✗ 0.0",
    "sit tensor<bivalens, [2]> r ← non (a ≻ b)",
    "sit tensor<bivalens, [2]> r ← (a ≺ 2.0) aut (a ≻ 3.0)",
    "sit tensor<bivalens, [2]> r ← (a ≻ 1.0) et (a ≤ b)",
];

#[cfg(feature = "hir-go")]
fn go_emits(body: &str) -> bool {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirGo)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default())
        .output
        .is_some()
}

#[cfg(feature = "hir-go")]
#[test]
fn go_rejects_the_lifted_forms() {
    for body in GO_GATED {
        assert_rejected(Target::HirGo, body);
    }
    for body in LIFTED
        .iter()
        .chain(TS_LIFTED)
        .filter(|body| !GO_GATED.contains(body))
    {
        let found = issues(Target::HirGo, body);
        assert!(
            !found.iter().any(|issue| issue == TENSOR_ISSUE),
            "Go `{body}` is gated: {found:?}"
        );
        assert!(go_emits(body), "Go `{body}` did not emit");
    }
}

/// The Rust emitter lifts the forms itself (`convert_elements`, `lift_with`,
/// `lift_with3`), so none of them reaches the lift issue.
#[cfg(feature = "hir-rust")]
#[test]
fn rust_emits_the_lifted_forms() {
    for body in LIFTED {
        let found = issues(Target::HirRust, body);
        assert!(
            !found.iter().any(|issue| issue == TENSOR_ISSUE),
            "Rust `{body}` is refused: {found:?}"
        );
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_lowers_numeric_negation_while_haskell_rejects_the_lifted_forms() {
    let swift_negation = "sit tensor<f32, [2]> r ← -a";
    for body in LIFTED[1..].iter() {
        for target in [Target::HirSwift, Target::HirHaskell] {
            if target == Target::HirSwift && *body == swift_negation {
                continue;
            }
            let session = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(target)
                    .with_dev_locale_root(),
            );
            let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
            let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
            assert!(result.output.is_none(), "{target:?} `{body}` emitted code");
        }
    }
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirSwift)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{swift_negation}\n}}\n");
    let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
    assert!(result.output.is_some(), "Swift `{swift_negation}` did not emit");
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_the_lifted_forms() {
    let found = issues(Target::HirFaber, "sit tensor<bivalens, [2]> r ← a > b");
    assert!(!found.iter().any(|issue| issue == TENSOR_ISSUE), "{found:?}");
}

#[cfg(feature = "hir-ts")]
#[test]
fn same_element_tensor_plus_keeps_its_emitter() {
    let found = issues(Target::HirTypeScript, "sit tensor<f32, [2]> r ← a + b");
    assert!(!found.iter().any(|issue| issue == TENSOR_ISSUE), "{found:?}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_admits_scalar_coalesce_over_a_shifted_view() {
    // The runtime carries `vel singula` over a nullable-element tensor as `coalesce`.
    let found = issues(Target::HirRust, "sit tensor<f32, [2]> r ← a.disloco([1]) vel singula 0.0");
    // Only the unused-binding warnings remain: the form type-checks and emits.
    assert!(found.iter().all(|issue| issue == "unused_variable"), "{found:?}");
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_still_rejects_coalesce_over_a_shifted_view() {
    assert_rejected(Target::HirTypeScript, "sit tensor<f32, [2]> r ← a.disloco([1]) vel singula 0.0");
}

/// `≡ ≢` between two tensors compare whole values; the runner, the
/// TypeScript and Go emitters and the Rust runtime are their executors, so
/// every other HIR-backed target names `tensor_equality_unsupported_on_target_not_yet`.
const WHOLE_EQUALITY: &[&str] = &[
    "sit bivalens r ← a ≡ b",
    "sit bivalens r ← a ≢ b",
    "sit bivalens r ← a ≡ a",
];

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_emits_whole_tensor_equality() {
    for body in WHOLE_EQUALITY {
        let found = issues(Target::HirTypeScript, body);
        assert!(
            !found.iter().any(|issue| issue == EQUALITY_ISSUE),
            "TypeScript `{body}` is gated: {found:?}"
        );
    }
}

/// The Go carrier compares whole tensors through `Aequa`.
#[cfg(feature = "hir-go")]
#[test]
fn go_emits_whole_tensor_equality() {
    for body in WHOLE_EQUALITY {
        let found = issues(Target::HirGo, body);
        assert!(
            !found.iter().any(|issue| issue == EQUALITY_ISSUE),
            "Go `{body}` is gated: {found:?}"
        );
        assert!(go_emits(body), "Go `{body}` did not emit");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_emits_whole_tensor_equality() {
    for body in WHOLE_EQUALITY {
        let found = issues(Target::HirRust, body);
        assert!(
            !found.iter().any(|issue| issue == EQUALITY_ISSUE),
            "Rust `{body}` is gated: {found:?}"
        );
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_and_haskell_never_emit_whole_tensor_equality() {
    for target in [Target::HirSwift, Target::HirHaskell] {
        for body in WHOLE_EQUALITY {
            let session = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(target)
                    .with_dev_locale_root(),
            );
            let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
            let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
            assert!(result.output.is_none(), "{target:?} `{body}` emitted code");
        }
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_whole_tensor_equality() {
    for body in WHOLE_EQUALITY {
        let found = issues(Target::HirFaber, body);
        assert!(!found.iter().any(|issue| issue == EQUALITY_ISSUE), "`{body}`: {found:?}");
    }
}
