//! A2-LIFT G02 and the operator-consistency lift: a scalar operator against a
//! register vector or matrix (`v * s`, `s - m`, `-v`), `÷` and `⊔ ⊓` between
//! two registers unroll per lane in MIR. Rust, Python, Go and TypeScript
//! emit the forms their backends own; Swift and Haskell refuse these lifts.
//! Other unsupported forms retain the named vector or matrix lift diagnostic.
//! Register `+ -` and `⊙ ⊘` have their own emitters and are not gated here.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
#[cfg(feature = "hir-ts")]
use radix_codegen_shared::reject_tensor_lift;
#[cfg(feature = "hir-ts")]
use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirStatement, HirStatementKind,
};
#[cfg(feature = "hir-ts")]
use radix_lexer::{Interner, Span};
#[cfg(feature = "hir-ts")]
use radix_types::{IndexExpr, Primitive, TypeTable};

const PRELUDE: &str = "sit vector<f32, magnitudo 3> a ← [1.0, 2.0, 3.0] ↦ vector<f32, magnitudo 3>
sit vector<f32, magnitudo 3> b ← [3.0, 2.0, 1.0] ↦ vector<f32, magnitudo 3>
sit matrix<f32, [2, 2]> m ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>
sit matrix<f32, [2, 2]> n ← [[4.0, 3.0], [2.0, 1.0]] ↦ matrix<f32, [2, 2]>
sit f32 s ← 2.0
";

// The shared gate builds through `CodegenError::not_yet`, so each emitted
// issue carries the gap suffix.
const VECTOR_ISSUE: &str = "vector_lift_unsupported_on_target_not_yet";
const MATRIX_ISSUE: &str = "matrix_lift_unsupported_on_target_not_yet";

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

fn rejected_with(target: Target, body: &str, issue: &str) -> bool {
    issues(target, body).iter().any(|found| found == issue)
}

#[cfg(feature = "hir-go")]
fn emits_go(body: &str) -> bool {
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

#[cfg(feature = "hir-ts")]
fn emits_typescript(body: &str) -> bool {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript)
            .with_dev_locale_root(),
    );
    let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
    crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default())
        .output
        .is_some()
}

const LIFTED: &[&str] = &[
    "sit vector<f32, magnitudo 3> r ← a * s",
    "sit vector<f32, magnitudo 3> r ← s * a",
    "sit vector<f32, magnitudo 3> r ← a / s",
    "sit vector<f32, magnitudo 3> r ← s - a",
    "sit vector<f32, magnitudo 3> r ← a + 1.0",
    "sit vector<f32, magnitudo 3> r ← -a",
    "sit vector<f32, magnitudo 3> r ← a ÷ s",
    "sit vector<f32, magnitudo 3> r ← a ÷ b",
    "sit vector<f32, magnitudo 3> r ← a ⊔ s",
    "sit vector<f32, magnitudo 3> r ← a ⊓ b",
    "sit vector<bivalens, magnitudo 3> r ← a ≺ b",
    "sit vector<bivalens, magnitudo 3> r ← a ≽ s",
    "sit vector<bivalens, magnitudo 3> r ← s ≻ a",
    "sit vector<bivalens, magnitudo 3> r ← a ≅ b",
    "sit vector<bivalens, magnitudo 3> r ← a ≇ s",
];

const LIFTED_MATRIX: &[&str] = &[
    "sit matrix<f32, [2, 2]> r ← m * s",
    "sit matrix<f32, [2, 2]> r ← s * m",
    "sit matrix<f32, [2, 2]> r ← m / s",
    "sit matrix<f32, [2, 2]> r ← s - m",
    "sit matrix<f32, [2, 2]> r ← m + 1.0",
    "sit matrix<f32, [2, 2]> r ← -m",
    "sit matrix<f32, [2, 2]> r ← m ÷ s",
    "sit matrix<f32, [2, 2]> r ← m ÷ n",
    "sit matrix<f32, [2, 2]> r ← m ⊔ s",
    "sit matrix<f32, [2, 2]> r ← m ⊓ n",
    "sit matrix<bivalens, [2, 2]> r ← m ≺ n",
    "sit matrix<bivalens, [2, 2]> r ← m ≽ s",
    "sit matrix<bivalens, [2, 2]> r ← s ≻ m",
    "sit matrix<bivalens, [2, 2]> r ← m ≅ n",
    "sit matrix<bivalens, [2, 2]> r ← m ≇ s",
];

/// The logic and select forms over a bool register mask, with the masks
/// taken as parameters so each form is the first one the gate meets.
const MASKED: &[(&str, &str)] = &[
    ("sit vector<bivalens, magnitudo 3> r ← k et k", VECTOR_ISSUE),
    ("sit vector<bivalens, magnitudo 3> r ← k aut verum", VECTOR_ISSUE),
    ("sit vector<bivalens, magnitudo 3> r ← non k", VECTOR_ISSUE),
    ("sit vector<f32, magnitudo 3> r ← k ✓ a ✗ b", VECTOR_ISSUE),
    ("sit matrix<bivalens, [2, 2]> r ← j et j", MATRIX_ISSUE),
    ("sit matrix<bivalens, [2, 2]> r ← j aut verum", MATRIX_ISSUE),
    ("sit matrix<bivalens, [2, 2]> r ← non j", MATRIX_ISSUE),
    ("sit matrix<f32, [2, 2]> r ← j ✓ m ✗ n", MATRIX_ISSUE),
];

fn masked_issues(target: Target, body: &str) -> (Vec<String>, bool) {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let source = format!(
        "functio masked(vector<bivalens, magnitudo 3> k, vector<f32, magnitudo 3> a, vector<f32, magnitudo 3> b, matrix<bivalens, [2, 2]> j, matrix<f32, [2, 2]> m, matrix<f32, [2, 2]> n) {{\n{body}\n}}\nincipit {{\n}}\n"
    );
    let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
    let issues = result
        .diagnostics
        .iter()
        .flat_map(|diagnostic| diagnostic.args.iter())
        .filter(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .collect();
    (issues, result.output.is_some())
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_rejects_register_logic_and_select_by_name() {
    // The TypeScript emitter owns the vector logic/select policy and lowers
    // those forms (488a0c84d2 added the shaped-lift dispatch); matrix logic and
    // select still fail closed by name. The historical name records the
    // matrix refusal this pin keeps.
    for (body, issue) in MASKED {
        let (found, emitted) = masked_issues(Target::HirTypeScript, body);
        if *issue == VECTOR_ISSUE {
            assert!(emitted, "`{body}`: {found:?}");
        } else {
            assert!(found.iter().any(|found| found == issue), "`{body}`: {found:?}");
        }
    }
}

#[cfg(feature = "hir-go")]
#[test]
fn go_emits_vector_logic_and_select_but_keeps_matrix_refusals() {
    for (body, issue) in MASKED {
        let (found, emitted) = masked_issues(Target::HirGo, body);
        if *issue == VECTOR_ISSUE {
            assert!(emitted, "`{body}`: {found:?}");
            assert!(!found.iter().any(|found| found == issue), "`{body}`: {found:?}");
        } else {
            assert!(found.iter().any(|found| found == issue), "`{body}`: {found:?}");
            assert!(!emitted, "matrix form unexpectedly emitted: `{body}`");
        }
    }
}

/// The Rust emitter lifts the register forms itself, so a float or boolean
/// lane form reaches output with no lift issue.
#[cfg(feature = "hir-rust")]
#[test]
fn rust_emits_register_logic_and_select() {
    for (body, _) in MASKED {
        let (found, emitted) = masked_issues(Target::HirRust, body);
        assert!(emitted, "`{body}`: {found:?}");
        assert!(
            !found
                .iter()
                .any(|issue| issue == VECTOR_ISSUE || issue == MATRIX_ISSUE),
            "`{body}`: {found:?}"
        );
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_and_haskell_refuse_logic_select_while_python_emits() {
    for target in [Target::HirSwift, Target::HirHaskell] {
        for (body, _) in MASKED {
            let (_, emitted) = masked_issues(target, body);
            assert!(!emitted, "{target:?} `{body}` emitted code");
        }
    }
    // 1b42d71644 added Python register lane lowering.
    for (body, _) in MASKED {
        let (found, emitted) = masked_issues(Target::HirPython, body);
        assert!(emitted, "Python `{body}`: {found:?}");
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_register_logic_and_select() {
    for (body, _) in MASKED {
        let (found, _) = masked_issues(Target::HirFaber, body);
        assert!(
            !found
                .iter()
                .any(|issue| issue == VECTOR_ISSUE || issue == MATRIX_ISSUE),
            "`{body}`: {found:?}"
        );
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_emits_matrix_arithmetic_lifts_but_rejects_unimplemented_matrix_forms() {
    for body in LIFTED {
        assert!(emits_typescript(body), "vector arithmetic did not emit: `{body}`");
        assert!(!rejected_with(Target::HirTypeScript, body, VECTOR_ISSUE), "`{body}`");
    }
    let comparisons = LIFTED_MATRIX
        .iter()
        .position(|body| body.contains("matrix<bivalens"))
        .expect("matrix comparison forms");
    let (arithmetic, unsupported) = LIFTED_MATRIX.split_at(comparisons);
    for body in arithmetic {
        assert!(emits_typescript(body), "matrix arithmetic did not emit: `{body}`");
        assert!(!rejected_with(Target::HirTypeScript, body, MATRIX_ISSUE), "`{body}`");
    }
    for body in unsupported {
        assert!(rejected_with(Target::HirTypeScript, body, MATRIX_ISSUE), "`{body}`");
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn shared_gate_defers_register_policy_to_typescript_but_keeps_other_targets_gated() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Fractus);
    let width = types.intern_index(IndexExpr::Literal(3));
    let vector = types.vector_with_width(number, width);
    let expression = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(radix_hir::DefId(1)),
                ty: Some(vector),
                span: Span::new(0, 0),
            }),
            Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Path(radix_hir::DefId(2)),
                ty: Some(number),
                span: Span::new(0, 0),
            }),
        ),
        ty: Some(vector),
        span: Span::new(0, 0),
    };
    let statement = HirStatement { id: HirId(2), kind: HirStatementKind::Expr(expression), span: Span::new(0, 0) };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();

    reject_tensor_lift(&hir, &types, &interner, Target::HirTypeScript)
        .expect("the TypeScript emitter owns its register-lift policy");
    let error = reject_tensor_lift(&hir, &types, &interner, Target::HirHaskell)
        .expect_err("the shared gate still decides for other source emitters");
    let issue = error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str());
    assert_eq!(issue, Some(VECTOR_ISSUE));
}

/// Go owns vector comparisons and boolean logic/select, while matrix
/// comparisons remain refused. Existing vector arithmetic and matrix arithmetic
/// admission stays unchanged.
#[cfg(feature = "hir-go")]
#[test]
fn go_emits_vector_comparisons_and_keeps_matrix_refusals() {
    let comparisons = LIFTED
        .iter()
        .position(|body| body.contains("vector<bivalens"))
        .expect("the vector comparison forms");
    let (arithmetic, gated) = LIFTED.split_at(comparisons);
    for body in arithmetic {
        assert!(!rejected_with(Target::HirGo, body, VECTOR_ISSUE), "`{body}` is gated");
    }
    for body in gated {
        assert!(emits_go(body), "`{body}` did not emit");
        assert!(!rejected_with(Target::HirGo, body, VECTOR_ISSUE), "`{body}` is gated");
    }
    let matrix_comparisons = LIFTED_MATRIX
        .iter()
        .position(|body| body.contains("matrix<bivalens"))
        .expect("the matrix comparison forms");
    let (arithmetic, gated_matrix) = LIFTED_MATRIX.split_at(matrix_comparisons);
    for body in arithmetic {
        assert!(!rejected_with(Target::HirGo, body, MATRIX_ISSUE), "`{body}` is gated");
    }
    for body in gated_matrix {
        assert!(rejected_with(Target::HirGo, body, MATRIX_ISSUE), "`{body}`");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_emits_the_lifted_register_forms() {
    for body in LIFTED.iter().chain(LIFTED_MATRIX) {
        let found = issues(Target::HirRust, body);
        assert!(
            !found
                .iter()
                .any(|issue| issue == VECTOR_ISSUE || issue == MATRIX_ISSUE),
            "`{body}`: {found:?}"
        );
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_and_haskell_refuse_unowned_lifts_while_python_emits() {
    for target in [Target::HirSwift, Target::HirHaskell, Target::HirPython] {
        for body in LIFTED.iter().chain(LIFTED_MATRIX) {
            let session = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(target)
                    .with_dev_locale_root(),
            );
            let source = format!("incipit {{\n{PRELUDE}{body}\n}}\n");
            let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
            if target == Target::HirPython {
                assert!(
                    result.output.is_some(),
                    "{target:?} `{body}` did not emit: {:?}",
                    result.diagnostics
                );
            } else {
                assert!(result.output.is_none(), "{target:?} `{body}` emitted code");
            }
        }
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemission_keeps_the_lifted_register_forms() {
    for body in LIFTED.iter().chain(LIFTED_MATRIX) {
        let found = issues(Target::HirFaber, body);
        assert!(
            !found
                .iter()
                .any(|issue| issue == VECTOR_ISSUE || issue == MATRIX_ISSUE),
            "`{body}`: {found:?}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn register_with_register_plus_keeps_its_rust_emitter() {
    for body in [
        "sit vector<f32, magnitudo 3> r ← a + b",
        "sit matrix<f32, [2, 2]> r ← m + n",
        "sit matrix<f32, [2, 2]> r ← m ⊙ n",
    ] {
        let found = issues(Target::HirRust, body);
        assert!(
            !found
                .iter()
                .any(|issue| issue == VECTOR_ISSUE || issue == MATRIX_ISSUE),
            "`{body}`: {found:?}"
        );
    }
}
