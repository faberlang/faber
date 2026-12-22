//! Specialization budget and key-reuse tests for field-walking generic templates.

use super::field_walk_specialize::{
    MAX_FIELD_WALK_MONOMORPHIZATIONS, MAX_FIELD_WALK_SPECIALIZATION_DEPTH,
};
use crate::test_support;
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;

fn field_walk_calls_source(count: usize) -> String {
    let mut source = String::from(
        "functio count_fields<T>(T res) → signatus {\n    varia signatus n ← 0\n    itera ex res apud [k] sit v {\n        n ← n + 1\n    }\n    redde n\n}\n\nincipit {\n",
    );
    for i in 0..count {
        source.push_str(&format!(
            "    sit ratio<f{i}: signatus> r{i} ← ratio<f{i}: signatus> {{ f{i} = {i} }}\n    sit signatus c{i} ← count_fields(r{i})\n"
        ));
    }
    source.push_str("}\n");
    source
}

fn count_field_walk_instances(hir: &radix_hir::HirModule) -> usize {
    hir.items
        .iter()
        .filter(|item| {
            matches!(
                &item.kind,
                HirItemKind::Function(func) if func.field_walk_instance
            )
        })
        .count()
}

/// Over 100 distinct concrete record shapes calling a field-walking generic
/// function in one module must specialize cleanly under the raised budget.
#[test]
fn field_walk_specialize_admits_over_100_distinct_record_shapes() {
    let source = field_walk_calls_source(120);
    let result = test_support::analyze_source_la(&source);
    assert!(
        result.is_ok(),
        "expected 120 distinct field-walk specializations to succeed, got: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    assert_eq!(count_field_walk_instances(hir), 120);
}

/// Same-key recursion reuses its materialized instance without spending extra budget.
#[test]
fn field_walk_specialize_same_key_recursion_reuses_instance() {
    let result = test_support::analyze_source_la(
        r#"
functio walk<T>(T res, bivalens again) → signatus {
    varia signatus n ← 0
    itera ex res apud [k] sit v {
        n ← n + 1
    }
    si again {
        redde walk(res, falsum)
    }
    redde n
}

incipit {
    sit ratio<a: signatus> r ← ratio<a: signatus> { a = 1 }
    sit signatus n ← walk(r, verum)
}
"#,
    );
    assert!(
        result.is_ok(),
        "same-key recursive field walk must reuse its instance, got: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    assert_eq!(count_field_walk_instances(hir), 1);
}

/// The 1,025th distinct field-walk key in one module still triggers the budget guard.
#[test]
fn field_walk_specialize_enforces_raised_monomorphization_budget() {
    let source = field_walk_calls_source(MAX_FIELD_WALK_MONOMORPHIZATIONS + 1);
    let result = test_support::analyze_source_la(&source);
    assert!(
        !result.is_ok(),
        "expected {} distinct field-walk specializations to exceed budget",
        MAX_FIELD_WALK_MONOMORPHIZATIONS + 1
    );
    assert!(
        result.result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id == Some(DiagnosticId::ForLoopCampiTemplateCallUnresolved)
        }),
        "expected ForLoopCampiTemplateCallUnresolved (E0922), got: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    assert_eq!(
        count_field_walk_instances(hir),
        MAX_FIELD_WALK_MONOMORPHIZATIONS
    );
}

/// Infinite polymorphic recursion (wrapping `T` into a larger record on every
/// recursive call) terminates cleanly at the specialization depth guard.
#[test]
fn field_walk_specialize_stops_polymorphic_recursion_at_depth_guard() {
    let result = test_support::analyze_source_la(
        r#"
functio grow<T>(T res) → signatus {
    varia signatus n ← 0
    itera ex res apud [k] sit v {
        sit ratio<inner: T> next ← ratio<inner: T> { inner = res }
        n ← n + grow(next)
    }
    redde n
}

incipit {
    sit ratio<a: signatus> r ← ratio<a: signatus> { a = 1 }
    sit signatus n ← grow(r)
}
"#,
    );
    assert!(
        !result.is_ok(),
        "polymorphic recursion must be stopped by the specialization depth guard"
    );
    assert!(
        result.result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id == Some(DiagnosticId::ForLoopCampiTemplateCallUnresolved)
        }),
        "expected ForLoopCampiTemplateCallUnresolved (E0922), got: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    assert_eq!(
        count_field_walk_instances(hir),
        MAX_FIELD_WALK_SPECIALIZATION_DEPTH
    );
}
