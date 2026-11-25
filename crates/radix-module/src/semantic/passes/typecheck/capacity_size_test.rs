//! Every count slot uses the explicit `size` marker, including its inference hole.
//!
//! Bare numbers and names keep their existing `*_needs_size` diagnostics; a bare `_`
//! in a count slot is retired by `capacity_hole_requires_size`. Type holes stay bare.

use crate::driver::AnalyzeRequest;
use crate::{Config, Target};

fn english(source: &str) -> Vec<crate::Diagnostic> {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .unwrap_or_else(|err| panic!("installed en pack should load: {err:?}"));
    let session = crate::driver::Session::new(
        Config::new()
            .with_locale_pack(pack)
            .with_target(Target::HirRust),
    );
    match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

fn has_issue(diagnostics: &[crate::Diagnostic], issue: &str) -> bool {
    diagnostics.iter().any(|diagnostic| {
        diagnostic.is_error()
            && diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue)
    })
}

fn accepted(source: &str) {
    let diagnostics = english(source);
    assert!(
        !diagnostics.iter().any(crate::Diagnostic::is_error),
        "expected accepted source, got: {diagnostics:?}",
    );
}

fn refused(source: &str, issue: &str) {
    let diagnostics = english(source);
    assert!(
        has_issue(&diagnostics, issue),
        "expected error issue {issue:?}, got: {diagnostics:?}",
    );
}

#[test]
fn inferred_count_holes_require_the_size_marker() {
    refused(
        "fn f(list<int, _> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
    refused(
        "fn f(queue<int, _> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
    refused(
        "fn f(stack<int, _> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
    refused(
        "fn f(string<_> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
    refused(
        "fn f(ascii<_> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
    refused(
        "fn f(vector<f32, _> xs) → int { return 0 }\nmain { print 1 }",
        "capacity_hole_requires_size",
    );
}

#[test]
fn marked_holes_are_count_holes_and_type_holes_stay_bare() {
    accepted(
        "fn l(list<int, size _> xs) → int { return 0 }\nfn q(queue<int, size _> xs) → int { return 0 }\nfn s(stack<int, size _> xs) → int { return 0 }\nfn t(string<size _> xs) → int { return 0 }\nfn a(ascii<size _> xs) → int { return 0 }\nfn v(vector<f32, size _> xs) → int { return 0 }\nfn shape(tensor<f32, [_]> xs) → int { return 0 }\nfn id<T>(T x) → T { return x }\nfn accept(list<_> xs) → int { return 0 }\nmain { let _ x ← 1\n print id<_>(x) }",
    );
}

#[test]
fn a_bare_capacity_is_retired_by_name() {
    refused("main { mut queue<int, 4> q ← empty\n print q.length() }", "capacity_needs_size");
    refused("main { mut stack<int, 4> s ← empty\n print s.length() }", "capacity_needs_size");
    refused(
        r#"main { let string<8> t ← "a" ↦ string<8>
 print t }"#,
        "capacity_needs_size",
    );
    refused("main { let ascii<4> c ← 'x'\n print c }", "capacity_needs_size");
    refused(
        "fn depth<size N>(queue<int, N> q) → int { return 0 }\nmain { print 1 }",
        "capacity_needs_size",
    );
    refused(
        "fn width<size N>(ascii<N> a) → int { return 0 }\nmain { print 1 }",
        "capacity_needs_size",
    );
}
