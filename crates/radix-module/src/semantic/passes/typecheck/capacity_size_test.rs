//! Capacity slots take `size`: `queue<T, size N>`,
//! `stack<T, size N>`, `string<size N>` and `ascii<size N>`.
//!
//! The bare forms `queue<T, 4>`, `stack<T, 4>`, `string<4>` and `ascii<4>` are
//! retired by name (`SEM008 capacity_needs_size`), like the list's bare count.
//! The `_` hole stays bare.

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

fn refused(source: &str, issue: &str) {
    let diagnostics = english(source);
    assert!(
        has_issue(&diagnostics, issue),
        "expected error issue {issue:?}, got: {diagnostics:?}",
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
