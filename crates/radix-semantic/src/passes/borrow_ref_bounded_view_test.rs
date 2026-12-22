#![cfg(feature = "private-tests")]
//! `ref` views over bounded buffers: the bind rules over bounded
//! kinds (lists, `string`, `ascii`, queue, and stack).
//!
//! A `ref` view accepts reads and `for from` iteration through it; a write or
//! mutating receiver through it is refused, a write to the view's source is
//! refused while the view is live (straight-line or inside a loop over the
//! view) and accepted after the view's last use, and a whole-value transfer
//! of the source — an `own` bind or an `own` call argument — is refused while
//! the view is live and accepted after its last use. Register-class
//! `vector`/`matrix` keep refusing the marker outright. Assertions use
//! diagnostic codes and issue slugs.

use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;

fn error_diagnostics(source: &str) -> Vec<(&'static str, Option<DiagnosticId>)> {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let analyzed = analyze_source_with_config(source, config);
    if std::env::var_os("FABER_TEST_DUMP").is_some() {
        eprintln!(
            "=== source ===\n{source}=== diagnostics ===\n{:?}\n",
            analyzed.diagnostics
        );
    }
    analyzed
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| {
            (
                crate::catalog_semantic::semantic_spec(d.kind).code,
                d.diagnostic_id,
            )
        })
        .collect()
}

/// One bounded kind: the type spelling, a literal initializer, a read through
/// a view of it, a write to a `mut` local of it, and the through-view write
/// with the diagnostic it must report. A kind with no index-assign uses its
/// mutating method for both writes.
struct Kind {
    label: &'static str,
    ty: &'static str,
    init: &'static str,
    read_b: &'static str,
    write_a: &'static str,
    write_b: &'static str,
    write_b_diag: (&'static str, Option<DiagnosticId>),
}

const KINDS: [Kind; 7] = [
    Kind {
        label: "bounded list",
        ty: "list<signed, size 4>",
        init: "[1, 2]",
        read_b: "print b[0]",
        write_a: "a[0] ← 9",
        write_b: "b[0] ← 9",
        write_b_diag: ("SEM056", Some(DiagnosticId::AssignThroughRef)),
    },
    Kind {
        label: "bounded string",
        ty: "string<size 8>",
        init: "\"abcdefgh\" ↦ string<size 8>",
        read_b: "print b.length()",
        write_a: "a[0] ← 'x'",
        write_b: "b[0] ← 'x'",
        write_b_diag: ("SEM056", Some(DiagnosticId::AssignThroughRef)),
    },
    Kind {
        label: "bounded ascii",
        ty: "ascii<size 8>",
        init: "'abcdefgh'",
        read_b: "print b.length()",
        write_a: "a[0] ← 'x'",
        write_b: "b[0] ← 'x'",
        write_b_diag: ("SEM056", Some(DiagnosticId::AssignThroughRef)),
    },
    Kind {
        label: "bounded queue",
        ty: "queue<signed, size 2>",
        init: "empty",
        read_b: "print b.length()",
        write_a: "a.append(1)",
        write_b: "b.append(1)",
        write_b_diag: ("SEM056", Some(DiagnosticId::MutatingReceiverThroughRef)),
    },
    Kind {
        label: "ranged list",
        ty: "list<signed, size 0 ‥ 4>",
        init: "[1, 2]",
        read_b: "print b.length()",
        write_a: "a[0] ← 9",
        write_b: "b[0] ← 9",
        write_b_diag: ("SEM056", Some(DiagnosticId::AssignThroughRef)),
    },
    Kind {
        label: "bounded stack",
        ty: "stack<signed, size 2>",
        init: "empty",
        read_b: "print b.length()",
        write_a: "a.append(1)",
        write_b: "b.append(1)",
        write_b_diag: ("SEM056", Some(DiagnosticId::MutatingReceiverThroughRef)),
    },
    Kind {
        label: "bounded byte list",
        ty: "list<b8, size 4>",
        init: "|01 02| ↦ list<b8, size 4>",
        read_b: "print b.length()",
        write_a: "a.append(9 ↦ u8)",
        write_b: "b.append(9 ↦ u8)",
        write_b_diag: ("SEM056", Some(DiagnosticId::MutatingReceiverThroughRef)),
    },
];

/// A program with a whole-value `own` sink for the kind plus a `main` that
/// declares `mut <ty> a` and runs `body`.
fn scenario(kind: &Kind, body: &[String]) -> String {
    let mut s = format!(
        "fn swallow(own {} xs) → void {{ print xs.length() }}\nmain {{\n    mut {} a ← {}\n",
        kind.ty, kind.ty, kind.init
    );
    for line in body {
        s += "    ";
        s += line;
        s += "\n";
    }
    s += "}\n";
    s
}

fn view_bind(kind: &Kind) -> String {
    format!("ref {} b ← a", kind.ty)
}

#[test]
fn reads_through_the_ref_view_are_accepted() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                kind.read_b.to_owned(),
                "print a.length()".to_owned(),
            ],
        );
        let found = error_diagnostics(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn writes_through_the_ref_view_are_refused() {
    for kind in &KINDS {
        let src = scenario(kind, &[view_bind(kind), kind.write_b.to_owned()]);
        assert_eq!(
            error_diagnostics(&src),
            [kind.write_b_diag],
            "{}",
            kind.label
        );
    }
    // The bounded list also has a mutating method: the mutator through the
    // view is refused like on the other kinds.
    let list = &KINDS[0];
    let src = scenario(list, &[view_bind(list), "b.append(4)".to_owned()]);
    assert_eq!(
        error_diagnostics(&src),
        [("SEM056", Some(DiagnosticId::MutatingReceiverThroughRef))]
    );
}

#[test]
fn list_append_obeys_the_view_region() {
    let list = &KINDS[0];
    let while_live = scenario(
        list,
        &[
            view_bind(list),
            "a.append(3)".to_owned(),
            list.read_b.to_owned(),
        ],
    );
    assert_eq!(
        error_diagnostics(&while_live),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );
    let after_last_use = scenario(
        list,
        &[
            view_bind(list),
            list.read_b.to_owned(),
            "a.append(3)".to_owned(),
        ],
    );
    assert!(error_diagnostics(&after_last_use).is_empty());
}

#[test]
fn queue_remove_first_obeys_the_view_region() {
    let queue = &KINDS[3];
    let through_view = scenario(queue, &[view_bind(queue), "b.remove_first()".to_owned()]);
    assert_eq!(
        error_diagnostics(&through_view),
        [("SEM056", Some(DiagnosticId::MutatingReceiverThroughRef))]
    );
    let while_live = scenario(
        queue,
        &[
            view_bind(queue),
            "a.remove_first()".to_owned(),
            queue.read_b.to_owned(),
        ],
    );
    assert_eq!(
        error_diagnostics(&while_live),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );
    let after_last_use = scenario(
        queue,
        &[
            view_bind(queue),
            queue.read_b.to_owned(),
            "a.remove_first()".to_owned(),
        ],
    );
    assert!(error_diagnostics(&after_last_use).is_empty());
}

#[test]
fn a_source_write_while_the_view_is_live_is_refused() {
    for kind in &KINDS {
        // The write sits before the view's later read, so the borrow is still
        // live at the write.
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                kind.write_a.to_owned(),
                kind.read_b.to_owned(),
            ],
        );
        assert_eq!(
            error_diagnostics(&src),
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{}",
            kind.label
        );
    }
}

#[test]
fn a_source_write_inside_a_loop_over_the_view_is_refused() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                format!("for from b let x {{ {} }}", kind.write_a),
            ],
        );
        assert_eq!(
            error_diagnostics(&src),
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{}",
            kind.label
        );
    }
}

#[test]
fn a_source_write_after_the_view_last_use_is_accepted() {
    for kind in &KINDS {
        // The read is the view's last use, so the write after it is legal.
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                kind.read_b.to_owned(),
                kind.write_a.to_owned(),
            ],
        );
        let found = error_diagnostics(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn a_source_write_after_a_loop_over_the_view_is_accepted() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                "for from b let x { print x }".to_owned(),
                kind.write_a.to_owned(),
            ],
        );
        let found = error_diagnostics(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn an_own_bind_of_the_source_while_the_view_is_live_is_refused() {
    for kind in &KINDS {
        // The view is read after the bind attempt, so it is live at the bind.
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                format!("let {} c ← own a", kind.ty),
                kind.read_b.to_owned(),
            ],
        );
        assert_eq!(
            error_diagnostics(&src),
            [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))],
            "{}",
            kind.label
        );
    }
}

#[test]
fn an_own_argument_of_the_source_while_the_view_is_live_is_refused() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                "swallow(own a)".to_owned(),
                kind.read_b.to_owned(),
            ],
        );
        assert_eq!(
            error_diagnostics(&src),
            [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))],
            "{}",
            kind.label
        );
    }
}

#[test]
fn an_own_bind_after_the_view_last_use_is_accepted() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                kind.read_b.to_owned(),
                format!("let {} c ← own a", kind.ty),
                "print c.length()".to_owned(),
            ],
        );
        let found = error_diagnostics(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn an_own_argument_after_the_view_last_use_is_accepted() {
    for kind in &KINDS {
        let src = scenario(
            kind,
            &[
                view_bind(kind),
                kind.read_b.to_owned(),
                "swallow(own a)".to_owned(),
            ],
        );
        let found = error_diagnostics(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn ref_over_a_scalar_vector_or_matrix_is_still_refused() {
    let scalar = "main {\n    let signed a ← 1\n    ref signed b ← a\n    print b\n}\n";
    assert_eq!(
        error_diagnostics(scalar),
        [("SEM008", Some(DiagnosticId::ScalarAccessMarker))]
    );
    let vector = "main {\n    let vf32[3] a ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n    ref vf32[3] v ← a\n    print v[0]\n}\n";
    assert_eq!(
        error_diagnostics(vector),
        [("SEM008", Some(DiagnosticId::ScalarAccessMarker))]
    );
    let matrix = "main {\n    let mf32[2, 2] a ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>\n    ref mf32[2, 2] m ← a\n    print m[[0, 0]]\n}\n";
    assert_eq!(
        error_diagnostics(matrix),
        [("SEM008", Some(DiagnosticId::ScalarAccessMarker))]
    );
}

/// The alternate write shapes are rejected even on mutable source values.
/// A queue ref also gets the borrow diagnostic, but that does not make queue
/// indexing a valid operation.
#[test]
fn unsupported_neighboring_write_shapes_are_refused() {
    for kind in [&KINDS[1], &KINDS[2]] {
        let source = scenario(kind, &["a.append('x')".to_owned()]);
        assert_eq!(
            error_diagnostics(&source),
            [("SEM004", Some(DiagnosticId::UnknownMethod))],
            "{} source",
            kind.label
        );
        let view = scenario(kind, &[view_bind(kind), "b.append('x')".to_owned()]);
        assert_eq!(
            error_diagnostics(&view),
            [("SEM004", Some(DiagnosticId::UnknownMethod))],
            "{} view",
            kind.label
        );
    }
    let queue = &KINDS[3];
    let source = scenario(queue, &["a[0] ← 9".to_owned()]);
    assert_eq!(
        error_diagnostics(&source),
        [("SEM011", Some(DiagnosticId::IndexingRequiresArrayOrMap))]
    );
    let view = scenario(queue, &[view_bind(queue), "b[0] ← 9".to_owned()]);
    assert_eq!(
        error_diagnostics(&view),
        [
            ("SEM011", Some(DiagnosticId::IndexingRequiresArrayOrMap)),
            ("SEM056", Some(DiagnosticId::AssignThroughRef))
        ]
    );
}

#[test]
fn chained_ref_view_keeps_source_frozen_until_last_use() {
    for kind in &KINDS {
        let bind_c = format!("ref {} c ← b", kind.ty);
        let read_c = kind.read_b.replace('b', "c");
        let live = scenario(
            kind,
            &[
                view_bind(kind),
                bind_c.clone(),
                kind.write_a.to_owned(),
                read_c.clone(),
            ],
        );
        let found = error_diagnostics(&live);
        assert!(
            found
                .iter()
                .any(|d| *d == ("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(
            kind,
            &[view_bind(kind), bind_c, read_c, kind.write_a.to_owned()],
        );
        let dead_found = error_diagnostics(&dead);
        assert!(dead_found.is_empty(), "{}: {dead_found:?}", kind.label);
    }
}

#[test]
fn inferred_ref_view_keeps_source_frozen_until_last_use() {
    for kind in &KINDS {
        let read_c = kind.read_b.replace('b', "c");
        let live = scenario(
            kind,
            &[
                view_bind(kind),
                "let _ c ← b".into(),
                kind.write_a.into(),
                read_c.clone(),
            ],
        );
        let found = error_diagnostics(&live);
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(
            kind,
            &[
                view_bind(kind),
                "let _ c ← b".into(),
                read_c,
                kind.write_a.into(),
            ],
        );
        let found = error_diagnostics(&dead);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn inferred_ref_view_remains_read_only() {
    for kind in &KINDS {
        let write_c = kind.write_b.replace('b', "c");
        let source = scenario(kind, &[view_bind(kind), "let _ c ← b".into(), write_c]);
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&kind.write_b_diag),
            "{}: {found:?}",
            kind.label
        );
    }
}

#[test]
fn inferred_ref_view_blocks_source_move_until_last_use() {
    for kind in &KINDS {
        let read_c = kind.read_b.replace('b', "c");
        let live = scenario(
            kind,
            &[
                view_bind(kind),
                "let _ c ← b".into(),
                "swallow(own a)".into(),
                read_c.clone(),
            ],
        );
        let found = error_diagnostics(&live);
        assert!(
            found.contains(&("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(
            kind,
            &[
                view_bind(kind),
                "let _ c ← b".into(),
                read_c,
                "swallow(own a)".into(),
            ],
        );
        let found = error_diagnostics(&dead);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn mutable_inferred_bounded_view_store_is_refused() {
    for kind in &KINDS {
        let source = scenario(kind, &[view_bind(kind), "mut _ c ← b".into()]);
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{}: {found:?}",
            kind.label
        );
    }
}

#[test]
fn inferred_bounded_view_retains_ref_type_in_hir() {
    let result = crate::test_support::analyze_source_la(
        r"
incipit {
    varia lista<signatus, magnitudo 4> a ← [1, 2]
    de lista<signatus, magnitudo 4> b ← a
    sit _ c ← b
    nota c[0]
}
",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let locals = crate::test_support::entry_local_tys(&result);
    assert_eq!(locals.len(), 3);
    assert!(result.types.is_ref_view(locals[1]));
    assert!(result.types.is_ref_view(locals[2]));
    assert!(result.types.is_bounded_buffer(locals[2]));
}

#[test]
fn inferred_unbounded_and_class_ref_bindings_remain_accepted() {
    for source in [
        "fn inspect(ref list<signed> b) → void {\n let _ c ← b\n print c.length()\n}\nmain {}",
        "class Cell { mut signed value }\nfn inspect(ref Cell b) → void {\n let _ c ← b\n print c.value\n}\nmain {}",
    ] {
        let found = error_diagnostics(source);
        assert!(found.is_empty(), "{source}: {found:?}");
    }
}

#[test]
fn typed_plain_bounded_view_bind_still_needs_marker() {
    let kind = &KINDS[0];
    let source = scenario(kind, &[view_bind(kind), format!("let {} c ← b", kind.ty)]);
    let found = error_diagnostics(&source);
    assert!(
        found
            .iter()
            .any(|d| d.1 == Some(DiagnosticId::ExplicitValueNeedsMarker)),
        "{found:?}"
    );
}

#[test]
fn chained_ref_view_blocks_source_move_until_last_use() {
    for kind in &KINDS {
        let bind_c = format!("ref {} c ← b", kind.ty);
        let read_c = kind.read_b.replace('b', "c");
        let move_a = "swallow(own a)".to_owned();
        let live = scenario(
            kind,
            &[
                view_bind(kind),
                bind_c.clone(),
                move_a.clone(),
                read_c.clone(),
            ],
        );
        let found = error_diagnostics(&live);
        assert!(
            found
                .iter()
                .any(|d| *d == ("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(kind, &[view_bind(kind), bind_c, read_c, move_a]);
        let dead_found = error_diagnostics(&dead);
        assert!(dead_found.is_empty(), "{}: {dead_found:?}", kind.label);
    }
}

#[test]
fn bounded_ref_view_closure_capture_reports_name() {
    for kind in &KINDS {
        let source = scenario(
            kind,
            &[
                view_bind(kind),
                format!("let () → void read ← fn () → void {{ {} }}", kind.read_b),
                "read()".to_owned(),
            ],
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(&source, config);
        assert!(
            result.diagnostics.iter().any(|d| {
                crate::catalog_semantic::semantic_spec(d.kind).code == "SEM054"
                    && d.diagnostic_id == Some(DiagnosticId::RefViewEscapeClosure)
                    && d.args
                        .iter()
                        .any(|arg| arg.name == "name" && arg.value == "b")
            }),
            "{}: {:?}",
            kind.label,
            result.diagnostics
        );
    }
}

#[test]
fn nested_bounded_view_capture_is_refused_but_closure_local_is_not() {
    let nested = "main {
    mut list<signed, size 4> a ← [1]
    ref list<signed, size 4> b ← a
    let () → void outer ← fn () → void {
        let () → signed inner ← fn () → signed ∴ b[0]
        print inner()
    }
    outer()
}
";
    let found = error_diagnostics(nested);
    assert_eq!(
        found
            .iter()
            .filter(|d| **d == ("SEM054", Some(DiagnosticId::RefViewEscapeClosure)))
            .count(),
        2,
        "{found:?}"
    );
    let local = "main {
    let () → signed read ← fn () → signed {
        mut list<signed, size 4> a ← [1]
        ref list<signed, size 4> b ← a
        return b[0]
    }
    print read()
}
";
    let found = error_diagnostics(local);
    assert!(
        !found
            .iter()
            .any(|d| *d == ("SEM054", Some(DiagnosticId::RefViewEscapeClosure))),
        "{found:?}"
    );
}

#[test]
fn bounded_ref_parameter_closure_capture_reports_name() {
    for kind in &KINDS {
        let source = format!(
            "fn inspect(ref {} b) → void {{\n    let () → void read ← fn () → void {{ {} }}\n    read()\n}}\nmain {{}}\n",
            kind.ty, kind.read_b
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(&source, config);
        assert!(
            result.diagnostics.iter().any(|d| {
                crate::catalog_semantic::semantic_spec(d.kind).code == "SEM054"
                    && d.diagnostic_id == Some(DiagnosticId::RefViewEscapeClosure)
                    && d.args
                        .iter()
                        .any(|arg| arg.name == "name" && arg.value == "b")
            }),
            "{}: {:?}",
            kind.label,
            result.diagnostics
        );
    }
    let source = "fn inspect(ref list<signed> b) → void {\n    let () capture → void read ← fn () capture → void { print b.length() }\n    read()\n}\nmain {}\n";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn nested_closure_captures_bounded_ref_closure_parameter() {
    for kind in &KINDS {
        let source = format!(
            "main {{\n    let _ outer ← fn (ref {} b) → void {{\n        let () → void inner ← fn () → void {{ {} }}\n        inner()\n    }}\n}}\n",
            kind.ty, kind.read_b
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(&source, config);
        let captures: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| {
                crate::catalog_semantic::semantic_spec(d.kind).code == "SEM054"
                    && d.diagnostic_id == Some(DiagnosticId::RefViewEscapeClosure)
                    && d.args
                        .iter()
                        .any(|arg| arg.name == "name" && arg.value == "b")
            })
            .collect();
        assert_eq!(
            captures.len(),
            1,
            "{}: {:?}",
            kind.label,
            result.diagnostics
        );
    }
    let unbounded = "main {\n    let _ outer ← fn (ref list<signed> b) → void {\n        let () capture → void inner ← fn () capture → void { print b.length() }\n        inner()\n    }\n}\n";
    let unbounded_found = error_diagnostics(unbounded);
    assert!(unbounded_found.is_empty(), "{unbounded_found:?}");
    let direct =
        "main {\n    let _ read ← fn (ref list<signed, size 4> b) → void { print b[0] }\n}\n";
    let direct_found = error_diagnostics(direct);
    assert!(direct_found.is_empty(), "{direct_found:?}");
}

#[test]
fn bounded_view_return_requires_parameter_roots_and_ref_return() {
    for kind in &KINDS {
        let local = format!(
            "fn make() → ref {} {{\n    let {} a ← {}\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            error_diagnostics(&local),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{}",
            kind.label
        );
        let param = format!(
            "fn identity(ref {} a) → ref {} {{\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty
        );
        let param_found = error_diagnostics(&param);
        assert!(param_found.is_empty(), "{}: {param_found:?}", kind.label);
        let unmarked = format!(
            "fn identity(ref {} a) → {} {{\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty
        );
        let unmarked_found = error_diagnostics(&unmarked);
        assert!(
            unmarked_found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
            "{}: {unmarked_found:?}",
            kind.label
        );
    }
}

/// pages is a bounded buffer like the four KINDS but has no `.length()` or
/// index-assign, so it cannot join the shared scenario; its return-position
/// pair gets its own test. The admit shape mirrors the pages corpus case.
#[test]
fn pages_ref_view_return_follows_the_parameter_root_rule() {
    let direct =
        "fn id_generic<size N>(ref pages[N] x) → ref pages[N] {\n    return x\n}\nmain {}\n";
    let direct_found = error_diagnostics(direct);
    assert!(direct_found.is_empty(), "{direct_found:?}");
    let direct_unmarked =
        "fn id_generic<size N>(ref pages[N] x) → pages[N] {\n    return x\n}\nmain {}\n";
    let direct_unmarked_found = error_diagnostics(direct_unmarked);
    assert!(
        direct_unmarked_found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{direct_unmarked_found:?}"
    );
    let param = "fn identity(ref pages[4] a) → ref pages[4] {\n    ref pages[4] b ← a\n    return b\n}\nmain {}\n";
    let param_found = error_diagnostics(param);
    assert!(param_found.is_empty(), "{param_found:?}");
    let unmarked = "fn identity(ref pages[4] a) → pages[4] {\n    ref pages[4] b ← a\n    return b\n}\nmain {}\n";
    let unmarked_found = error_diagnostics(unmarked);
    assert!(
        unmarked_found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{unmarked_found:?}"
    );
}

/// The pages runtime case itself, not just its `id_generic` declaration: the
/// returned view and the `let ref p1 g ← id_generic<size 1>(a)` call that
/// binds it must both analyze clean, and so must the case's other view uses.
#[test]
fn pages_runtime_corpus_case_analyzes_cleanly() {
    let corpus =
        include_str!("../../../../corpus/behavior/pages/runtime-ops-and-conversions/main.fab");
    let source = corpus
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("text stdout section")
        .0;
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn bounded_view_return_reports_name_and_closure_uses_own_return_context() {
    let source = "fn make() → ref list<signed, size 4> {
    let list<signed, size 4> a ← [1]
    ref list<signed, size 4> b ← a
    return b
}
main {}";
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = analyze_source_with_config(source, config);
    assert!(
        result.diagnostics.iter().any(|d| {
            crate::catalog_semantic::semantic_spec(d.kind).code == "SEM054"
                && d.diagnostic_id == Some(DiagnosticId::RefViewEscapeReturn)
                && d.args
                    .iter()
                    .any(|arg| arg.name == "name" && arg.value == "b")
        }),
        "{:?}",
        result.diagnostics
    );

    let closure = "main {
    let _ id ← fn (ref list<signed, size 4> a) → ref list<signed, size 4> ∴ a
}";
    let closure_found = error_diagnostics(closure);
    assert!(closure_found.is_empty(), "{closure_found:?}");
}

#[test]
fn repointing_bounded_ref_view_freezes_new_source_until_last_use() {
    for kind in &KINDS {
        let write_other = kind.write_a.replacen('a', "other", 1);
        let read_cur = kind.read_b.replacen('b', "cur", 1);
        let bind_other = format!("mut {} other ← {}", kind.ty, kind.init);
        let bind_cur = format!("ref {} cur ← a", kind.ty);

        let while_live = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                "cur ← other".to_owned(),
                write_other.clone(),
                read_cur.clone(),
            ],
        );
        assert_eq!(
            error_diagnostics(&while_live),
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{} write while live",
            kind.label
        );

        let after_last_use = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                "cur ← other".to_owned(),
                read_cur.clone(),
                write_other,
            ],
        );
        let found = error_diagnostics(&after_last_use);
        assert!(found.is_empty(), "{} after last use: {found:?}", kind.label);

        let own_while_live = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                "cur ← other".to_owned(),
                "swallow(own other)".to_owned(),
                read_cur.clone(),
            ],
        );
        assert_eq!(
            error_diagnostics(&own_while_live),
            [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))],
            "{} own while live",
            kind.label
        );

        let own_after_last_use = scenario(
            kind,
            &[
                bind_other,
                bind_cur,
                "cur ← other".to_owned(),
                read_cur,
                "swallow(own other)".to_owned(),
            ],
        );
        let found = error_diagnostics(&own_after_last_use);
        assert!(
            found.is_empty(),
            "{} own after last use: {found:?}",
            kind.label
        );
    }

    // Bounded stack uses mutating method `append` like bounded queue.
    let stack_live = "main {
    mut stack<signed, size 2> a ← empty
    mut stack<signed, size 2> other ← empty
    ref stack<signed, size 2> cur ← a
    cur ← other
    other.append(1)
    print cur.length()
}
";
    assert_eq!(
        error_diagnostics(stack_live),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );
    let stack_dead = "main {
    mut stack<signed, size 2> a ← empty
    mut stack<signed, size 2> other ← empty
    ref stack<signed, size 2> cur ← a
    cur ← other
    print cur.length()
    other.append(1)
}
";
    let stack_dead_found = error_diagnostics(stack_dead);
    assert!(stack_dead_found.is_empty(), "{stack_dead_found:?}");
}

#[test]
fn repointing_bounded_ref_view_through_chain_freezes_inherited_root() {
    for kind in &KINDS {
        let write_other = kind.write_a.replacen('a', "other", 1);
        let read_cur = kind.read_b.replacen('b', "cur", 1);
        let bind_other = format!("mut {} other ← {}", kind.ty, kind.init);
        let bind_v = format!("ref {} v ← other", kind.ty);
        let bind_cur = format!("ref {} cur ← a", kind.ty);

        let while_live = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_v.clone(),
                bind_cur.clone(),
                "cur ← v".to_owned(),
                write_other.clone(),
                read_cur.clone(),
            ],
        );
        assert_eq!(
            error_diagnostics(&while_live),
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{} chained repoint while live",
            kind.label
        );

        let after_last_use = scenario(
            kind,
            &[
                bind_other,
                bind_v,
                bind_cur,
                "cur ← v".to_owned(),
                read_cur,
                write_other,
            ],
        );
        let found = error_diagnostics(&after_last_use);
        assert!(
            found.is_empty(),
            "{} chained repoint after last use: {found:?}",
            kind.label
        );
    }
}

#[test]
fn repointing_bounded_ref_view_releases_prior_source_and_tracks_repoint_back() {
    let write_old_after_repoint = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    print cur[0]
    cur ← b
    a[0] ← 9
    print cur[0]
}
";
    let write_old_found = error_diagnostics(write_old_after_repoint);
    assert!(write_old_found.is_empty(), "{write_old_found:?}");

    let repoint_back_while_live = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    print cur[0]
    cur ← b
    print cur[0]
    cur ← a
    a[0] ← 10
    print cur[0]
}
";
    assert_eq!(
        error_diagnostics(repoint_back_while_live),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    let repoint_back_after_last_use = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    print cur[0]
    cur ← b
    print cur[0]
    cur ← a
    print cur[0]
    a[0] ← 10
}
";
    let repoint_back_found = error_diagnostics(repoint_back_after_last_use);
    assert!(repoint_back_found.is_empty(), "{repoint_back_found:?}");
}

#[test]
fn repointing_bounded_ref_view_in_branch_keeps_both_sources_borrowed_until_last_use() {
    let write_new_after_branch = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    if true {
        cur ← b
    }
    b[0] ← 9
    print cur[0]
}
";
    assert_eq!(
        error_diagnostics(write_new_after_branch),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    let write_old_after_branch = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    if true {
        cur ← b
    }
    a[0] ← 9
    print cur[0]
}
";
    assert_eq!(
        error_diagnostics(write_old_after_branch),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    let write_both_after_last_use = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> b ← [3, 4]
    ref list<signed, size 4> cur ← a
    if true {
        cur ← b
    }
    print cur[0]
    a[0] ← 9
    b[0] ← 8
}
";
    let write_both_found = error_diagnostics(write_both_after_last_use);
    assert!(write_both_found.is_empty(), "{write_both_found:?}");
}

#[test]
fn returning_bounded_ref_view_repointed_to_local_is_refused() {
    for kind in &KINDS {
        let straight = format!(
            "fn leak(ref {} p) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    cur ← local\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            error_diagnostics(&straight),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} straight-line repoint to local",
            kind.label
        );

        let conditional = format!(
            "fn leak(ref {} p, bool flag) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    if flag {{\n        cur ← local\n    }}\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            error_diagnostics(&conditional),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} conditional repoint to local",
            kind.label
        );

        let param_repoint = format!(
            "fn pick(ref {} p1, ref {} p2) → ref {} {{\n    ref {} cur ← p1\n    cur ← p2\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.ty
        );
        let found = error_diagnostics(&param_repoint);
        assert!(
            found.is_empty(),
            "{} repoint to another param: {found:?}",
            kind.label
        );

        let repoint_param_directly = format!(
            "fn leak_param(ref {} p) → ref {} {{\n    mut {} local ← {}\n    p ← local\n    return p\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init
        );
        assert_eq!(
            error_diagnostics(&repoint_param_directly),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} repoint ref param directly to local",
            kind.label
        );
    }
}

#[test]
fn loop_carried_bounded_ref_repoint_freezes_propagated_source_and_refuses_escape() {
    for kind in &KINDS {
        let write_other = kind.write_a.replacen('a', "other", 1);
        let read_v = kind.read_b.replacen('b', "v", 1);
        let bind_other = format!("mut {} other ← {}", kind.ty, kind.init);
        let bind_cur = format!("ref {} cur ← a", kind.ty);
        let bind_v = format!("ref {} v ← a", kind.ty);

        let while_live = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                bind_v.clone(),
                "mut signed i ← 0".to_owned(),
                "for ∞ while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                write_other.clone(),
                read_v.clone(),
            ],
        );
        assert_eq!(
            error_diagnostics(&while_live),
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{} loop-carried write while live",
            kind.label
        );

        let after_last_use = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                bind_v.clone(),
                "mut signed i ← 0".to_owned(),
                "for ∞ while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                read_v.clone(),
                write_other,
            ],
        );
        let found = error_diagnostics(&after_last_use);
        assert!(
            found.is_empty(),
            "{} loop-carried write after last use: {found:?}",
            kind.label
        );

        let own_while_live = scenario(
            kind,
            &[
                bind_other,
                bind_cur,
                bind_v,
                "mut signed i ← 0".to_owned(),
                "for ∞ while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                "swallow(own other)".to_owned(),
                read_v,
            ],
        );
        assert_eq!(
            error_diagnostics(&own_while_live),
            [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))],
            "{} loop-carried own while live",
            kind.label
        );

        let escape_return = format!(
            "fn leak(ref {} p) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    ref {} v ← p\n    for exclusive 2 {{\n        v ← cur\n        cur ← local\n    }}\n    return v\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty, kind.ty
        );
        assert_eq!(
            error_diagnostics(&escape_return),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} loop-carried escape return",
            kind.label
        );
    }

    // Multi-hop loop-carried propagation (`w ← v; v ← cur; cur ← other`).
    let multi_hop = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> other ← [3, 4]
    ref list<signed, size 4> cur ← a
    ref list<signed, size 4> v ← a
    ref list<signed, size 4> w ← a
    for exclusive 3 {
        w ← v
        v ← cur
        cur ← other
    }
    other[0] ← 9
    print w[0]
}
";
    assert_eq!(
        error_diagnostics(multi_hop),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    // Loop back-edge write before lexically-later re-point (`other[0] ← 9; print cur[0]; cur ← other`).
    let back_edge_write = "main {
    mut list<signed, size 4> a ← [1, 2]
    mut list<signed, size 4> other ← [3, 4]
    ref list<signed, size 4> cur ← a
    for exclusive 2 {
        other[0] ← 9
        print cur[0]
        cur ← other
    }
}
";
    assert_eq!(
        error_diagnostics(back_edge_write),
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );
}

#[test]
fn unbounded_and_class_ref_captures_are_not_bounded_view_escapes() {
    let sources = [
        "fn inspect(ref list<signed, [1 … ∞]> b) → void {\n    let () capture → void read ← fn () capture → void { print b.length() }\n    read()\n}\nmain {}\n",
        "fn inspect(ref list<signed> b) → void {\n    let () capture → void read ← fn () capture → void { print b.length() }\n    read()\n}\nmain {}\n",
        "class Cell {\n    mut signed value\n}\nfn inspect(ref Cell b) → void {\n    let () capture → void read ← fn () capture → void { print b.value }\n    read()\n}\nmain {}\n",
    ];
    for source in sources {
        let found = error_diagnostics(source);
        assert!(found.is_empty(), "{found:?}");
    }
}

#[test]
fn bounded_view_store_assignment_is_refused_but_repoint_is_allowed() {
    for kind in &KINDS {
        let store = scenario(
            kind,
            &[
                view_bind(kind),
                format!("mut {} dst ← {}", kind.ty, kind.init),
                "dst ← b".to_owned(),
            ],
        );
        let found = error_diagnostics(&store);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{}: {found:?}",
            kind.label
        );
        assert!(
            !found
                .iter()
                .any(|(_, id)| *id == Some(DiagnosticId::ExplicitValueNeedsMarker)),
            "{}: {found:?}",
            kind.label
        );
        let repoint = scenario(
            kind,
            &[
                view_bind(kind),
                format!("ref {} cur ← a", kind.ty),
                "cur ← b".to_owned(),
                "print cur.length()".to_owned(),
            ],
        );
        let found = error_diagnostics(&repoint);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn bounded_view_store_field_and_parameter_use_escape_diagnostic() {
    let sources = [
        "class Holder { mut list<signed, size 4> values }\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut Holder h ← Holder { values = [2] }\n    h.values ← b\n}",
        "fn use_view(ref list<signed, size 4> b) → void {\n    mut list<signed, size 4> dst ← [2]\n    dst ← b\n}\nmain {}",
    ];
    for source in sources {
        let found = error_diagnostics(source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{found:?}"
        );
        assert!(
            !found
                .iter()
                .any(|(_, id)| *id == Some(DiagnosticId::ExplicitValueNeedsMarker)),
            "{found:?}"
        );
    }
    let ordinary = "main {\n    let list<signed, size 4> a ← [1]\n    mut list<signed, size 4> dst ← [2]\n    dst ← a\n}";
    let found = error_diagnostics(ordinary);
    assert!(
        found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::ExplicitValueNeedsMarker)),
        "{found:?}"
    );
}

#[test]
fn bounded_view_store_own_init_and_call_are_refused() {
    for kind in &KINDS {
        for action in [
            format!("let {} c ← own b", kind.ty),
            "swallow(own b)".to_owned(),
        ] {
            let source = scenario(kind, &[view_bind(kind), action.clone()]);
            let found = error_diagnostics(&source);
            assert!(
                found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
                "{} {action}: {found:?}",
                kind.label
            );
            if action.starts_with("swallow") {
                assert!(
                    found
                        .iter()
                        .any(|(_, id)| *id == Some(DiagnosticId::RefToMutOrOwnPosition)),
                    "{}: {found:?}",
                    kind.label
                );
            }
        }
    }
}

#[test]
fn bounded_view_store_conversion_aggregate_and_parameter_name() {
    let cases = [
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut list<signed, size 4> dst ← [2]\n    dst ↤ b\n}",
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let _ values ← [b]\n}",
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let tuple<list<signed, size 4>, signed> values ← [b, 1]\n}",
        "class Holder { mut list<signed, size 4> values }\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut Holder h ← Holder { values = [2] }\n    h.values ← b\n}",
        "fn use_view(ref list<signed, size 4> b) → void {\n    mut list<signed, size 4> dst ← [2]\n    dst ← b\n}\nmain {}",
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut list<list<signed, size 4>> values ← []\n    values.append(b)\n}",
    ];
    for source in cases {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::RefViewEscapeStore))
            .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "name" && arg.value == "b")
        );
        assert_eq!(
            diagnostic.issue(),
            Some("ref_view_escape_store"),
            "{source}"
        );
        assert_eq!(
            crate::catalog_semantic::semantic_help_for_id(
                diagnostic.diagnostic_id,
                diagnostic.kind,
                &diagnostic.args,
            )
            .as_deref(),
            Some("keep the view in a local ref binding instead of storing it"),
            "{source}"
        );
    }
}

#[test]
fn bounded_view_store_does_not_reject_scalar_reads_or_unbounded_refs() {
    let cases = [
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let _ values ← [b[0]]\n    print values[0]\n}",
        "main {\n    let list<signed> a ← [1]\n    ref list<signed> b ← a\n    mut list<signed> c ← []\n    c ← b\n    print c.length()\n}",
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let list<signed, size 4> c ← copy b\n    print c[0]\n}",
        "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut list<signed, size 4> c ← [2]\n    c ← copy b\n    print c[0]\n}",
    ];
    for source in cases {
        let found = error_diagnostics(source);
        assert!(found.is_empty(), "{source}: {found:?}");
    }
}

#[test]
fn bounded_view_store_latin_reports_e1832() {
    let source = "incipit {\n    sit lista<signatus, magnitudo 4> a ← [1]\n    de lista<signatus, magnitudo 4> b ← a\n    varia lista<signatus, magnitudo 4> c ← [2]\n    c ← b\n}";
    let result = crate::test_support::analyze_source_la(source);
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::RefViewEscapeStore))
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "name" && arg.value == "b"),
        "{:?}",
        diagnostic.args
    );
    assert_eq!(diagnostic.issue(), Some("ref_view_escape_store"));
    assert_eq!(
        crate::catalog_semantic::semantic_help(diagnostic.kind, &diagnostic.args).as_deref(),
        Some("keep the view in a local ref binding instead of storing it")
    );
}

#[test]
fn bounded_view_store_mut_init_is_refused() {
    for kind in &KINDS {
        let source = scenario(kind, &[view_bind(kind), format!("mut {} c ← b", kind.ty)]);
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{}: {found:?}",
            kind.label
        );
    }
}

#[test]
fn bounded_view_store_user_method_mut_argument_is_refused() {
    let source = "class Consumer {\n    fn take(mut list<signed, size 4> xs) → void { xs[0] ← 3 }\n}\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let Consumer consumer ← Consumer {}\n    consumer.take(mut b)\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
        "{found:?}"
    );
}

#[test]
fn bounded_view_store_struct_literal_is_refused() {
    let source = "class Holder { mut list<signed, size 4> values }\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let Holder h ← Holder { values = b }\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
        "{found:?}"
    );
    let control = "class Holder { mut list<signed, size 4> values }\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let Holder h ← Holder { values = [2] }\n    print h.values[0]\n}";
    let found = error_diagnostics(control);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn bounded_view_escapes_carry_the_catalog_issue_discriminator() {
    let cases = [
        (
            "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut list<signed, size 4> c ← [2]\n    c ← b\n}\n",
            DiagnosticId::RefViewEscapeStore,
            "ref_view_escape_store",
            "keep the view in a local ref binding instead of storing it",
        ),
        (
            "fn make() → ref list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    return b\n}\nmain {}\n",
            DiagnosticId::RefViewEscapeReturn,
            "ref_view_escape_return",
            "return a ref view only when its roots are borrowed inputs",
        ),
        (
            "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    let () → void read ← fn () → void { print b[0] }\n    read()\n}\n",
            DiagnosticId::RefViewEscapeClosure,
            "ref_view_escape_closure",
            "pass the source to the closure instead of capturing the view",
        ),
    ];
    for (source, id, issue, help) in cases {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = analyze_source_with_config(source, config);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{issue}: {:?}", result.diagnostics));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "name" && arg.value == "b"),
            "{issue}: {:?}",
            diagnostic.args
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue),
            "{issue}: {:?}",
            diagnostic.args
        );
        assert_eq!(
            crate::catalog_semantic::semantic_help(diagnostic.kind, &diagnostic.args).as_deref(),
            Some(help),
            "{issue}"
        );
    }
}

/// The six `ref-bounded-view-escape-{return,store,closure}{,-en}` reference
/// reject exempla: each corpus source analyzes to exactly the escape
/// diagnostic its front matter pins, so the corpus reject oracle matches what
/// the pass emits. The closure pair names only the escape diagnosis (E1538);
/// the bounded-buffer capture refusal (E1664) would restate the same capture
/// and is suppressed.
#[test]
fn bounded_view_escape_corpus_sources_report_the_pinned_diagnostics() {
    fn escape_diagnostics(source: &str, locale: &str) -> Vec<Option<DiagnosticId>> {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .expect("load locale pack"),
        );
        analyze_source_with_config(source, config)
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect()
    }

    fn corpus_body(corpus: &str) -> &str {
        corpus.split_once("+++ faber\n").expect("faber section").1
    }

    let cases: [(&str, &str, &[Option<DiagnosticId>]); 6] = [
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-return/ref-bounded-view-escape-return-reject.fab"
            ),
            "la",
            &[Some(DiagnosticId::RefViewEscapeReturn)],
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-return-en/ref-bounded-view-escape-return-reject-en.fab"
            ),
            "en",
            &[Some(DiagnosticId::RefViewEscapeReturn)],
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-store/ref-bounded-view-escape-store-reject.fab"
            ),
            "la",
            &[Some(DiagnosticId::RefViewEscapeStore)],
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-store-en/ref-bounded-view-escape-store-reject-en.fab"
            ),
            "en",
            &[Some(DiagnosticId::RefViewEscapeStore)],
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-closure/ref-bounded-view-escape-closure-reject.fab"
            ),
            "la",
            &[Some(DiagnosticId::RefViewEscapeClosure)],
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-escape-closure-en/ref-bounded-view-escape-closure-reject-en.fab"
            ),
            "en",
            &[Some(DiagnosticId::RefViewEscapeClosure)],
        ),
    ];
    for (corpus, locale, expected) in cases {
        assert_eq!(
            escape_diagnostics(corpus_body(corpus), locale),
            expected,
            "{locale}: {corpus}"
        );
    }
}

#[test]
fn bounded_view_store_conditional_cannot_hide_view() {
    for value in ["true ✓ b ✗ [3]", "true ✓ [3] ✗ b"] {
        let source = format!(
            "main {{\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut list<signed, size 4> dst ← [2]\n    dst ← {value}\n}}"
        );
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{value}: {found:?}"
        );
    }
    // A scalar read in the condition does not make the resulting value a view.
    let source = "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← a\n    mut signed dst ← 0\n    dst ← b[0] ≻ 0 ✓ 1 ✗ 2\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn conditional_bounded_ref_tracks_both_sources_and_last_use() {
    for bind in [
        "ref list<signed, size 4> b ← true ✓ a ✗ other",
        "ref list<signed, size 4> b ← a\n    b ← true ✓ other ✗ a",
    ] {
        for source in ["a", "other"] {
            let prefix = format!(
                "main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> other ← [2]\n    {bind}\n"
            );
            let blocked = format!("{prefix}    {source}[0] ← 9\n    print b[0]\n}}");
            let found = error_diagnostics(&blocked);
            assert!(
                found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
                "{bind} {source}: {found:?}"
            );
            let released = format!("{prefix}    print b[0]\n    {source}[0] ← 9\n}}");
            let found = error_diagnostics(&released);
            assert!(found.is_empty(), "{bind} {source}: {found:?}");
        }
    }
}

#[test]
fn conditional_bounded_ref_escape_and_move_are_refused() {
    let source = "fn make() → ref list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    let list<signed, size 4> other ← [2]\n    ref list<signed, size 4> b ← true ✓ a ✗ other\n    return b\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
    let source = "main {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> other ← [2]\n    ref list<signed, size 4> b ← true ✓ a ✗ other\n    let _ moved ← own other\n    print b[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn conditional_repoint_inherits_view_roots_across_loop_iterations() {
    let source = "main {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> other ← [2]\n    ref list<signed, size 4> first ← a\n    ref list<signed, size 4> second ← other\n    ref list<signed, size 4> cur ← first\n    mut signed i ← 0\n    for ∞ while i ≺ 2 {\n        cur ← true ✓ first ✗ second\n        i ← i + 1\n    }\n    other[0] ← 9\n    print cur[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn conditional_repoint_corpus_reports_write_while_borrowed() {
    for (corpus, locale) in [
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-conditional-source-en/ref-bounded-view-conditional-source-en.fab"
            ),
            "en",
        ),
        (
            include_str!(
                "../../../../corpus/reference/reject/ref-bounded-view-conditional-source/ref-bounded-view-conditional-source.fab"
            ),
            "la",
        ),
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let source = corpus.split_once("+++ faber\n").unwrap().1;
        let result = analyze_source_with_config(source, config);
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(errors, [Some(DiagnosticId::WriteWhileBorrowed)], "{locale}");
    }
}

#[test]
fn conditional_bounded_ref_with_temporary_tracks_named_source() {
    for bind in [
        "ref list<signed, size 4> b ← true ✓ a ✗ [2]",
        "ref list<signed, size 4> b ← a\n    b ← true ✓ [2] ✗ a",
    ] {
        let prefix = format!("main {{\n    mut list<signed, size 4> a ← [1]\n    {bind}\n");
        let blocked = format!("{prefix}    a[0] ← 9\n    print b[0]\n}}");
        let found = error_diagnostics(&blocked);
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{bind}: {found:?}"
        );
        let released = format!("{prefix}    print b[0]\n    a[0] ← 9\n}}");
        let found = error_diagnostics(&released);
        assert!(found.is_empty(), "{bind}: {found:?}");
    }
}

#[test]
fn conditional_bounded_ref_with_temporary_blocks_move_and_return() {
    let source = "main {\n    mut list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← true ✓ a ✗ [2]\n    let _ moved ← own a\n    print b[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))),
        "{found:?}"
    );
    let source = "fn make() → ref list<signed, size 4> {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← true ✓ [2] ✗ a\n    return b\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn conditional_repoint_with_temporary_in_loop_tracks_source() {
    let source = "main {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> other ← [2]\n    ref list<signed, size 4> b ← a\n    mut signed i ← 0\n    for ∞ while i ≺ 2 {\n        b ← true ✓ other ✗ [3]\n        i ← i + 1\n    }\n    other[0] ← 9\n    print b[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn mixed_bounded_conditional_freezes_text_and_queue_sources() {
    for (ty, init, alternative, write) in [
        (
            "string<size 8>",
            "\"abcdefgh\" ↦ string<size 8>",
            "\"ijklmnop\" ↦ string<size 8>",
            "a[0] ← 'x'",
        ),
        ("ascii<size 8>", "'abcdefgh'", "'ijklmnop'", "a[0] ← 'x'"),
        ("queue<signed, size 2>", "empty", "empty", "a.append(1)"),
    ] {
        let prefix = format!(
            "main {{\n    mut {ty} a ← {init}\n    ref {ty} b ← true ✓ a ✗ {alternative}\n"
        );
        let blocked = format!("{prefix}    {write}\n    print b.length()\n}}");
        let found = error_diagnostics(&blocked);
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{ty}: {found:?}"
        );
        let released = format!("{prefix}    print b.length()\n    {write}\n}}");
        let found = error_diagnostics(&released);
        assert!(found.is_empty(), "{ty}: {found:?}");
    }
}

#[test]
fn mixed_bounded_conditional_still_refuses_store_and_closure_escape() {
    let prefix = "main {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> b ← true ✓ a ✗ [2]\n";
    for (tail, id) in [
        (
            "    mut list<signed, size 4> c ← [3]\n    c ← b\n}",
            DiagnosticId::RefViewEscapeStore,
        ),
        (
            "    let () → void read ← fn () → void { print b[0] }\n    read()\n}",
            DiagnosticId::RefViewEscapeClosure,
        ),
    ] {
        let found = error_diagnostics(&format!("{prefix}{tail}"));
        assert!(found.contains(&("SEM054", Some(id))), "{id:?}: {found:?}");
    }
    let found = error_diagnostics(&format!("{prefix}    let _ x ← b[0]\n    print x\n}}"));
    assert!(found.is_empty(), "scalar read: {found:?}");
}

#[test]
fn mixed_parameter_and_temporary_view_cannot_escape() {
    for body in [
        "ref list<signed, size 4> b ← true ✓ self.values ✗ [2]\n    return b",
        "ref list<signed, size 4> b ← true ✓ [2] ✗ self.values\n    ref list<signed, size 4> c ← b\n    return c",
        "ref list<signed, size 4> b ← self.values\n    b ← true ✓ self.values ✗ [2]\n    return b",
        "ref list<signed, size 4> b ← self.values\n    b ← [2]\n    return b",
        "ref list<signed, size 4> b ← self.values\n    ref list<signed, size 4> c ← self.values\n    mut signed i ← 0\n    for ∞ while i ≺ 2 {\n        c ← b\n        b ← true ✓ self.values ✗ [2]\n        i ← i + 1\n    }\n    return c",
    ] {
        let source = format!(
            "class Holder {{\n    let list<signed, size 4> values\n    fn identity() → ref list<signed, size 4> {{\n        {body}\n    }}\n}}\nmain {{}}\n"
        );
        let found = error_diagnostics(&source);
        assert_eq!(
            found,
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{body}"
        );
    }
    let replaced = "class Holder {
    let list<signed, size 4> values
    fn identity() → ref list<signed, size 4> {
        ref list<signed, size 4> b ← true ✓ self.values ✗ [2]
        b ← self.values
        return b
    }
}
main {}
";
    assert!(
        error_diagnostics(replaced).is_empty(),
        "{:?}",
        error_diagnostics(replaced)
    );
    let replaced_unmarked = "fn identity(list<signed, size 4> a) → ref list<signed, size 4> {
    ref list<signed, size 4> b ← true ✓ a ✗ [2]
    b ← a
    return b
}
main {}
";
    assert_eq!(
        error_diagnostics(replaced_unmarked),
        [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
    );
}

#[test]
fn returned_conditional_bounded_view_freezes_both_arguments() {
    let function = "fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    ref list<signed, size 4> view ← true ✓ a ✗ b\n    return view\n}\n";
    for name in ["a", "b"] {
        let prefix = format!(
            "{function}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← choose(a, b)\n"
        );
        for (action, diagnostic) in [
            (format!("{name}[0] ← 9"), DiagnosticId::WriteWhileBorrowed),
            (
                format!("let _ moved ← own {name}"),
                DiagnosticId::CannotMoveWhileBorrowed,
            ),
        ] {
            let found = error_diagnostics(&format!("{prefix}    {action}\n    print view[0]\n}}"));
            assert!(
                found.iter().any(|(_, id)| *id == Some(diagnostic)),
                "{name}: {found:?}"
            );
        }
        let released =
            error_diagnostics(&format!("{prefix}    print view[0]\n    {name}[0] ← 9\n}}"));
        assert!(released.is_empty(), "{name}: {released:?}");
    }
}

#[test]
fn returned_conditional_bounded_view_local_alternative_is_refused() {
    let source = "fn choose(ref list<signed, size 4> a) → ref list<signed, size 4> {\n    let list<signed, size 4> local ← [2]\n    ref list<signed, size 4> view ← true ✓ a ✗ local\n    return view\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn returned_bounded_view_ignores_unreturned_argument() {
    let source = "fn first(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> { return a }\nmain {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← first(a, b)\n    b[0] ← 9\n    print view[0]\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn direct_conditional_return_refuses_local_alternative() {
    let source = "fn choose(ref list<signed, size 4> a) → ref list<signed, size 4> {\n    let list<signed, size 4> local ← [2]\n    return true ✓ a ✗ local\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn forwarded_returned_view_freezes_both_arguments() {
    let funcs = "fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    ref list<signed, size 4> v ← true ✓ a ✗ b\n    return v\n}\nfn forward(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    return choose(a, b)\n}\n";
    for name in ["a", "b"] {
        let source = format!(
            "{funcs}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> v ← forward(a, b)\n    {name}[0] ← 9\n    print v[0]\n}}"
        );
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{name}: {found:?}"
        );
    }
}

#[test]
fn returned_bounded_view_repoint_tracks_all_call_sources() {
    let prefix = "fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    ref list<signed, size 4> v ← true ✓ a ✗ b\n    return v\n}\nmain {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    mut list<signed, size 4> c ← [3]\n    ref list<signed, size 4> v ← c\n    v ← choose(a, b)\n";
    for source in ["a", "b"] {
        let blocked =
            error_diagnostics(&format!("{prefix}    {source}[0] ← 9\n    print v[0]\n}}"));
        assert!(
            blocked.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{source}: {blocked:?}"
        );
        let released =
            error_diagnostics(&format!("{prefix}    print v[0]\n    {source}[0] ← 9\n}}"));
        assert!(released.is_empty(), "{source}: {released:?}");
    }
}

#[test]
fn returned_bounded_view_tracks_loop_carried_call_sources() {
    let source = "fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    ref list<signed, size 4> v ← true ✓ a ✗ b\n    return v\n}\nmain {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> cur ← a\n    ref list<signed, size 4> v ← a\n    mut signed i ← 0\n    for ∞ while i ≺ 2 {\n        v ← cur\n        cur ← choose(a, b)\n        i ← i + 1\n    }\n    b[0] ← 9\n    print v[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn recursive_unresolved_bounded_return_still_freezes_known_arguments() {
    let source = "fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b, bool again) → ref list<signed, size 4> {\n    if again { return choose(a, b, false) }\n    ref list<signed, size 4> v ← true ✓ a ✗ b\n    return v\n}\nmain {\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> v ← choose(a, b, false)\n    b[0] ← 9\n    print v[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn omitted_optional_argument_does_not_drop_other_possible_view_sources() {
    for (declarations, setup, callee) in [
        ("", "", "choose"),
        (
            "class Selector {\n fn choose(ref list<signed, size 4> a, bool again, ref list<signed, size 4> ∪ none extra coalesce null) → ref list<signed, size 4> {\n  if again { return self.choose(a, false) }\n  return a\n }\n}\n",
            "let Selector selector ← Selector {}\n",
            "selector.choose",
        ),
    ] {
        let function = if declarations.is_empty() {
            "fn choose(ref list<signed, size 4> a, bool again, ref list<signed, size 4> ∪ none extra coalesce null) → ref list<signed, size 4> {\n if again { return choose(a, false) }\n return a\n}\n"
        } else {
            declarations
        };
        let prefix = format!(
            "{function}main {{\n {setup} mut list<signed, size 4> a ← [1]\n ref list<signed, size 4> view ← {callee}(a, false)\n"
        );
        let blocked = error_diagnostics(&format!("{prefix} a[0] ← 9\n print view[0]\n}}"));
        let write_error = ("SEM052", Some(DiagnosticId::WriteWhileBorrowed));
        assert!(blocked.contains(&write_error), "{callee}: {blocked:?}");
        let released = error_diagnostics(&format!("{prefix} print view[0]\n a[0] ← 9\n}}"));
        assert_eq!(
            blocked
                .into_iter()
                .filter(|error| *error != write_error)
                .collect::<Vec<_>>(),
            released,
            "{callee}: moving the write after the last use must release the borrow"
        );
    }
}

#[test]
fn named_actuals_on_ordinary_calls_are_refused_by_the_parser() {
    let source = "fn first(ref list<signed, size 4> a) → ref list<signed, size 4> { return a }\nmain {\n    let list<signed, size 4> a ← [1]\n    ref list<signed, size 4> v ← first(a: a)\n    print v[0]\n}";
    let found = error_diagnostics(source);
    assert!(
        found
            .iter()
            .any(|(_, id)| *id == Some(DiagnosticId::ParseLabeledActualNotTemplateCall)),
        "{found:?}"
    );
}

#[test]
fn method_call_bounded_view_tracks_returned_parameters() {
    let funcs = "class Selector {\n fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b, ref list<signed, size 4> c) → ref list<signed, size 4> { return true ✓ a ✗ b }\n}\n";
    for root in ["a", "b"] {
        let prefix = format!(
            "{funcs}main {{\n let Selector s ← Selector {{}}\n mut list<signed, size 4> a ← [1]\n mut list<signed, size 4> b ← [2]\n mut list<signed, size 4> c ← [3]\n ref list<signed, size 4> v ← s.choose(a, b, c)\n"
        );
        for (action, id) in [
            (format!("{root}[0] ← 9"), DiagnosticId::WriteWhileBorrowed),
            (
                format!("let _ moved ← own {root}"),
                DiagnosticId::CannotMoveWhileBorrowed,
            ),
        ] {
            let blocked = error_diagnostics(&format!("{prefix} {action}\n print v[0]\n}}"));
            assert!(
                blocked.iter().any(|(_, found)| *found == Some(id)),
                "{root}: {blocked:?}"
            );
        }
        let released = error_diagnostics(&format!("{prefix} print v[0]\n {root}[0] ← 9\n}}"));
        assert!(released.is_empty(), "{root}: {released:?}");
        let unrelated = error_diagnostics(&format!("{prefix} c[0] ← 9\n print v[0]\n}}"));
        assert!(unrelated.is_empty(), "unrelated: {unrelated:?}");
    }
}

#[test]
fn forwarded_method_bounded_return_preserves_only_actual_sources() {
    let funcs = "class Selector {\n fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b, ref list<signed, size 4> c) → ref list<signed, size 4> { return true ✓ a ✗ b }\n}\nfn forward(ref list<signed, size 4> a, ref list<signed, size 4> b, ref list<signed, size 4> c) → ref list<signed, size 4> {\n let Selector s ← Selector {}\n return s.choose(a, b, c)\n}\n";
    let prefix = format!(
        "{funcs}main {{\n mut list<signed, size 4> a ← [1]\n mut list<signed, size 4> b ← [2]\n mut list<signed, size 4> c ← [3]\n ref list<signed, size 4> v ← forward(a, b, c)\n"
    );
    for root in ["a", "b"] {
        let found = error_diagnostics(&format!("{prefix} {root}[0] ← 9\n print v[0]\n}}"));
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{root}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!("{prefix} c[0] ← 9\n print v[0]\n}}"));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn method_return_cannot_hide_a_local_origin() {
    let source = "class Selector {\n fn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> { return true ✓ a ✗ b }\n}\nfn leak(ref list<signed, size 4> p) → ref list<signed, size 4> {\n let Selector s ← Selector {}\n let list<signed, size 4> local ← [2]\n return s.choose(p, local)\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn indirect_bounded_ref_call_freezes_argument_until_last_use() {
    let prefix = "main {\n let _ id ← fn (ref list<signed, size 4> a) → ref list<signed, size 4> ∴ a\n mut list<signed, size 4> source ← [1]\n ref list<signed, size 4> view ← id(source)\n";
    for (action, id) in [
        ("source[0] ← 9", DiagnosticId::WriteWhileBorrowed),
        (
            "let _ moved ← own source",
            DiagnosticId::CannotMoveWhileBorrowed,
        ),
    ] {
        let found = error_diagnostics(&format!("{prefix} {action}\n print view[0]\n}}"));
        assert!(
            found.iter().any(|(_, found)| *found == Some(id)),
            "{found:?}"
        );
    }
    let found = error_diagnostics(&format!("{prefix} print view[0]\n source[0] ← 9\n}}"));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn indirect_bounded_return_is_not_treated_as_proven_parameter_provenance() {
    let source = "fn forward(ref list<signed, size 4> p) → ref list<signed, size 4> {\n let _ id ← fn (ref list<signed, size 4> a) → ref list<signed, size 4> ∴ a\n return id(p)\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn opaque_method_result_freezes_all_possible_sources_until_last_use() {
    let prefix = "interface Selector {\n fn choose(ref list<signed, size 4> a) → ref list<signed, size 4>\n}\nclass Pick implements Selector {\n fn choose(ref list<signed, size 4> a) → ref list<signed, size 4> { return a }\n}\nmain {\n mut Selector selector ← Pick {}\n mut list<signed, size 4> a ← [1]\n ref list<signed, size 4> view ← selector.choose(a)\n";
    for action in ["a[0] ← 9", "selector ← Pick {}"] {
        let found = error_diagnostics(&format!("{prefix} {action}\n print view[0]\n}}"));
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{action}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!(
        "{prefix} print view[0]\n a[0] ← 9\n selector ← Pick {{}}\n}}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn indirect_bounded_ref_call_does_not_freeze_by_value_arguments() {
    let source = "main {\n let _ choose ← fn (ref list<signed, size 4> a, bool flag) → ref list<signed, size 4> ∴ a\n mut list<signed, size 4> source ← [1]\n mut bool flag ← true\n ref list<signed, size 4> view ← choose(source, flag)\n flag ← false\n print view[0]\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn indirect_bounded_return_cannot_hide_in_conditional() {
    let source = "fn forward(ref list<signed, size 4> p) → ref list<signed, size 4> {\n let _ id ← fn (ref list<signed, size 4> a) → ref list<signed, size 4> ∴ a\n return true ✓ id(p) ✗ p\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn opaque_method_view_does_not_freeze_by_value_scalar_argument() {
    let source = "interface Selector {\n fn choose(ref list<signed, size 4> a, bool flag) → ref list<signed, size 4>\n}\nclass Pick implements Selector {\n fn choose(ref list<signed, size 4> a, bool flag) → ref list<signed, size 4> { return a }\n}\nmain {\n let Selector selector ← Pick {}\n mut list<signed, size 4> a ← [1]\n mut bool flag ← true\n ref list<signed, size 4> view ← selector.choose(a, flag)\n flag ← false\n print view[0]\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn indirect_bounded_repoint_freezes_every_possible_argument() {
    let prefix = "main {\n let _ choose ← fn (ref list<signed, size 4> a, ref list<signed, size 4> b, bool flag) → ref list<signed, size 4> ∴ flag ✓ a ✗ b\n mut list<signed, size 4> a ← [1]\n mut list<signed, size 4> b ← [2]\n mut list<signed, size 4> c ← [3]\n ref list<signed, size 4> view ← c\n view ← choose(a, b, true)\n";
    for name in ["a", "b"] {
        let found = error_diagnostics(&format!("{prefix} {name}[0] ← 9\n print view[0]\n}}"));
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{name}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!(
        "{prefix} c[0] ← 9\n print view[0]\n a[0] ← 8\n b[0] ← 7\n}}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn receiver_bounded_view_freezes_its_owner_until_last_use() {
    let prefix = "class Holder {\n mut list<signed, size 4> values\n fn view() → ref list<signed, size 4> { return self.values }\n}\nmain {\n mut Holder holder ← Holder { values = [1] }\n ref list<signed, size 4> view ← holder.view()\n";
    for (action, id) in [
        ("holder.values[0] ← 9", DiagnosticId::WriteWhileBorrowed),
        (
            "let _ moved ← own holder",
            DiagnosticId::CannotMoveWhileBorrowed,
        ),
    ] {
        let found = error_diagnostics(&format!("{prefix} {action}\n print view[0]\n}}"));
        assert!(
            found.iter().any(|(_, found)| *found == Some(id)),
            "{action}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!(
        "{prefix} print view[0]\n holder.values[0] ← 9\n}}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn repointing_a_view_does_not_change_a_chained_view_of_the_old_source() {
    let source = "main {\n mut list<signed, size 4> a ← [1]\n let list<signed, size 4> other ← [2]\n ref list<signed, size 4> view ← a\n ref list<signed, size 4> chained ← view\n view ← other\n print chained[0]\n print view[0]\n a[0] ← 9\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn receiver_view_freezes_aliasing_owner_storage_until_last_use() {
    let prefix = "class Holder {\n mut list<signed, size 4> values\n fn view() → ref list<signed, size 4> { return self.values }\n}\nfn consume(own Holder x) → void { print x.values[0] }\nmain {\n mut Holder holder ← Holder { values = [1] }\n mut Holder alias ← holder\n ref list<signed, size 4> view ← alias.view()\n";
    for (operation, diagnostic) in [
        (
            "holder.values[0] ← 9",
            ("SEM052", Some(DiagnosticId::WriteWhileBorrowed)),
        ),
        (
            "let _ moved ← own holder",
            ("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed)),
        ),
        (
            "consume(own holder)",
            ("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed)),
        ),
    ] {
        let blocked = error_diagnostics(&format!("{prefix} {operation}\n print view[0]\n}}"));
        assert_eq!(blocked, [diagnostic], "{operation}");
        let released = error_diagnostics(&format!("{prefix} print view[0]\n {operation}\n}}"));
        assert!(released.is_empty(), "{operation}: {released:?}");
    }
    // Replacing the other handle does not change the storage named by alias.
    let rebound = error_diagnostics(&format!(
        "{prefix} holder ← Holder {{ values = [3] }}\n print view[0]\n print holder.values[0]\n}}"
    ));
    assert!(rebound.is_empty(), "{rebound:?}");
}

#[test]
fn receiver_view_freezes_storage_shared_via_a_field() {
    let prefix = "class Holder {\n mut list<signed, size 4> values\n}\nclass Wrapper {\n mut Holder item\n fn view() → ref list<signed, size 4> { return self.item.values }\n}\nfn change(mut Holder x) → void { x.values[0] ← 9 }\nmain {\n mut Holder holder ← Holder { values = [1] }\n let Wrapper wrapper ← Wrapper { item = holder }\n ref list<signed, size 4> view ← wrapper.view()\n";
    for (operation, diagnostic) in [
        (
            "holder.values[0] ← 9",
            ("SEM052", Some(DiagnosticId::WriteWhileBorrowed)),
        ),
        (
            "change(mut holder)",
            ("SEM052", Some(DiagnosticId::MutableBorrowConflict)),
        ),
        (
            "let _ moved ← own holder",
            ("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed)),
        ),
    ] {
        let blocked = error_diagnostics(&format!("{prefix} {operation}\n print view[0]\n}}"));
        assert_eq!(blocked, [diagnostic], "{operation}");
        let released = error_diagnostics(&format!("{prefix} print view[0]\n {operation}\n}}"));
        assert!(released.is_empty(), "{operation}: {released:?}");
    }
}

#[test]
fn receiver_and_parameter_alternatives_freeze_both_sources() {
    let prefix = "class Holder {\n mut list<signed, size 4> values\n fn choose(ref list<signed, size 4> other, bool flag) → ref list<signed, size 4> { if flag { return self.values } return other }\n}\nmain {\n mut Holder holder ← Holder { values = [1] }\n mut list<signed, size 4> other ← [2]\n ref list<signed, size 4> view ← holder.choose(other, true)\n";
    for (action, id) in [
        ("holder.values[0] ← 9", DiagnosticId::WriteWhileBorrowed),
        ("other[0] ← 9", DiagnosticId::WriteWhileBorrowed),
        (
            "let _ moved ← own holder",
            DiagnosticId::CannotMoveWhileBorrowed,
        ),
        (
            "let _ moved ← own other",
            DiagnosticId::CannotMoveWhileBorrowed,
        ),
    ] {
        let found = error_diagnostics(&format!("{prefix} {action}\n print view[0]\n}}"));
        assert!(
            found.iter().any(|(_, found)| *found == Some(id)),
            "{action}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!(
        "{prefix} print view[0]\n holder.values[0] ← 9\n other[0] ← 9\n}}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn receiver_return_cannot_hide_a_local_origin() {
    let source = "class Holder {\n mut list<signed, size 4> values\n fn choose(bool flag) → ref list<signed, size 4> {\n  let list<signed, size 4> local ← [2]\n  return flag ✓ self.values ✗ local\n }\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn forwarded_receiver_view_preserves_owner_and_rejects_local_owner() {
    let prefix = "class Holder {\n mut list<signed, size 4> values\n fn view() → ref list<signed, size 4> { return self.values }\n}\nfn forward(ref Holder holder) → ref list<signed, size 4> { return holder.view() }\n";
    let found = error_diagnostics(&format!(
        "{prefix}main {{\n mut Holder holder ← Holder {{ values = [1] }}\n ref list<signed, size 4> view ← forward(holder)\n holder.values[0] ← 9\n print view[0]\n}}"
    ));
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
    let found = error_diagnostics(&format!(
        "{prefix}fn leak() → ref list<signed, size 4> {{\n let Holder holder ← Holder {{ values = [1] }}\n return holder.view()\n}}\nmain {{}}"
    ));
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn receiver_view_alias_returns_and_unrelated_argument_stays_unfrozen() {
    let source = "class Holder {\n mut list<signed, size 4> values\n fn view(ref list<signed, size 4> unused) → ref list<signed, size 4> {\n  ref list<signed, size 4> inner ← self.values\n  return inner\n }\n}\nmain {\n let Holder holder ← Holder { values = [1] }\n mut list<signed, size 4> unused ← [2]\n ref list<signed, size 4> view ← holder.view(unused)\n unused[0] ← 9\n print view[0]\n}";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn bounded_view_cannot_escape_owned_parameter() {
    for mode in ["own", "copy"] {
        let source = format!(
            "fn leak({mode} list<signed, size 4> source) → ref list<signed, size 4> {{\n ref list<signed, size 4> view ← source\n return view\n}}\nmain {{}}"
        );
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
            "{mode}: {found:?}"
        );
    }
}

#[test]
fn direct_return_of_view_into_owned_parameter_is_refused() {
    for mode in ["own", "copy"] {
        let source = format!(
            "fn leak({mode} list<signed, size 4> source) → ref list<signed, size 4> {{ return source }}\nmain {{}}"
        );
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
            "{mode}: {found:?}"
        );
    }
    let local = "fn leak() → ref list<signed, size 4> { let list<signed, size 4> source ← [1]\n return source }\nmain {}";
    let found = error_diagnostics(local);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn bounded_ref_return_from_mut_parameter_is_refused() {
    for source in [
        "fn view(mut list<signed, size 4> source) → ref list<signed, size 4> {\n    ref list<signed, size 4> v ← source\n    return v\n}\nmain {}",
        "fn view(mut list<signed, size 4> source) → ref list<signed, size 4> {\n    return source\n}\nmain {}",
        "class Holder {\n    mut list<signed, size 4> values\n}\nfn view(mut Holder holder) → ref list<signed, size 4> {\n    ref list<signed, size 4> v ← holder.values\n    return v\n}\nmain {}",
        "class Holder {\n    mut list<signed, size 4> values\n}\nfn view(mut Holder holder) → ref list<signed, size 4> {\n    return holder.values\n}\nmain {}",
        "main {\n    let _ leak ← fn (mut list<signed, size 4> source) → ref list<signed, size 4> ∴ source\n}",
        "main {\n    let (mut list<signed, [4]>) → ref list<signed, [4]> leak ← fn (mut list<signed, [4]> source) ∴ source\n}",
    ] {
        let found = error_diagnostics(source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
            "{source}\n{found:?}"
        );
    }
}

#[test]
fn closure_cannot_return_a_view_of_its_owned_parameter() {
    let source = "main {\n let _ leak ← fn (own list<signed, size 4> source) → ref list<signed, size 4> ∴ source\n}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn contextual_bounded_closure_return_checks_every_source() {
    let borrowed = "main {\n let (ref list<signed, [4]>, ref list<signed, [4]>, bool) → ref list<signed, [4]> select ← fn (ref list<signed, [4]> a, ref list<signed, [4]> b, bool flag) ∴ flag ✓ a ✗ b\n}";
    let found = error_diagnostics(borrowed);
    assert!(found.is_empty(), "{found:?}");
    let owned = "main {\n let (own list<signed, [4]>) → ref list<signed, [4]> leak ← fn (own list<signed, [4]> a) ∴ a\n}";
    assert_eq!(
        error_diagnostics(owned),
        [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))]
    );
}

#[test]
fn receiver_view_freezes_every_bounded_kind_until_last_use() {
    for kind in &KINDS {
        let prefix = format!(
            "class Holder {{\n mut {} values\n fn view() → ref {} {{ return self.values }}\n}}\nmain {{\n mut Holder holder ← Holder {{ values = {} }}\n ref {} b ← holder.view()\n",
            kind.ty, kind.ty, kind.init, kind.ty
        );
        let write = kind.write_a.replacen('a', "holder.values", 1);
        let blocked = error_diagnostics(&format!("{prefix} {write}\n {}\n}}", kind.read_b));
        assert!(
            blocked.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{}: {blocked:?}",
            kind.label
        );
        let released = error_diagnostics(&format!("{prefix} {}\n {write}\n}}", kind.read_b));
        assert!(released.is_empty(), "{}: {released:?}", kind.label);
    }
}

#[test]
fn repointing_bounded_view_cannot_store_inner_block_storage_in_outer_binding() {
    for kind in &KINDS {
        let outer = view_bind(kind);
        let inner = format!("let {} inner ← {}", kind.ty, kind.init);
        let source = scenario(
            kind,
            &[
                outer.clone(),
                "if true {".into(),
                inner,
                "b ← inner".into(),
                "}".into(),
                kind.read_b.into(),
            ],
        );
        assert_eq!(
            error_diagnostics(&source),
            [("SEM054", Some(DiagnosticId::RefViewEscapeStore))],
            "{}: {source}",
            kind.label
        );

        let source = format!(
            "fn repoint(ref {} b) → void {{\n if true {{\n  let {} inner ← {}\n  b ← inner\n }}\n {}\n}}\nmain {{}}",
            kind.ty, kind.ty, kind.init, kind.read_b
        );
        assert_eq!(
            error_diagnostics(&source),
            [("SEM054", Some(DiagnosticId::RefViewEscapeStore))],
            "{} parameter slot",
            kind.label
        );

        let source = format!(
            "fn repoint(ref list<signed> xs, ref {} b) → void {{\n for from xs let i if i ≡ 1 {{\n  let {} inner ← {}\n  b ← inner\n }}\n {}\n}}\nmain {{}}",
            kind.ty, kind.ty, kind.init, kind.read_b
        );
        assert_eq!(
            error_diagnostics(&source),
            [("SEM054", Some(DiagnosticId::RefViewEscapeStore))],
            "{} guarded loop slot",
            kind.label
        );

        for tail in [
            vec![kind.read_b, "}"],
            vec![kind.read_b, "}", "b ← a", kind.read_b],
        ] {
            let mut body = vec![
                outer.clone(),
                "if true {".into(),
                format!("let {} inner ← {}", kind.ty, kind.init),
                "b ← inner".into(),
            ];
            body.extend(tail.into_iter().map(str::to_string));
            let source = scenario(kind, &body);
            let found = error_diagnostics(&source);
            assert!(found.is_empty(), "{}: {source}\n{found:?}", kind.label);
        }

        // The alias dies inside the block, but its backing storage does not.
        let source = scenario(
            kind,
            &[
                outer,
                "if true {".into(),
                format!("ref {} inner ← a", kind.ty),
                "b ← inner".into(),
                "}".into(),
                kind.read_b.into(),
            ],
        );
        let found = error_diagnostics(&source);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn conditional_repoint_keeps_inner_storage_only_as_long_as_the_value_reaches_uses() {
    let source = |body, tail| {
        format!(
            "fn inspect(bool choose) → void {{
    let list<signed, size 4> a ← [1]
    ref list<signed, size 4> b ← a
    if choose {{
        mut list<signed, size 4> inner ← [2]
        b ← choose ✓ inner ✗ a
        {body}
    }}
    {tail}
}}
main {{}}"
        )
    };
    let released = error_diagnostics(&source("print b[0]\n        inner[0] ← 3", ""));
    assert!(released.is_empty(), "{released:?}");
    let blocked = error_diagnostics(&source("inner[0] ← 3\n        print b[0]", ""));
    assert_eq!(
        blocked,
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    assert_eq!(
        error_diagnostics(&source("print b[0]", "print b[0]")),
        [("SEM054", Some(DiagnosticId::RefViewEscapeStore))]
    );
}

#[test]
fn repoint_cannot_carry_iteration_storage_into_the_next_iteration() {
    let source = |before, after| {
        format!(
            "main {{
    let list<signed, size 4> a ← [1]
    ref list<signed, size 4> b ← a
    for from [1, 2] let i {{
        let list<signed, size 4> inner ← [i]
        {before}
        b ← inner
        {after}
    }}
}}"
        )
    };
    let local_use = error_diagnostics(&source("", "print b[0]"));
    assert!(local_use.is_empty(), "{local_use:?}");
    assert_eq!(
        error_diagnostics(&source("print b[0]", "")),
        [("SEM054", Some(DiagnosticId::RefViewEscapeStore))]
    );
}

#[test]
fn repoint_to_a_loop_binder_can_end_inside_the_iteration() {
    let source = |tail| {
        format!(
            "fn inspect(ref list<list<signed, size 4>> rows) → void {{
    let list<signed, size 4> a ← [1]
    ref list<signed, size 4> b ← a
    for from rows let inner {{
        b ← inner
        print b[0]
    }}
    {tail}
}}
main {{}}"
        )
    };
    let local_use = error_diagnostics(&source(""));
    assert!(local_use.is_empty(), "{local_use:?}");
    assert_eq!(
        error_diagnostics(&source("print b[0]")),
        [("SEM054", Some(DiagnosticId::RefViewEscapeStore))]
    );
}

#[test]
fn storing_a_returned_bounded_view_requires_copying_explicitly() {
    let prefix = "fn view(ref list<signed, size 4> a) → ref list<signed, size 4> { return a }\nclass Holder { mut list<signed, size 4> values }\nmain {\n let list<signed, size 4> a ← [1]\n";
    for store in [
        "let Holder holder ← Holder { values = view(a) }",
        "let _ values ← [view(a)]",
        "mut list<signed, size 4> dst ← [2]\n dst ← view(a)",
    ] {
        let found = error_diagnostics(&format!("{prefix} {store}\n}}"));
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeStore))),
            "{store}: {found:?}"
        );
    }
    let found = error_diagnostics(&format!(
        "{prefix} mut list<signed, size 4> dst ← [2]\n dst ← copy view(a)\n print dst[0]\n}}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn returned_bounded_view_cannot_cross_an_unmarked_return_boundary() {
    let source = "fn view(ref list<signed, size 4> a) → ref list<signed, size 4> { return a }\nfn leak(ref list<signed, size 4> a) → list<signed, size 4> { return view(a) }\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn repoint_escape_exemplars_report_the_outer_view_name() {
    let en = include_str!(
        "../../../../corpus/reference/reject/ref-bounded-view-escape-repoint-en/ref-bounded-view-escape-repoint-reject-en.fab"
    );
    let la = include_str!(
        "../../../../corpus/reference/reject/ref-bounded-view-escape-repoint/ref-bounded-view-escape-repoint-reject.fab"
    );
    let source = |case: &'static str| case.split_once("+++ faber\n").unwrap().1;
    let mut en_config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    en_config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    for (result, name) in [
        (analyze_source_with_config(source(en), en_config), "view"),
        (crate::test_support::analyze_source_la(source(la)), "visus"),
    ] {
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), 1, "{errors:?}");
        let diagnostic = errors[0];
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::RefViewEscapeStore)
        );
        assert_eq!(diagnostic.issue(), Some("ref_view_escape_store"));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "name" && arg.value == name)
        );
    }
}

#[test]
fn returning_an_aggregate_cannot_hide_a_bounded_view_of_local_storage() {
    let source = "class Holder { mut list<signed, size 4> values }\nfn leak() → Holder {\n let list<signed, size 4> a ← [1]\n ref list<signed, size 4> view ← a\n return Holder { values = view }\n}\nmain {}";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
        "{found:?}"
    );
}

#[test]
fn branch_repointed_return_freezes_projected_argument_storage() {
    let prefix = "class Holder { mut list<signed, size 4> values }\nfn choose(ref Holder a, ref Holder b, bool flag) → ref list<signed, size 4> {\n ref list<signed, size 4> result ← a.values\n if flag { result ← b.values }\n return result\n}\nmain {\n mut Holder a ← Holder { values = [1] }\n mut Holder b ← Holder { values = [2] }\n ref list<signed, size 4> view ← choose(a, b, true)\n";
    for root in ["a", "b"] {
        let write = format!("{root}.values[0] ← 9");
        let found = error_diagnostics(&format!("{prefix} {write}\n print view[0]\n}}"));
        assert_eq!(
            found,
            [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))],
            "{root}"
        );
        let found = error_diagnostics(&format!("{prefix} print view[0]\n {write}\n}}"));
        assert!(found.is_empty(), "{root}: {found:?}");
    }
}

#[test]
fn projection_write_through_a_bounded_ref_call_result_is_refused() {
    let prefix = "fn view(ref list<signed, size 4> a) → ref list<signed, size 4> { return a }\nclass Holder {\n mut list<signed, size 4> values\n fn view() → ref list<signed, size 4> { return self.values }\n}\nmain {\n mut list<signed, size 4> a ← [1]\n let Holder holder ← Holder { values = [2] }\n";
    for target in ["view(a)[0]", "holder.view()[0]"] {
        let found = error_diagnostics(&format!("{prefix} {target} ← 2\n}}"));
        assert_eq!(
            found,
            [("SEM056", Some(DiagnosticId::AssignThroughRef))],
            "{target}"
        );
    }
}

#[test]
fn bounded_view_cannot_outlive_an_iteration_binding() {
    let prefix = "main {\n let list<signed, [4]> initial ← [1]\n let list<list<signed, [4]>> rows ← [[2]]\n ref list<signed, [4]> view ← initial\n";
    for header in [
        "for from rows let row",
        "for from rows let row if true",
        "for from rows with rows let row with other",
    ] {
        let rejected = format!("{prefix} {header} {{\n  view ← row\n }}\n print view[0]\n}}");
        let found = error_diagnostics(&rejected);
        assert_eq!(
            found,
            [("SEM054", Some(DiagnosticId::RefViewEscapeStore))],
            "{header}"
        );
        let accepted = format!(
            "{prefix} {header} {{\n  ref list<signed, [4]> local ← row\n  print local[0]\n }}\n print view[0]\n}}"
        );
        let found = error_diagnostics(&accepted);
        assert!(found.is_empty(), "{header}: {found:?}");
    }
}

#[test]
fn bounded_view_is_live_when_a_condition_precedes_its_last_use() {
    let prefix = "fn change(mut list<signed, [4]> a) → bool {\n a[0] ← 9\n return true\n}\nmain {\n mut list<signed, [4]> a ← [1]\n ref list<signed, [4]> view ← a\n let list<signed> items ← [1, 2]\n";
    for header in [
        "if change(mut a)",
        "for ∞ while change(mut a)",
        "for from items let item if change(mut a)",
    ] {
        let live = format!("{prefix} {header} {{\n  print view[0]\n }}\n}}");
        let found = error_diagnostics(&live);
        assert_eq!(
            found,
            [("SEM052", Some(DiagnosticId::MutableBorrowConflict))],
            "{header}"
        );
        let released = format!("{prefix} print view[0]\n {header} {{\n  print a[0]\n }}\n}}");
        let found = error_diagnostics(&released);
        assert!(found.is_empty(), "{header}: {found:?}");
    }
}

#[test]
fn passing_the_source_and_its_live_view_to_one_call_is_refused() {
    let source = "fn change(mut list<signed, [4]> a, ref list<signed, [4]> read) → void {\n a[0] ← 9\n print read[0]\n}\nmain {\n mut list<signed, [4]> a ← [1]\n ref list<signed, [4]> view ← a\n change(mut a, view)\n}";
    let found = error_diagnostics(source);
    assert_eq!(
        found,
        [("SEM052", Some(DiagnosticId::MutableBorrowConflict))]
    );
}

#[test]
fn bounded_view_cannot_outlive_a_match_binding() {
    let prefix = "union Packet { Row { list<signed, [4]> values } }\nmain {\n let list<signed, [4]> initial ← [1]\n let Packet packet ← variant Row { values = [2] } ∷ Packet\n ref list<signed, [4]> view ← initial\n match packet {\n  case Row let row {\n";
    let suffix = "  }\n }\n print view[0]\n}";
    let found = error_diagnostics(&format!("{prefix}   view ← row\n{suffix}"));
    assert_eq!(found, [("SEM054", Some(DiagnosticId::RefViewEscapeStore))]);
    let found = error_diagnostics(&format!(
        "{prefix}   ref list<signed, [4]> local ← row\n   print local[0]\n{suffix}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn bounded_view_cannot_outlive_a_caught_value() {
    let prefix = "fn fail() → void ⇥ string[4] { throw \"errs\" ↦ string[4] }\nmain {\n let string[4] initial ← \"init\"\n ref string[4] view ← initial\n do { fail() } catch caught {\n";
    let suffix = " }\n print view.length()\n}";
    let found = error_diagnostics(&format!("{prefix}  view ← caught\n{suffix}"));
    assert_eq!(found, [("SEM054", Some(DiagnosticId::RefViewEscapeStore))]);
    let found = error_diagnostics(&format!(
        "{prefix}  ref string[4] local ← caught\n  print local.length()\n{suffix}"
    ));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn a_bounded_ref_argument_lends_all_possible_sources_until_the_call_finishes() {
    let program = "fn lend(ref list<signed, [4]> xs) → ref list<signed, [4]> { return xs }
fn inspect(ref list<signed, [4]> view, mut list<signed, [4]> xs) → void {
 xs[0] ← 8
 print view[0]
}
fn take(ref list<signed, [4]> view, own list<signed, [4]> xs) → void {
 print view[0]
 print xs[0]
}
main {
 mut list<signed, [4]> a ← [1]
 mut list<signed, [4]> b ← [2]
 mut list<signed, [4]> c ← [3]
";
    for (views, view, roots) in [
        ("", "true ✓ a ✗ b", &["a", "b"][..]),
        ("", "true ✓ lend(a) ✗ lend(b)", &["a", "b"]),
        (
            " ref list<signed, [4]> va ← a\n ref list<signed, [4]> vb ← b\n",
            "true ✓ va ✗ vb",
            &["a", "b"],
        ),
        (" ref list<signed, [4]> va ← a\n", "va", &["a"]),
    ] {
        let program = format!("{program}{views}");
        for root in roots {
            let live = format!("{program} inspect({view}, mut {root})\n}}");
            assert_eq!(
                error_diagnostics(&live),
                [("SEM052", Some(DiagnosticId::MutableBorrowConflict))],
                "{live}"
            );
            let moved = format!("{program} take({view}, own {root})\n}}");
            assert_eq!(
                error_diagnostics(&moved),
                [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))],
                "{moved}"
            );
        }
        let released = format!("{program} inspect({view}, mut c)\n a[0] ← 4\n b[0] ← 5\n}}");
        assert!(error_diagnostics(&released).is_empty(), "{released}");
    }
}

#[test]
fn reborrowed_argument_uses_the_repointed_field_not_its_previous_field() {
    let source = "class Holder {
 mut list<signed, [4]> items
 mut list<signed, [4]> spare
}
fn inspect(ref list<signed, [4]> view, mut list<signed, [4]> xs) → void {
 xs[0] ← 8
 print view[0]
}
main {
 mut Holder holder ← Holder { items = [1], spare = [2] }
 let list<signed, [4]> other ← [3]
 ref list<signed, [4]> alternate ← other
 ref list<signed, [4]> view ← holder.items
 view ← holder.spare
 inspect(true ✓ view ✗ alternate, mut holder.items)
}";
    assert_eq!(error_diagnostics(source), []);
    assert_eq!(
        error_diagnostics(&source.replace("mut holder.items)", "mut holder.spare)")),
        [("SEM052", Some(DiagnosticId::MutableBorrowConflict))],
    );
}

#[test]
fn unmarked_bounded_parameter_ref_return_is_refused_with_e1539() {
    for kind in &KINDS {
        let via_local = format!(
            "fn first_view({ty} xs) → ref {ty} {{\n    ref {ty} r ← xs\n    return r\n}}\nmain {{}}\n",
            ty = kind.ty
        );
        assert_eq!(
            error_diagnostics(&via_local),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} via local",
            kind.label
        );
        let direct = format!(
            "fn first_view({ty} xs) → ref {ty} {{\n    return xs\n}}\nmain {{}}\n",
            ty = kind.ty
        );
        assert_eq!(
            error_diagnostics(&direct),
            [("SEM054", Some(DiagnosticId::RefViewEscapeReturn))],
            "{} direct",
            kind.label
        );
    }

    for source in [
        "fn first_view(pages[4] xs) → ref pages[4] {\n    ref pages[4] r ← xs\n    return r\n}\nmain {}",
        "fn first_view(pages[4] xs) → ref pages[4] {\n    return xs\n}\nmain {}",
        "fn chained(list<signed, [4]> xs) → ref list<signed, [4]> {\n    ref list<signed, [4]> r1 ← xs\n    ref list<signed, [4]> r2 ← r1\n    return r2\n}\nmain {}",
        "fn let_alias(list<signed, [4]> xs) → ref list<signed, [4]> {\n    ref list<signed, [4]> r ← xs\n    let _ c ← r\n    return c\n}\nmain {}",
        "fn repoint(ref list<signed, [4]> good, list<signed, [4]> bad) → ref list<signed, [4]> {\n    ref list<signed, [4]> r ← good\n    r ← bad\n    return r\n}\nmain {}",
        "fn choose(ref list<signed, [4]> good, list<signed, [4]> bad, bool flag) → ref list<signed, [4]> {\n    return flag ✓ good ✗ bad\n}\nmain {}",
        "fn lend(ref list<signed, [4]> xs) → ref list<signed, [4]> { return xs }\nfn forward(list<signed, [4]> xs) → ref list<signed, [4]> { return lend(xs) }\nmain {}",
        "class Holder {\n    mut list<signed, [4]> values\n}\nfn view(Holder holder) → ref list<signed, [4]> {\n    return holder.values\n}\nmain {}",
        "class Holder {\n    mut list<signed, [4]> values\n}\nfn view(Holder holder) → ref list<signed, [4]> {\n    ref list<signed, [4]> r ← holder.values\n    return r\n}\nmain {}",
        "class Relay {\n    fn view(list<signed, [4]> xs) → ref list<signed, [4]> {\n        ref list<signed, [4]> r ← xs\n        return r\n    }\n}\nmain {}",
        "main {\n    let _ leak ← fn (list<signed, [4]> xs) → ref list<signed, [4]> ∴ xs\n}",
        "main {\n    let (list<signed, [4]>) → ref list<signed, [4]> leak ← fn (list<signed, [4]> xs) ∴ xs\n}",
    ] {
        let found = error_diagnostics(source);
        assert!(
            found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn))),
            "{source}\n{found:?}"
        );
    }

    // Check the structured diagnostic args (`name` and `issue`) on the exact reproducer shape.
    let repro = "fn first_view(list<signed, [4]> xs) → ref list<signed, [4]> {
    ref list<signed, [4]> r ← xs
    return r
}
main {
    mut list<signed, [4]> buf ← [1, 2, 3, 4]
    ref list<signed, [4]> view ← first_view(buf)
    buf[1] ← 99
    print view[1]
}";
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let analyzed = analyze_source_with_config(repro, config);
    assert!(
        analyzed.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(DiagnosticId::RefViewEscapeReturn)
                && d.issue() == Some("ref_view_escape_return")
                && d.args
                    .iter()
                    .any(|arg| arg.name == "name" && arg.value == "r")
        }),
        "{:?}",
        analyzed.diagnostics
    );
}

#[test]
fn ref_marked_bounded_parameter_return_enforces_call_site_write_and_move_freeze() {
    let prefix = "fn first_view(ref list<signed, [4]> xs) → ref list<signed, [4]> {
    ref list<signed, [4]> r ← xs
    return r
}
main {
    mut list<signed, [4]> buf ← [1, 2, 3, 4]
    ref list<signed, [4]> view ← first_view(buf)
";
    let write_blocked =
        error_diagnostics(&format!("{prefix}    buf[1] ← 99\n    print view[1]\n}}"));
    assert_eq!(
        write_blocked,
        [("SEM052", Some(DiagnosticId::WriteWhileBorrowed))]
    );

    let move_blocked = error_diagnostics(&format!(
        "{prefix}    let _ moved ← own buf\n    print view[1]\n}}"
    ));
    assert_eq!(
        move_blocked,
        [("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))]
    );

    let write_after_last_use =
        error_diagnostics(&format!("{prefix}    print view[1]\n    buf[1] ← 99\n}}"));
    assert!(write_after_last_use.is_empty(), "{write_after_last_use:?}");

    let move_after_last_use = error_diagnostics(&format!(
        "{prefix}    print view[1]\n    let _ moved ← own buf\n    print moved[1]\n}}"
    ));
    assert!(move_after_last_use.is_empty(), "{move_after_last_use:?}");
}

#[test]
fn slice_intrinsic_return_from_ref_param_is_accepted() {
    let source = "fn window(ref list<b8> raw) → ref list<b8, size 2> ⇥ string {\n    return raw.slice<size 2>(1)\n}\nmain {}\n";
    let found = error_diagnostics(source);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn slice_intrinsic_return_from_local_storage_is_refused() {
    let source = "fn window() → ref list<b8, size 2> ⇥ string {\n    let list<b8> raw ← |00 01 02 03|\n    return raw.slice<size 2>(1)\n}\nmain {}\n";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM054", Some(DiagnosticId::RefViewEscapeReturn)))
            || found.contains(&("SEM057", Some(DiagnosticId::TensorViewEscape))),
        "{found:?}"
    );
}

#[test]
fn slice_intrinsic_return_freezes_source_until_last_use() {
    let funcs = "fn window(ref list<b8> raw) → ref list<b8, size 2> ⇥ string {\n    return raw.slice<size 2>(1)\n}\n";
    let write = format!(
        "{funcs}main {{\n    mut list<b8> raw ← |00 01 02 03|\n    let list<b8> other ← |aa bb cc dd|\n    let ref list<b8, size 2> fallback ← other.slice<size 2>(0)\n    let ref list<b8, size 2> view ← window(raw) ⊥ fallback\n    raw[0] ← 9\n    print view[0]\n}}\n"
    );
    let found = error_diagnostics(&write);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
    let after = format!(
        "{funcs}main {{\n    mut list<b8> raw ← |00 01 02 03|\n    let list<b8> other ← |aa bb cc dd|\n    let ref list<b8, size 2> fallback ← other.slice<size 2>(0)\n    let ref list<b8, size 2> view ← window(raw) ⊥ fallback\n    print view[0]\n    raw[0] ← 9\n}}\n"
    );
    let found = error_diagnostics(&after);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn slice_intrinsic_return_refuses_move_while_borrowed() {
    let source = "fn swallow(own list<b8> raw) → void { print raw[0] }\nfn window(ref list<b8> raw) → ref list<b8, size 2> ⇥ string {\n    return raw.slice<size 2>(1)\n}\nmain {\n    let list<b8> raw ← |00 01 02 03|\n    let list<b8> other ← |aa bb cc dd|\n    let ref list<b8, size 2> fallback ← other.slice<size 2>(0)\n    let ref list<b8, size 2> view ← window(raw) ⊥ fallback\n    swallow(own raw)\n    print view[0]\n}\n";
    let found = error_diagnostics(source);
    assert!(
        found.contains(&("SEM053", Some(DiagnosticId::CannotMoveWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn call_default_return_tracks_default_parameter_only() {
    let funcs = "fn boom() → ref list<signed, size 4> ⇥ string {\n    throw \"x\"\n}\nfn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    return boom() ⊥ a\n}\n";
    let unused = format!(
        "{funcs}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← choose(a, b)\n    b[0] ← 9\n    print view[0]\n}}\n"
    );
    let found = error_diagnostics(&unused);
    assert!(found.is_empty(), "unused b should stay writable: {found:?}");
    let used = format!(
        "{funcs}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← choose(a, b)\n    a[0] ← 9\n    print view[0]\n}}\n"
    );
    let found = error_diagnostics(&used);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}

#[test]
fn call_default_return_unions_proven_call_and_default_sources() {
    let funcs = "fn id(ref list<signed, size 4> a) → ref list<signed, size 4> ⇥ string { return a }\nfn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    return id(a) ⊥ b\n}\n";
    for root in ["a", "b"] {
        let source = format!(
            "{funcs}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← choose(a, b)\n    {root}[0] ← 9\n    print view[0]\n}}\n"
        );
        let found = error_diagnostics(&source);
        assert!(
            found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
            "{root}: {found:?}"
        );
    }
}

#[test]
fn call_default_with_unproven_argument_call_keeps_argument_frozen() {
    // Opaque/recursive boom(a) is unproven; the CallDefault soft path must not
    // drop `a` and leave only `b` as a complete summary.
    let funcs = "fn boom(ref list<signed, size 4> x) → ref list<signed, size 4> ⇥ string {\n    return boom(x)\n}\nfn choose(ref list<signed, size 4> a, ref list<signed, size 4> b) → ref list<signed, size 4> {\n    return boom(a) ⊥ b\n}\n";
    let source = format!(
        "{funcs}main {{\n    mut list<signed, size 4> a ← [1]\n    mut list<signed, size 4> b ← [2]\n    ref list<signed, size 4> view ← choose(a, b)\n    a[0] ← 9\n    print view[0]\n}}\n"
    );
    let found = error_diagnostics(&source);
    assert!(
        found.contains(&("SEM052", Some(DiagnosticId::WriteWhileBorrowed))),
        "{found:?}"
    );
}
