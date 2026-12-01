//! `ref` views over bounded buffers: the bind rules over the four bounded
//! kinds (bounded list, bounded `string`, bounded `ascii`, bounded queue).
//!
//! A `ref` view accepts reads and `for from` iteration through it; a write or
//! mutating receiver through it is refused, a write to the view's source is
//! refused while the view is live (straight-line or inside a loop over the
//! view) and accepted after the view's last use, and a whole-value transfer
//! of the source — an `own` bind or an `own` call argument — is refused while
//! the view is live and accepted after its last use. Register-class
//! `vector`/`matrix` keep refusing the marker outright. Assertions use
//! diagnostic codes and issue slugs.

use crate::test_support::{analyze_source_with_config, issue};

fn issues(source: &str) -> Vec<String> {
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
            format!(
                "{}:{}",
                crate::catalog_semantic::semantic_spec(d.kind).code,
                issue(d).unwrap_or("<no issue slug>")
            )
        })
        .collect()
}

/// One bounded kind: the type spelling, a literal initializer, a read through
/// a view of it, a write to a `mut` local of it, and the through-view write
/// with the issue it must report. A kind with no index-assign uses its
/// mutating method for both writes.
struct Kind {
    label: &'static str,
    ty: &'static str,
    init: &'static str,
    read_b: &'static str,
    write_a: &'static str,
    write_b: &'static str,
    write_b_issue: &'static str,
}

const KINDS: [Kind; 4] = [
    Kind {
        label: "bounded list",
        ty: "list<int, size 4>",
        init: "[1, 2]",
        read_b: "print b[0]",
        write_a: "a[0] ← 9",
        write_b: "b[0] ← 9",
        write_b_issue: "SEM056:assign_through_ref",
    },
    Kind {
        label: "bounded string",
        ty: "string<size 8>",
        init: "\"abc\" ↦ string<size 8>",
        read_b: "print b.length()",
        write_a: "a[0] ← 'x'",
        write_b: "b[0] ← 'x'",
        write_b_issue: "SEM056:assign_through_ref",
    },
    Kind {
        label: "bounded ascii",
        ty: "ascii<size 8>",
        init: "'abc'",
        read_b: "print b.length()",
        write_a: "a[0] ← 'x'",
        write_b: "b[0] ← 'x'",
        write_b_issue: "SEM056:assign_through_ref",
    },
    Kind {
        label: "bounded queue",
        ty: "queue<int, size 2>",
        init: "empty",
        read_b: "print b.length()",
        write_a: "a.append(1)",
        write_b: "b.append(1)",
        write_b_issue: "SEM056:mutating_receiver_through_ref",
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
        let found = issues(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn writes_through_the_ref_view_are_refused() {
    for kind in &KINDS {
        let src = scenario(kind, &[view_bind(kind), kind.write_b.to_owned()]);
        assert_eq!(issues(&src), [kind.write_b_issue], "{}", kind.label);
    }
    // The bounded list also has a mutating method: the mutator through the
    // view is refused like on the other kinds.
    let list = &KINDS[0];
    let src = scenario(list, &[view_bind(list), "b.append(4)".to_owned()]);
    assert_eq!(issues(&src), ["SEM056:mutating_receiver_through_ref"]);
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
    assert_eq!(issues(&while_live), ["SEM052:write_while_borrowed"]);
    let after_last_use = scenario(
        list,
        &[
            view_bind(list),
            list.read_b.to_owned(),
            "a.append(3)".to_owned(),
        ],
    );
    assert!(issues(&after_last_use).is_empty());
}

#[test]
fn queue_remove_first_obeys_the_view_region() {
    let queue = &KINDS[3];
    let through_view = scenario(queue, &[view_bind(queue), "b.remove_first()".to_owned()]);
    assert_eq!(
        issues(&through_view),
        ["SEM056:mutating_receiver_through_ref"]
    );
    let while_live = scenario(
        queue,
        &[
            view_bind(queue),
            "a.remove_first()".to_owned(),
            queue.read_b.to_owned(),
        ],
    );
    assert_eq!(issues(&while_live), ["SEM052:write_while_borrowed"]);
    let after_last_use = scenario(
        queue,
        &[
            view_bind(queue),
            queue.read_b.to_owned(),
            "a.remove_first()".to_owned(),
        ],
    );
    assert!(issues(&after_last_use).is_empty());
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
            issues(&src),
            ["SEM052:write_while_borrowed"],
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
            issues(&src),
            ["SEM052:write_while_borrowed"],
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
        let found = issues(&src);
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
        let found = issues(&src);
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
            issues(&src),
            ["SEM053:cannot_move_while_borrowed"],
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
            issues(&src),
            ["SEM053:cannot_move_while_borrowed"],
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
        let found = issues(&src);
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
        let found = issues(&src);
        assert!(found.is_empty(), "{}: {found:?}", kind.label);
    }
}

#[test]
fn ref_over_a_scalar_vector_or_matrix_is_still_refused() {
    let scalar = "main {\n    let int a ← 1\n    ref int b ← a\n    print b\n}\n";
    assert_eq!(issues(scalar), ["SEM008:scalar_access_marker"]);
    let vector = "main {\n    let vf32[3] a ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n    ref vf32[3] v ← a\n    print v[0]\n}\n";
    assert_eq!(issues(vector), ["SEM008:scalar_access_marker"]);
    let matrix = "main {\n    let mf32[2, 2] a ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>\n    ref mf32[2, 2] m ← a\n    print m[[0, 0]]\n}\n";
    assert_eq!(issues(matrix), ["SEM008:scalar_access_marker"]);
}

/// The alternate write shapes are rejected even on mutable source values.
/// A queue ref also gets the borrow diagnostic, but that does not make queue
/// indexing a valid operation.
#[test]
fn unsupported_neighboring_write_shapes_are_refused() {
    for kind in [&KINDS[1], &KINDS[2]] {
        let source = scenario(kind, &["a.append('x')".to_owned()]);
        assert_eq!(
            issues(&source),
            ["SEM004:unknown_method"],
            "{} source",
            kind.label
        );
        let view = scenario(kind, &[view_bind(kind), "b.append('x')".to_owned()]);
        assert_eq!(
            issues(&view),
            ["SEM004:unknown_method"],
            "{} view",
            kind.label
        );
    }
    let queue = &KINDS[3];
    let source = scenario(queue, &["a[0] ← 9".to_owned()]);
    assert_eq!(issues(&source), ["SEM011:indexing_requires_array_or_map"]);
    let view = scenario(queue, &[view_bind(queue), "b[0] ← 9".to_owned()]);
    assert_eq!(
        issues(&view),
        [
            "SEM011:indexing_requires_array_or_map",
            "SEM056:assign_through_ref"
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
        let found = issues(&live);
        assert!(
            found
                .iter()
                .any(|issue| issue == "SEM052:write_while_borrowed"),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(
            kind,
            &[view_bind(kind), bind_c, read_c, kind.write_a.to_owned()],
        );
        assert!(
            issues(&dead).is_empty(),
            "{}: {:?}",
            kind.label,
            issues(&dead)
        );
    }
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
        let found = issues(&live);
        assert!(
            found
                .iter()
                .any(|issue| issue == "SEM053:cannot_move_while_borrowed"),
            "{}: {found:?}",
            kind.label
        );
        let dead = scenario(kind, &[view_bind(kind), bind_c, read_c, move_a]);
        assert!(
            issues(&dead).is_empty(),
            "{}: {:?}",
            kind.label,
            issues(&dead)
        );
    }
}

#[test]
fn bounded_ref_view_closure_capture_reports_name() {
    for kind in &KINDS {
        let source = scenario(
            kind,
            &[
                view_bind(kind),
                format!("let () → void read ← () → void ∴ do {{ {} }}", kind.read_b),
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
                    && issue(d) == Some("ref_view_escape_closure")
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
    mut list<int, size 4> a ← [1]
    ref list<int, size 4> b ← a
    let () → void outer ← () → void ∴ do {
        let () → int inner ← () → int ∴ b[0]
        print inner()
    }
    outer()
}
";
    let found = issues(nested);
    assert_eq!(
        found
            .iter()
            .filter(|i| *i == "SEM054:ref_view_escape_closure")
            .count(),
        2,
        "{found:?}"
    );
    let local = "main {
    let () → int read ← () → int ∴ do {
        mut list<int, size 4> a ← [1]
        ref list<int, size 4> b ← a
        return b[0]
    }
    print read()
}
";
    let found = issues(local);
    assert!(
        !found.iter().any(|i| i == "SEM054:ref_view_escape_closure"),
        "{found:?}"
    );
}

#[test]
fn bounded_ref_parameter_closure_capture_reports_name() {
    for kind in &KINDS {
        let source = format!(
            "fn inspect(ref {} b) → void {{\n    let () → void read ← () → void ∴ do {{ {} }}\n    read()\n}}\nmain {{}}\n",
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
                    && issue(d) == Some("ref_view_escape_closure")
                    && d.args
                        .iter()
                        .any(|arg| arg.name == "name" && arg.value == "b")
            }),
            "{}: {:?}",
            kind.label,
            result.diagnostics
        );
    }
    let source = "fn inspect(ref list<int> b) → void {\n    let () → void read ← () → void ∴ do { print b.length() }\n    read()\n}\nmain {}\n";
    assert!(issues(source).is_empty(), "{:?}", issues(source));
}

#[test]
fn nested_closure_captures_bounded_ref_closure_parameter() {
    for kind in &KINDS {
        let source = format!(
            "main {{\n    let _ outer ← (ref {} b) → void ∴ do {{\n        let () → void inner ← () → void ∴ do {{ {} }}\n        inner()\n    }}\n}}\n",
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
                    && issue(d) == Some("ref_view_escape_closure")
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
    let unbounded = "main {\n    let _ outer ← (ref list<int> b) → void ∴ do {\n        let () → void inner ← () → void ∴ do { print b.length() }\n        inner()\n    }\n}\n";
    assert!(issues(unbounded).is_empty(), "{:?}", issues(unbounded));
    let direct =
        "main {\n    let _ read ← (ref list<int, size 4> b) → void ∴ do { print b[0] }\n}\n";
    assert!(issues(direct).is_empty(), "{:?}", issues(direct));
}

#[test]
fn bounded_view_return_requires_parameter_roots_and_ref_return() {
    for kind in &KINDS {
        let local = format!(
            "fn make() → ref {} {{\n    let {} a ← {}\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            issues(&local),
            ["SEM054:ref_view_escape_return"],
            "{}",
            kind.label
        );
        let param = format!(
            "fn identity(ref {} a) → ref {} {{\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty
        );
        assert!(
            issues(&param).is_empty(),
            "{}: {:?}",
            kind.label,
            issues(&param)
        );
        let unmarked = format!(
            "fn identity(ref {} a) → {} {{\n    ref {} b ← a\n    return b\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty
        );
        assert!(
            issues(&unmarked).contains(&"SEM054:ref_view_escape_return".to_owned()),
            "{}: {:?}",
            kind.label,
            issues(&unmarked)
        );
    }
}

/// pages is a bounded buffer like the four KINDS but has no `.length()` or
/// index-assign, so it cannot join the shared scenario; its return-position
/// pair gets its own test. The admit shape mirrors the pages corpus case.
#[test]
fn pages_ref_view_return_follows_the_parameter_root_rule() {
    let direct = "fn id_generic<size N>(ref pages<size N> x) → ref pages<size N> {\n    return x\n}\nmain {}\n";
    assert!(issues(direct).is_empty(), "{:?}", issues(direct));
    let direct_unmarked =
        "fn id_generic<size N>(ref pages<size N> x) → pages<size N> {\n    return x\n}\nmain {}\n";
    assert!(
        issues(direct_unmarked).contains(&"SEM054:ref_view_escape_return".to_owned()),
        "{:?}",
        issues(direct_unmarked)
    );
    let param = "fn identity(ref pages<size 4> a) → ref pages<size 4> {\n    ref pages<size 4> b ← a\n    return b\n}\nmain {}\n";
    assert!(issues(param).is_empty(), "{:?}", issues(param));
    let unmarked = "fn identity(ref pages<size 4> a) → pages<size 4> {\n    ref pages<size 4> b ← a\n    return b\n}\nmain {}\n";
    assert!(
        issues(unmarked).contains(&"SEM054:ref_view_escape_return".to_owned()),
        "{:?}",
        issues(unmarked)
    );
}

#[test]
fn bounded_view_return_reports_name_and_closure_uses_own_return_context() {
    let source = "fn make() → ref list<int, size 4> {
    let list<int, size 4> a ← [1]
    ref list<int, size 4> b ← a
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
                && issue(d) == Some("ref_view_escape_return")
                && d.args
                    .iter()
                    .any(|arg| arg.name == "name" && arg.value == "b")
        }),
        "{:?}",
        result.diagnostics
    );

    let closure = "main {
    let _ id ← (ref list<int, size 4> a) → ref list<int, size 4> ∴ a
}";
    assert!(issues(closure).is_empty(), "{:?}", issues(closure));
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
            issues(&while_live),
            ["SEM052:write_while_borrowed"],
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
        let found = issues(&after_last_use);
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
            issues(&own_while_live),
            ["SEM053:cannot_move_while_borrowed"],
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
        let found = issues(&own_after_last_use);
        assert!(
            found.is_empty(),
            "{} own after last use: {found:?}",
            kind.label
        );
    }

    // Bounded stack uses mutating method `append` like bounded queue.
    let stack_live = "main {
    mut stack<int, size 2> a ← empty
    mut stack<int, size 2> other ← empty
    ref stack<int, size 2> cur ← a
    cur ← other
    other.append(1)
    print cur.length()
}
";
    assert_eq!(issues(stack_live), ["SEM052:write_while_borrowed"]);
    let stack_dead = "main {
    mut stack<int, size 2> a ← empty
    mut stack<int, size 2> other ← empty
    ref stack<int, size 2> cur ← a
    cur ← other
    print cur.length()
    other.append(1)
}
";
    assert!(issues(stack_dead).is_empty(), "{:?}", issues(stack_dead));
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
            issues(&while_live),
            ["SEM052:write_while_borrowed"],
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
        let found = issues(&after_last_use);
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
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    print cur[0]
    cur ← b
    a[0] ← 9
    print cur[0]
}
";
    assert!(
        issues(write_old_after_repoint).is_empty(),
        "{:?}",
        issues(write_old_after_repoint)
    );

    let repoint_back_while_live = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    print cur[0]
    cur ← b
    print cur[0]
    cur ← a
    a[0] ← 10
    print cur[0]
}
";
    assert_eq!(
        issues(repoint_back_while_live),
        ["SEM052:write_while_borrowed"]
    );

    let repoint_back_after_last_use = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    print cur[0]
    cur ← b
    print cur[0]
    cur ← a
    print cur[0]
    a[0] ← 10
}
";
    assert!(
        issues(repoint_back_after_last_use).is_empty(),
        "{:?}",
        issues(repoint_back_after_last_use)
    );
}

#[test]
fn repointing_bounded_ref_view_in_branch_keeps_both_sources_borrowed_until_last_use() {
    let write_new_after_branch = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    if true {
        cur ← b
    }
    b[0] ← 9
    print cur[0]
}
";
    assert_eq!(
        issues(write_new_after_branch),
        ["SEM052:write_while_borrowed"]
    );

    let write_old_after_branch = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    if true {
        cur ← b
    }
    a[0] ← 9
    print cur[0]
}
";
    assert_eq!(
        issues(write_old_after_branch),
        ["SEM052:write_while_borrowed"]
    );

    let write_both_after_last_use = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> b ← [3, 4]
    ref list<int, size 4> cur ← a
    if true {
        cur ← b
    }
    print cur[0]
    a[0] ← 9
    b[0] ← 8
}
";
    assert!(
        issues(write_both_after_last_use).is_empty(),
        "{:?}",
        issues(write_both_after_last_use)
    );
}

#[test]
fn returning_bounded_ref_view_repointed_to_local_is_refused() {
    for kind in &KINDS {
        let straight = format!(
            "fn leak(ref {} p) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    cur ← local\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            issues(&straight),
            ["SEM054:ref_view_escape_return"],
            "{} straight-line repoint to local",
            kind.label
        );

        let conditional = format!(
            "fn leak(ref {} p, bool flag) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    if flag {{\n        cur ← local\n    }}\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty
        );
        assert_eq!(
            issues(&conditional),
            ["SEM054:ref_view_escape_return"],
            "{} conditional repoint to local",
            kind.label
        );

        let param_repoint = format!(
            "fn pick(ref {} p1, ref {} p2) → ref {} {{\n    ref {} cur ← p1\n    cur ← p2\n    return cur\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.ty
        );
        let found = issues(&param_repoint);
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
            issues(&repoint_param_directly),
            ["SEM054:ref_view_escape_return"],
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
                "mut int i ← 0".to_owned(),
                "while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                write_other.clone(),
                read_v.clone(),
            ],
        );
        assert_eq!(
            issues(&while_live),
            ["SEM052:write_while_borrowed"],
            "{} loop-carried write while live",
            kind.label
        );

        let after_last_use = scenario(
            kind,
            &[
                bind_other.clone(),
                bind_cur.clone(),
                bind_v.clone(),
                "mut int i ← 0".to_owned(),
                "while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                read_v.clone(),
                write_other,
            ],
        );
        let found = issues(&after_last_use);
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
                "mut int i ← 0".to_owned(),
                "while i ≺ 2 {".to_owned(),
                "    v ← cur".to_owned(),
                "    cur ← other".to_owned(),
                "    i ← i + 1".to_owned(),
                "}".to_owned(),
                "swallow(own other)".to_owned(),
                read_v,
            ],
        );
        assert_eq!(
            issues(&own_while_live),
            ["SEM053:cannot_move_while_borrowed"],
            "{} loop-carried own while live",
            kind.label
        );

        let escape_return = format!(
            "fn leak(ref {} p) → ref {} {{\n    mut {} local ← {}\n    ref {} cur ← p\n    ref {} v ← p\n    mut int i ← 0\n    while i ≺ 2 {{\n        v ← cur\n        cur ← local\n        i ← i + 1\n    }}\n    return v\n}}\nmain {{}}\n",
            kind.ty, kind.ty, kind.ty, kind.init, kind.ty, kind.ty
        );
        assert_eq!(
            issues(&escape_return),
            ["SEM054:ref_view_escape_return"],
            "{} loop-carried escape return",
            kind.label
        );
    }

    // Multi-hop loop-carried propagation (`w ← v; v ← cur; cur ← other`).
    let multi_hop = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> other ← [3, 4]
    ref list<int, size 4> cur ← a
    ref list<int, size 4> v ← a
    ref list<int, size 4> w ← a
    mut int i ← 0
    while i ≺ 3 {
        w ← v
        v ← cur
        cur ← other
        i ← i + 1
    }
    other[0] ← 9
    print w[0]
}
";
    assert_eq!(issues(multi_hop), ["SEM052:write_while_borrowed"]);

    // Loop back-edge write before lexically-later re-point (`other[0] ← 9; print cur[0]; cur ← other`).
    let back_edge_write = "main {
    mut list<int, size 4> a ← [1, 2]
    mut list<int, size 4> other ← [3, 4]
    ref list<int, size 4> cur ← a
    mut int i ← 0
    while i ≺ 2 {
        other[0] ← 9
        print cur[0]
        cur ← other
        i ← i + 1
    }
}
";
    assert_eq!(issues(back_edge_write), ["SEM052:write_while_borrowed"]);
}
