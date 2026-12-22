use crate::diagnostics::inspect_document;
use crate::index::SymbolKind;
use crate::source::{LineCol, LineIndex};
use radix_module::driver::Config;

#[test]
fn name_based_and_line_col_queries_resolve_symbols_and_references() {
    let source = "\
+++ toml
locale = \"en\"
+++ faber

# Two-dimensional point.
class Point {
    let signed x
    let signed y

    # Sum both coordinates.
    fn sum() → signed {
        return self.x + self.y
    }
}

enum Color {
    Red,
    Blue
}

main {
    let _ p ← Point { x ← 1, y ← 2 }
    let Color c ← Color.Red
    let signed ? ← p.sum()
    let Color ? ← c
}
";

    let analysis = inspect_document("geometry.fab", source, &Config::default(), None);
    assert!(
        analysis.diagnostics.is_empty(),
        "expected clean fixture, got {:?}",
        analysis.diagnostics
    );

    let index = &analysis.index;
    let lines = LineIndex::new(source);

    // Name-based lookup works for both short and qualified `Container.member` names.
    let sum_defs = index.definition_by_name("Point.sum");
    assert_eq!(sum_defs.len(), 1);
    assert_eq!(sum_defs[0].name, "sum");
    assert_eq!(sum_defs[0].qualified_name.as_deref(), Some("Point.sum"));
    assert_eq!(sum_defs[0].kind, SymbolKind::Method);
    assert!(sum_defs[0].hover_markdown.contains("Sum both coordinates."));

    let red_definitions = index.definition_by_name("Color.Red");
    assert_eq!(red_definitions.len(), 1);
    assert_eq!(red_definitions[0].kind, SymbolKind::EnumMember);

    let red_all_occurrences = index.references_by_name("Color.Red", true);
    assert_eq!(red_all_occurrences.len(), 2);
    let red_uses = index.references_by_name("Color.Red", false);
    assert_eq!(red_uses.len(), 1);

    // Substring symbol search matches qualified names case-insensitively.
    let matches = index.find_symbols("point.");
    let qualified: Vec<&str> = matches
        .iter()
        .filter_map(|hit| hit.qualified_name.as_deref())
        .collect();
    assert_eq!(qualified, vec!["Point.x", "Point.y", "Point.sum"]);

    // 1-based LineCol hover over `p.sum()` resolves to the method hover card.
    let call_byte = source.find("p.sum()").expect("find p.sum()") + 2;
    let call_lc = lines.line_col_at_byte(call_byte);
    assert!(call_lc.line > 1);
    let roundtrip = lines
        .byte_at_line_col(LineCol {
            line: call_lc.line,
            column: call_lc.column,
        })
        .expect("roundtrip line col");
    let hover = index.hover_at_byte(roundtrip).expect("hover on p.sum");
    assert!(hover.markdown.contains("fn sum() → signed"));
}

#[test]
fn dual_section_document_checks_and_navigates_both_program_and_test_sections() {
    let clean_source = "\
+++ toml
locale = \"en\"
+++ faber

# Double an integer.
@ public
fn twice(signed x) → signed {
    return x * 2
}

+++ faber test

test \"twice doubles input\" {
    let _ result ← twice(21)
    assert result ≡ 42
}
";

    let analysis = inspect_document("math.fab", clean_source, &Config::default(), None);
    assert!(
        analysis.diagnostics.is_empty(),
        "valid dual-section file should check clean, got {:?}",
        analysis.diagnostics
    );

    // 1. Go-to-definition from `twice(21)` inside `+++ faber test` jumps to `fn twice` in `+++ faber`.
    let test_call_byte = clean_source.find("twice(21)").expect("find twice(21)");
    let def_span = analysis
        .index
        .definition_at_byte(test_call_byte)
        .expect("definition from test section");
    assert_eq!(&clean_source[def_span.start..def_span.end], "twice");
    let lines = LineIndex::new(clean_source);
    assert_eq!(lines.line_col_at_byte(def_span.start).line, 7);

    // 2. Hover on `twice(21)` inside `+++ faber test` shows program doc comment and signature.
    let hover = analysis
        .index
        .hover_at_byte(test_call_byte)
        .expect("hover on twice in test section");
    assert!(
        hover.markdown.contains("Double an integer."),
        "expected program doc comment in test-section hover, got:\n{}",
        hover.markdown
    );

    // 3. References from `fn twice` in `+++ faber` includes the call inside `+++ faber test`.
    let decl_byte = clean_source.find("fn twice").expect("find fn twice") + 3;
    let refs = analysis.index.references_at_byte(decl_byte, true);
    assert_eq!(refs.len(), 2, "expected decl + test call, got {refs:?}");

    // 4. Hover on local `result` inside `+++ faber test` shows inferred type `int`.
    let result_byte = clean_source.find("result ←").expect("find result");
    let local_hover = analysis
        .index
        .hover_at_byte(result_byte)
        .expect("hover on test-local result");
    assert!(
        local_hover.markdown.contains("let signed result"),
        "expected inferred signed on test local, got:\n{}",
        local_hover.markdown
    );

    // 5. Type error inside `+++ faber test` reports diagnostic on the exact test-section line.
    let bad_test_source = "\
+++ toml
locale = \"en\"
+++ faber

@ public
fn twice(signed x) → signed {
    return x * 2
}

+++ faber test

test \"bad arg type\" {
    let signed ? ← twice(\"nope\")
}
";
    let bad = inspect_document("math.fab", bad_test_source, &Config::default(), None);
    assert!(
        !bad.diagnostics.is_empty(),
        "expected type error from +++ faber test section"
    );
    let bad_lines = LineIndex::new(bad_test_source);
    let err_line = bad_lines
        .line_col_at_byte(bad.diagnostics[0].span.start)
        .line;
    let expected_line = bad_lines
        .line_col_at_byte(bad_test_source.find("\"nope\"").expect("find nope"))
        .line;
    assert_eq!(
        err_line, expected_line,
        "diagnostic from +++ faber test must land on exact raw file line"
    );
}

#[test]
fn expression_bodies_and_suite_hooks_collect_ast_spans() {
    use crate::ast_spans::AstSpanFacts;
    use radix_module::services::inspect_diagnostics_for_source_without_discovery;

    let source = include_str!("../../radix-lsp/src/fixtures/expression_spans.fab");
    let inspection = inspect_diagnostics_for_source_without_discovery(
        "expression_spans.fab",
        source,
        false,
        None,
        None,
        &Config::default(),
    );
    let program = inspection.program.as_ref().expect("parsed program");
    let interner = inspection.interner.as_ref().expect("interner");
    let facts = AstSpanFacts::collect(program, interner);
    let body = source.split_once("+++ faber\n").unwrap().1;
    let spans: Vec<_> = facts
        .type_name_refs
        .iter()
        .filter(|(name, _)| name == "Point")
        .map(|(_, span)| &body[span.start as usize..span.end as usize])
        .collect();
    assert_eq!(
        spans.len(),
        7,
        "all type references in nested expression and suite bodies"
    );
    assert!(spans.iter().all(|text| *text == "Point"));
}

#[test]
fn check_document_reports_dual_section_test_errors_on_exact_line() {
    use crate::diagnostics::check_document;

    let source = "\
+++ toml
locale = \"en\"

+++ faber

@ public
fn twice(signed x) → signed {
    return x * 2
}

+++ faber test

test \"bad arg\" {
    let signed ? ← twice(\"nope\")
}
";
    let diags = check_document("math.fab", source, &Config::default(), None);
    assert!(
        !diags.is_empty(),
        "expected check_document to report +++ faber test error"
    );
    let lines = LineIndex::new(source);
    let err_line = lines.line_col_at_byte(diags[0].span.start).line;
    let expected_line = lines
        .line_col_at_byte(source.find("\"nope\"").expect("find nope"))
        .line;
    assert_eq!(
        err_line, expected_line,
        "check_document test diagnostic must anchor to exact raw file line"
    );
}

#[test]
fn dual_section_respects_public_filter_shadowing_and_private_refusal() {
    // 1. Test-local helper shadowing a @ public export + private program fn present:
    //    synthesized self-import excludes shadowed `twice` and private `secret`.
    let shadow_source = "\
+++ toml
locale = \"en\"

+++ faber

fn secret(signed x) → signed {
    return x + 1
}

@ public
fn twice(signed x) → signed {
    return secret(x) * 2
}

+++ faber test

fn twice(signed x) → signed {
    return x * 3
}

test \"local shadow wins\" {
    let signed ? ← twice(4)
}
";
    let shadowed = inspect_document("shadow.fab", shadow_source, &Config::default(), None);
    assert!(
        shadowed.diagnostics.is_empty(),
        "expected clean check when test section shadows @ public export and program has private helpers, got {:?}",
        shadowed.diagnostics
    );

    // 2. Reaching a private program fn directly from +++ faber test must stay refused.
    let private_reach_source = "\
+++ toml
locale = \"en\"

+++ faber

fn secret(signed x) → signed {
    return x + 1
}

@ public
fn twice(signed x) → signed {
    return secret(x) * 2
}

+++ faber test

test \"cannot call private\" {
    let signed ? ← secret(4)
}
";
    let refused = inspect_document("priv.fab", private_reach_source, &Config::default(), None);
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::DiagnosticSeverity::Error),
        "expected error when +++ faber test reaches private program fn"
    );
}

#[test]
fn hover_param_does_not_duplicate_mut_keyword() {
    let source = "\
+++ toml
locale = \"en\"

+++ faber

@ public
fn bump(mut signed x) → void {
    x ← x + 1
}
";
    let analysis = inspect_document("bump.fab", source, &Config::default(), None);
    let hits = analysis.index.definition_by_name("bump");
    assert_eq!(hits.len(), 1);
    assert!(
        !hits[0].hover_markdown.contains("mut mut"),
        "hover signature duplicated mut keyword: {}",
        hits[0].hover_markdown
    );
    assert!(
        hits[0].hover_markdown.contains("mut signed x"),
        "expected single `mut signed x` in hover signature: {}",
        hits[0].hover_markdown
    );
}

#[test]
fn dual_section_class_member_navigation() {
    let source = "\
+++ toml
locale = \"en\"
+++ faber

@ public
class Point {
    let signed x
    # Sum the coordinates.
    fn sum() → signed {
        return self.x
    }
}

@ public
class Other {
    let signed x
    fn sum() → signed {
        return self.x
    }
}

+++ faber test

test \"point\" {
    let _ p ← Point { x ← 1 }
    let _ other ← Other { x ← 2 }
    let signed ? ← p.sum()
    let signed ? ← p.x
    let signed ? ← other.sum()
    let signed ? ← other.x
}
";
    let analysis = inspect_document("geometry.fab", source, &Config::default(), None);
    assert!(
        analysis.diagnostics.is_empty(),
        "{:?}",
        analysis.diagnostics
    );
    for (decl, usage, doc) in [
        ("fn sum", "p.sum()", "Sum the coordinates."),
        ("signed x", "p.x\n", "signed x"),
    ] {
        let decl_byte = source.find(decl).unwrap() + decl.find(' ').unwrap() + 1;
        let use_byte = source.find(usage).unwrap() + 2;
        let def = analysis
            .index
            .definition_at_byte(use_byte)
            .expect("member definition");
        assert_eq!(def.start, decl_byte);
        let hover = analysis
            .index
            .hover_at_byte(use_byte)
            .expect("member hover");
        assert!(hover.markdown.contains(doc), "{}", hover.markdown);
        let refs = analysis.index.references_at_byte(decl_byte, true);
        assert!(refs.iter().any(|span| span.start == use_byte), "{refs:?}");
        let from_use = analysis.index.references_at_byte(use_byte, true);
        assert_eq!(refs, from_use);
        let other_use = if usage.starts_with("p.sum") {
            "other.sum()"
        } else {
            "other.x\n"
        };
        let other_byte = source.find(other_use).unwrap() + 6;
        assert!(!refs.iter().any(|span| span.start == other_byte));
        assert_ne!(analysis.index.definition_at_byte(other_byte), Some(def));
        assert!(
            analysis
                .index
                .references_by_name(
                    if usage.starts_with("p.sum") {
                        "Point.sum"
                    } else {
                        "Point.x"
                    },
                    true
                )
                .contains(&refs[0])
        );
    }
}
