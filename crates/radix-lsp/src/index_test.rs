use crate::diagnostics::inspect_document;
use crate::position::LineIndex;
use crate::protocol::{Position, SymbolKind};
use radix_module::driver::Config;

/// Locate the UTF-16 [`Position`] of the `occurrence`th (0-based) match of `needle` in `source`.
fn pos_of(source: &str, needle: &str, occurrence: usize) -> Position {
    let mut start = 0;
    let mut seen = 0;
    while let Some(rel) = source[start..].find(needle) {
        let abs = start + rel;
        if seen == occurrence {
            return LineIndex::new(source).position_at_byte(abs);
        }
        seen += 1;
        start = abs + needle.len();
    }
    panic!("did not find occurrence #{occurrence} of {needle:?} in source");
}

#[test]
fn document_symbols_hover_definition_and_references_on_frontmatter_file() {
    let uri = "file:///virtual/geometry.fab";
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

# Add two integers.
fn add(signed a, signed b) → signed {
    return a + b
}

enum Color {
    Red,
    Blue
}

type Score = signed

const signed LIMIT = 10

main {
    let _ p ← Point { x ← 1, y ← 2 }
    let _ total ← add(p.x, p.sum())
    let signed ? ← total + LIMIT
}
";

    let (diagnostics, index) = inspect_document(uri, source, &Config::default(), None);
    assert!(
        diagnostics.is_empty(),
        "valid fixture should have zero diagnostics, got {diagnostics:?}"
    );

    // 1. Hierarchical document symbols.
    let symbols = index.document_symbols();
    let names: Vec<&str> = symbols.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["Point", "add", "Color", "Score", "LIMIT", "main"]
    );
    let point_sym = &symbols[0];
    assert_eq!(point_sym.kind, SymbolKind::Class);
    let point_children: Vec<(&str, SymbolKind)> = point_sym
        .children
        .iter()
        .map(|c| (c.name.as_str(), c.kind))
        .collect();
    assert_eq!(
        point_children,
        vec![
            ("x", SymbolKind::Field),
            ("y", SymbolKind::Field),
            ("sum", SymbolKind::Method),
        ]
    );
    let color_sym = &symbols[2];
    assert_eq!(color_sym.kind, SymbolKind::Enum);
    assert_eq!(color_sym.children.len(), 2);
    // Selection ranges must always lie inside their enclosing symbol ranges.
    for sym in symbols {
        assert!(sym.selection_range.start >= sym.range.start);
        assert!(sym.selection_range.end <= sym.range.end);
        for child in &sym.children {
            assert!(child.selection_range.start >= child.range.start);
            assert!(child.selection_range.end <= child.range.end);
        }
    }

    // 2. Hover over frontmatter returns None.
    assert!(
        index
            .hover(
                source,
                Position {
                    line: 1,
                    character: 2
                }
            )
            .is_none()
    );

    // 3. Hover over inferred `let _ total` binding shows inferred `int` type.
    let total_decl_pos = pos_of(source, "total", 0);
    let total_hover = index
        .hover(source, total_decl_pos)
        .expect("hover on inferred local");
    assert!(
        total_hover.contents.value.contains("let signed total"),
        "expected inferred type in hover, got:\n{}",
        total_hover.contents.value
    );

    // 4. Hover over `add` call site shows signature + leading `#` doc comment.
    let add_call_pos = pos_of(source, "add(", 1);
    let add_hover = index
        .hover(source, add_call_pos)
        .expect("hover on function call");
    assert!(
        add_hover
            .contents
            .value
            .contains("fn add(signed a, signed b) → signed"),
        "expected signature in hover, got:\n{}",
        add_hover.contents.value
    );
    assert!(
        add_hover.contents.value.contains("Add two integers."),
        "expected doc comment in hover, got:\n{}",
        add_hover.contents.value
    );

    // 5. Go-to-definition from `add(...)`, `total`, `Point { ... }`, `p.x`, and `p.sum()`.
    let add_def_pos = pos_of(source, "add(", 0);
    let add_loc = index
        .definition(uri, source, add_call_pos)
        .expect("definition for add");
    assert_eq!(add_loc.uri, uri);
    assert_eq!(add_loc.range.start, add_def_pos);

    let total_use_pos = pos_of(source, "total", 1);
    let total_loc = index
        .definition(uri, source, total_use_pos)
        .expect("definition for local total");
    assert_eq!(total_loc.range.start, total_decl_pos);

    let point_decl_pos = pos_of(source, "Point", 0);
    let point_ctor_pos = pos_of(source, "Point", 1);
    let point_loc = index
        .definition(uri, source, point_ctor_pos)
        .expect("definition for Point constructor");
    assert_eq!(point_loc.range.start, point_decl_pos);

    let px_pos = pos_of(source, "p.x", 0);
    let field_x_use = Position {
        line: px_pos.line,
        character: px_pos.character + 2,
    };
    let field_x_decl = pos_of(source, "let signed x", 0);
    let field_x_loc = index
        .definition(uri, source, field_x_use)
        .expect("definition for field p.x");
    assert_eq!(field_x_loc.range.start.line, field_x_decl.line);

    let psum_pos = pos_of(source, "p.sum()", 0);
    let method_sum_use = Position {
        line: psum_pos.line,
        character: psum_pos.character + 2,
    };
    let method_sum_decl = pos_of(source, "fn sum", 0);
    let method_sum_loc = index
        .definition(uri, source, method_sum_use)
        .expect("definition for method p.sum");
    assert_eq!(method_sum_loc.range.start.line, method_sum_decl.line);

    // 6. Find-references with and without declaration.
    let refs_with_decl = index.references(uri, source, total_use_pos, true);
    assert_eq!(refs_with_decl.len(), 2);
    let refs_without_decl = index.references(uri, source, total_use_pos, false);
    assert_eq!(refs_without_decl.len(), 1);
    assert_eq!(refs_without_decl[0].range.start, total_use_pos);
}

#[test]
fn hover_renders_types_and_keywords_in_active_file_locale() {
    let uri = "file:///virtual/latin_hover.fab";
    let source = "\
+++
locale = \"la\"
+++
functio adde(signatus a, signatus b) → signatus {
    redde a + b
}

incipit {
    sit _ summa ← adde(1, 2)
    sit signatus ? ← summa
}
";
    let (diagnostics, index) = inspect_document(uri, source, &Config::default(), None);
    assert!(
        diagnostics.is_empty(),
        "valid Latin fixture should check clean, got {diagnostics:?}"
    );

    let summa_pos = pos_of(source, "summa", 0);
    let hover = index
        .hover(source, summa_pos)
        .expect("hover on Latin local");
    assert!(
        hover.contents.value.contains("sit signatus summa"),
        "expected full Latin keyword + type spelling in Latin file hover, got:\n{}",
        hover.contents.value
    );

    let adde_call_pos = pos_of(source, "adde(", 1);
    let fn_hover = index
        .hover(source, adde_call_pos)
        .expect("hover on Latin function call");
    assert!(
        fn_hover
            .contents
            .value
            .contains("functio adde(signatus a, signatus b) → signatus"),
        "expected Latin function keyword and parameter types in hover, got:\n{}",
        fn_hover.contents.value
    );
}

#[test]
fn partial_analysis_and_ast_fallback_preserve_symbols_and_hover() {
    // 1. Typecheck error in `main` still retains HIR for `helper` and `val`.
    let uri_type_err = "file:///virtual/type_err.fab";
    let type_err_source = "\
fn helper(signed n) → signed {
    return n + 1
}

main {
    let _ val ← helper(5)
    let string bad ← val
    let string ? ← bad
}
";
    let (diags, index) = inspect_document(uri_type_err, type_err_source, &Config::default(), None);
    assert!(!diags.is_empty(), "expected type mismatch diagnostic");
    assert_eq!(index.document_symbols().len(), 2);
    let val_pos = pos_of(type_err_source, "val", 0);
    let val_hover = index
        .hover(type_err_source, val_pos)
        .expect("hover should still resolve despite later type error");
    assert!(
        val_hover.contents.value.contains("signed"),
        "expected inferred signed on val, got:\n{}",
        val_hover.contents.value
    );

    // 2. Early resolution failure (unknown identifier) stops before HIR,
    //    but AST fallback still produces document symbols.
    let uri_ast = "file:///virtual/unresolved.fab";
    let ast_source = "\
class Box {
    let signed value
}

fn broken() → signed {
    return does_not_exist
}
";
    let (ast_diags, ast_index) = inspect_document(uri_ast, ast_source, &Config::default(), None);
    assert!(!ast_diags.is_empty(), "expected unresolved name diagnostic");
    let ast_names: Vec<&str> = ast_index
        .document_symbols()
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(ast_names, vec!["Box", "broken"]);
    assert_eq!(ast_index.document_symbols()[0].children.len(), 1);
    assert_eq!(ast_index.document_symbols()[0].children[0].name, "value");
}

#[test]
fn type_annotations_variants_annotations_loops_and_catch_navigate_precisely() {
    let uri = "file:///virtual/edge_cases.fab";
    let source = "\
class Point {
    let signed x
}

enum Color {
    Red,
    Blue
}

@ faber deprecated { note = \"bump\" }
fn bump(Point p, list<Point> pts) → Color {
    mut signed acc ← p.x
    for from pts let item {
        acc ← acc + item.x
    }
    if acc ≻ 0 {
        return Color.Red
    }
    return Color.Blue
}

fn risky(signed n) → signed ⇥ string {
    if n ≺ 0 {
        throw \"neg\"
    }
    return n
}

main {
    let _ p ← Point { x ← 3 }
    let Color picked ← bump(p, [p])
    mut signed score ← 0
    match picked {
        case Color.Red {
            score ← 1
        }
        case Color.Blue {
            score ← 2
        }
    }
    do {
        let signed ? ← risky(-1)
    } catch err {
        let string ? ← err
    }
    let signed ? ← score
}
";

    let (diagnostics, index) = inspect_document(uri, source, &Config::default(), None);
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != Some(crate::protocol::DiagnosticSeverity::Error)),
        "fixture should have zero errors, got {diagnostics:?}"
    );

    // 1. Annotation string `"bump"` must NOT hijack the `fn bump` selection span.
    let fn_bump_pos = pos_of(source, "fn bump", 0);
    let bump_call_pos = pos_of(source, "bump(", 1);
    let bump_def = index
        .definition(uri, source, bump_call_pos)
        .expect("definition for bump");
    assert_eq!(
        bump_def.range.start.line, fn_bump_pos.line,
        "definition must land on `fn bump`, not `@ faber deprecated` string"
    );

    // 2. Type-position go-to-definition (`Point p`, `list<Point>`, `→ Color`).
    let point_decl_pos = pos_of(source, "Point", 0);
    let point_param_pos = pos_of(source, "Point", 1);
    let point_list_pos = pos_of(source, "Point", 2);
    assert_eq!(
        index
            .definition(uri, source, point_param_pos)
            .expect("def from param type")
            .range
            .start,
        point_decl_pos
    );
    assert_eq!(
        index
            .definition(uri, source, point_list_pos)
            .expect("def from generic type arg")
            .range
            .start,
        point_decl_pos
    );

    let color_decl_pos = pos_of(source, "Color", 0);
    let color_ret_pos = pos_of(source, "Color", 1);
    assert_eq!(
        index
            .definition(uri, source, color_ret_pos)
            .expect("def from return type")
            .range
            .start,
        color_decl_pos
    );

    // 3. Qualified enum expression (`Color.Red`) and match pattern (`case Color.Red`)
    //    split cleanly into `Color` -> enum and `Red` -> variant.
    let red_decl_pos = pos_of(source, "Red", 0);
    let expr_color_red = pos_of(source, "Color.Red", 0);
    assert_eq!(
        index
            .definition(uri, source, expr_color_red)
            .expect("Color in Color.Red expr")
            .range
            .start,
        color_decl_pos
    );
    let expr_red_pos = Position {
        line: expr_color_red.line,
        character: expr_color_red.character + 6,
    };
    assert_eq!(
        index
            .definition(uri, source, expr_red_pos)
            .expect("Red in Color.Red expr")
            .range
            .start,
        red_decl_pos
    );

    let case_color_red = pos_of(source, "Color.Red", 1);
    assert_eq!(
        index
            .definition(uri, source, case_color_red)
            .expect("Color in case Color.Red")
            .range
            .start,
        color_decl_pos
    );
    let case_red_pos = Position {
        line: case_color_red.line,
        character: case_color_red.character + 6,
    };
    assert_eq!(
        index
            .definition(uri, source, case_red_pos)
            .expect("Red in case Color.Red")
            .range
            .start,
        red_decl_pos
    );

    // 4. Loop binder `item` supports hover, definition, and references.
    let item_decl_pos = pos_of(source, "item", 0);
    let item_use_pos = pos_of(source, "item", 1);
    let item_hover = index
        .hover(source, item_decl_pos)
        .expect("hover on loop binder item");
    assert!(
        item_hover.contents.value.contains("Point"),
        "expected loop element type Point in hover, got:\n{}",
        item_hover.contents.value
    );
    assert_eq!(
        index
            .definition(uri, source, item_use_pos)
            .expect("def for loop binder item")
            .range
            .start,
        item_decl_pos
    );
    assert_eq!(index.references(uri, source, item_use_pos, true).len(), 2);

    // 5. Catch binder `err` supports hover, definition, and references.
    let err_decl_pos = pos_of(source, "err", 0);
    let err_use_pos = pos_of(source, "err", 1);
    let err_hover = index
        .hover(source, err_decl_pos)
        .expect("hover on catch binder err");
    assert!(
        err_hover.contents.value.contains("err"),
        "expected catch binder hover, got:\n{}",
        err_hover.contents.value
    );
    assert_eq!(
        index
            .definition(uri, source, err_use_pos)
            .expect("def for catch binder err")
            .range
            .start,
        err_decl_pos
    );
    assert_eq!(index.references(uri, source, err_use_pos, true).len(), 2);
}

#[test]
fn test_suite_loop_binder_uses_exact_span() {
    let uri = "file:///virtual/test_loop.fab";
    let source = include_str!("fixtures/test_loop.fab");
    let (diagnostics, index) = inspect_document(uri, source, &Config::default(), None);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let binder = pos_of(source, "item", 2);
    let usage = pos_of(source, "item", 3);
    assert_eq!(
        index
            .definition(uri, source, usage)
            .expect("binder definition")
            .range
            .start,
        binder
    );
    assert_eq!(index.references(uri, source, usage, true).len(), 2);
}

#[test]
fn semantic_cache_digest_is_location_free_and_fails_closed_on_warnings() {
    use crate::index::WorkspaceSemanticCache;
    use std::collections::BTreeMap;

    let unique = format!(
        "radix-lsp-digest-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let file = dir.join("math.fab");

    let base_src = "\
@ public
fn alpha(signed x) → signed {
    return x + 1
}

@ public
fn beta(signed y) → signed {
    return y * 2
}
";
    let moved_src = "\
# Reordered with extra comments and blank lines.

@ public
fn beta(signed y) → signed {
    return y + y
}


# Different body below.
@ public
fn alpha(signed x) → signed {
    let signed tmp ← x
    return tmp + 1
}
";
    let sig_changed_src = "\
@ public
fn alpha(signed x, signed delta) → signed {
    return x + delta
}

@ public
fn beta(signed y) → signed {
    return y * 2
}
";
    let warning_src = "\
@ public
fn alpha(signed x) → signed {
    let signed unused ← 0
    return x + 1
}
";

    let canonical_dir = std::fs::canonicalize(&dir).expect("canonicalize dir");
    let mut cache = WorkspaceSemanticCache::new();
    cache.set_root(canonical_dir);
    let config = Config::default();

    let extract = |src: &str| {
        std::fs::write(&file, src).expect("write fixture");
        let canonical_file = std::fs::canonicalize(&file).expect("canonicalize file");
        let uri = crate::diagnostics::uri_for_file_path(&canonical_file);
        let (diags, idx) = inspect_document(&uri, src, &config, None);
        let overlays = BTreeMap::from([(canonical_file.clone(), src.to_owned())]);
        cache.extract_module_summary(
            &canonical_file,
            &uri,
            src,
            &config,
            &overlays,
            &diags,
            Some(&idx),
        )
    };

    let base_entry = extract(base_src);
    let moved_entry = extract(moved_src);
    let sig_entry = extract(sig_changed_src);
    let warn_entry = extract(warning_src);

    let _ = std::fs::remove_dir_all(&dir);

    assert!(base_entry.is_provable(), "{base_entry:?}");
    assert!(moved_entry.is_provable(), "{moved_entry:?}");
    assert_eq!(
        base_entry.semantic_digest(),
        moved_entry.semantic_digest(),
        "blank lines, comments, body-only edits, and reordering must preserve semantic digest"
    );
    assert!(sig_entry.is_provable(), "{sig_entry:?}");
    assert_ne!(
        base_entry.semantic_digest(),
        sig_entry.semantic_digest(),
        "signature edits must change semantic digest"
    );
    assert!(
        !warn_entry.is_provable(),
        "warning-bearing modules must fail closed"
    );
}
