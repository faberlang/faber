//! `trim_unused_imports` must distinguish a real qualified package use from
//! text that only looks like one: `pos.x` is an identifier, `"strings.x"` is a
//! string literal, and a comment is not code. Keeping an import from such a
//! substring makes `go build` reject the file with "imported and not used".

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};
use std::collections::BTreeSet;

fn imports(paths: &[&'static str]) -> BTreeSet<&'static str> {
    paths.iter().copied().collect()
}

fn span() -> Span {
    Span::new(0, 1)
}

#[test]
fn identifier_substring_does_not_keep_an_unused_import() {
    let mut os = imports(&["os"]);
    trim_unused_imports(&mut os, "value := pos.x");
    assert!(
        os.is_empty(),
        "identifier `pos.x` must not keep the `os` import: {os:?}"
    );
}

#[test]
fn string_literal_substring_does_not_keep_an_unused_import() {
    let mut strings = imports(&["strings"]);
    trim_unused_imports(&mut strings, "marker := \"strings.x\"");
    assert!(
        strings.is_empty(),
        "string literal must not keep the `strings` import: {strings:?}"
    );
}

#[test]
fn comment_substring_does_not_keep_an_unused_import() {
    let mut os = imports(&["os"]);
    trim_unused_imports(&mut os, "// os.Exit(1)\nvalue := 1");
    assert!(
        os.is_empty(),
        "comment must not keep the `os` import: {os:?}"
    );

    let mut block = imports(&["os"]);
    trim_unused_imports(&mut block, "/* os.Exit(1) */ value := 1");
    assert!(
        block.is_empty(),
        "block comment must not keep the `os` import: {block:?}"
    );
}

#[test]
fn raw_literal_and_longer_identifier_do_not_keep_an_unused_import() {
    let mut raw = imports(&["strings"]);
    trim_unused_imports(&mut raw, "marker := `strings.x`");
    assert!(
        raw.is_empty(),
        "raw string literal must not keep the `strings` import: {raw:?}"
    );

    let mut longer = imports(&["os"]);
    trim_unused_imports(&mut longer, "value := xos.field");
    assert!(
        longer.is_empty(),
        "a longer identifier must not keep the `os` import: {longer:?}"
    );
}

/// A literal text→number conversion is folded to its constant at emit time,
/// which removes the only real `strconv` use; the string literal
/// `"strconv.marker"` in the same body must not keep the import alive.
#[test]
fn folded_literal_parse_does_not_keep_strconv_from_a_string_literal() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let marker = interner.intern("strconv.marker");
    let foldable = interner.intern("42");

    let marker_expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::String(marker)),
        ty: Some(text),
        span: span(),
    };
    let print_marker = HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![marker_expr]),
            ty: None,
            span: span(),
        }),
        span: span(),
    };
    let conversion = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Conversion {
            route: None,
            source: Box::new(HirExpression {
                id: HirId(7),
                kind: HirExpressionKind::Literal(HirLiteral::String(foldable)),
                ty: Some(text),
                span: span(),
            }),
            target: HirConversionTarget::Type(number),
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        ty: Some(number),
        span: span(),
    };
    let print_folded = HirStatement {
        id: HirId(4),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![conversion]),
            ty: None,
            span: span(),
        }),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![print_marker, print_folded],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let output = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go leaf emits the folded literal conversion");

    assert!(output.code.contains("strconv.marker"), "{}", output.code);
    assert!(output.code.contains("42"), "{}", output.code);
    assert!(
        !output.code.contains("\"strconv\""),
        "the folded parse must not keep `strconv` for a string literal: {}",
        output.code
    );
}
