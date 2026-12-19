//! Typecheck pins for `textus.cursor()` / en `string.iterator()` → `cursor<littera>` (CC-2).

use super::TypeChecker;
use crate::locale::LocalePack;
use crate::{IndexExpr, Resolver, Type, TypeTable};
use radix_intrinsics::{
    IntrinsicReceiver, IntrinsicReturnKind, lookup_method_for_type, receivers_for_type,
};
use radix_lexer::Interner;
use radix_target::Target;

/// Direct table pin: `textus.cursor()` yields the `littera` text element (design note).
#[test]
fn text_cursor_type_is_cursor_of_character() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let text = checker.text_type();
    let text_ty = checker.types.get(text).clone();
    assert_eq!(receivers_for_type(&text_ty), &[IntrinsicReceiver::String]);
    let entry = lookup_method_for_type(&text_ty, "cursor", 0).expect("textus.cursor");
    assert_eq!(entry.return_kind, IntrinsicReturnKind::CursorStringOne);
    let element = checker.string_one_type();
    let cursor_ty = checker.types.cursor(element);
    let Type::Cursor(inner) = checker.types.get(cursor_ty).clone() else {
        panic!(
            "textus.cursor() is Type::Cursor, got {:?}",
            checker.types.get(cursor_ty)
        );
    };
    assert!(
        matches!(
            checker.types.get(inner),
            Type::BoundedString { capacity }
                if matches!(checker.types.get_index(*capacity), IndexExpr::Literal(1))
        ),
        "textus.cursor() element is textus[1], got {:?}",
        checker.types.get(inner)
    );
}

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

#[test]
fn en_string_cursor_accepts_as_iterator_character() {
    let source = r"fn walk(string s) → generator<string[1]> {
    return s.iterator()
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_string_retired_cursor_is_refused() {
    let source = r"fn walk(string s) → generator<string[1]> {
    return s.cursor()
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::UnknownMethod)),
        "expected unknown_method, got {:?}",
        result.diagnostics
    );
}
