//! Typecheck pins for `textus.cursor()` / en `string.iterator()` → `cursor<littera>` (CC-2).

use super::TypeChecker;
use crate::locale::LocalePack;
use crate::{Primitive, Resolver, Type, TypeTable};
use radix_intrinsics::{
    IntrinsicReceiver, IntrinsicReturnKind, lookup_method_for_type, receivers_for_type,
};
use radix_lexer::Interner;
use radix_target::Target;

/// Direct table pin: `textus.cursor()` yields the `littera` text element (D10.1).
#[test]
fn text_cursor_type_is_cursor_of_character() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let text = checker.text_type();
    let text_ty = checker.types.get(text).clone();
    assert_eq!(receivers_for_type(&text_ty), &[IntrinsicReceiver::Textus]);
    let entry = lookup_method_for_type(&text_ty, "cursor", 0).expect("textus.cursor");
    assert_eq!(entry.return_kind, IntrinsicReturnKind::CursorLittera);
    let element = checker.text_element_type();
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
            Type::Primitive(Primitive::Littera)
        ),
        "textus.cursor() element is littera (D10.1), got {:?}",
        checker.types.get(inner)
    );
}

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

#[test]
fn en_string_cursor_accepts_as_iterator_character() {
    let source = r"fn walk(string s) → iterator<char> {
    return s.iterator()
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn en_string_retired_cursor_is_refused() {
    let source = r"fn walk(string s) → iterator<char> {
    return s.cursor()
}";
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        result.diagnostics.iter().any(|diagnostic| diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "unknown_method")),
        "expected unknown_method, got {:?}",
        result.diagnostics
    );
}
