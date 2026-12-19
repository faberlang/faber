//! Typecheck pins for `ascii.cursor()` → `cursor<littera>` (CC-1).

use super::TypeChecker;
use crate::{IndexExpr, Resolver, Type, TypeTable};
use radix_intrinsics::{
    IntrinsicReceiver, IntrinsicReturnKind, lookup_method_for_type, receivers_for_type,
};
use radix_lexer::Interner;
use radix_target::Target;

/// Direct table pin: `ascii.cursor()` is `Type::Cursor` of `littera` (design note).
#[test]
fn ascii_cursor_type_is_cursor_of_character() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let ascii = checker.ascii_type();
    let ascii_ty = checker.types.get(ascii).clone();
    assert_eq!(
        receivers_for_type(&ascii_ty),
        &[IntrinsicReceiver::Ascii, IntrinsicReceiver::String]
    );
    let entry = lookup_method_for_type(&ascii_ty, "cursor", 0).expect("ascii.cursor");
    assert_eq!(entry.return_kind, IntrinsicReturnKind::CursorAsciiOne);
    let element = checker.ascii_one_type();
    let cursor_ty = checker.types.cursor(element);
    let Type::Cursor(inner) = checker.types.get(cursor_ty).clone() else {
        panic!(
            "ascii.cursor() is Type::Cursor, got {:?}",
            checker.types.get(cursor_ty)
        );
    };
    assert!(
        matches!(
            checker.types.get(inner),
            Type::BoundedAscii { capacity }
                if matches!(checker.types.get_index(*capacity), IndexExpr::Literal(1))
        ),
        "ascii.cursor() element is ascii[1], got {:?}",
        checker.types.get(inner)
    );
}
