//! VEC-2 pins: finalize canonicalizes the width/shape of register families
//! (`vector`, `matrix`, `sparsa`) so a solved index hole never survives in a
//! generic call's result type. The file also pins canonicalization of
//! `Type::Applied` size arguments.

use super::*;
use crate::{Resolver, TypeTable};
use radix_lexer::{Interner, Span};
use radix_target::Target;

fn solved_hole(checker: &mut TypeChecker<'_>, value: u64) -> crate::IndexId {
    let hole = checker.fresh_index_hole();
    let literal = checker.types.intern_index(IndexExpr::Literal(value));
    checker.constrain_index_equal(hole, literal, Span::default());
    hole
}

#[test]
fn canonicalize_replaces_solved_hole_in_register_families() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let f32_ty = checker.types.primitive(Primitive::Fractus);
    let hole = solved_hole(&mut checker, 3);
    let literal = checker.types.intern_index(IndexExpr::Literal(3));
    let carriers = [
        checker.types.vector_with_width(f32_ty, hole),
        checker.types.matrix_with_shape(f32_ty, hole),
        checker.types.sparsa_with_shape(f32_ty, hole),
    ];
    let expected = [
        checker.types.vector_with_width(f32_ty, literal),
        checker.types.matrix_with_shape(f32_ty, literal),
        checker.types.sparsa_with_shape(f32_ty, literal),
    ];
    for (carrier, expected) in carriers.into_iter().zip(expected) {
        let canonical = checker.canonicalize_type(carrier);
        assert!(
            checker.types.equals(canonical, expected),
            "solved hole must canonicalize to the literal width, got {:?}",
            checker.types.get(canonical)
        );
    }
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}

#[test]
fn canonicalize_replaces_solved_hole_in_applied_size_args() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let base = checker.types.intern(Type::Struct(crate::DefId(4117)));
    let hole_c = solved_hole(&mut checker, 4);
    let hole_w = solved_hole(&mut checker, 8);
    let hole_kvd = solved_hole(&mut checker, 4);
    let lit_4 = checker.types.intern_index(IndexExpr::Literal(4));
    let lit_8 = checker.types.intern_index(IndexExpr::Literal(8));

    let applied_with_holes = checker.types.intern(Type::Applied(
        base,
        vec![
            radix_types::AppliedArg::Size(hole_c),
            radix_types::AppliedArg::Size(hole_w),
            radix_types::AppliedArg::Size(hole_kvd),
        ],
    ));
    let expected = checker.types.intern(Type::Applied(
        base,
        vec![
            radix_types::AppliedArg::Size(lit_4),
            radix_types::AppliedArg::Size(lit_8),
            radix_types::AppliedArg::Size(lit_4),
        ],
    ));

    let canonical = checker.canonicalize_type(applied_with_holes);
    assert!(
        checker.types.equals(canonical, expected),
        "solved size holes in Type::Applied must canonicalize to literals, got {:?}",
        checker.types.get(canonical)
    );
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}
