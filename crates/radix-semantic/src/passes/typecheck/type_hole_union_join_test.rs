//! U-04 — mixed-source join under a union-hole (`∪`) expectation.
//!
//! Arrays, `si`/`secus` (and sibling `casu`/match branch joins) accumulate
//! member types when the expected type is a union hole, instead of going
//! through the monomorphic `common_type` join (which would reject
//! heterogeneous branches). Monomorphic and concrete expectations keep
//! today's `common_type` behavior byte-for-byte — no silent union widen.
//!
//! Closeout filter: `cargo test -p radix --lib type_hole_union_join`.

use super::*;
use radix_target::Target;

// NOTE: `TypeChecker::new` borrows the `TypeTable` for the checker lifetime,
// so tests drive everything through `checker.types` (the same arena) and
// never keep a second handle to the table.

fn fresh_union_hole(checker: &mut TypeChecker<'_>, var: u32) -> TypeId {
    checker.types.intern(Type::InferUnion(InferVar(var)))
}

fn members_of(checker: &TypeChecker<'_>, var: InferVar) -> Vec<TypeId> {
    checker
        .infer
        .union_members
        .borrow()
        .get(&var)
        .cloned()
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Checker-level join primitives
// ---------------------------------------------------------------------------

#[test]
fn common_type_accumulates_into_union_hole() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let var = InferVar(8101);
    let hole = fresh_union_hole(&mut checker, var.0);

    // Hole on the left: the other side becomes a member, the hole stays open.
    let result = checker.common_type(hole, number, span);
    assert_eq!(result, hole, "common_type must keep the hole open");
    assert_eq!(members_of(&checker, var), vec![number]);

    // Hole on the right: same accumulation, no error.
    let result = checker.common_type(text, hole, span);
    assert_eq!(result, hole);
    let got = members_of(&checker, var);
    assert_eq!(got.len(), 2);
    assert!(got.contains(&number) && got.contains(&text));

    // Hole against itself is a no-op.
    let result = checker.common_type(hole, hole, span);
    assert_eq!(result, hole);
    assert!(
        checker.errors.is_empty(),
        "union-hole joins must not diagnose"
    );
}

#[test]
fn common_type_union_hole_flattens_explicit_union_and_merges() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let var = InferVar(8102);
    let hole = fresh_union_hole(&mut checker, var.0);

    // An explicit union value joins by contributing each member.
    let union_ty = checker.types.intern(Type::Union(vec![number, text]));
    let result = checker.common_type(union_ty, hole, span);
    assert_eq!(result, hole);
    let got = members_of(&checker, var);
    assert_eq!(got.len(), 2);
    assert!(got.contains(&number) && got.contains(&text));

    // A second union hole merges its member set into this one (copy).
    let var_b = InferVar(8103);
    let hole_b = fresh_union_hole(&mut checker, var_b.0);
    checker.unify_assign_issue(
        hole_b,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let result = checker.common_type(hole, hole_b, span);
    assert_eq!(result, hole);
    assert_eq!(
        members_of(&checker, var).len(),
        2,
        "merge must dedup shared members"
    );
    assert!(checker.errors.is_empty());
}

#[test]
fn common_type_monomorphic_infer_does_not_accumulate() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();

    // `common_type` is not the monomorphic bind path: a `_` hole passed to it
    // keeps today's behavior (no union accumulation, no silent widen).
    let mono = checker.fresh_infer();
    checker.common_type(mono, number, span);
    assert!(
        checker.infer.union_members.borrow().is_empty(),
        "monomorphic join must not touch union accumulation"
    );
}

#[test]
fn common_type_heterogeneous_monomorphic_still_mismatches() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);

    // No silent union widen: number vs text without a hole still errors.
    let result = checker.common_type(number, text, span);
    assert_eq!(result, checker.error_type);
    assert!(
        !checker.errors.is_empty(),
        "heterogeneous monomorphic join must diagnose"
    );
    assert!(checker.infer.union_members.borrow().is_empty());
}

#[test]
fn common_type_concrete_join_unchanged() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();

    let result = checker.common_type(number, number, span);
    assert_eq!(checker.resolve_inferred_type(result), number);
    assert!(checker.errors.is_empty());
}

// ---------------------------------------------------------------------------
// Source-level (analysis) acceptance / rejection
// ---------------------------------------------------------------------------

// NOTE: the `si`/`secus` statement form is statement-only in the parser; the
// expression-level branch join is the `sic`/`secus` ternary, which lowers to
// the same `HirExpressionKind::Si` → `check_if` path as a `si` statement.
