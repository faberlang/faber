//! U-02 — inference accumulation for the union hole (`Type::InferUnion`).
//!
//! The standalone `∪` hole accumulates member types from direct flows into the
//! slot instead of binding a single inhabitant the way the monomorphic `_`
//! hole does. These tests lock the accumulation primitives in `infer.rs`
//! (unify arms, `accumulate_into_union_hole`, occurs guard) and the
//! `union_members` state on `TypeChecker`.
//!
//! Closeout filter: `cargo test -p radix --lib type_hole_union_infer`.

use super::*;
use crate::passes::typecheck::test_support;
use radix_target::Target;

// NOTE: `TypeChecker::new` borrows the `TypeTable` for the checker lifetime, so
// tests drive everything through `checker.types` (the same arena) and never
// keep a second handle to the table.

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
// Checker-level accumulation primitives
// ---------------------------------------------------------------------------

#[test]
fn union_hole_accumulates_direct_flows_and_dedups() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let var = InferVar(7001);
    let hole = fresh_union_hole(&mut checker, var.0);

    // First direct flow: the hole stays open and the member accumulates.
    let result = checker.unify_assign_issue(
        hole,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole, "union hole must stay open after accumulation");
    assert_eq!(members_of(&checker, var), vec![number]);

    // A second distinct flow accumulates both members.
    checker.unify_assign_issue(
        hole,
        text,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let got = members_of(&checker, var);
    assert_eq!(got.len(), 2, "two direct flows must accumulate both");
    assert!(got.contains(&number) && got.contains(&text));

    // A duplicate flow dedups through structural `equals`.
    checker.unify_assign_issue(
        hole,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let got = members_of(&checker, var);
    assert_eq!(got.len(), 2, "duplicate flows must dedup");
    assert!(checker.errors.is_empty(), "accumulation must not error");
}

#[test]
fn union_hole_accumulates_under_join_policy_too() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let var = InferVar(7002);
    let hole = fresh_union_hole(&mut checker, var.0);

    let result = checker.unify_join(
        hole,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole);
    assert_eq!(members_of(&checker, var), vec![number]);
}

#[test]
fn union_hole_merges_member_sets_without_moving() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let var_a = InferVar(7101);
    let var_b = InferVar(7102);
    let hole_a = fresh_union_hole(&mut checker, var_a.0);
    let hole_b = fresh_union_hole(&mut checker, var_b.0);

    checker.unify_assign_issue(
        hole_a,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    checker.unify_assign_issue(
        hole_b,
        text,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );

    // InferUnion ∪ InferUnion merges (copies) the other hole's set.
    let result = checker.unify_assign_issue(
        hole_a,
        hole_b,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole_a, "the accumulating hole stays open");
    let got = members_of(&checker, var_a);
    assert_eq!(got.len(), 2, "merge must union member sets");
    assert!(got.contains(&number) && got.contains(&text));

    // The source hole keeps its own members (copy, not move).
    assert_eq!(members_of(&checker, var_b), vec![text]);

    // Reverse argument order also merges, deduping shared members.
    checker.unify_assign_issue(
        hole_b,
        hole_a,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let got = members_of(&checker, var_b);
    assert_eq!(got.len(), 2, "reverse merge must also union sets");
    assert!(got.contains(&number) && got.contains(&text));
}

#[test]
fn union_hole_merging_same_hole_is_noop() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let var = InferVar(7103);
    let hole = fresh_union_hole(&mut checker, var.0);

    let result = checker.unify_assign_issue(
        hole,
        hole,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole);
    assert!(members_of(&checker, var).is_empty());
    assert!(checker.errors.is_empty());
}

#[test]
fn union_hole_flattens_explicit_union_members() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let var = InferVar(7201);
    let hole = fresh_union_hole(&mut checker, var.0);

    // An explicit `A ∪ B` value flowing into the hole contributes each member.
    let union_ty = checker.types.intern(Type::Union(vec![number, text]));
    let result = checker.unify_assign_issue(
        hole,
        union_ty,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole);
    let got = members_of(&checker, var);
    assert_eq!(got.len(), 2);
    assert!(got.contains(&number) && got.contains(&text));

    // Flattening an already-present member dedups.
    checker.unify_assign_issue(
        hole,
        union_ty,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(members_of(&checker, var).len(), 2);
}

#[test]
fn union_hole_occurs_check_rejects_recursive_member() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let var = InferVar(7301);
    let hole = fresh_union_hole(&mut checker, var.0);

    // Accumulating `lista<∪>` into `∪` would form a recursive semantic type.
    let array_of_hole = checker.types.array(hole);
    let result = checker.unify_assign_issue(
        array_of_hole,
        hole,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, checker.error_type);
    assert!(
        !checker.errors.is_empty(),
        "occurs violation must be diagnosed"
    );
    assert!(
        members_of(&checker, var).is_empty(),
        "no recursive member stored"
    );
}

#[test]
fn union_hole_occurs_check_allows_self_slot_flow() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let var = InferVar(7302);
    let hole = fresh_union_hole(&mut checker, var.0);

    let result = checker.unify_assign_issue(
        hole,
        hole,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(result, hole);
    assert!(checker.errors.is_empty());
    assert!(members_of(&checker, var).is_empty());
}

#[test]
fn union_hole_keeps_pending_monomorphic_member_and_later_resolution() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let var = InferVar(7401);
    let hole = fresh_union_hole(&mut checker, var.0);

    // Cross-shape `_` → `∪`: an unbound monomorphic hole is kept as a pending
    // member (finalize resolves it through substitutions).
    let mono = checker.fresh_infer();
    checker.unify_assign_issue(
        hole,
        mono,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let got = members_of(&checker, var);
    assert!(
        got.contains(&mono),
        "pending `_` hole must be kept as a member"
    );

    // Once the monomorphic hole binds, a later flow contributes its resolution.
    checker.unify_assign_issue(
        mono,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    checker.unify_assign_issue(
        hole,
        mono,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let got = members_of(&checker, var);
    assert!(
        got.contains(&number),
        "bound `_` resolution must accumulate"
    );
    assert!(checker.errors.is_empty());
}

#[test]
fn resolve_inferred_type_leaves_union_hole_visible() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let var = InferVar(7501);
    let hole = fresh_union_hole(&mut checker, var.0);

    // The hole resolves to itself (never collapsed to its member set) so
    // later `unify_with_policy` accumulation arms can still see it.
    assert_eq!(checker.resolve_inferred_type(hole), hole);

    // Accumulation must not create a substitution for the hole.
    checker.unify_assign_issue(
        hole,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(checker.resolve_inferred_type(hole), hole);
    assert!(
        checker.infer.substitutions.borrow().get(&var).is_none(),
        "union holes must never enter the substitution map"
    );
}

#[test]
fn monomorphic_infer_path_is_unchanged() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();

    // `_` holes still bind a single inhabitant through substitutions.
    let mono = checker.fresh_infer();
    let result = checker.unify_assign_issue(
        mono,
        number,
        span,
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    assert_eq!(checker.resolve_inferred_type(result), number);
    assert_eq!(checker.resolve_inferred_type(mono), number);

    // No union accumulation happened anywhere.
    assert!(
        checker.infer.union_members.borrow().is_empty(),
        "monomorphic `_` path must not touch union accumulation"
    );
}

// ---------------------------------------------------------------------------
// Source-level (analysis) acceptance
// ---------------------------------------------------------------------------

#[test]
fn type_pattern_constraint_reuses_union_accumulation() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let span = radix_lexer::Span::default();
    let number = checker.number_type();
    let text = checker.types.primitive(Primitive::String);
    let source_hole = checker.fresh_infer();

    assert!(checker.constrain_type_pattern(
        source_hole,
        number,
        span,
        radix_diagnostics::DiagnosticId::PatternTypeMismatch,
    ));
    assert!(checker.constrain_type_pattern(
        source_hole,
        text,
        span,
        radix_diagnostics::DiagnosticId::PatternTypeMismatch,
    ));

    let union_hole = checker.resolve_inferred_type(source_hole);
    let union_var = checker
        .infer_union_var_of(union_hole)
        .expect("pattern constraint must promote to InferUnion");
    let members = members_of(&checker, union_var);
    assert_eq!(members.len(), 2);
    assert!(members.contains(&number) && members.contains(&text));
    assert!(checker.errors.is_empty());
}

#[test]
fn param_hole_writeback_materializes_solved_union_on_hir() {
    // N4a writeback: finalize rewrites ret/err/expr/local but not params, so
    // the solved union must be written back onto the HIR param slot for the
    // exported signature to show the solve (the N4b seam reads `param.ty`).
    let result = test_support::analyze_ok_la(
        r"
functio probe(_ u) → vacuum {
    discerne u {
        casu signatus sit i { nota i }
        casu textus sit s { nota s }
    }
}
",
    );
    let hir = result.hir.as_ref().expect("hir");
    let func = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .expect("probe item");
    let Type::Union(members) = result.types.get(func.params[0].ty) else {
        panic!(
            "param slot must hold the solved union, got {:?}",
            result.types.get(func.params[0].ty)
        );
    };
    assert_eq!(members.len(), 2, "solve must keep both pattern members");
    assert!(
        members
            .iter()
            .any(|ty| matches!(result.types.get(*ty), Type::Primitive(Primitive::Signed)))
    );
    assert!(
        members
            .iter()
            .any(|ty| matches!(result.types.get(*ty), Type::Primitive(Primitive::String)))
    );
}
