use super::*;
use crate::passes::typecheck::Resolver;
use radix_target::Target;
use radix_types::TypeTable;

#[test]
fn closed_error_slot_solves_distinct_members_and_singletons() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let var = checker.fresh_union_hole();
    let text = checker.types.primitive(Primitive::String);
    let number = checker.number_type();
    let error = checker.error_type;
    checker
        .infer
        .union_members
        .borrow_mut()
        .insert(var, vec![error, text, text]);
    assert_eq!(checker.solve_trap_error_slot(var), text);
    checker
        .infer
        .union_members
        .borrow_mut()
        .insert(var, vec![text, number, text]);
    let result = checker.solve_trap_error_slot(var);
    assert_eq!(checker.types.get(result), &Type::Union(vec![text, number]));
}

#[test]
fn closed_error_slot_flattens_late_solved_union() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let var = checker.fresh_union_hole();
    let pending = checker.fresh_infer();
    let text = checker.types.primitive(Primitive::String);
    let number = checker.number_type();
    let union = checker.types.intern(Type::Union(vec![text, number]));
    checker
        .infer
        .union_members
        .borrow_mut()
        .insert(var, vec![text, pending]);
    checker.unify_assign_issue(
        pending,
        union,
        radix_lexer::Span::default(),
        radix_diagnostics::DiagnosticId::TypeMismatch,
    );
    let result = checker.solve_trap_error_slot(var);
    assert_eq!(checker.types.get(result), &Type::Union(vec![text, number]));
    assert!(checker.errors.is_empty());
}

#[test]
fn closed_error_slot_keeps_empty_hole_open() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let var = checker.fresh_union_hole();
    let error = checker.error_type;
    checker
        .infer
        .union_members
        .borrow_mut()
        .insert(var, vec![error]);
    let result = checker.solve_trap_error_slot(var);
    assert_eq!(checker.types.get(result), &Type::InferUnion(var));
}
