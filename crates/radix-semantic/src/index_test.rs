//! Tests for index expression interning, variable identity, and the
//! alias-use index-hole freshening walk.
//!
//! These tests prove that `IndexExpr` values are interned as distinct `IndexIds`,
//! that `IndexVars` track identity correctly, that tuple and literal
//! expressions round-trip through the `TypeTable`, and that each use of an
//! alias body receives inference holes independent of every other use.

use super::{IndexExpr, IndexVar};
use crate::index::freshen_alias_index_holes;
use crate::test_support::{AnalyzedFixture, analyze_ok_la};
use crate::{Primitive, Type, TypeTable};
use radix_hir::{HirItemKind, HirStatementKind};
use radix_lexer::Symbol;

/// Types of the first function's body locals, in source order.
///
/// The alias-use proof needs locals inside a function body, not the entry
/// block, so the declared types can unify against differently-bounded
/// parameters.
fn function_local_tys(unit: &AnalyzedFixture) -> Vec<crate::TypeId> {
    let hir = unit.hir.as_ref().expect("HIR");
    let item = hir
        .items
        .iter()
        .find(|item| matches!(item.kind, HirItemKind::Function(_)))
        .expect("function item");
    let HirItemKind::Function(function) = &item.kind else {
        panic!("expected function item, got {item:?}");
    };
    let body = function.body.as_ref().expect("function body");
    body.statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.ty,
            _ => None,
        })
        .collect()
}

#[test]
fn intern_index_returns_stable_ids() {
    let mut types = TypeTable::new();
    let a = types.intern_index(IndexExpr::Literal(4));
    let b = types.intern_index(IndexExpr::Literal(4));
    assert_ne!(a, b);
    assert_eq!(types.get_index(a), &IndexExpr::Literal(4));
}

#[test]
fn index_equals_on_literals_params_and_tuples() {
    let mut types = TypeTable::new();
    let lit_a = types.intern_index(IndexExpr::Literal(3));
    let lit_b = types.intern_index(IndexExpr::Literal(3));
    let lit_c = types.intern_index(IndexExpr::Literal(4));
    assert!(types.index_equals(lit_a, lit_b));
    assert!(!types.index_equals(lit_a, lit_c));

    let n = types.intern_index(IndexExpr::Param(Symbol(1)));
    let m = types.intern_index(IndexExpr::Param(Symbol(1)));
    let k = types.intern_index(IndexExpr::Param(Symbol(2)));
    assert!(types.index_equals(n, m));
    assert!(!types.index_equals(n, k));

    let d0 = types.intern_index(IndexExpr::Literal(2));
    let d1 = types.intern_index(IndexExpr::Literal(3));
    let tuple = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    let tuple_copy = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    let tuple_rev = types.intern_index(IndexExpr::Tuple(vec![d1, d0]));
    assert!(types.index_equals(tuple, tuple_copy));
    assert!(!types.index_equals(tuple, tuple_rev));
}

#[test]
fn rank0_shape_is_empty_tuple() {
    let mut types = TypeTable::new();
    let shape = types.rank0_shape();
    assert!(matches!(types.get_index(shape), IndexExpr::Tuple(dims) if dims.is_empty()));
}

#[test]
fn unspecified_shape_is_singleton_per_table() {
    let mut types = TypeTable::new();
    let a = types.unspecified_shape();
    let b = types.unspecified_shape();
    assert_eq!(a, b);
    assert!(types.get_index(a).is_unspecified());
}

#[test]
fn tensor_equality_requires_element_and_shape() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Float);
    let shape_a = types.intern_index(IndexExpr::Literal(2));
    let shape_b = types.intern_index(IndexExpr::Literal(3));
    let t1 = types.tensor_with_shape(elem, shape_a);
    let t2 = types.tensor_with_shape(elem, shape_a);
    let t3 = types.tensor_with_shape(elem, shape_b);
    assert!(types.equals(t1, t2));
    assert!(!types.equals(t1, t3));
    assert!(matches!(types.get(t1), Type::Tensor(e, s) if *e == elem && *s == shape_a));
}

#[test]
fn alias_substitution_preserves_interval_step() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(1)));
    let replacement = types.primitive(Primitive::Float);
    let step = types.intern_index(IndexExpr::Literal(3));
    let interval = types.intervallum_with_step(param, step);
    let mut vars = handroll::FxHashMap::default();
    vars.insert(Symbol(1), replacement);

    let substituted = crate::index::substitute_alias_params(&mut types, interval, &vars);

    assert!(matches!(
        types.get(substituted),
        Type::Range(bound, actual_step) if *bound == replacement && *actual_step == step
    ));
}

#[test]
fn infer_hole_predicate_matches_infer_nodes() {
    let mut types = TypeTable::new();
    let hole = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let rank0 = types.rank0_shape();
    assert!(types.get_index(hole).is_infer());
    assert!(!types.get_index(rank0).is_infer());
}

#[test]
fn infer_index_vars_equal_by_id() {
    let mut types = TypeTable::new();
    let v0a = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let v0b = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let v1 = types.intern_index(IndexExpr::Infer(IndexVar(1)));
    assert!(types.index_equals(v0a, v0b));
    assert!(!types.index_equals(v0a, v1));
}

#[test]
fn freshen_gives_each_use_independent_capacity_holes() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let stored = types.fresh_index_infer_var();
    let stored_hole = types.intern_index(IndexExpr::Infer(stored));

    let queue = types.bounded_queue(element, stored_hole);
    let stack = types.bounded_stack(element, stored_hole);

    for body in [queue, stack] {
        let use_a = freshen_alias_index_holes(&mut types, body);
        let use_b = freshen_alias_index_holes(&mut types, body);
        let capacity_var = |ty| match types.get(ty) {
            Type::BoundedQueue { capacity, .. } | Type::BoundedStack { capacity, .. } => {
                match types.get_index(*capacity) {
                    IndexExpr::Infer(var) => *var,
                    other => panic!("expected Infer capacity, got {other:?}"),
                }
            }
            other => panic!("expected a bounded carrier, got {other:?}"),
        };
        let (a, b) = (capacity_var(use_a), capacity_var(use_b));
        assert_ne!(a, b, "each use must receive its own hole");
        assert_ne!(a, stored);
        assert_ne!(b, stored);
        assert_eq!(capacity_var(body), stored, "stored body keeps its hole");
    }
}

#[test]
fn freshen_reaches_shape_and_dimension_holes() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let stored = types.fresh_index_infer_var();
    let hole = types.intern_index(IndexExpr::Infer(stored));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![hole, four]));
    let tensor = types.tensor_with_shape(element, shape);

    let use_a = freshen_alias_index_holes(&mut types, tensor);
    let use_b = freshen_alias_index_holes(&mut types, tensor);
    let dims = |ty| match types.get(ty) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims.clone(),
            other => panic!("expected Tuple shape, got {other:?}"),
        },
        other => panic!("expected Tensor, got {other:?}"),
    };
    let (a, b) = (dims(use_a), dims(use_b));

    assert!(matches!(types.get_index(a[0]), IndexExpr::Infer(_)));
    assert!(matches!(types.get_index(b[0]), IndexExpr::Infer(_)));
    assert!(
        !types.index_equals(a[0], b[0]),
        "dimension holes differ per use"
    );
    assert!(
        !types.index_equals(a[0], hole),
        "use differs from the stored hole"
    );
    assert_eq!(a[1], four, "non-hole dimensions retain their id");
    assert_eq!(b[1], four);
}

#[test]
fn freshen_keeps_carriers_without_holes() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let capacity = types.intern_index(IndexExpr::Literal(8));
    let queue = types.bounded_queue(element, capacity);
    assert_eq!(freshen_alias_index_holes(&mut types, queue), queue);

    let axis = types.intern_index(IndexExpr::Param(Symbol(3)));
    let tensor = types.tensor_with_shape(element, axis);
    assert_eq!(freshen_alias_index_holes(&mut types, tensor), tensor);
}

#[test]
fn queue_and_stack_alias_uses_solve_independently() {
    // The ruling requires an explicit acquisition marker for a named bounded
    // queue or stack; `exemplum` keeps each parameter's own capacity for the
    // per-use alias hole to solve.
    for source in [
        r"typus Q = queue<signatus, magnitudo _>

functio f(queue<signatus, magnitudo 4> a, queue<signatus, magnitudo 2> b) → vacuum {
    sit Q x ← exemplum a
    sit Q y ← exemplum b
}",
        r"typus S = stack<signatus, magnitudo _>

functio f(stack<signatus, magnitudo 4> a, stack<signatus, magnitudo 2> b) → vacuum {
    sit S x ← exemplum a
    sit S y ← exemplum b
}",
    ] {
        let unit = analyze_ok_la(source);
        let local_tys = function_local_tys(&unit);
        assert_eq!(local_tys.len(), 2, "both uses must lower as locals");
        let solved = local_tys.iter().map(|ty| match unit.types.get(*ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => unit.types.get(*inner),
            other => other,
        });
        for (ty, expected) in solved.zip([4u64, 2]) {
            assert!(
                matches!(ty, Type::BoundedQueue { capacity, .. } | Type::BoundedStack { capacity, .. }
                    if matches!(unit.types.get_index(*capacity), IndexExpr::Literal(value) if *value == expected)),
                "use must solve its own capacity to {expected}, got {ty:?}"
            );
        }
    }
}

#[test]
fn container_alias_element_holes_solve_independently() {
    // Fresh call results keep the literal elements acquisitions-free (the
    // bounded-ascii explicit-value ruling), while the per-use alias hole still
    // solves from each element's own capacity.
    let unit = analyze_ok_la(
        r"typus W = lista<ascii<magnitudo _>>

functio f() → vacuum {
    sit W x ← [g()]
    sit W y ← [h()]
}

functio g() → ascii<magnitudo 1> { redde 'a' }
functio h() → ascii<magnitudo 2> { redde 'ab' }",
    );
    let local_tys = function_local_tys(&unit);
    assert_eq!(local_tys.len(), 2, "both uses must lower as locals");
    for (ty, expected) in local_tys.iter().zip([1u64, 2]) {
        let array = match unit.types.get(*ty) {
            Type::Alias(_, inner) => unit.types.get(*inner),
            other => other,
        };
        assert!(
            matches!(array, Type::Array(element)
                if matches!(unit.types.get(*element),
                    Type::BoundedAscii { capacity } if matches!(unit.types.get_index(*capacity),
                        IndexExpr::Literal(value) if *value == expected))),
            "element hole must solve to ascii<{expected}>, got {array:?}"
        );
    }
}
