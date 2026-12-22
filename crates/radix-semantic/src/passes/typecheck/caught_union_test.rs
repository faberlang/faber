//! Lexical catches (`fac … cape`, and the conditional `si … cape` form) collect
//! the error types of their protected body into one sink and solve it with the
//! `capta` solver: one distinct member binds directly, several distinct members
//! bind the canonical union, and a nested boundary — including a `call ⊥
//! default` — contributes only to its nearest catch.

use crate::test_support::analyze_source_la;
use crate::{Primitive, Type, TypeId};
use radix_hir::visit::{HirVisitor, walk_cape, walk_program};

struct CapeBindings {
    tys: Vec<Option<TypeId>>,
}

impl HirVisitor for CapeBindings {
    fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
        self.tys.push(cape.binding_ty);
        walk_cape(self, cape);
    }
}

/// Analyze `source` and return each catch's binding type in source order.
pub(super) fn cape_bindings(source: &str) -> (crate::test_support::AnalyzedFixture, Vec<TypeId>) {
    let unit = analyze_source_la(source);
    assert!(
        !unit.diagnostics.iter().any(|diag| diag.is_error()),
        "expected no errors: {:?}",
        unit.diagnostics
    );
    let mut collector = CapeBindings { tys: Vec::new() };
    walk_program(&mut collector, unit.hir.as_ref().expect("hir"));
    let tys = collector
        .tys
        .into_iter()
        .map(|ty| ty.expect("catch binding_ty must be recorded"))
        .collect();
    (unit, tys)
}

fn assert_is_text(unit: &crate::test_support::AnalyzedFixture, ty: TypeId) {
    let text = unit.types.primitive(Primitive::String);
    assert!(
        unit.types.equals(ty, text),
        "expected a direct textus binding, got {:?}",
        unit.types.get(ty)
    );
}

/// Members of a solved union, as primitive tags for display in assertions.
fn union_primitives(
    unit: &crate::test_support::AnalyzedFixture,
    ty: TypeId,
) -> Vec<Option<Primitive>> {
    match unit.types.get(ty) {
        Type::Union(members) => members
            .iter()
            .map(|member| match unit.types.get(*member) {
                Type::Primitive(prim) => Some(*prim),
                _ => None,
            })
            .collect(),
        other => panic!("expected a union binding, got {other:?}"),
    }
}

#[test]
fn caught_union_empty_cape_binds_ignotum() {
    let (unit, tys) = cape_bindings(concat!(
        "functio f() → signatus {\n",
        "    fac {\n        redde 1\n    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    assert!(
        matches!(unit.types.get(binding), Type::Primitive(Primitive::Unknown)),
        "an empty protected body keeps `ignotum`, got {:?}",
        unit.types.get(binding)
    );
}

#[test]
fn caught_union_singleton_and_repeated_type_bind_directly() {
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n        redde cadit_textum()\n    } cape err {\n        redde 0\n    }\n",
        "    fac {\n",
        "        si verum { redde cadit_textum() } secus { redde cadit_textum() }\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    assert_eq!(tys.len(), 2, "two catches expected");
    for binding in tys {
        assert_is_text(&unit, binding);
    }
}

#[test]
fn caught_union_distinct_types_bind_the_canonical_union() {
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio cadit_numerum() → signatus ⇥ signatus {\n    redde 2\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n",
        "        si verum { redde cadit_textum() } secus { redde cadit_numerum() }\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    let members = union_primitives(&unit, binding);
    assert_eq!(members.len(), 2, "two distinct members: {members:?}");
    assert!(
        members.contains(&Some(Primitive::Int)) && members.contains(&Some(Primitive::String)),
        "the catch binds the union of both escaping error types"
    );
}

#[test]
fn caught_union_nested_boundaries_isolate_members() {
    // The inner catch owns only `cadit_textum`; the error thrown inside that
    // handler escapes to the restored outer boundary, which never sees the
    // inner body's textus member.
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio cadit_numerum() → signatus ⇥ signatus {\n    redde 2\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n",
        "        fac {\n            redde cadit_textum()\n        } cape internus {\n            redde cadit_numerum()\n        }\n",
        "    } cape externus {\n        redde 0\n    }\n",
        "}\n",
    ));
    assert_eq!(tys.len(), 2, "two catches expected");
    assert_is_text(&unit, tys[0]);
    let number = unit.types.primitive(Primitive::Int);
    assert!(
        unit.types.equals(tys[1], number),
        "the outer catch binds only the handler's escaping error, got {:?}",
        unit.types.get(tys[1])
    );
}

#[test]
fn caught_union_mixed_family_and_other_error_type() {
    // A declared fault family is one member beside an ordinary error type.
    let (unit, tys) = cape_bindings(concat!(
        "functio indicem() → signatus ⇥ IndexFault {\n    iace finge IndexFault.NegativeIndex\n}\n\n",
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n",
        "        si verum { redde indicem() } secus { redde cadit_textum() }\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    let members = union_primitives(&unit, binding);
    assert_eq!(members.len(), 2, "family and textus members: {members:?}");
    assert!(
        members.contains(&Some(Primitive::String)),
        "the ordinary error type is a member: {members:?}"
    );
    assert!(
        members.contains(&None),
        "the fault family is one nominal member: {members:?}"
    );
}

#[test]
fn caught_union_nested_capta_keeps_its_members_out_of_the_catch() {
    // The other nesting order: a `capta` inside the protected body owns the
    // textus error, so the catch collects only the outer producer's numerus.
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio cadit_numerum() → signatus ⇥ signatus {\n    redde 2\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n",
        "        sit _ r ← capta { cadit_textum() }\n",
        "        nota r\n",
        "        redde cadit_numerum()\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    let number = unit.types.primitive(Primitive::Int);
    assert!(
        unit.types.equals(binding, number),
        "a nested capta intercepts its own error, got {:?}",
        unit.types.get(binding)
    );
}

#[test]
fn caught_union_conditional_cape_binds_the_then_branch_members() {
    // The `si … cape` form opens the same collecting slot as `fac … cape`:
    // distinct producers inside the then-branch bind the canonical union.
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio cadit_numerum() → signatus ⇥ signatus {\n    redde 2\n}\n\n",
        "functio f() → signatus {\n",
        "    si verum {\n",
        "        si verum { redde cadit_textum() } secus { redde cadit_numerum() }\n",
        "    } cape err {\n",
        "        redde 0\n",
        "    } secus {\n",
        "        redde 1\n",
        "    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    let members = union_primitives(&unit, binding);
    assert_eq!(
        members.len(),
        2,
        "two distinct then-branch members: {members:?}"
    );
    assert!(
        members.contains(&Some(Primitive::Int)) && members.contains(&Some(Primitive::String)),
        "the conditional catch binds the union of both then-branch error types"
    );
}

#[test]
fn caught_union_call_default_inside_catch_does_not_pollute_binding() {
    // `call ⊥ default` keeps its own monomorphic local sink: the recovered
    // textus error never reaches the enclosing catch, which binds only the
    // escaping numerus producer.
    let (unit, tys) = cape_bindings(concat!(
        "functio cadit_textum() → signatus ⇥ textus {\n    redde 1\n}\n\n",
        "functio cadit_numerum() → signatus ⇥ signatus {\n    redde 2\n}\n\n",
        "functio f() → signatus {\n",
        "    fac {\n",
        "        sit _ n ← cadit_textum() ⊥ 0\n",
        "        nota n\n",
        "        redde cadit_numerum()\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    let [binding] = tys[..] else {
        panic!("expected exactly one catch, got {tys:?}");
    };
    let number = unit.types.primitive(Primitive::Int);
    assert!(
        unit.types.equals(binding, number),
        "⊥-recovered textus must not enter the catch binding, got {:?}",
        unit.types.get(binding)
    );
}
