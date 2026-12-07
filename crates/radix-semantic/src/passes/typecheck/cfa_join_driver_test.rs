//! Direct coverage of the normal-edge join driver before its result is applied.

use super::*;
use radix_target::Target;
use radix_types::TypeTable;

#[test]
fn cfa_join_assigned_edge_returns_base() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    let errata = checker.types.intern(Type::Struct(DefId(1)));
    let bonum = checker.types.intern(Type::Struct(DefId(2)));
    let base_ty = checker.types.intern(Type::Union(vec![errata, bonum]));
    let r = DefId(3);
    let base = BindingInfo {
        ty: base_ty,
        scalar_text: false,
        mutable: true,
    };
    let narrowed = BindingInfo { ty: errata, ..base };
    checker.flow.flow_bases.insert(r, base);
    let mut incoming =
        FlowEdgeState::capture(Default::default(), checker.flow.range_flow.snapshot());
    incoming.bindings.insert(r, narrowed);
    let mut assigned = incoming.clone();
    assigned.mark_all_invalidated([r]);
    let untouched = incoming.clone();

    assert_ne!(base_ty, errata);
    let joined = checker.join_flow_states(&incoming, &[&assigned, &untouched]);
    assert_eq!(
        joined.bindings.get(&r).expect("joined binding r").ty,
        base_ty
    );
}
