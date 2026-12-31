use super::*;
use radix_lexer::Symbol;
use radix_types::space::{SpaceAxisDomain, SpaceAxisSpec, SpacePredicateBinOp, SpacePredicateExpr};
use radix_types::{DefId, IndexExpr, Primitive};

fn fixture() -> (TypeTable, SpaceRef, SpaceRef, SpaceRef, SpaceRef) {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(4));
    let axis = SpaceAxisSpec {
        def_id: DefId(100),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..4).map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    let mut spec = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![],
        axes: vec![axis],
        methods: vec![],
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::NotEq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
        },
    };
    types.register_space_domain(DefId(1), spec.clone());
    spec.space_def_id = DefId(2);
    spec.axes[0].def_id = DefId(200);
    types.register_space_domain(DefId(2), spec.clone());
    spec.space_def_id = DefId(3);
    spec.predicate = SpacePredicateExpr::bool(false);
    types.register_space_domain(DefId(3), spec);
    let parent = SpaceRef::Named(DefId(1));
    let subset = SpaceRef::Refine {
        base: Box::new(parent.clone()),
        span: (1, 2),
    };
    types.register_space_refinement(
        (1, 2),
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2))),
        },
    );
    (
        types,
        parent,
        subset,
        SpaceRef::Named(DefId(2)),
        SpaceRef::Named(DefId(3)),
    )
}

#[test]
fn owner_key_normalizes_and_rejects() {
    let (types, parent, subset, unrelated, empty) = fixture();
    let a = OwnerDomain::new(&types, parent.clone(), 10).unwrap();
    let b = OwnerDomain::new(&types, parent.clone(), 10).unwrap();
    let coords = [SpaceAxisValue::Int(2)];
    let key = a.key(&parent, &coords).unwrap();
    assert_eq!(key, a.key(&subset, &coords).unwrap());
    assert_eq!(key, a.key(&parent, &coords).unwrap());
    assert_ne!(key, b.key(&parent, &coords).unwrap());
    assert_eq!(a.len().unwrap(), SpaceCount::from(3_u128));
    assert_eq!(
        a.key(&parent, &[SpaceAxisValue::Int(1)]),
        Err(OwnerKeyError::InvalidPoint)
    );
    assert_eq!(
        a.key(&subset, &[SpaceAxisValue::Int(3)]),
        Err(OwnerKeyError::InvalidPoint)
    );
    assert_eq!(
        a.key(&unrelated, &coords),
        Err(OwnerKeyError::DomainMismatch)
    );
    let empty_owner = OwnerDomain::new(&types, empty.clone(), 10).unwrap();
    assert_eq!(empty_owner.len().unwrap(), SpaceCount::ZERO);
    assert_eq!(
        empty_owner.key(&empty, &coords),
        Err(OwnerKeyError::InvalidPoint)
    );
    let limited = OwnerDomain::new(&types, parent.clone(), 1).unwrap();
    assert_eq!(
        limited.key(&parent, &coords),
        Err(OwnerKeyError::Unaffordable)
    );
}
