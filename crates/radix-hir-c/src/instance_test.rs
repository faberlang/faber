use super::*;
use radix_types::{GenericPolicyArg, IndexExpr};

#[test]
fn policy_and_size_arguments_are_unsafe_for_instance_layouts() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Struct(DefId(1)));
    let leaf = types.intern(Type::Struct(DefId(2)));
    let size = types.intern_index(IndexExpr::Literal(3));
    let mut generic_bases = FxHashMap::default();
    let collected = FxHashMap::default();
    let args = [
        (AppliedArg::Type(leaf), false),
        (AppliedArg::Size(size), true),
        (AppliedArg::Via(GenericPolicyArg::Policy(Symbol(1))), true),
        (AppliedArg::Via(GenericPolicyArg::Param(Symbol(1))), true),
    ];
    for (arg, expected) in args {
        let applied = types.intern(Type::Applied(base, vec![arg]));
        assert_eq!(
            unsafe_argument(&types, applied, &generic_bases, &mut Vec::new(), &collected),
            expected
        );
    }
    generic_bases.insert(DefId(1), vec![Symbol(1)]);
    let policy = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Via(GenericPolicyArg::Policy(Symbol(1)))],
    ));
    assert!(unsafe_argument(
        &types,
        policy,
        &generic_bases,
        &mut Vec::new(),
        &collected
    ));
}
