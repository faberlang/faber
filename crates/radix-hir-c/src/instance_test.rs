use super::*;
use radix_types::{GenericPolicyArg, IndexExpr, Primitive};

#[test]
fn non_type_application_arguments_are_unsafe() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let size = types.intern_index(IndexExpr::Literal(3));
    let arguments = [
        (AppliedArg::Type(number), false),
        (AppliedArg::Size(size), true),
        (
            AppliedArg::Policy(GenericPolicyArg::Policy(Symbol(0))),
            true,
        ),
        (AppliedArg::Policy(GenericPolicyArg::Param(Symbol(1))), true),
    ];
    for (argument, expected) in arguments {
        let application = types.intern(Type::Applied(number, vec![argument]));
        let actual = unsafe_argument(
            &types,
            application,
            &FxHashMap::default(),
            &mut Vec::new(),
            &FxHashMap::default(),
        );
        assert_eq!(actual, expected, "{argument:?}");
    }
}

#[test]
fn unsafe_argument_refuses_policy_arguments() {
    let mut types = TypeTable::new();
    let base = types.primitive(Primitive::Int);
    let concrete = types.intern(Type::Applied(base, vec![AppliedArg::Type(base)]));
    let policy = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Policy(GenericPolicyArg::Policy(Symbol(0)))],
    ));
    let forwarded = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Policy(GenericPolicyArg::Param(Symbol(0)))],
    ));
    let bases = FxHashMap::default();
    let collected = FxHashMap::default();
    assert!(!unsafe_argument(
        &types,
        concrete,
        &bases,
        &mut Vec::new(),
        &collected
    ));
    for id in [policy, forwarded] {
        assert!(unsafe_argument(
            &types,
            id,
            &bases,
            &mut Vec::new(),
            &collected
        ));
    }
}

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
        (
            AppliedArg::Policy(GenericPolicyArg::Policy(Symbol(1))),
            true,
        ),
        (AppliedArg::Policy(GenericPolicyArg::Param(Symbol(1))), true),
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
        vec![AppliedArg::Policy(GenericPolicyArg::Policy(Symbol(1)))],
    ));
    assert!(unsafe_argument(
        &types,
        policy,
        &generic_bases,
        &mut Vec::new(),
        &collected
    ));
}
#[test]
fn policy_arguments_are_not_safe_c_instances() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Primitive(Primitive::Int));
    let policy = types.intern(Type::Applied(
        base,
        vec![AppliedArg::Policy(GenericPolicyArg::Policy(Symbol(1)))],
    ));
    let ordinary = types.intern(Type::Applied(base, vec![AppliedArg::Type(base)]));
    let bases = FxHashMap::default();
    let collected = FxHashMap::default();
    assert!(unsafe_argument(
        &types,
        policy,
        &bases,
        &mut vec![],
        &collected
    ));
    assert!(!unsafe_argument(
        &types,
        ordinary,
        &bases,
        &mut vec![],
        &collected
    ));
}
