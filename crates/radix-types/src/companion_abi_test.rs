//! The saved-pair layout: `(primals...) -> (Y, Saves)` and
//! `(primals..., Saves, upstream) -> (gradient slots)`, the contract a Phase 3
//! `custom_vjp` pair shares with a generated one.

use crate::companion_abi::{GradientSlot, gradient_slot};
use crate::{
    BackwardCompanionAbi, IndexExpr, Primitive, SavedBackwardAbi, Type, TypeId, TypeTable,
};
use radix_lexer::Interner;

fn tensor(types: &mut TypeTable) -> TypeId {
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(2));
    types.tensor_with_shape(f32, shape)
}

fn plain(types: &mut TypeTable, names: &Interner) -> BackwardCompanionAbi {
    let a = tensor(types);
    let b = tensor(types);
    let scalar = types.primitive(Primitive::Int);
    let value = types.primitive(Primitive::Float);
    BackwardCompanionAbi::describe(&[a, b, scalar], value, types, names).expect("plain ABI")
}

#[test]
fn saved_pair_is_the_custom_vjp_contract_around_the_plain_abi() {
    let mut types = TypeTable::new();
    let names = Interner::new();
    let plain = plain(&mut types, &names);
    let [a, b, scalar] = [
        plain.primal_params[0],
        plain.primal_params[1],
        plain.primal_params[2],
    ];
    let value = plain.upstream;
    let saves = types.intern(Type::Struct(crate::DefId(7)));
    let saved = SavedBackwardAbi::new(&plain, saves);
    assert_eq!(
        plain.backward_params(types.primitive(Primitive::None)),
        &[a, b, scalar, types.primitive(Primitive::None), value]
    );

    // forward_saved(primals...) -> (Y, Saves): the value first, the bundle second.
    assert_eq!(saved.forward_saved_params(), &[a, b, scalar]);
    assert_eq!(saved.forward_saved_return(), [value, saves]);
    // backward(primals..., Saves, upstream): the bundle after every primal, before the
    // upstream cotangent, which is the same `Y` the forward companion returns.
    assert_eq!(saved.backward_params(), &[a, b, scalar, saves, value]);
    assert_eq!(saved.gradient_slots(), &[a, b]);
    assert_eq!(saved.saves(), saves);
    assert_eq!(saved.plain(), &plain);
}

#[test]
fn saved_pair_inherits_the_wrt_pruned_gradient_tuple() {
    let mut types = TypeTable::new();
    let names = Interner::new();
    let full = plain(&mut types, &names);
    let saves = types.intern(Type::Struct(crate::DefId(9)));
    // `wrt = ["b"]` keeps only `b`'s slot; the parameters both companions take are
    // unchanged, so the pruned VJP reads the same primals and the same bundle.
    let pruned = BackwardCompanionAbi {
        primal_params: full.primal_params.clone(),
        gradient_slots: vec![full.gradient_slots[1]],
        upstream: full.upstream,
    };
    let saved = SavedBackwardAbi::new(&pruned, saves);
    assert_eq!(saved.gradient_slots(), &[full.gradient_slots[1]]);
    let mut expected = full.primal_params.clone();
    expected.extend([saves, full.upstream]);
    assert_eq!(saved.backward_params(), expected);
    assert_eq!(saved.forward_saved_return(), [full.upstream, saves]);

    // A single-slot and an empty `wrt` stay tuples the caller constructs; the contract
    // reports the slots without collapsing either arity.
    let none = BackwardCompanionAbi {
        primal_params: full.primal_params.clone(),
        gradient_slots: Vec::new(),
        upstream: full.upstream,
    };
    assert!(
        SavedBackwardAbi::new(&none, saves)
            .gradient_slots()
            .is_empty()
    );
}

#[test]
fn saved_pair_reports_the_tensor_slot_a_record_parameter_plans() {
    let mut types = TypeTable::new();
    let mut names = Interner::new();
    let field = names.intern("w");
    let a = tensor(&mut types);
    let record = types.record([(field, a)]);
    let value = types.primitive(Primitive::Float);
    let plain =
        BackwardCompanionAbi::describe(&[a, record], value, &mut types, &names).expect("plain ABI");
    let GradientSlot::Record { gradient, .. } = gradient_slot(record, &mut types, &names)
        .expect("record slot")
        .expect("planned")
    else {
        panic!("a record parameter plans a record gradient slot")
    };
    let saves = types.intern(Type::Struct(crate::DefId(11)));
    let saved = SavedBackwardAbi::new(&plain, saves);
    assert_eq!(saved.gradient_slots(), &[a, gradient]);
    assert_eq!(saved.forward_saved_params(), &[a, record]);
}
