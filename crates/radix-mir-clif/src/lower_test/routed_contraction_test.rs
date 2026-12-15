//! Routed contraction goes through its dedicated runtime ABI.
use super::*;
use crate::abi::{self, RUNTIME_SYMBOLS};
use crate::capability::{DeviceRoute, classify_with_types_and_device};
use radix_types::routed_contraction::{RoutedAxis as AxisSize, RoutedContraction};

#[test]
fn routed_contraction_lowers_to_runtime_symbol() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let f = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let bank_shape = types.intern_index(IndexExpr::Tuple(vec![two, two, two]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let x_shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let bank = types.tensor_with_shape(f, bank_shape);
    let ids = types.tensor_with_shape(id, ids_shape);
    let gates = types.tensor_with_shape(f, ids_shape);
    let x = types.tensor_with_shape(f, x_shape);
    let result = types.tensor_with_shape(f, x_shape);
    let contract = RoutedContraction {
        bank,
        ids,
        gates,
        x,
        result,
        extents: [2, 2, 3, 2, 2].map(AxisSize::Literal),
    };
    let locals = [bank, ids, gates, x, result]
        .into_iter()
        .enumerate()
        .map(|(i, ty)| local(i as u32, MirType::semantic(ty)))
        .collect();
    let args = (0..4)
        .map(|i| MirOperand::Place(MirPlace::local(MirLocalId(i))))
        .collect();
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::RoutedContraction(Box::new(contract)),
            args,
            Some(MirPlace::local(MirLocalId(4))),
            MirType::semantic(result),
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let route = DeviceRoute::default();
    let verdict = classify_with_types_and_device(&program, &types, &route);
    assert!(verdict.is_capable(), "{verdict:?}");
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let object = lower_program(&input).unwrap();
    assert!(names(&object, abi::device::TENSOR_ROUTED_CONTRACTION.name));
    assert!(
        RUNTIME_SYMBOLS
            .iter()
            .any(|s| s.name == abi::device::TENSOR_ROUTED_CONTRACTION.name)
    );
    assert!(abi::device::collects_tensors(
        &abi::device::TENSOR_ROUTED_CONTRACTION
    ));
}
