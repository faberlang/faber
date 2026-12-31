//! Shape checks can project through a nullable record without dropping the check.

use super::*;

#[test]
fn optional_record_field_axis_lowers_through_a_presence_guard() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let buffer = interner.intern("buffer");
    let data = interner.intern("data");
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.intern(Type::Tensor(float, extent));
    let mut inner_fields = handroll::FxHashMap::default();
    inner_fields.insert(data, tensor);
    let inner = types.intern(Type::Record(inner_fields));
    let optional = types.option(inner);
    let mut outer_fields = handroll::FxHashMap::default();
    outer_fields.insert(buffer, optional);
    let holder = MirType::semantic(types.intern(Type::Record(outer_fields)));
    let vacuum = ty(&types, Primitive::Void);
    let check = MirShapeCheck {
        relations: vec![MirShapeRelation {
            left: MirShapeExpr::TensorFieldAxis {
                argument: 0,
                fields: vec![buffer, data],
                axis: 0,
            },
            right: MirShapeExpr::Literal(4),
        }],
        size_bindings: Vec::new(),
    };
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, holder)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::TensorShapeCheck(check),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            None,
            vacuum,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("optional record field shape check lowers");
    assert!(names(
        &object.bytes,
        crate::abi::device::TENSOR_SHAPE_CHECK.name
    ));
    assert!(names(&object.bytes, crate::abi::OPT_BITS.name));
    assert!(names(&object.bytes, crate::abi::OPT_SOME.name));
    assert!(
        !names(&object.bytes, crate::abi::device::TENSOR_PIN.name),
        "temporary shape arguments must not permanently pin tensors"
    );

    // A shape-size witness cannot produce an extent from an absent carrier.
    // Keep its former refusal until that operation has explicit absent semantics.
    let mut size_program = program;
    let signed = ty(&types, Primitive::Int);
    size_program.functions[0].locals.push(local(1, signed));
    size_program.functions[0].blocks[0].statements[0] = runtime_call(
        MirIntrinsic::TensorShapeSize(MirShapeExpr::TensorFieldAxis {
            argument: 0,
            fields: vec![buffer, data],
            axis: 0,
        }),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        Some(MirPlace::local(MirLocalId(1))),
        signed,
    );
    let error = emit_program(
        &size_program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect_err("shape-size through an optional record remains unsupported");
    assert_eq!(error.shape, "field of a non-genus");
}
