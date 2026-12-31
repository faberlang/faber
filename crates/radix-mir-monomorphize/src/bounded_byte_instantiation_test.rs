use super::*;
use crate::{
    IndexExpr, MirBlock, MirBlockId, MirConstant, MirFunctionId, MirParam, MirParamMode,
    MirProgram, MirValidationContext, Symbol, ValidatedMir,
};
use radix_mir::generic::{MirShapeBindings, instantiate_generic_type_with_shapes};

fn fixture(types: &mut TypeTable) -> (MirFunction, Symbol) {
    let name = Symbol(201);
    let element = types.intern(Type::Param(name));
    let capacity = types.intern_index(IndexExpr::Literal(3));
    let list = MirType::semantic(types.bounded_array(element, capacity));
    let span = Span::default();
    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: list,
        mode: MirParamMode::Owned,
        span,
    };
    let mut place = MirPlace::local(param.local);
    place
        .projections
        .push(MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(0),
        )));
    (
        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param],
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                span,
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(place))),
                    span,
                },
            }],
            return_ty: MirType::semantic(element),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
        name,
    )
}

#[test]
fn specialized_byte_index_keeps_generic_result_and_validates() {
    let mut types = TypeTable::new();
    let (mut function, name) = fixture(&mut types);
    let byte = MirType::semantic(types.bits(BitsWidth::B8));
    ensure_byte_index_type(&mut types);
    let bindings = MirGenericBindings::from_iter([(name, byte)]);
    preserve_index_results(&types, &mut function, &bindings).expect("repair byte read");
    assert_eq!(function.temps.len(), 1);
    let MirStatementKind::RuntimeCall { call, .. } = &function.blocks[0].statements[0].kind else {
        panic!("byte index must retain a typed scalar conversion");
    };
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        panic!("expected conversion");
    };
    assert_eq!(conversion.target_ty, byte);
    assert_eq!(conversion.flavor, MirConversionFlavor::Runtime);
    assert!(matches!(
        types.get(conversion.source_ty.semantic_id()),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
    ));
    assert!(
        matches!(&call.args[0], MirOperand::Place(place) if matches!(place.projections[0], MirProjection::ProvenIndex(_)))
    );
    function.params[0].ty = instantiate_generic_type_with_shapes(
        &mut types,
        function.params[0].ty,
        &bindings,
        &MirShapeBindings::default(),
        Span::default(),
    )
    .expect("instantiate byte carrier");
    function.return_ty = byte;
    ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("generic b8 read must validate with the ordinary u8 projection contract");
}

#[test]
fn non_byte_specialization_leaves_mir_identical() {
    let mut types = TypeTable::new();
    let (mut function, name) = fixture(&mut types);
    let original = function.clone();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    preserve_index_results(
        &types,
        &mut function,
        &MirGenericBindings::from_iter([(name, integer)]),
    )
    .expect("integer instantiation needs no repair");
    assert_eq!(
        function, original,
        "no extra operation on non-byte generic paths"
    );
}

#[test]
fn concrete_byte_index_still_yields_unsigned_byte() {
    let mut types = TypeTable::new();
    let (mut function, name) = fixture(&mut types);
    let byte = MirType::semantic(types.bits(BitsWidth::B8));
    ensure_byte_index_type(&mut types);
    let capacity = types.intern_index(IndexExpr::Literal(3));
    function.params[0].ty = MirType::semantic(types.bounded_octeti(capacity));
    function.return_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U8));
    let original = function.clone();
    preserve_index_results(
        &types,
        &mut function,
        &MirGenericBindings::from_iter([(name, byte)]),
    )
    .expect("concrete index needs no repair even inside a generic function");
    assert_eq!(function, original);
    ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        MirValidationContext::new(&types),
    )
    .expect("direct byte index retains its original unsigned-byte contract");
}
