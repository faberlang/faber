use super::*;
use radix_hir::{HirTypeParam, HirTypeParamConstraint};
use radix_lexer::Symbol;
use radix_semantic::RuntimeExtentId;

fn size_param(def_id: u32, name: u32) -> HirTypeParam {
    HirTypeParam {
        domain: None,
        def_id: radix_hir::DefId(def_id),
        kind: radix_syntax::GenericParamKind::Size,
        name: Symbol(name),
        span: Span::default(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }
}

#[test]
fn only_unwitnessed_size_parameters_get_hidden_scalar_formals() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let source_witness = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let hidden_witness = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: 1 }));
    let mut builder = super::super::FunctionBuilder::new(&types);
    builder.add_param(
        radix_hir::DefId(100),
        Symbol(100),
        number,
        radix_hir::HirParamMode::Owned,
        Span::default(),
    );
    builder
        .signature
        .size_param_sources
        .insert(radix_hir::DefId(1), source_witness);

    builder.add_missing_size_carrier_params(&[&size_param(1, 1), &size_param(2, 2)], Span::default());

    assert!(builder.errors.is_empty(), "hidden carrier construction should succeed");
    assert_eq!(
        builder.storage.params.len(),
        2,
        "the witnessed N keeps its authored axis; only K is hidden"
    );
    assert_eq!(builder.storage.params[1].name, Some(Symbol(2)));
    assert_eq!(
        builder
            .bindings
            .get(&radix_hir::DefId(2))
            .map(|binding| binding.local),
        Some(builder.storage.params[1].local),
        "the source-level size parameter reads its hidden scalar formal"
    );
    assert_eq!(
        builder
            .signature
            .size_param_sources
            .get(&radix_hir::DefId(1)),
        Some(&source_witness)
    );
    assert_eq!(
        builder
            .signature
            .size_param_sources
            .get(&radix_hir::DefId(2)),
        Some(&hidden_witness)
    );
}

#[test]
fn method_hidden_size_witness_uses_absolute_parameter_ordinal() {
    use radix_hir::shape_obligations::ShapeRelationBoundary;
    use radix_mir::{MirOperand, MirPlace, MirShapeExpr};

    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: 2 }));
    let mut builder = super::super::FunctionBuilder::new(&types);
    builder.signature.formal_parameter_offset = 1;
    for id in [100, 101] {
        builder.add_param(
            radix_hir::DefId(id),
            Symbol(id),
            number,
            radix_hir::HirParamMode::Owned,
            Span::default(),
        );
    }
    builder.add_missing_size_carrier_params(&[&size_param(1, 1)], Span::default());
    let mut arguments = Vec::new();
    let shape = builder
        .lower_runtime_shape_source(
            RuntimeExtentId::ScalarParameter { parameter: 2 },
            &mut arguments,
            None,
            ShapeRelationBoundary::FunctionEntry,
            0,
        )
        .expect("hidden size carrier should resolve");
    assert_eq!(shape, MirShapeExpr::ScalarArgument { argument: 0 });
    assert_eq!(
        arguments,
        vec![MirOperand::Place(MirPlace::local(builder.storage.params[2].local))]
    );

    let mut authored_arguments = Vec::new();
    let authored = builder
        .lower_runtime_shape_source(
            RuntimeExtentId::ScalarParameter { parameter: 0 },
            &mut authored_arguments,
            None,
            ShapeRelationBoundary::FunctionEntry,
            0,
        )
        .expect("authored parameter should resolve after the receiver");
    assert_eq!(authored, MirShapeExpr::ScalarArgument { argument: 0 });
    assert_eq!(
        authored_arguments,
        vec![MirOperand::Place(MirPlace::local(builder.storage.params[1].local))]
    );
}
