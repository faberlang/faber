use super::*;
use radix_hir::{HirTypeParam, HirTypeParamConstraint};
use radix_lexer::Symbol;
use radix_semantic::RuntimeExtentId;

fn size_param(def_id: u32, name: u32) -> HirTypeParam {
    HirTypeParam {
        domain: None,
        def_id: radix_hir::DefId(def_id),
        kind: radix_syntax::GenericParamKind::Magnitudo,
        name: Symbol(name),
        span: Span::default(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
    }
}

#[test]
fn only_unwitnessed_size_parameters_get_hidden_scalar_formals() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Numerus);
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

    builder.add_missing_size_carrier_params(&[size_param(1, 1), size_param(2, 2)], Span::default());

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
