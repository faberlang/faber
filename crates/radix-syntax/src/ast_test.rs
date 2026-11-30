use super::*;

#[test]
fn via_slot_types_preserve_words_and_parameter_identity() {
    let ident = Ident {
        name: Symbol(7),
        span: Span::new(3, 8),
    };
    let reduction = ReductionOperator::Param(ident.clone());
    let sort = SortOrder::Param(ident);
    for name in [
        match reduction {
            ReductionOperator::Param(name) => name,
            _ => panic!(),
        },
        match sort {
            SortOrder::Param(name) => name,
            _ => panic!(),
        },
    ] {
        assert_eq!(name.name, Symbol(7));
        assert_eq!(name.span, Span::new(3, 8));
    }
    assert!(matches!(
        ReductionOperator::Word(ReductaOp::Sum),
        ReductionOperator::Word(ReductaOp::Sum)
    ));
    assert!(matches!(
        SortOrder::Word(SortDirection::Descending),
        SortOrder::Word(SortDirection::Descending)
    ));
}
