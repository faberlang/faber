use super::width_params;
use radix_hir::{DefId, HirTypeParam, HirTypeParamConstraint};
use radix_lexer::{Span, Symbol};
use radix_syntax::GenericParamKind;

fn param(
    id: u32,
    name: u32,
    kind: GenericParamKind,
    constraint: HirTypeParamConstraint,
) -> HirTypeParam {
    HirTypeParam {
        def_id: DefId(id),
        kind,
        name: Symbol(name),
        span: Span::new(0, 0),
        constraint,
        default: None,
        domain: None,
    }
}

#[test]
fn width_parameter_names_preserve_hir_identity_across_generic_scopes() {
    let genus = [param(
        1,
        10,
        GenericParamKind::Type,
        HirTypeParamConstraint::Signed,
    )];
    let function = [
        param(2, 10, GenericParamKind::Type, HirTypeParamConstraint::Float),
        param(3, 11, GenericParamKind::Type, HirTypeParamConstraint::Any),
        param(4, 12, GenericParamKind::Size, HirTypeParamConstraint::Any),
    ];
    let names = width_params(&genus, &function);
    assert_eq!(names.len(), 3);
    assert_eq!(
        names.get(&DefId(1)),
        Some(&(Symbol(10), Some(radix_syntax::NumericParamKind::Signed)))
    );
    assert_eq!(
        names.get(&DefId(2)),
        Some(&(Symbol(10), Some(radix_syntax::NumericParamKind::Float)))
    );
    assert_eq!(names.get(&DefId(3)), Some(&(Symbol(11), None)));
    assert!(!names.contains_key(&DefId(4)));
    let genus_only = width_params(&genus, &[]);
    assert_eq!(genus_only.len(), 1);
    assert_eq!(
        genus_only.get(&DefId(1)),
        Some(&(Symbol(10), Some(radix_syntax::NumericParamKind::Signed)))
    );
}
