use super::*;
use crate::{Resolver, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

#[test]
fn concrete_param_int_hir_lowering_and_refusals() {
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut lowerer =
        Lowerer::new_with_contracts(&mut resolver, &mut types, &mut interner, None, None, None);
    let expr = |signed, width| TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::ParamInt {
            signed,
            width: Box::new(width),
        },
        builtin_head: None,
        span: Span::new(0, 1),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    };
    for (signed, bits, expected) in [
        (true, 2, NumericWidth::SignedBits(2)),
        (false, 1, NumericWidth::UnsignedBits(1)),
        (true, 64, NumericWidth::I64),
        (false, 64, NumericWidth::U64),
    ] {
        let ty = lowerer.lower_type(&expr(signed, ShapeExpr::Literal(bits)));
        assert_eq!(
            lowerer.types.get(ty),
            &Type::SizedNumeric(Primitive::Int, expected)
        );
    }
    for (signed, width, expected) in [
        (
            true,
            ShapeExpr::Literal(1),
            DiagnosticId::ParamIntInvalidWidth,
        ),
        (
            false,
            ShapeExpr::Literal(65),
            DiagnosticId::ParamIntInvalidWidth,
        ),
        (
            false,
            ShapeExpr::Infer,
            DiagnosticId::ParamIntExtentNotStatic,
        ),
    ] {
        let ty = lowerer.lower_type(&expr(signed, width));
        assert_eq!(lowerer.types.get(ty), &Type::Error);
        let errors = lowerer.take_errors();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].diagnostic_id, Some(expected));
    }
}

#[test]
fn symbolic_param_int_hir_lowering() {
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern("W");
    let mut lowerer =
        Lowerer::new_with_contracts(&mut resolver, &mut types, &mut interner, None, None, None);
    lowerer.push_type_params([(
        radix_hir::DefId(0),
        name,
        radix_syntax::GenericParamKind::Size,
    )]);
    let width = ShapeExpr::Add(
        Box::new(ShapeExpr::Var(radix_syntax::Ident {
            name,
            span: Span::new(0, 1),
        })),
        1,
    );
    for signed in [true, false] {
        let ty = lowerer.lower_param_int_type(signed, &width);
        let index = match lowerer.types.get(ty) {
            Type::SymbolicSigned { width } if signed => *width,
            Type::SymbolicUnsigned { width } if !signed => *width,
            other => panic!("unexpected type: {other:?}"),
        };
        assert!(matches!(
            lowerer.types.get_index(index),
            radix_types::IndexExpr::Affine { offset: 1, .. }
        ));
    }
    assert!(lowerer.take_errors().is_empty());
}
