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
        (true, 128, NumericWidth::SignedBits(128)),
        (false, 256, NumericWidth::UnsignedBits(256)),
        (true, 65535, NumericWidth::SignedBits(65535)),
        (false, 65535, NumericWidth::UnsignedBits(65535)),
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
            ShapeExpr::Literal(65536),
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

#[test]
fn concrete_and_symbolic_param_bits_hir_lowering_and_refusals() {
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let s = interner.intern("S");
    let e = interner.intern("E");
    let m = interner.intern("M");
    let mut lowerer =
        Lowerer::new_with_contracts(&mut resolver, &mut types, &mut interner, None, None, None);
    let expr = |width| TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::ParamBits {
            width: Box::new(width),
        },
        builtin_head: None,
        span: Span::new(0, 1),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    };

    for (bits, expected) in [
        (1, radix_types::BitsWidth::Width(1)),
        (4, radix_types::BitsWidth::Width(4)),
        (6, radix_types::BitsWidth::Width(6)),
        (8, radix_types::BitsWidth::B8),
        (16, radix_types::BitsWidth::B16),
        (32, radix_types::BitsWidth::B32),
        (63, radix_types::BitsWidth::Width(63)),
        (64, radix_types::BitsWidth::B64),
        (128, radix_types::BitsWidth::Width(128)),
        (1024, radix_types::BitsWidth::Width(1024)),
        (65535, radix_types::BitsWidth::Width(65535)),
    ] {
        let ty = lowerer.lower_type(&expr(ShapeExpr::Literal(bits)));
        assert_eq!(lowerer.types.get(ty), &Type::Bits(expected));
    }

    for (width, issue) in [
        (ShapeExpr::Literal(0), "param_bits_invalid_width"),
        (ShapeExpr::Literal(65536), "param_bits_invalid_width"),
        (ShapeExpr::Infer, "param_bits_extent_not_static"),
    ] {
        let ty = lowerer.lower_type(&expr(width));
        assert_eq!(lowerer.types.get(ty), &Type::Error);
        let errors = lowerer.take_errors();
        assert_eq!(errors.len(), 1);
        assert!(
            errors[0]
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue),
            "expected issue {issue}, got {:?}",
            errors[0]
        );
    }

    // Symbolic `bits[S + E + M]` lowers to `Type::SymbolicBits` over `IndexExpr::Add`.
    lowerer.push_type_params([
        (radix_hir::DefId(0), s, radix_syntax::GenericParamKind::Size),
        (radix_hir::DefId(1), e, radix_syntax::GenericParamKind::Size),
        (radix_hir::DefId(2), m, radix_syntax::GenericParamKind::Size),
    ]);
    let sem_shape = ShapeExpr::AddExpr(
        Box::new(ShapeExpr::AddExpr(
            Box::new(ShapeExpr::Var(radix_syntax::Ident {
                name: s,
                span: Span::new(0, 1),
            })),
            Box::new(ShapeExpr::Var(radix_syntax::Ident {
                name: e,
                span: Span::new(0, 1),
            })),
        )),
        Box::new(ShapeExpr::Var(radix_syntax::Ident {
            name: m,
            span: Span::new(0, 1),
        })),
    );
    let sym_ty = lowerer.lower_param_bits_type(&sem_shape);
    assert!(matches!(
        lowerer.types.get(sym_ty),
        Type::SymbolicBits { .. }
    ));
    assert!(lowerer.take_errors().is_empty());
}

#[test]
fn rational_capability_hir_lowering_rejects_all_shaped_elements() {
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern("R");
    let rational = types.rational();
    let def_id = resolver.fresh_def_id();
    resolver
        .define(crate::Symbol {
            def_id,
            name,
            kind: crate::SymbolKind::TypeAlias,
            ty: Some(rational),
            mutable: false,
            span: Span::default(),
        })
        .unwrap();
    let mut lowerer =
        Lowerer::new_with_contracts(&mut resolver, &mut types, &mut interner, None, None, None);
    let expr = |kind| TypeExpr {
        nullable: false,
        mode: None,
        kind,
        builtin_head: None,
        span: Span::default(),
        form: radix_syntax::TypeFormLevel::LONG,
        iuncta_label: None,
    };
    for family in 0..4 {
        let element = Box::new(expr(TypeExprKind::Named(
            radix_syntax::Ident {
                name,
                span: Span::default(),
            },
            vec![],
        )));
        let shape = ShapeExpr::Literal(2);
        let kind = match family {
            0 => TypeExprKind::Tensor(element, shape),
            1 => TypeExprKind::Vector(element, shape),
            2 => TypeExprKind::Matrix(element, shape),
            _ => TypeExprKind::Sparse(element, shape),
        };
        lowerer.lower_type(&expr(kind));
        let errors = lowerer.take_errors();
        assert!(
            errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::TensorElementRational)),
            "{family}: {errors:?}"
        );
    }
}
