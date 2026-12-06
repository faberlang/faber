//! Spanned trait implementation coverage: every AST node type returns its
//! parse-time `Span` value.

use super::Spanned;
use crate::TypeFormLevel;
use crate::{
    Annotation, AnnotationKind, Expr, ExprKind, Ident, Literal, Program, Stmt, StmtKind, TypeExpr,
    TypeExprKind,
};
use radix_lexer::{Span, Symbol};

#[test]
fn spanned_impls_return_direct_parse_spans() {
    assert_eq!(program().span(), Span::new(1, 9));
    assert_eq!(stmt().span(), Span::new(2, 8));
    assert_eq!(expr().span(), Span::new(3, 7));
    assert_eq!(ident().span(), Span::new(4, 6));
    assert_eq!(ty().span(), Span::new(5, 10));
    assert_eq!(annotation().span(), Span::new(6, 11));
}

#[test]
fn shaped_conversion_carrier_preserves_type_and_optional_tail() {
    let shaped = crate::ShapedConversionExpr {
        operator_span: Span::default(),
        expr: Box::new(expr()),
        target: ty(),
        via: Some(crate::PolicyClause {
            word: ident(),
            policy: None,
        }),
        recovery: Some(Box::new(expr())),
    };
    assert!(matches!(shaped.target.kind, TypeExprKind::Infer));
    assert_eq!(shaped.via.as_ref().unwrap().word.span, Span::new(4, 6));
    assert_eq!(shaped.recovery.as_ref().unwrap().span, Span::new(3, 7));
    let without_tail = crate::ShapedConversionExpr {
        operator_span: Span::default(),
        expr: Box::new(expr()),
        target: ty(),
        via: None,
        recovery: None,
    };
    assert!(without_tail.via.is_none() && without_tail.recovery.is_none());
}

fn program() -> Program {
    Program {
        statements: Vec::new(),
        shaped_operator_spans: Vec::new(),
        end_trivia: Vec::new(),
        span: Span::new(1, 9),
        region: None,
    }
}

fn stmt() -> Stmt {
    Stmt {
        id: 1,
        kind: StmtKind::Expr(crate::ExprStmt {
            expr: Box::new(expr()),
        }),
        span: Span::new(2, 8),
        annotations: Vec::new(),
        leading_trivia: Vec::new(),
        trailing_comment: None,
    }
}

fn expr() -> Expr {
    Expr {
        id: 2,
        kind: ExprKind::Literal(Literal::Int(1)),
        span: Span::new(3, 7),
    }
}

fn ident() -> Ident {
    Ident {
        name: Symbol(1),
        span: Span::new(4, 6),
    }
}

fn ty() -> TypeExpr {
    TypeExpr {
        nullable: false,
        mode: None,
        kind: TypeExprKind::Infer,
        builtin_head: None,
        span: Span::new(5, 10),
        form: TypeFormLevel::LONG,
        iuncta_label: None,
    }
}

fn annotation() -> Annotation {
    Annotation {
        kind: AnnotationKind::Future,
        span: Span::new(6, 11),
    }
}
