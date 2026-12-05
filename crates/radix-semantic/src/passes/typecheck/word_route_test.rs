use crate::test_support::analyze_ok_la;
use crate::{Primitive, Type};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirId};
use radix_types::NumericWidth;

#[derive(Default)]
struct BinaryExpressions(
    Vec<(
        HirId,
        HirBinOp,
        Option<radix_types::TypeId>,
        Option<radix_types::TypeId>,
        Option<radix_types::TypeId>,
    )>,
);

impl HirVisitor for BinaryExpressions {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind {
            self.0.push((expr.id, *op, lhs.ty, rhs.ty, expr.ty));
        }
        walk_expr(self, expr);
    }
}

#[test]
fn trapping_integer_division_by_word_records_the_route_fact() {
    let fixture = analyze_ok_la(
        "incipit {\n    sit modulus<i64> a ← -7\n    sit modulus<i64> w ← 2\n    nota a / w\n}\n",
    );
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let mut binaries = BinaryExpressions::default();
    walk_program(&mut binaries, hir);
    let [(id, op, Some(lhs_ty), Some(rhs_ty), Some(result_ty))] = binaries.0.as_slice() else {
        panic!(
            "expected one fully typed binary expression: {:?}",
            binaries.0
        );
    };

    assert_eq!(*op, HirBinOp::Div);
    assert!(matches!(
        fixture.result.types.get(*lhs_ty),
        Type::ModularWord(NumericWidth::I64)
    ));
    assert!(matches!(
        fixture.result.types.get(*rhs_ty),
        Type::ModularWord(NumericWidth::I64)
    ));
    assert!(matches!(
        fixture.result.types.get(*result_ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(128))
    ));
    assert_eq!(
        fixture.result.tensor_edge_policies.word_routes.get(id),
        Some(&radix_hir::WordRouteFact {
            policy: radix_hir::WordDivisionPolicy::Modular,
            width: NumericWidth::I64,
        })
    );
}
