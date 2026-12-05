use super::*;
use crate::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
use crate::size::Size;
use crate::types::ScalarType;

#[test]
fn fold_result_counts_as_definition() {
    let result = VarId(1);
    let fold = Stmt::Fold(Fold {
        op: FoldOp::Sum,
        ty: ScalarType::I64,
        domain: Domain {
            count: Size::lit(4),
            index: VarId(0),
            elem: Box::new(Expr::Var(VarId(0))),
        },
        scope: FoldScope::Serial,
        order: FoldOrder::Target,
        result,
    });
    assert!(single_definitions(&vec![fold.clone()]).contains(&result));
    let block = vec![
        fold,
        Stmt::Assign {
            var: result,
            value: Expr::Var(VarId(0)),
        },
    ];
    assert!(!single_definitions(&block).contains(&result));
}
