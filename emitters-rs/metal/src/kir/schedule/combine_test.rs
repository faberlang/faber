use super::*;
use radix_kir::param::AlignFact;
use radix_kir::types::AccessWidth;

fn run() -> Run<'static> {
    Run {
        vars: Vars::default(),
        scalar: "start",
        input: "input",
        output: "output",
        lane: 0,
        workgroup: 1,
        width: 4,
        per_outer: 1,
        max_start: 0,
        stores: 0,
        fuel: 100,
    }
}
fn load(index: Expr) -> Expr {
    Expr::Load {
        from: Place::Buffer {
            param: "input".into(),
            index: Box::new(index),
        },
        width: AccessWidth::W4,
        align: AlignFact::Element,
    }
}
fn int(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}
#[test]
fn dense_and_sparse_slots_preserve_updates_and_removals() {
    let mut vars = Vars::default();
    for id in [VarId(0), VarId(4095), VarId(4096), VarId(u32::MAX)] {
        assert_eq!(vars.insert(id, V::Bool(true)), None);
        assert_eq!(vars.insert(id, V::Bool(false)), Some(V::Bool(true)));
        assert_eq!(vars.get(&id), Some(&V::Bool(false)));
        assert_eq!(vars.remove(&id), Some(V::Bool(false)));
        assert_eq!(vars.get(&id), None);
    }
}
#[test]
fn load_and_extract_reject_invalid_indices() {
    let mut r = run();
    assert!(
        r.expr(&Expr::Extract {
            vector: Box::new(load(int(0))),
            lane: 4
        })
        .is_err()
    );
    assert!(r.expr(&load(int(1))).is_err());
    r.lane = 1;
    assert!(r.expr(&load(int(i128::MIN))).is_err());
    r.lane = 0;
    assert!(r.expr(&load(int(i128::MAX))).is_err());
}
#[test]
fn minimum_branch_restores_duplicate_prelude_writes() {
    let mut r = run();
    let (a, b, temp) = (VarId(1), VarId(2), VarId(3));
    r.vars.insert(a, V::Min([1, 0, 0, 0]));
    r.vars.insert(b, V::Min([2, 0, 0, 0]));
    r.vars.insert(temp, V::Bool(true));
    let branch = Stmt::If {
        cond: Expr::Compare(
            CompareOp::Lt,
            Box::new(Expr::Var(a)),
            Box::new(Expr::Var(b)),
        ),
        then_block: vec![
            Stmt::Let {
                var: temp,
                value: Expr::Const(Constant::Bool(false)),
            },
            Stmt::Let {
                var: temp,
                value: Expr::Const(Constant::Bool(true)),
            },
            Stmt::Assign {
                var: b,
                value: Expr::Var(a),
            },
        ],
        else_block: vec![],
    };
    assert_eq!(r.block(&[branch]), Ok(false));
    assert_eq!(r.vars.get(&temp), Some(&V::Bool(true)));
    assert_eq!(r.vars.get(&b), Some(&V::Min([3, 0, 0, 0])));
}
