pub enum BinOp {
    Add,
    Sub,
    Mul,
}

pub enum Expr {
    Zero,
    Lit(i64),
    Neg(Box<Expr>),
    Bin {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
}

pub fn op_precedence(op: BinOp) -> i32 {
    match op {
        BinOp::Add | BinOp::Sub => 1,
        BinOp::Mul => 2,
    }
}

pub fn is_simple(e: &Expr) -> bool {
    match e {
        Expr::Zero | Expr::Lit(_) => true,
        Expr::Neg(inner) => match &**inner {
            Expr::Zero | Expr::Lit(_) => true,
            _ => false,
        },
        _ => false,
    }
}

pub fn eval_expr(e: &Expr) -> i64 {
    match e {
        Expr::Zero => 0,
        Expr::Lit(n) => *n,
        Expr::Neg(inner) => -eval_expr(inner),
        Expr::Bin { op, lhs, rhs } => {
            let l = eval_expr(lhs);
            let r = eval_expr(rhs);
            match op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul => l * r,
            }
        }
    }
}
