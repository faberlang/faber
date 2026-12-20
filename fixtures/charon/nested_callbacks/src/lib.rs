use std::collections::BTreeSet;

pub const MAGIC_BYTES: &[u8] = b"KIR!";
pub const LABEL_PREFIX: &str = "fld:";
pub const SCALE_FACTOR: f64 = 1.5;

pub enum Expr {
    Lit(i32),
    Field { id: i32, slot: i32 },
}

pub enum Stmt {
    Assign { target: i32, value: Expr },
    If {
        cond: Expr,
        then_block: Vec<Stmt>,
        else_block: Vec<Stmt>,
    },
}

pub fn walk_stmt<'a>(block: &'a [Stmt], f: &mut dyn FnMut(&'a Stmt)) {
    for stmt in block {
        f(stmt);
        if let Stmt::If {
            then_block,
            else_block,
            ..
        } = stmt
        {
            walk_stmt(then_block, f);
            walk_stmt(else_block, f);
        }
    }
}

pub fn walk_expr<'a>(expr: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    f(expr);
}

pub fn walk_expr_in_block<'a>(block: &'a [Stmt], f: &mut dyn FnMut(&'a Expr)) {
    walk_stmt(block, &mut |stmt| match stmt {
        Stmt::Assign { value, .. } => walk_expr(value, f),
        Stmt::If { cond, .. } => walk_expr(cond, f),
    });
}

pub fn collect_targets(block: &[Stmt]) -> Vec<i32> {
    let mut targets = Vec::new();
    walk_stmt(block, &mut |stmt| {
        if let Stmt::Assign { target, .. } = stmt {
            targets.push(*target);
        }
    });
    targets
}

pub fn collect_fields(block: &[Stmt]) -> BTreeSet<i32> {
    let mut fields = BTreeSet::new();
    walk_expr_in_block(block, &mut |expr| {
        if let Expr::Field { id, slot } = expr {
            fields.insert(*id * 100 + *slot);
        }
    });
    fields
}

pub fn read_globals() -> (u8, u8, &'static str, f64) {
    assert!(!MAGIC_BYTES.is_empty());
    (MAGIC_BYTES[0], MAGIC_BYTES[3], LABEL_PREFIX, SCALE_FACTOR)
}

pub fn try_fold_closure_option(vals: &[u32], limit: u32) -> Option<u32> {
    vals.iter().try_fold(0u32, |acc, &v| {
        let next = acc.checked_add(v)?;
        if next > limit {
            None
        } else {
            Some(next)
        }
    })
}

pub fn try_fold_closure_result(vals: &[u32], scale: u32, max_val: u32) -> Result<u32, &'static str> {
    vals.iter().try_fold(0u32, |acc, &v| {
        let next = acc + v * scale;
        if next > max_val {
            Err("limit exceeded")
        } else {
            Ok(next)
        }
    })
}

pub fn try_fold_fndef_mul(vals: &[u64]) -> Option<u64> {
    vals.iter().copied().try_fold(1u64, u64::checked_mul)
}

pub trait Runner {
    fn run(&self) -> i32;
}

pub struct ConstRunner(pub i32);

impl Runner for ConstRunner {
    fn run(&self) -> i32 {
        self.0
    }
}

pub fn escape_box_dyn(x: i32) -> Box<dyn Runner> {
    Box::new(ConstRunner(x))
}
