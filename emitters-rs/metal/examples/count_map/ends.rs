//! Exact entry and exit recognition for the experimental count-map schedule.
//! The loop proof must establish the accumulator bounds before code generation.
use super::resolve::{Env, expand};
use radix_kir::ir::{
    ArithOp, Axis, Block, CompareOp, Constant, Rounding, Stmt, StorePolicy, UnaryOp,
};
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::program::{Determinism, KernelDomain, Program, SpanReason, StageSpan, StageWork};
use radix_kir::size::Size;
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{Expr, KernelTier, Place, ScalarType, VarId};
use std::collections::{HashMap, HashSet};

pub struct Ends<'a> {
    pub loop_body: &'a Block,
    pub coords: [VarId; 4],
    pub start: String,
    pub selector: String,
    pub optional_count: u32,
    pub input: String,
    pub event: String,
    pub accumulators: [VarId; 2],
    pub counter: VarId,
    pub pack_multiplier: u64,
    pub declarations: HashMap<VarId, Type>,
    pub bound_lets: HashSet<VarId>,
}

fn int(ty: ScalarType, value: i128) -> Expr {
    Expr::Const(Constant::Int { ty, value })
}
fn i(value: i128) -> Expr {
    int(ScalarType::I64, value)
}
fn ar(op: ArithOp, a: Expr, b: Expr) -> Expr {
    Expr::Arith(op, Box::new(a), Box::new(b))
}
fn cmp(op: CompareOp, a: Expr, b: Expr) -> Expr {
    Expr::Compare(op, Box::new(a), Box::new(b))
}
fn cv(to: ScalarType, value: Expr) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    }
}
fn global() -> Expr {
    cv(
        ScalarType::I64,
        ar(
            ArithOp::Add,
            ar(
                ArithOp::Mul,
                cv(ScalarType::U64, Expr::GroupId(Axis::X)),
                cv(ScalarType::U64, Expr::GroupSize(Axis::X)),
            ),
            cv(ScalarType::U64, Expr::ThreadId(Axis::X)),
        ),
    )
}
fn shift(v: Expr, n: u32) -> Expr {
    cv(
        ScalarType::I64,
        ar(
            ArithOp::Shr,
            cv(ScalarType::U32, v),
            int(ScalarType::U32, n.into()),
        ),
    )
}
fn mask(v: Expr, n: u32) -> Expr {
    cv(
        ScalarType::I64,
        ar(
            ArithOp::BitAnd,
            cv(ScalarType::U32, v),
            int(ScalarType::U32, n.into()),
        ),
    )
}

fn lets(
    block: &[Stmt],
    expected: &[Expr],
    env: &mut Env,
    used: &mut HashSet<VarId>,
) -> Result<(), String> {
    if block.len() != expected.len() {
        return Err("unexpected straight-line length".into());
    }
    for (stmt, want) in block.iter().zip(expected) {
        let Stmt::Let { var, value } = stmt else {
            return Err("expected immutable binding".into());
        };
        if !used.insert(*var) {
            return Err("duplicate binding".into());
        }
        let value = expand(value, env, &[]).ok_or("unresolved binding")?;
        if value != *want {
            return Err("unexpected binding expression".into());
        }
        env.insert(*var, value);
    }
    Ok(())
}
fn fault(block: &[Stmt], code: u32) -> bool {
    matches!(block, [Stmt::Fault(record)] if record.code == code && record.detail.is_none())
}
fn assigned(
    stmt: &Stmt,
    expected: &Expr,
    decl: &HashMap<VarId, Type>,
    ty: ScalarType,
) -> Result<VarId, String> {
    let Stmt::Assign { var, value } = stmt else {
        return Err("expected assignment".into());
    };
    if value != expected || decl.get(var) != Some(&Type::Scalar(ty)) {
        return Err("unexpected assignment".into());
    }
    Ok(*var)
}
fn names(params: &[Param]) -> Result<[String; 5], String> {
    let [
        Param::Buffer {
            name: a,
            elem: ea,
            access: Access::Read,
            ..
        },
        Param::Buffer {
            name: b,
            elem: eb,
            access: Access::Read,
            ..
        },
        Param::Scalar { name: c, ty: tc },
        Param::Scalar { name: d, ty: td },
        Param::Buffer {
            name: e,
            elem: ee,
            access: Access::ReadWrite,
            ..
        },
    ] = params
    else {
        return Err("unexpected parameter ABI".into());
    };
    let u32_elem = ElemType::Value(Type::Scalar(ScalarType::U32));
    if ea != &u32_elem
        || eb != &u32_elem
        || ee != &u32_elem
        || *tc != Type::Scalar(ScalarType::I32)
        || *td != Type::Scalar(ScalarType::I32)
    {
        return Err("unexpected parameter types".into());
    }
    let values = [a.clone(), b.clone(), c.clone(), d.clone(), e.clone()];
    if values.iter().collect::<HashSet<_>>().len() != 5 {
        return Err("duplicate parameters".into());
    }
    Ok(values)
}

pub fn verify_ends(program: &Program, width: u32, rows: u32) -> Result<Ends<'_>, String> {
    if !matches!(program.target.0.as_str(), "metal" | "metal4")
        || program.tier != KernelTier::Default
        || program.determinism != Determinism::Bounded
        || !program.extent_map.entries.is_empty()
    {
        return Err("unsupported program target or metadata".into());
    }
    if !width.is_power_of_two() || width < 2 || rows == 0 || rows > width {
        return Err("invalid dimensions".into());
    }
    let [stage] = program.stages.as_slice() else {
        return Err("expected one stage".into());
    };
    if stage.span
        != (StageSpan::First {
            reason: SpanReason::Unstated,
        })
    {
        return Err("unsupported stage span".into());
    }
    let StageWork::Kernel(kernel) = &stage.work else {
        return Err("expected kernel".into());
    };
    if kernel.domain != KernelDomain::Lane
        || !kernel.shared.is_empty()
        || !kernel.private.is_empty()
        || !kernel.assumptions.is_empty()
        || !stage.wide_buffers.is_empty()
        || !program.scratch.is_empty()
        || program.selection.is_some()
    {
        return Err("unexpected kernel features".into());
    }
    let [input, event, start, selector, output] = names(&kernel.params)?;
    if kernel.signature != kernel.params {
        return Err("signature differs from parameters".into());
    }
    let literal = |size: &Size| match size {
        Size::Literal(n) => Some(*n),
        _ => None,
    };
    let count = u64::from(width)
        .checked_pow(3)
        .and_then(|x| x.checked_mul(u64::from(rows)))
        .ok_or("dimension overflow")?;
    if count > u64::from(u32::MAX)
        || literal(&stage.launch.workgroup[1]) != Some(1)
        || literal(&stage.launch.workgroup[2]) != Some(1)
        || literal(&stage.launch.grid[1]) != Some(1)
        || literal(&stage.launch.grid[2]) != Some(1)
        || literal(&stage.launch.workgroup[0])
            .and_then(|a| literal(&stage.launch.grid[0]).and_then(|b| a.checked_mul(b)))
            != Some(count)
    {
        return Err("launch does not cover the requested lanes".into());
    }
    let mut decl = HashMap::new();
    let mut index = 0;
    while let Some(Stmt::Var { var, ty }) = kernel.body.get(index) {
        if decl.insert(*var, ty.clone()).is_some() {
            return Err("duplicate declaration".into());
        }
        index += 1;
    }
    let body = &kernel.body[index..];
    if body.len() != 28 {
        return Err(format!("unexpected entry/exit length {}", body.len()));
    }
    let mut used: HashSet<VarId> = decl.keys().copied().collect();
    let mut env = Env::new();
    let s = cv(ScalarType::I64, Expr::ScalarOf(start.clone()));
    let lower = cmp(CompareOp::Ge, s.clone(), i(0));
    let upper = cmp(CompareOp::Le, s.clone(), i(i128::from(width - rows)));
    let both = ar(ArithOp::And, lower.clone(), upper.clone());
    lets(
        &body[0..8],
        &[
            s.clone(),
            lower.clone(),
            lower,
            s,
            upper.clone(),
            upper,
            both.clone(),
            both.clone(),
        ],
        &mut env,
        &mut used,
    )?;
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = &body[8]
    else {
        return Err("expected admission branch".into());
    };
    if expand(cond, &env, &[]).as_ref() != Some(&both)
        || then_block.len() != 9
        || else_block.len() != 1
    {
        return Err("unexpected admission branch".into());
    }
    let q = cv(ScalarType::I64, Expr::ScalarOf(selector.clone()));
    let lower = cmp(CompareOp::Ge, q.clone(), i(-1));
    let Stmt::Let {
        value: Expr::Compare(CompareOp::Lt, _, limit),
        ..
    } = &then_block[4]
    else {
        return Err("expected selector upper bound".into());
    };
    let Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: limit,
    }) = &**limit
    else {
        return Err("expected literal selector upper bound".into());
    };
    let optional_count = u32::try_from(*limit).map_err(|_| "invalid selector upper bound")?;
    if optional_count == 0 || optional_count > u32::BITS {
        return Err("selector upper bound exceeds the word width".into());
    }
    let upper = cmp(CompareOp::Lt, q.clone(), i(i128::from(optional_count)));
    let valid = ar(ArithOp::And, lower.clone(), upper.clone());
    lets(
        &then_block[..8],
        &[
            q.clone(),
            lower.clone(),
            lower,
            q,
            upper.clone(),
            upper,
            valid.clone(),
            valid.clone(),
        ],
        &mut env,
        &mut used,
    )?;
    let Stmt::Assign { var: flag, value } = &then_block[8] else {
        return Err("expected admission result".into());
    };
    if decl.get(flag) != Some(&Type::Scalar(ScalarType::Bool))
        || expand(value, &env, &[]).as_ref() != Some(&valid)
        || assigned(
            &else_block[0],
            &Expr::Const(Constant::Bool(false)),
            &decl,
            ScalarType::Bool,
        )? != *flag
    {
        return Err("unexpected admission result".into());
    }
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = &body[9]
    else {
        return Err("expected admission fault".into());
    };
    if *cond != Expr::Unary(UnaryOp::Not, Box::new(Expr::Var(*flag)))
        || !fault(then_block, 0)
        || !else_block.is_empty()
    {
        return Err("unexpected admission fault".into());
    }
    let lane = global();
    let shift_count = width.trailing_zeros();
    let one = shift(lane.clone(), shift_count);
    let two = shift(one.clone(), shift_count);
    let three = shift(two.clone(), shift_count);
    let expected = [
        three,
        mask(two, width - 1),
        mask(one, width - 1),
        mask(lane.clone(), width - 1),
    ];
    let mut coords = [*flag; 4];
    for n in 0..4 {
        coords[n] = assigned(&body[10 + n], &expected[n], &decl, ScalarType::I64)?;
    }
    let mut init = [*flag; 3];
    for n in 0..3 {
        init[n] = assigned(&body[14 + n], &i(0), &decl, ScalarType::I64)?;
    }
    let vars = [
        coords[0], coords[1], coords[2], coords[3], init[0], init[1], init[2], *flag,
    ];
    if vars.iter().collect::<HashSet<_>>().len() != vars.len() {
        return Err("overlapping mutable variables".into());
    }
    let Stmt::Loop { body: loop_body } = &body[17] else {
        return Err("expected loop".into());
    };
    // Preserve accumulator leaves when resolving the post-loop expression.
    env.clear();
    let Stmt::Let { value: product, .. } = &body[19] else {
        return Err("expected packed product".into());
    };
    let Expr::Arith(ArithOp::Mul, a, b) = product else {
        return Err("expected packed multiplication".into());
    };
    let Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: multiplier,
    }) = &**b
    else {
        return Err("expected integer multiplier".into());
    };
    if **a != Expr::Var(init[0]) || *multiplier <= 0 {
        return Err("invalid pack multiplier".into());
    }
    let multiplier = u64::try_from(*multiplier).map_err(|_| "pack multiplier too large")?;
    let product = ar(ArithOp::Mul, Expr::Var(init[0]), i(i128::from(multiplier)));
    let packed = ar(ArithOp::Add, product.clone(), Expr::Var(init[1]));
    // The explicit checks are retained in the matched IR; the loop proof must
    // show that both arithmetic checks and the narrowing check cannot fire.
    let leaves = [init[0], init[1]];
    for (stmt, want) in body[18..24].iter().zip([
        lane.clone(),
        product.clone(),
        product,
        packed.clone(),
        packed.clone(),
        packed.clone(),
    ]) {
        let Stmt::Let { var, value } = stmt else {
            return Err("expected output binding".into());
        };
        if !used.insert(*var) {
            return Err("duplicate output binding".into());
        }
        let value = expand(value, &env, &leaves).ok_or("unresolved output binding")?;
        if value != want {
            return Err("unexpected output binding".into());
        }
        env.insert(*var, value);
    }
    let Stmt::If {
        cond,
        then_block,
        else_block,
    } = &body[24]
    else {
        return Err("expected output range check".into());
    };
    let range = ar(
        ArithOp::Or,
        cmp(CompareOp::Lt, packed.clone(), i(0)),
        cmp(CompareOp::Gt, packed.clone(), i(i128::from(u32::MAX))),
    );
    if expand(cond, &env, &leaves).as_ref() != Some(&range)
        || !fault(then_block, 1)
        || !else_block.is_empty()
    {
        return Err("unexpected output range check".into());
    }
    let Stmt::Assign { var, value } = &body[25] else {
        return Err("expected output assignment".into());
    };
    if decl.get(var) != Some(&Type::Scalar(ScalarType::I64))
        || vars.contains(var)
        || expand(value, &env, &leaves).as_ref() != Some(&packed)
    {
        return Err("unexpected output assignment".into());
    }
    env.insert(*var, packed.clone());
    let Stmt::Store {
        target: Place::Buffer { param, index },
        value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: AlignFact::Element,
    } = &body[26]
    else {
        return Err("expected scalar output store".into());
    };
    if param != &output
        || expand(index, &env, &leaves).as_ref() != Some(&lane)
        || expand(value, &env, &leaves).as_ref() != Some(&cv(ScalarType::U32, packed))
        || !matches!(body[27], Stmt::Return)
    {
        return Err("unexpected output store".into());
    }
    let bound_lets = used
        .difference(&decl.keys().copied().collect())
        .copied()
        .collect();
    Ok(Ends {
        loop_body,
        coords,
        start,
        selector,
        optional_count,
        input,
        event,
        accumulators: [init[0], init[1]],
        counter: init[2],
        pack_multiplier: multiplier,
        declarations: decl,
        bound_lets,
    })
}
