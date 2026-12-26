//! Same-block coalescing of independently proven scalar reads.
use super::*;

pub(super) fn coalesce(
    body: Block,
    facts: &ReadFacts,
    params: &[Param],
    zero_slab_origins: &HashSet<String>,
    next: &mut u32,
) -> Block {
    let aligned: HashMap<_, _> = params
        .iter()
        .filter_map(|p| match p {
            Param::Buffer {
                name,
                elem: ElemType::Value(Type::Scalar(scalar @ (ScalarType::F32 | ScalarType::U32))),
                align,
                ..
            } => Some((name.clone(), (is_aligned(*align), *scalar))),
            _ => None,
        })
        .collect();
    let mut typed_floats = HashSet::new();
    let mut non_floats = HashSet::new();
    collect_float_vars(&body, &mut typed_floats, &mut non_floats);
    typed_floats.retain(|v| !non_floats.contains(v));
    let aligned_vars = HashSet::new();
    block(
        body,
        facts,
        &aligned,
        zero_slab_origins,
        &aligned_vars,
        &typed_floats,
        next,
    )
}

fn collect_float_vars(
    block: &[Stmt],
    floats: &mut HashSet<VarId>,
    non_floats: &mut HashSet<VarId>,
) {
    for stmt in block {
        match stmt {
            Stmt::Var {
                var,
                ty: Type::Scalar(ScalarType::F32 | ScalarType::F64),
            } => {
                floats.insert(*var);
            }
            Stmt::Var { var, .. } => {
                non_floats.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_float_vars(then_block, floats, non_floats);
                collect_float_vars(else_block, floats, non_floats);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                collect_float_vars(body, floats, non_floats);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct Read {
    stmt: usize,
    param: String,
    base: Expr,
    offset: i128,
    mode: Option<ArithOp>,
    index: Expr,
    aligned: bool,
    shifted: bool,
}

pub(super) fn unwrap_slab_load_index(param: &str, index: &Expr) -> Option<(VarId, bool)> {
    match index {
        Expr::Var(var) => Some((*var, false)),
        Expr::Arith(ArithOp::WrapSub, inner, rhs) => {
            let Expr::Var(var) = inner.as_ref() else {
                return None;
            };
            let origin = match rhs.as_ref() {
                Expr::Convert {
                    value,
                    to: ScalarType::I64 | ScalarType::U64,
                    policy: StorePolicy::Plain | StorePolicy::Wrapping,
                    ..
                } => value.as_ref(),
                other => other,
            };
            matches!(
                origin,
                Expr::Extract { vector, lane: 0 }
                    if matches!(vector.as_ref(), Expr::SlabOriginOf(buf) if buf == param)
            )
            .then_some((*var, true))
        }
        _ => None,
    }
}

fn is_aligned(align: AlignFact) -> bool {
    matches!(align, AlignFact::Bytes(n) if n >= 16 && n % 16 == 0)
}

fn size_within(expr: &Expr, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    expr.children().into_iter().all(|e| size_within(e, budget))
}

fn contains(expr: &Expr, var: VarId) -> bool {
    *expr == Expr::Var(var) || expr.children().into_iter().any(|e| contains(e, var))
}

// Expressions suitable for symbolic index substitution; exact arithmetic
// still needs a separate fault check before a read can cross it.
fn pure(e: &Expr) -> bool {
    match e {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => true,
        Expr::Arith(
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul,
            a,
            b,
        ) => pure(a) && pure(b),
        _ => false,
    }
}

// Ring operations and bit-level reinterpretations cannot fault; exact integer
// arithmetic and plain narrowing conversions need range proof before a read can
// move across them.
fn infallible(e: &Expr) -> bool {
    match e {
        Expr::Var(_)
        | Expr::Const(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => true,
        Expr::Arith(ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul, a, b) => {
            infallible(a) && infallible(b)
        }
        Expr::Arith(
            ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor | ArithOp::And | ArithOp::Or,
            a,
            b,
        )
        | Expr::Compare(_, a, b) => infallible(a) && infallible(b),
        Expr::Arith(ArithOp::Shr | ArithOp::WrapShl, a, b)
            if matches!(b.as_ref(), Expr::Const(Constant::Int { value: 0.., .. })) =>
        {
            infallible(a)
        }
        Expr::Fma(a, b, c) => infallible(a) && infallible(b) && infallible(c),
        Expr::FloatToBits { value, .. } | Expr::FloatFromBits { bits: value, .. } => {
            infallible(value)
        }
        Expr::Convert {
            value,
            policy: StorePolicy::Wrapping,
            ..
        } => infallible(value),
        _ => false,
    }
}

fn scalar_int_bounds(ty: ScalarType) -> Option<(i128, i128)> {
    match ty {
        ScalarType::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        ScalarType::U8 => Some((0, i128::from(u8::MAX))),
        ScalarType::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        ScalarType::U16 => Some((0, i128::from(u16::MAX))),
        ScalarType::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        ScalarType::U32 => Some((0, i128::from(u32::MAX))),
        ScalarType::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        ScalarType::U64 => Some((0, i128::from(u64::MAX))),
        _ => None,
    }
}

fn eval_interval(
    e: &Expr,
    bounds: &HashMap<VarId, (i128, i128)>,
    buffers: &HashMap<String, (bool, ScalarType)>,
) -> Option<(i128, i128)> {
    match e {
        Expr::Const(Constant::Int { value, .. }) => Some((*value, *value)),
        Expr::Var(v) => bounds.get(v).copied(),
        Expr::Load {
            from: Place::Buffer { param, .. },
            width: AccessWidth::W1,
            ..
        } => match buffers.get(param) {
            Some((_, ScalarType::U32)) => Some((0, i128::from(u32::MAX))),
            _ => None,
        },
        Expr::Convert {
            value, to, policy, ..
        } => match policy {
            StorePolicy::Wrapping => scalar_int_bounds(*to),
            StorePolicy::Plain => {
                let (lo, hi) = eval_interval(value, bounds, buffers)?;
                let (tlo, thi) = scalar_int_bounds(*to)?;
                (lo >= tlo && hi <= thi).then_some((lo, hi))
            }
            _ => None,
        },
        Expr::Arith(ArithOp::BitAnd, a, b) => {
            let mask = match (a.as_ref(), b.as_ref()) {
                (_, Expr::Const(Constant::Int { value, .. }))
                | (Expr::Const(Constant::Int { value, .. }), _)
                    if (0..=i128::from(i64::MAX)).contains(value) =>
                {
                    *value
                }
                _ => return None,
            };
            Some((0, mask))
        }
        Expr::Arith(ArithOp::Shr, a, b) => {
            let Expr::Const(Constant::Int { value: shift, .. }) = b.as_ref() else {
                return None;
            };
            if !(0..64).contains(shift) {
                return None;
            }
            let (lo, hi) = eval_interval(a, bounds, buffers)?;
            (lo >= 0).then_some((lo >> shift, hi >> shift))
        }
        Expr::Arith(ArithOp::Add, a, b) => {
            let (al, ah) = eval_interval(a, bounds, buffers)?;
            let (bl, bh) = eval_interval(b, bounds, buffers)?;
            Some((al.checked_add(bl)?, ah.checked_add(bh)?))
        }
        _ => None,
    }
}

/// Whether `e` is guaranteed not to trap, using both structural infallibility
/// and straight-line interval bounds on exact integer ops and plain converts.
fn proven_infallible(
    e: &Expr,
    bounds: &HashMap<VarId, (i128, i128)>,
    buffers: &HashMap<String, (bool, ScalarType)>,
    floats: &HashSet<VarId>,
) -> bool {
    if infallible(e) || float_alu(e, floats) {
        return true;
    }
    match e {
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } => {
            if !proven_infallible(value, bounds, buffers, floats) {
                return false;
            }
            if matches!(to, ScalarType::F32 | ScalarType::F64) {
                return true;
            }
            eval_interval(value, bounds, buffers)
                .zip(scalar_int_bounds(*to))
                .is_some_and(|((lo, hi), (tlo, thi))| lo >= tlo && hi <= thi)
        }
        Expr::Arith(ArithOp::Add, a, b) => {
            proven_infallible(a, bounds, buffers, floats)
                && proven_infallible(b, bounds, buffers, floats)
                && eval_interval(e, bounds, buffers)
                    .is_some_and(|(lo, hi)| lo >= 0 && hi <= i128::from(i32::MAX))
        }
        Expr::Bitcast { value, to } => {
            proven_infallible(value, bounds, buffers, floats)
                && matches!(to, ScalarType::F32 | ScalarType::U32 | ScalarType::I32)
                && eval_interval(value, bounds, buffers)
                    .is_some_and(|(lo, hi)| lo >= 0 && hi <= i128::from(u32::MAX))
        }
        Expr::FloatToBits { value, .. } | Expr::FloatFromBits { bits: value, .. } => {
            proven_infallible(value, bounds, buffers, floats)
        }
        _ => false,
    }
}

fn collect_assigned(block: &[Stmt], out: &mut HashSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. }
            | Stmt::Var { var, .. }
            | Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } => {
                out.insert(*var);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_assigned(then_block, out);
                collect_assigned(else_block, out);
            }
            Stmt::For { var, body, .. } => {
                out.insert(*var);
                collect_assigned(body, out);
            }
            Stmt::Loop { body } => collect_assigned(body, out),
            Stmt::Fold(fold) => {
                out.insert(fold.domain.index);
                out.insert(fold.result);
            }
            Stmt::Scan(scan) => {
                out.insert(scan.domain.index);
            }
            _ => {}
        }
    }
}

fn expr_aligned_by_four(e: &Expr, aligned_vars: &HashSet<VarId>) -> bool {
    match e {
        Expr::Var(v) => aligned_vars.contains(v),
        Expr::Const(Constant::Int { value, .. }) => value % GROUP == 0,
        // Only exact value-preserving integer conversions preserve divisibility by 4.
        Expr::Convert {
            value,
            to: ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64,
            policy: StorePolicy::Plain,
            ..
        } => expr_aligned_by_four(value, aligned_vars),
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) => {
            expr_aligned_by_four(a, aligned_vars) || expr_aligned_by_four(b, aligned_vars)
        }
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::WrapAdd | ArithOp::WrapSub, a, b) => {
            expr_aligned_by_four(a, aligned_vars) && expr_aligned_by_four(b, aligned_vars)
        }
        Expr::Arith(ArithOp::Shl | ArithOp::WrapShl, _, shift) => {
            matches!(shift.as_ref(), Expr::Const(Constant::Int { value, .. }) if *value >= 2)
        }
        _ => multiple_of_group(e, &HashMap::new(), &HashMap::new(), &mut HashSet::new()),
    }
}

// Floating arithmetic is infallible, unlike exact integer arithmetic. Track
// only locally known float values; unknown or reassigned variables stay unsafe.
fn float_alu(e: &Expr, floats: &HashSet<VarId>) -> bool {
    match e {
        Expr::Var(v) => floats.contains(v),
        Expr::Const(Constant::Float {
            ty: ScalarType::F32 | ScalarType::F64,
            ..
        }) => true,
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div, a, b) => {
            float_alu(a, floats) && float_alu(b, floats)
        }
        Expr::Unary(radix_kir::ir::UnaryOp::Neg, a) => float_alu(a, floats),
        Expr::Fma(a, b, c) => float_alu(a, floats) && float_alu(b, floats) && float_alu(c, floats),
        _ => false,
    }
}

fn float_value(
    e: &Expr,
    floats: &HashSet<VarId>,
    buffers: &HashMap<String, (bool, ScalarType)>,
) -> bool {
    float_alu(e, floats)
        || matches!(
            e,
            Expr::FloatFromBits { .. }
                | Expr::Convert {
                    to: ScalarType::F32 | ScalarType::F64,
                    ..
                }
                | Expr::Bitcast {
                    to: ScalarType::F32 | ScalarType::F64,
                    ..
                }
        )
        || matches!(e, Expr::Load { from: Place::Buffer { param, .. }, .. } if matches!(buffers.get(param), Some((_, ScalarType::F32))))
}

fn nonnegative(e: &Expr) -> bool {
    match e {
        Expr::Const(Constant::Int { value: 0.., .. })
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => true,
        Expr::Arith(ArithOp::Add | ArithOp::Mul, a, b) => nonnegative(a) && nonnegative(b),
        _ => false,
    }
}

// A successfully read 32-bit index has a byte offset in a u64 binding, so
// adding at most fifteen stays within the exact integer envelope.
fn safe_index_step(e: &Expr, env: &Env, reads: &[Read]) -> bool {
    let Expr::Arith(ArithOp::Add, a, b) = e else {
        return false;
    };
    // Only the outer operation is being executed now. Do not excuse a
    // potentially faulting nested computation on the strength of its result.
    if !matches!(a.as_ref(), Expr::Var(_) | Expr::Const(_))
        || !matches!(b.as_ref(), Expr::Var(_) | Expr::Const(_))
    {
        return false;
    }
    let Some(resolved) = env.subst(e) else {
        return false;
    };
    let (base, offset, mode) = split(resolved);
    if reads.iter().any(|r| {
        r.base == base
            && compatible(r.mode, mode)
            && offset
                .checked_sub(r.offset)
                .is_some_and(|d| (0..=15).contains(&d))
    }) {
        return true;
    }
    // For B+k, a prior in-bounds read of A+B bounds B from above if
    // A is nonnegative. Thus even the intermediate B+k cannot overflow.
    let (Expr::Var(var), Expr::Const(Constant::Int { value: 1..=15, .. })) =
        (a.as_ref(), b.as_ref())
    else {
        return false;
    };
    let Some(term) = env.subst(&Expr::Var(*var)) else {
        return false;
    };
    reads.iter().any(|r| {
        r.offset >= 0
            && r.mode != Some(ArithOp::WrapAdd)
            && match &r.base {
                Expr::Arith(ArithOp::Add, left, right) => {
                    (left.as_ref() == &term && nonnegative(right))
                        || (right.as_ref() == &term && nonnegative(left))
                }
                _ => false,
            }
    })
}

fn aligned_index(e: &Expr) -> bool {
    match e {
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) => aligned_index(a) || aligned_index(b),
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::WrapAdd | ArithOp::WrapSub, a, b) => {
            aligned_index(a) && aligned_index(b)
        }
        _ => multiple_of_group(e, &HashMap::new(), &HashMap::new(), &mut HashSet::new()),
    }
}

// A wrapping offset is not generally interchangeable with an exact offset.
// An unadorned base can match either: its successful read bounds it before
// the small positive lane offsets are applied.
fn compatible(a: Option<ArithOp>, b: Option<ArithOp>) -> bool {
    a.is_none() || b.is_none() || a == b
}

fn split(e: Expr) -> (Expr, i128, Option<ArithOp>) {
    match e {
        Expr::Const(Constant::Int { ty, value }) => (expr::lit_int(ty, 0), value, None),
        Expr::Arith(op @ (ArithOp::Add | ArithOp::WrapAdd), a, b) => match (*a, *b) {
            (base, Expr::Const(Constant::Int { value, .. })) => (base, value, Some(op)),
            (Expr::Const(Constant::Int { value, .. }), base) => (base, value, Some(op)),
            (a, Expr::Arith(ArithOp::Add, b, c)) if op == ArithOp::Add => {
                if let Expr::Const(Constant::Int { value, .. }) = *c {
                    (Expr::Arith(op, Box::new(a), b), value, Some(op))
                } else {
                    (
                        Expr::Arith(op, Box::new(a), Box::new(Expr::Arith(ArithOp::Add, b, c))),
                        0,
                        None,
                    )
                }
            }
            (a, b) => (Expr::Arith(op, Box::new(a), Box::new(b)), 0, None),
        },
        other => (other, 0, None),
    }
}

fn block(
    mut body: Block,
    facts: &ReadFacts,
    aligned: &HashMap<String, (bool, ScalarType)>,
    zero_slab_origins: &HashSet<String>,
    outer_aligned_vars: &HashSet<VarId>,
    typed_floats: &HashSet<VarId>,
    next: &mut u32,
) -> Block {
    let mut env = Env::default();
    let mut floats = typed_floats.clone();
    let mut bounds: HashMap<VarId, (i128, i128)> = HashMap::new();
    let mut aligned_vars = outer_aligned_vars.clone();
    let mut reads: Vec<Read> = Vec::new();
    let mut replacements: HashMap<usize, (VarId, u8)> = HashMap::new();
    let mut vectors: HashMap<usize, (VarId, String, Expr)> = HashMap::new();
    for (pos, stmt) in body.iter_mut().enumerate() {
        let pair = match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => Some((*var, value as &Expr)),
            Stmt::Var { .. } => continue,
            Stmt::Loop { body: inner } => {
                let mut mutated = HashSet::new();
                collect_assigned(inner, &mut mutated);
                let inner_aligned: HashSet<VarId> = aligned_vars
                    .iter()
                    .copied()
                    .filter(|v| !mutated.contains(v))
                    .collect();
                let taken = std::mem::take(inner);
                *inner = block(
                    taken,
                    facts,
                    aligned,
                    zero_slab_origins,
                    &inner_aligned,
                    typed_floats,
                    next,
                );
                aligned_vars.retain(|v| !mutated.contains(v));
                reads.clear();
                env.values.clear();
                floats = typed_floats.clone();
                bounds.clear();
                None
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let mut mutated = HashSet::new();
                collect_assigned(then_block, &mut mutated);
                collect_assigned(else_block, &mut mutated);
                let taken_then = std::mem::take(then_block);
                *then_block = block(
                    taken_then,
                    facts,
                    aligned,
                    zero_slab_origins,
                    &aligned_vars,
                    typed_floats,
                    next,
                );
                let taken_else = std::mem::take(else_block);
                *else_block = block(
                    taken_else,
                    facts,
                    aligned,
                    zero_slab_origins,
                    &aligned_vars,
                    typed_floats,
                    next,
                );
                aligned_vars.retain(|v| !mutated.contains(v));
                reads.clear();
                env.values.clear();
                floats = typed_floats.clone();
                bounds.clear();
                None
            }
            Stmt::For {
                var, body: inner, ..
            } => {
                let mut mutated = HashSet::new();
                mutated.insert(*var);
                collect_assigned(inner, &mut mutated);
                let inner_aligned: HashSet<VarId> = aligned_vars
                    .iter()
                    .copied()
                    .filter(|v| !mutated.contains(v))
                    .collect();
                let taken = std::mem::take(inner);
                *inner = block(
                    taken,
                    facts,
                    aligned,
                    zero_slab_origins,
                    &inner_aligned,
                    typed_floats,
                    next,
                );
                aligned_vars.retain(|v| !mutated.contains(v));
                reads.clear();
                env.values.clear();
                floats = typed_floats.clone();
                bounds.clear();
                None
            }
            _ => {
                aligned_vars.clear();
                reads.clear();
                env.values.clear();
                floats = typed_floats.clone();
                bounds.clear();
                None
            }
        };
        let Some((var, value)) = pair else { continue };
        // Existing symbolic values and pending groups must not outlive a write
        // to a variable on which they depend.
        let is_float = float_value(value, &floats, aligned);
        let float_alu = float_alu(value, &floats);
        let is_aligned_var = expr_aligned_by_four(value, &aligned_vars);
        let interval = eval_interval(value, &bounds, aligned);
        let infallible_value = proven_infallible(value, &bounds, aligned, &floats);
        if is_float || typed_floats.contains(&var) {
            floats.insert(var);
        } else {
            floats.remove(&var);
        }
        if is_aligned_var {
            aligned_vars.insert(var);
        } else {
            aligned_vars.remove(&var);
        }
        if let Some(iv) = interval {
            bounds.insert(var, iv);
        } else {
            bounds.remove(&var);
        }
        let resolved_value = if pure(value) { env.subst(value) } else { None };
        let safe_step = safe_index_step(value, &env, &reads)
            || resolved_value
                .as_ref()
                .is_some_and(|e| env.values.values().any(|old| old == e));
        env.values.retain(|_, e| !contains(e, var));
        reads.retain(|r| !contains(&r.base, var));
        env.values.remove(&var);
        if let Expr::Load {
            from: Place::Buffer { param, index },
            width: AccessWidth::W1,
            align,
        } = value
        {
            let Some((index_var, shifted)) = unwrap_slab_load_index(param, index) else {
                reads.clear();
                continue;
            };
            if !facts.is_proven(param, index_var) {
                reads.clear();
                continue;
            }
            // A proven read of an unsupported element type is not a motion
            // barrier, but is not itself eligible for coalescing.
            let Some((base_aligned, _)) = aligned.get(param) else {
                continue;
            };
            let var_expr = Expr::Var(index_var);
            let Some(resolved) = env.subst(&var_expr) else {
                reads.clear();
                continue;
            };
            let origin_aligned = !shifted || zero_slab_origins.contains(param);
            let access_aligned = is_aligned(*align)
                || (*base_aligned
                    && origin_aligned
                    && (aligned_index(&resolved)
                        || expr_aligned_by_four(&var_expr, &aligned_vars)
                        || expr_aligned_by_four(&resolved, &aligned_vars)));
            let (base, offset, mode) = split(resolved);
            if reads.len() == 64 {
                reads.remove(0);
            }
            reads.push(Read {
                stmt: pos,
                param: param.clone(),
                base: base.clone(),
                offset,
                mode,
                index: index.as_ref().clone(),
                aligned: access_aligned,
                shifted,
            });
            if let Some(first) = reads
                .iter()
                .find(|r| {
                    r.param == *param
                        && r.shifted == shifted
                        && r.base == base
                        && compatible(r.mode, mode)
                        && r.offset.checked_add(3) == Some(offset)
                })
                .cloned()
            {
                let found: Vec<_> = (0..4)
                    .filter_map(|lane| {
                        reads
                            .iter()
                            .find(|r| {
                                r.param == *param
                                    && r.shifted == shifted
                                    && r.base == base
                                    && compatible(r.mode, first.mode)
                                    && compatible(r.mode, mode)
                                    && r.offset == first.offset + lane
                            })
                            .cloned()
                    })
                    .collect();
                if found.len() == 4
                    && found[0].stmt < found[1].stmt
                    && found[1].stmt < found[2].stmt
                    && found[2].stmt < found[3].stmt
                    && !found.iter().any(|r| replacements.contains_key(&r.stmt))
                {
                    if first.aligned {
                        let vector = VarId(*next);
                        *next += 1;
                        vectors.insert(first.stmt, (vector, first.param, first.index));
                        for (lane, read) in found.iter().enumerate() {
                            replacements.insert(read.stmt, (vector, lane as u8));
                        }
                    }
                }
            }
        } else if pure(value) {
            // Exact arithmetic can overflow. Do not move a read across it.
            if !infallible_value && !safe_step && !float_alu {
                reads.clear();
            }
            if let Some(resolved) =
                resolved_value.filter(|e| !contains(e, var) && size_within(e, &mut 128))
            {
                env.values.insert(var, resolved);
            }
        } else if !infallible_value && !float_alu {
            reads.clear();
        }
    }
    let mut out = Vec::new();
    for (pos, mut stmt) in body.drain(..).enumerate() {
        if let Some((var, param, index)) = vectors.remove(&pos) {
            out.push(Stmt::Let {
                var,
                value: Expr::Load {
                    from: Place::Buffer {
                        param,
                        index: Box::new(index),
                    },
                    width: AccessWidth::W4,
                    align: AlignFact::Bytes(16),
                },
            });
        }
        if let Some((vector, lane)) = replacements.get(&pos) {
            if let Stmt::Let { value, .. } | Stmt::Assign { value, .. } = &mut stmt {
                *value = Expr::Extract {
                    vector: Box::new(Expr::Var(*vector)),
                    lane: *lane,
                };
            }
        }
        out.push(stmt);
    }
    out
}
