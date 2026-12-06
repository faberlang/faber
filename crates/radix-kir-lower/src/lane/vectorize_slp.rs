//! Same-block coalescing of independently proven scalar reads.
use super::*;

pub(super) fn coalesce(body: Block, facts: &ReadFacts, params: &[Param], next: &mut u32) -> Block {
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
    block(body, facts, &aligned, next)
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

// Ring operations cannot fault; exact arithmetic may exceed the integer envelope.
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
        Expr::Arith(ArithOp::BitAnd | ArithOp::BitOr | ArithOp::And | ArithOp::Or, a, b)
        | Expr::Compare(_, a, b) => infallible(a) && infallible(b),
        Expr::Arith(ArithOp::Shr | ArithOp::WrapShl, a, b)
            if matches!(b.as_ref(), Expr::Const(Constant::Int { value: 0.., .. })) =>
        {
            infallible(a)
        }
        Expr::Fma(a, b, c) => infallible(a) && infallible(b) && infallible(c),
        Expr::FloatToBits { value, .. } => infallible(value),
        _ => false,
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
    body: Block,
    facts: &ReadFacts,
    aligned: &HashMap<String, (bool, ScalarType)>,
    next: &mut u32,
) -> Block {
    let mut body: Block = body
        .into_iter()
        .map(|stmt| match stmt {
            Stmt::Loop { body } => Stmt::Loop {
                body: block(body, facts, aligned, next),
            },
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => Stmt::If {
                cond,
                then_block: block(then_block, facts, aligned, next),
                else_block: block(else_block, facts, aligned, next),
            },
            other => other,
        })
        .collect();
    let mut env = Env::default();
    let mut floats = HashSet::new();
    let mut reads: Vec<Read> = Vec::new();
    let mut replacements: HashMap<usize, (VarId, u8)> = HashMap::new();
    let mut vectors: HashMap<usize, (VarId, String, Expr)> = HashMap::new();
    for (pos, stmt) in body.iter().enumerate() {
        let pair = match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => Some((*var, value)),
            Stmt::Var { .. } => continue,
            _ => {
                reads.clear();
                env.values.clear();
                floats.clear();
                None
            }
        };
        let Some((var, value)) = pair else { continue };
        // Existing symbolic values and pending groups must not outlive a write
        // to a variable on which they depend.
        let is_float = float_value(value, &floats, aligned);
        let float_alu = float_alu(value, &floats);
        if is_float {
            floats.insert(var);
        } else {
            floats.remove(&var);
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
            let Expr::Var(index_var) = index.as_ref() else {
                reads.clear();
                continue;
            };
            if !facts.is_proven(param, *index_var) {
                reads.clear();
                continue;
            }
            // A proven read of an unsupported element type is not a motion
            // barrier, but is not itself eligible for coalescing.
            let Some((base_aligned, _)) = aligned.get(param) else {
                continue;
            };
            let Some(resolved) = env.subst(index) else {
                reads.clear();
                continue;
            };
            let access_aligned = is_aligned(*align) || (*base_aligned && aligned_index(&resolved));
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
            });
            if let Some(first) = reads
                .iter()
                .find(|r| {
                    r.param == *param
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
            if !infallible(value) && !safe_step && !float_alu {
                reads.clear();
            }
            if let Some(resolved) =
                resolved_value.filter(|e| !contains(e, var) && size_within(e, &mut 128))
            {
                env.values.insert(var, resolved);
            }
        } else if !infallible(value) && !float_alu {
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
