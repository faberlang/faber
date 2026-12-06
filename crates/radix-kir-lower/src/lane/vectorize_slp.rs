//! Same-block coalescing of independently proven scalar reads.
use super::*;

pub(super) fn coalesce(body: Block, facts: &ReadFacts, params: &[Param], next: &mut u32) -> Block {
    let aligned: HashMap<_, _> = params
        .iter()
        .filter_map(|p| match p {
            Param::Buffer {
                name,
                elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
                align,
                ..
            } => Some((name.clone(), is_aligned(*align))),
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

// Only expressions that cannot read memory, exit, or fault may be crossed.
fn pure(e: &Expr) -> bool {
    match e {
        Expr::Const(_) | Expr::Var(_) => true,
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
        Expr::Var(_) | Expr::Const(_) => true,
        Expr::Arith(ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul, a, b) => {
            infallible(a) && infallible(b)
        }
        _ => false,
    }
}

// An already-read f32 index is nonnegative and its byte offset fits in a
// u64-sized binding. Adding at most fifteen to that index fits the exact integer
// envelope. Accept only this direct step, not arbitrary nested arithmetic.
fn safe_index_step(e: &Expr, env: &Env, reads: &[Read]) -> bool {
    let Expr::Arith(ArithOp::Add, a, b) = e else {
        return false;
    };
    let (Expr::Var(var), Expr::Const(Constant::Int { value: 1..=15, .. })) =
        (a.as_ref(), b.as_ref())
    else {
        return false;
    };
    let Some(index) = env.subst(&Expr::Var(*var)) else {
        return false;
    };
    let (base, offset) = split(index);
    reads.iter().any(|r| r.base == base && r.offset == offset)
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

fn split(e: Expr) -> (Expr, i128) {
    match e {
        Expr::Const(Constant::Int { ty, value }) => (expr::lit_int(ty, 0), value),
        Expr::Arith(op @ (ArithOp::Add | ArithOp::WrapAdd), a, b) => match (*a, *b) {
            (base, Expr::Const(Constant::Int { value, .. })) => (base, value),
            (Expr::Const(Constant::Int { value, .. }), base) => (base, value),
            (a, b) => (Expr::Arith(op, Box::new(a), Box::new(b)), 0),
        },
        other => (other, 0),
    }
}

fn block(body: Block, facts: &ReadFacts, aligned: &HashMap<String, bool>, next: &mut u32) -> Block {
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
                None
            }
        };
        let Some((var, value)) = pair else { continue };
        // Existing symbolic values and pending groups must not outlive a write
        // to a variable on which they depend.
        let resolved_value = if pure(value) { env.subst(value) } else { None };
        let safe_step = safe_index_step(value, &env, &reads);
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
            let Some(base_aligned) = aligned.get(param) else {
                reads.clear();
                continue;
            };
            if !facts.is_proven(param, *index_var) {
                reads.clear();
                continue;
            }
            let Some(resolved) = env.subst(index) else {
                reads.clear();
                continue;
            };
            let access_aligned = is_aligned(*align) || (*base_aligned && aligned_index(&resolved));
            let (base, offset) = split(resolved);
            if reads.len() == 64 {
                reads.remove(0);
            }
            reads.push(Read {
                stmt: pos,
                param: param.clone(),
                base: base.clone(),
                offset,
                index: index.as_ref().clone(),
                aligned: access_aligned,
            });
            if let Some(first) = reads
                .iter()
                .find(|r| {
                    r.param == *param && r.base == base && r.offset.checked_add(3) == Some(offset)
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
            if !infallible(value) && !safe_step {
                reads.clear();
            }
            if let Some(resolved) =
                resolved_value.filter(|e| !contains(e, var) && size_within(e, &mut 128))
            {
                env.values.insert(var, resolved);
            }
        } else {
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
