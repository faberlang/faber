//! Simplify a lane body with the value facts the launch proves.
//!
//! A lane coordinate is often written as `lane / n` and `lane % n` and then
//! rebuilt as `(lane / n) * n + lane % n`. That rebuild is the lane itself,
//! and a printer that saw it would still divide in 64 bits and check a divisor
//! and a quotient the launch already rules out. This pass:
//!
//! * substitutes the lane body's single-assignment integer temporaries, so the
//!   rebuild is one expression again, and folds constants;
//! * rewrites `(x / y) * y + x % y` to `x`;
//! * drops a fault whose condition the enclosing guard or [`Facts`] proves
//!   false, including a bounds check the lane guard just above already states;
//! * divides in 32-bit unsigned arithmetic where both operands are proven in
//!   `[0, u32::MAX]` and the divisor is proven nonzero (the lane's domain and
//!   a tensor extent are both below the index limit);
//! * if-converts cheap scalar diamonds whose arms can safely be evaluated eagerly;
//! * removes definitions no surviving statement reads.
//!
//! Range decisions use [`radix_kir::range`], the interval analysis over the
//! body; a condition no fact proves false stays. If-conversion additionally
//! requires syntactically non-faulting operations and definitely initialized
//! operands, without speculating loads or checks.

use radix_kir::ir::{
    ArithOp, CompareOp, Constant, FragEpilogue, Rounding, StorePolicy, StorePolicyKind, UnaryOp,
};
use radix_kir::param::Param;
use radix_kir::range::Facts;
use radix_kir::{Block, Expr, Launch, Place, ScalarType, Stmt, VarId};
use std::collections::{HashMap, HashSet};

/// Simplify `body` using `params` and the optional launch.
#[cfg(test)]
pub(super) fn simplify(body: Block, params: &[Param], launch: Option<&Launch>) -> Block {
    simplify_with_rounded_reads(body, params, launch, &HashMap::new())
}

/// Simplify `body`, additionally using the guarded float shadows recorded by
/// lane lowering for single-assignment integer rounding slots.
#[cfg(test)]
pub(super) fn simplify_with_rounded_reads(
    body: Block,
    params: &[Param],
    launch: Option<&Launch>,
    rounded: &HashMap<VarId, (VarId, ScalarType)>,
) -> Block {
    simplify_with_rounded_reads_and_assumptions(body, params, launch, rounded, &[])
}

/// Simplify `body`, using guarded float shadows for single-assignment integer
/// rounding slots and seeding kernel-entry `assumptions`.
pub(super) fn simplify_with_rounded_reads_and_assumptions(
    body: Block,
    params: &[Param],
    launch: Option<&Launch>,
    rounded: &HashMap<VarId, (VarId, ScalarType)>,
    assumptions: &[Expr],
) -> Block {
    let mut hoist_facts = Facts::analyze_without_checks(&body, params, launch);
    let mut hoist_counts = HashMap::new();
    collect_definitions(
        &body,
        &mut hoist_counts,
        &mut HashMap::new(),
        &mut HashMap::new(),
    );
    let body = hoist_lane_coordinates(body, &mut hoist_facts, &hoist_counts);
    let defs = definitions(&body);
    let mut counts = HashMap::new();
    let mut values = HashMap::new();
    let mut declared = HashMap::new();
    collect_definitions(&body, &mut counts, &mut values, &mut declared);
    let rounded = rounded
        .iter()
        .filter(|(var, _)| counts.get(var) == Some(&1))
        .map(|(var, shadow)| (*var, *shadow))
        .collect();
    let mut loop_reads = HashSet::new();
    collect_coordinate_loop_reads(&body, &mut loop_reads);
    let keep_invariant = defs
        .keys()
        .filter(|var| loop_reads.contains(var))
        .copied()
        .collect();
    let mut subst = Subst {
        defs,
        keep_invariant,
        memo: HashMap::new(),
        open: HashSet::new(),
        rounded,
        fold_const_converts: true,
    };
    // Keep a computed entry-evaluated bound in its original binding when a
    // loop header reads it. Substituting it would repeat the computation and
    // any fault checks the backend emits for it.
    let mut loop_reads = HashSet::new();
    collect_loop_reads(&body, &HashSet::new(), &mut loop_reads);
    let keep: Vec<_> = loop_reads
        .into_iter()
        .filter(|var| {
            subst
                .resolve(*var)
                .is_some_and(|value| has_arithmetic(&value))
        })
        .collect();
    for var in keep {
        subst.defs.remove(&var);
    }
    subst.memo.clear();
    let body = rewrite_block(body, &mut subst);
    // A fault's own range check must not prove the fault cannot happen.
    let mut facts =
        Facts::analyze_without_checks_with_assumptions(&body, params, launch, assumptions);
    let mut flow_bools = HashMap::new();
    let body = prune_block(body, &mut facts, &[], &mut flow_bools);
    let body = if_convert::convert(body, &declared, &counts, params);
    let mut facts = Facts::analyze_with_assumptions(&body, params, launch, assumptions);
    let mut body = narrow_block(body, &mut facts, params);
    loop {
        let reads = read_vars(&body);
        let (next, changed) = drop_dead(body, &reads);
        body = next;
        if !changed {
            break;
        }
    }
    body
}

/// Simplify a lane body after the load-vectorizing unroller, on every target
/// whose body the unroller ran on.
///
/// Each copy of an unrolled iteration still binds the address computations of
/// the scalar loads the unroller replaced with extracts of the group's vector
/// load, and nothing reads them again (`PERF:` eight orphaned 64-bit chains
/// per two-walk group inflated the KIR, the emitted MSL/PTX and the declared
/// register counts). Substitute the single-assignment integer temporaries and
/// drop definitions no statement reads, to a fixpoint, with the same
/// conservative rules the pre-unroll simplification applies: a lane
/// coordinate a loop reads stays in its binding so its arithmetic is not
/// duplicated at every reader, and a computed bound a loop header reads stays
/// in its binding so the computation and any fault checks the backend emits
/// for it are not repeated per header evaluation.
pub(super) fn after_unroll(body: Block) -> Block {
    let defs = definitions(&body);
    // A lane coordinate the loop reads keeps its binding: substituting it
    // would repeat the computation at every reader (see `Subst::resolve`).
    let mut coordinate_reads = HashSet::new();
    collect_coordinate_loop_reads(&body, &mut coordinate_reads);
    let keep_invariant = defs
        .keys()
        .filter(|var| coordinate_reads.contains(var))
        .copied()
        .collect();
    let mut subst = Subst {
        defs,
        keep_invariant,
        memo: HashMap::new(),
        open: HashSet::new(),
        rounded: HashMap::new(),
        fold_const_converts: true,
    };
    // Keep a computed entry-evaluated bound in its original binding when a
    // loop header reads it. Substituting it would repeat the computation and
    // any fault checks the backend emits for it.
    let mut loop_reads = HashSet::new();
    collect_loop_reads(&body, &HashSet::new(), &mut loop_reads);
    let keep: Vec<_> = loop_reads
        .into_iter()
        .filter(|var| {
            subst
                .resolve(*var)
                .is_some_and(|value| has_arithmetic(&value))
        })
        .collect();
    for var in keep {
        subst.defs.remove(&var);
    }
    subst.memo.clear();
    let mut body = rewrite_block(body, &mut subst);
    loop {
        let reads = read_vars(&body);
        let (next, changed) = drop_dead(body, &reads);
        body = next;
        if !changed {
            break;
        }
    }
    body
}

/// Simplify a term before enforcing its fault policy, keeping definitions and
/// constant conversions (consumed by callers and printers outside this block).
pub(super) fn simplify_term(body: Block, params: &[Param], assumptions: &[Expr]) -> Block {
    let mut subst = Subst {
        defs: definitions(&body),
        keep_invariant: HashSet::new(),
        memo: HashMap::new(),
        open: HashSet::new(),
        rounded: HashMap::new(),
        fold_const_converts: false,
    };
    let body = rewrite_block(body, &mut subst);
    let mut facts =
        Facts::analyze_without_checks_with_assumptions(&body, params, None, assumptions);
    for assumption in assumptions {
        facts.push_flow_guard(assumption, true);
    }
    prune_block(body, &mut facts, &[], &mut HashMap::new())
}

fn has_arithmetic(expr: &Expr) -> bool {
    matches!(expr, Expr::Arith(..)) || expr.children().into_iter().any(has_arithmetic)
}

fn collect_loop_reads(block: &Block, inherited: &HashSet<VarId>, reads: &mut HashSet<VarId>) {
    let mut available = inherited.clone();
    for stmt in block {
        match stmt {
            Stmt::Let { var, .. } | Stmt::Assign { var, .. } => {
                available.insert(*var);
            }
            Stmt::Loop { body } => {
                let mut header_reads = HashSet::new();
                for stmt in body {
                    match stmt {
                        Stmt::If { cond, .. } => {
                            read_expr(cond, &mut header_reads);
                            break;
                        }
                        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                            read_expr(value, &mut header_reads);
                        }
                        _ => break,
                    }
                }
                reads.extend(header_reads.intersection(&available).copied());
                collect_loop_reads(body, &available, reads);
            }
            Stmt::For { body, .. } => collect_loop_reads(body, &available, reads),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_loop_reads(then_block, &available, reads);
                collect_loop_reads(else_block, &available, reads);
            }
            _ => {}
        }
    }
}

/// Every variable a `Let` or `Assign` binds exactly once, with its value. A
/// mutable local whose store would apply a range policy is kept: substituting
/// its value into a reader would drop the store's check.
fn definitions(block: &Block) -> HashMap<VarId, Expr> {
    let mut counts: HashMap<VarId, u32> = HashMap::new();
    let mut values = HashMap::new();
    let mut declared = HashMap::new();
    collect_definitions(block, &mut counts, &mut values, &mut declared);
    values
        .into_iter()
        .filter(|(var, _)| {
            counts.get(var) == Some(&1)
                && declared.get(var).is_none_or(|ty: &radix_kir::types::Type| {
                    matches!(
                        ty,
                        radix_kir::types::Type::Scalar(
                            ScalarType::I64 | ScalarType::U64 | ScalarType::Bool
                        )
                    )
                })
        })
        .collect()
}

fn collect_definitions(
    block: &Block,
    counts: &mut HashMap<VarId, u32>,
    values: &mut HashMap<VarId, Expr>,
    declared: &mut HashMap<VarId, radix_kir::types::Type>,
) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                *counts.entry(*var).or_insert(0) += 1;
                values.insert(*var, value.clone());
            }
            Stmt::Var { var, ty } => {
                declared.insert(*var, ty.clone());
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_definitions(then_block, counts, values, declared);
                collect_definitions(else_block, counts, values, declared);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                collect_definitions(body, counts, values, declared)
            }
            _ => {}
        }
    }
}

// Only move total, independently bounded lane expressions. In particular, do
// not speculate loads, mutable variables, narrow arithmetic, or guarded code.
fn total_lane_expr(expr: &Expr, facts: &mut Facts) -> bool {
    let shape = match expr {
        Expr::Const(Constant::Int { ty, .. }) => matches!(
            ty,
            ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
        ),
        Expr::ThreadId(_) | Expr::GroupId(_) | Expr::GroupSize(_) => true,
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } => {
            matches!(
                to,
                ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
            ) && total_lane_expr(value, facts)
        }
        Expr::Arith(ArithOp::Add | ArithOp::Mul | ArithOp::BitAnd, a, b) => {
            total_lane_expr(a, facts) && total_lane_expr(b, facts)
        }
        Expr::Arith(ArithOp::Div | ArithOp::Rem, a, b) => {
            matches!(b.as_ref(), Expr::Const(Constant::Int { value, .. }) if *value > 0)
                && total_lane_expr(a, facts)
                && total_lane_expr(b, facts)
        }
        _ => false,
    };
    shape && matches!(facts.range(expr), (Some(lo), Some(hi)) if lo >= 0 && hi <= i32::MAX as i128)
}

// Expand only dominating, immutable lane-only bindings; never speculate a load
// or a value defined in a conditional arm.
fn expand_lane_expr(expr: &Expr, env: &HashMap<VarId, Expr>) -> Option<Expr> {
    // Avoid exponential expression growth through chains such as x = y + y.
    fn consume(expr: &Expr, budget: &mut usize) -> Option<()> {
        *budget = budget.checked_sub(1)?;
        for child in expr.children() {
            consume(child, budget)?;
        }
        Some(())
    }
    fn expand(expr: &Expr, env: &HashMap<VarId, Expr>, budget: &mut usize) -> Option<Expr> {
        if let Expr::Var(var) = expr {
            let value = env.get(var)?;
            consume(value, budget)?;
            return Some(value.clone());
        }
        *budget = budget.checked_sub(1)?;
        match expr {
            Expr::Const(Constant::Int { .. })
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_) => Some(expr.clone()),
            Expr::Arith(op, a, b) => Some(Expr::Arith(
                *op,
                Box::new(expand(a, env, budget)?),
                Box::new(expand(b, env, budget)?),
            )),
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => Some(Expr::Convert {
                value: Box::new(expand(value, env, budget)?),
                to: *to,
                policy: policy.clone(),
                rounding: *rounding,
            }),
            _ => None,
        }
    }
    expand(expr, env, &mut 256)
}

fn remember_lane_binding(
    stmt: &Stmt,
    env: &mut HashMap<VarId, Expr>,
    facts: &mut Facts,
    counts: &HashMap<VarId, u32>,
) {
    if let Stmt::Let { var, value } = stmt {
        if counts.get(var) == Some(&1) {
            if let Some(expanded) = expand_lane_expr(value, env) {
                if total_lane_expr(&expanded, facts) {
                    env.insert(*var, expanded);
                }
            }
        }
    }
}

fn hoist_lane_coordinates(block: Block, facts: &mut Facts, counts: &HashMap<VarId, u32>) -> Block {
    hoist_lane_block(block, facts, counts, &HashMap::new())
}

fn hoist_lane_block(
    block: Block,
    facts: &mut Facts,
    counts: &HashMap<VarId, u32>,
    inherited: &HashMap<VarId, Expr>,
) -> Block {
    let mut out = Vec::new();
    let mut env = inherited.clone();
    for stmt in block {
        match stmt {
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let mut loop_env = env.clone();
                loop_env.remove(&var);
                let body = hoist_lane_block(body, facts, counts, &loop_env);
                let mut inner = Vec::new();
                for stmt in body {
                    if let Stmt::Let { var: v, value } = &stmt {
                        if counts.get(v) == Some(&1) && *v != var {
                            if let Some(expanded) = expand_lane_expr(value, &loop_env) {
                                if has_arithmetic(&expanded)
                                    && has_lane_coordinate(&expanded)
                                    && total_lane_expr(&expanded, facts)
                                {
                                    let moved = Stmt::Let {
                                        var: *v,
                                        value: expanded,
                                    };
                                    remember_lane_binding(&moved, &mut env, facts, counts);
                                    remember_lane_binding(&moved, &mut loop_env, facts, counts);
                                    out.push(moved);
                                    continue;
                                }
                            }
                        }
                    }
                    remember_lane_binding(&stmt, &mut loop_env, facts, counts);
                    inner.push(stmt);
                }
                out.push(Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body: inner,
                });
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => out.push(Stmt::If {
                cond,
                then_block: hoist_lane_block(then_block, facts, counts, &env),
                else_block: hoist_lane_block(else_block, facts, counts, &env),
            }),
            Stmt::Loop { body } => out.push(Stmt::Loop {
                body: hoist_lane_block(body, facts, counts, &env),
            }),
            _ => {
                remember_lane_binding(&stmt, &mut env, facts, counts);
                out.push(stmt);
            }
        }
    }
    out
}

fn collect_coordinate_loop_reads(block: &Block, reads: &mut HashSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::For { body, .. } | Stmt::Loop { body } => reads.extend(read_vars(body)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_coordinate_loop_reads(then_block, reads);
                collect_coordinate_loop_reads(else_block, reads);
            }
            _ => {}
        }
    }
}

fn has_lane_coordinate(expr: &Expr) -> bool {
    matches!(expr, Expr::ThreadId(_) | Expr::GroupId(_))
        || expr.children().into_iter().any(has_lane_coordinate)
}

struct Subst {
    defs: HashMap<VarId, Expr>,
    keep_invariant: HashSet<VarId>,
    memo: HashMap<VarId, Option<Expr>>,
    open: HashSet<VarId>,
    rounded: HashMap<VarId, (VarId, ScalarType)>,
    /// Fold conversions of constants into retyped constants. The term fault
    /// simplification turns this off so a term's conversions keep their nodes.
    fold_const_converts: bool,
}

impl Subst {
    /// The integer expression a variable stands for, when it is bound once and
    /// its value is integer arithmetic rather than a load, a float or a call.
    fn resolve(&mut self, var: VarId) -> Option<Expr> {
        if let Some(known) = self.memo.get(&var) {
            return known.clone();
        }
        if self.open.contains(&var) {
            return None;
        }
        let Some(value) = self.defs.get(&var).cloned() else {
            self.memo.insert(var, None);
            return None;
        };
        self.open.insert(var);
        let value = rewrite_expr(value, self);
        self.open.remove(&var);
        let coordinate_arithmetic = has_arithmetic(&value) && has_lane_coordinate(&value);
        let usable = (integer_expr(&value) || boolean_expr(&value))
            && !reads_var(&value, var)
            && !(self.keep_invariant.contains(&var) && coordinate_arithmetic);
        let value = usable.then_some(value);
        self.memo.insert(var, value.clone());
        value
    }
}

fn contains_division(expr: &Expr) -> bool {
    matches!(expr, Expr::Arith(ArithOp::Div | ArithOp::Rem, ..))
        || expr.children().into_iter().any(contains_division)
}

fn rewrite_block(block: Block, subst: &mut Subst) -> Block {
    let mut out = Vec::with_capacity(block.len());
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => out.push(Stmt::Let {
                var,
                value: rewrite_expr(value, subst),
            }),
            Stmt::Var { .. } => out.push(stmt),
            Stmt::Assign { var, value } => out.push(Stmt::Assign {
                var,
                value: rewrite_expr(value, subst),
            }),
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align,
            } => out.push(Stmt::Store {
                target,
                value: rewrite_expr(value, subst),
                width,
                policy,
                align,
            }),
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let cond = rewrite_expr(cond, subst);
                let then_block = rewrite_block(then_block, subst);
                let else_block = rewrite_block(else_block, subst);
                match constant_bool(&cond) {
                    Some(true) => out.extend(then_block),
                    Some(false) => out.extend(else_block),
                    None => out.push(Stmt::If {
                        cond,
                        then_block,
                        else_block,
                    }),
                }
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => out.push(Stmt::For {
                var,
                from: rewrite_expr(from, subst),
                to: match &to {
                    Expr::Var(var)
                        if subst
                            .resolve(*var)
                            .is_some_and(|expr| contains_division(&expr)) =>
                    {
                        to
                    }
                    _ => rewrite_expr(to, subst),
                },
                step,
                law,
                body: rewrite_block(body, subst),
            }),
            Stmt::Loop { body } => out.push(Stmt::Loop {
                body: rewrite_block(body, subst),
            }),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            } => out.push(Stmt::Atomic {
                op,
                target,
                value: rewrite_expr(value, subst),
                expected: expected.map(|value| rewrite_expr(value, subst)),
                scope,
                order,
                result,
            }),
            Stmt::Fault(mut record) => {
                if let Some(detail) = record.detail.take() {
                    record.detail = Some(rewrite_expr(detail, subst));
                }
                out.push(Stmt::Fault(record));
            }
            Stmt::Fold(mut fold) => {
                fold.domain.elem = Box::new(rewrite_expr(*fold.domain.elem, subst));
                out.push(Stmt::Fold(fold));
            }
            Stmt::Scan(mut scan) => {
                scan.domain.elem = Box::new(rewrite_expr(*scan.domain.elem, subst));
                out.push(Stmt::Scan(scan));
            }
            Stmt::FragFill { frag, spec, value } => out.push(Stmt::FragFill {
                frag,
                spec,
                value: rewrite_expr(value, subst),
            }),
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                transpose,
            } => out.push(Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch: rewrite_expr(pitch, subst),
                transpose,
            }),
            Stmt::FragStore {
                frag,
                to,
                pitch,
                epilogue,
            } => out.push(Stmt::FragStore {
                frag,
                to,
                pitch: rewrite_expr(pitch, subst),
                epilogue: epilogue.map(|ep| rewrite_epilogue(ep, subst)),
            }),
            other => out.push(other),
        }
    }
    out
}

fn rewrite_place(place: Place, subst: &mut Subst) -> Place {
    match place {
        Place::Buffer { param, index } => Place::Buffer {
            param,
            index: Box::new(rewrite_expr(*index, subst)),
        },
        Place::Shared { array, index } => Place::Shared {
            array,
            index: Box::new(rewrite_expr(*index, subst)),
        },
        Place::Private { array, index } => Place::Private {
            array,
            index: Box::new(rewrite_expr(*index, subst)),
        },
        Place::Scratch { name, index } => Place::Scratch {
            name,
            index: Box::new(rewrite_expr(*index, subst)),
        },
    }
}

fn rewrite_epilogue(epilogue: FragEpilogue, subst: &mut Subst) -> FragEpilogue {
    match epilogue {
        FragEpilogue::Bias { place } => FragEpilogue::Bias {
            place: rewrite_place(place, subst),
        },
        FragEpilogue::BiasSilu { place } => FragEpilogue::BiasSilu {
            place: rewrite_place(place, subst),
        },
        FragEpilogue::Silu => FragEpilogue::Silu,
        FragEpilogue::ScaledResidual { residual, scale } => FragEpilogue::ScaledResidual {
            residual: rewrite_place(residual, subst),
            scale: rewrite_expr(scale, subst),
        },
        FragEpilogue::PairedSwiGLU {
            gate,
            bias_a,
            bias_b,
        } => FragEpilogue::PairedSwiGLU {
            gate,
            bias_a: bias_a.map(|place| rewrite_place(place, subst)),
            bias_b: bias_b.map(|place| rewrite_place(place, subst)),
        },
        FragEpilogue::PairedGlu {
            gate,
            bias_a,
            bias_b,
        } => FragEpilogue::PairedGlu {
            gate,
            bias_a: bias_a.map(|place| rewrite_place(place, subst)),
            bias_b: bias_b.map(|place| rewrite_place(place, subst)),
        },
    }
}

fn narrow_epilogue(
    epilogue: FragEpilogue,
    facts: &mut Facts,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
) -> FragEpilogue {
    match epilogue {
        FragEpilogue::Bias { place } => FragEpilogue::Bias {
            place: narrow_place(place, facts, params, vars),
        },
        FragEpilogue::BiasSilu { place } => FragEpilogue::BiasSilu {
            place: narrow_place(place, facts, params, vars),
        },
        FragEpilogue::Silu => FragEpilogue::Silu,
        FragEpilogue::ScaledResidual { residual, scale } => FragEpilogue::ScaledResidual {
            residual: narrow_place(residual, facts, params, vars),
            scale: narrow_expr(scale, facts, params, vars),
        },
        FragEpilogue::PairedSwiGLU {
            gate,
            bias_a,
            bias_b,
        } => FragEpilogue::PairedSwiGLU {
            gate,
            bias_a: bias_a.map(|place| narrow_place(place, facts, params, vars)),
            bias_b: bias_b.map(|place| narrow_place(place, facts, params, vars)),
        },
        FragEpilogue::PairedGlu {
            gate,
            bias_a,
            bias_b,
        } => FragEpilogue::PairedGlu {
            gate,
            bias_a: bias_a.map(|place| narrow_place(place, facts, params, vars)),
            bias_b: bias_b.map(|place| narrow_place(place, facts, params, vars)),
        },
    }
}

fn rounded_source(expr: &Expr) -> Option<VarId> {
    match expr {
        Expr::Var(var) => Some(*var),
        Expr::Convert {
            value,
            to: ScalarType::F32 | ScalarType::F64,
            policy: StorePolicy::Plain,
            ..
        } => rounded_source(value),
        _ => None,
    }
}

fn rewrite_expr(expr: Expr, subst: &mut Subst) -> Expr {
    match expr {
        Expr::Var(var) => match subst.resolve(var) {
            Some(value) => value,
            None => Expr::Var(var),
        },
        Expr::Unary(op, value) => {
            let value = rewrite_expr(*value, subst);
            unary(op, value)
        }
        Expr::Arith(op, a, b) => {
            let a = rewrite_expr(*a, subst);
            let b = rewrite_expr(*b, subst);
            arith(op, a, b)
        }
        Expr::Compare(op, a, b) => {
            let a = rewrite_expr(*a, subst);
            let b = rewrite_expr(*b, subst);
            compare(op, a, b)
        }
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(rewrite_expr(*a, subst)),
            Box::new(rewrite_expr(*b, subst)),
            Box::new(rewrite_expr(*c, subst)),
        ),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => Expr::Select {
            cond: Box::new(rewrite_expr(*cond, subst)),
            then: Box::new(rewrite_expr(*then, subst)),
            otherwise: Box::new(rewrite_expr(*otherwise, subst)),
        },
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => {
            if policy == StorePolicy::Plain
                && matches!(to, ScalarType::F32 | ScalarType::F64)
                && let Some(slot) = rounded_source(value.as_ref())
                && let Some((shadow, from)) = subst.rounded.get(&slot).copied()
            {
                if from == to {
                    return Expr::Var(shadow);
                }
                return Expr::Convert {
                    value: Box::new(Expr::Var(shadow)),
                    to,
                    policy,
                    rounding,
                };
            }
            let value = rewrite_expr(*value, subst);
            if let Expr::Convert {
                to: from,
                policy: StorePolicy::Plain,
                ..
            } = &value
                && *from == to
                && policy == StorePolicy::Plain
            {
                return value;
            }
            if subst.fold_const_converts
                && let (Expr::Const(Constant::Int { value: literal, .. }), StorePolicy::Plain) =
                    (&value, policy)
                && integer_scalar(to)
                && radix_kir::semantics::integer_range(to)
                    .is_some_and(|(low, high)| (low..=high).contains(literal))
            {
                return Expr::Const(Constant::Int {
                    ty: to,
                    value: *literal,
                });
            }
            if subst.fold_const_converts
                && let Some(folded) = fold_float_convert(&value, to, policy, rounding)
            {
                return folded;
            }
            Expr::Convert {
                value: Box::new(value),
                to,
                policy,
                rounding,
            }
        }
        Expr::Math { func, args } => Expr::Math {
            func,
            args: args
                .into_iter()
                .map(|arg| rewrite_expr(arg, subst))
                .collect(),
        },
        Expr::IntDot {
            a,
            b,
            acc,
            a_signed,
            b_signed,
        } => Expr::IntDot {
            a: Box::new(rewrite_expr(*a, subst)),
            b: Box::new(rewrite_expr(*b, subst)),
            acc: Box::new(rewrite_expr(*acc, subst)),
            a_signed,
            b_signed,
        },
        Expr::MulHi(a, b) => Expr::MulHi(
            Box::new(rewrite_expr(*a, subst)),
            Box::new(rewrite_expr(*b, subst)),
        ),
        Expr::Decimal { op, args } => Expr::Decimal {
            op,
            args: args
                .into_iter()
                .map(|arg| rewrite_expr(arg, subst))
                .collect(),
        },
        Expr::SubgroupBroadcast { value, lane } => Expr::SubgroupBroadcast {
            value: Box::new(rewrite_expr(*value, subst)),
            lane: Box::new(rewrite_expr(*lane, subst)),
        },
        Expr::SubgroupShuffle { value, src_lane } => Expr::SubgroupShuffle {
            value: Box::new(rewrite_expr(*value, subst)),
            src_lane: Box::new(rewrite_expr(*src_lane, subst)),
        },
        Expr::WorkgroupBroadcast { value } => Expr::WorkgroupBroadcast {
            value: Box::new(rewrite_expr(*value, subst)),
        },
        Expr::Bitcast { value, to } => Expr::Bitcast {
            value: Box::new(rewrite_expr(*value, subst)),
            to,
        },
        Expr::FloatFromBits { bits, format } => Expr::FloatFromBits {
            bits: Box::new(rewrite_expr(*bits, subst)),
            format,
        },
        Expr::FloatToBits { value, format } => Expr::FloatToBits {
            value: Box::new(rewrite_expr(*value, subst)),
            format,
        },
        // A load's index names a read the vectorizer tracks by variable: the
        // index itself is not substituted.
        other => other,
    }
}

/// Fold constant float or integer conversions into `f32`/`f64` so literal narrowing
/// (e.g. `0.0 -> f32` or `0 -> f32`) does not keep an `f64` constant or conversion node
/// alive for targets without binary64. Trapping non-finite conversions stay dynamic so
/// their fault still fires.
fn fold_float_convert(
    value: &Expr,
    to: ScalarType,
    policy: StorePolicy,
    rounding: Rounding,
) -> Option<Expr> {
    if !matches!(to, ScalarType::F32 | ScalarType::F64) || policy == StorePolicy::Wrapping {
        return None;
    }
    let converted = match value {
        Expr::Const(Constant::Float {
            ty: ScalarType::F32 | ScalarType::F64,
            value: literal,
        }) => match to {
            ScalarType::F32 => f64::from(radix_kir::semantics::f64_to_f32(*literal, rounding)),
            ScalarType::F64 => *literal,
            _ => return None,
        },
        Expr::Const(Constant::Int { value: literal, .. }) => {
            match radix_kir::semantics::convert(
                radix_kir::semantics::Number::Int(*literal),
                to,
                policy,
                rounding,
            ) {
                Ok(radix_kir::semantics::Number::F32(f)) => f64::from(f),
                Ok(radix_kir::semantics::Number::F64(f)) => f,
                _ => return None,
            }
        }
        _ => return None,
    };
    if policy == StorePolicy::Trapping && !converted.is_finite() {
        return None;
    }
    Some(Expr::Const(Constant::Float {
        ty: to,
        value: converted,
    }))
}

fn unary(op: UnaryOp, value: Expr) -> Expr {
    match (op, value) {
        (UnaryOp::Not, Expr::Const(Constant::Bool(flag))) => Expr::Const(Constant::Bool(!flag)),
        (UnaryOp::Neg, Expr::Const(Constant::Float { ty, value })) => {
            Expr::Const(Constant::Float { ty, value: -value })
        }
        (op, value) => Expr::Unary(op, Box::new(value)),
    }
}

fn arith(op: ArithOp, a: Expr, b: Expr) -> Expr {
    if let Some(value) = fold_arith(op, &a, &b) {
        return value;
    }
    match op {
        ArithOp::Add => {
            if is_int(&b, 0) {
                return a;
            }
            if is_int(&a, 0) {
                return b;
            }
            if let Some(value) = rebuild_lane(&a, &b).or_else(|| rebuild_lane(&b, &a)) {
                return value;
            }
        }
        ArithOp::Sub => {
            if is_int(&b, 0) {
                return a;
            }
        }
        ArithOp::Mul => {
            if is_int(&b, 1) {
                return a;
            }
            if is_int(&a, 1) {
                return b;
            }
            if is_int(&a, 0) || is_int(&b, 0) {
                return int_const(0);
            }
        }
        ArithOp::Div => {
            if is_int(&b, 1) {
                return a;
            }
            if is_int(&a, 0) && !is_int(&b, 0) {
                return int_const(0);
            }
        }
        ArithOp::Rem => {
            if is_int(&b, 1) && total_range_condition(&a) {
                return int_const(0);
            }
        }
        ArithOp::And => {
            if let Some(flag) = constant_bool(&a) {
                return if flag { b } else { a };
            }
            if let Some(flag) = constant_bool(&b) {
                return if flag { a } else { b };
            }
        }
        ArithOp::Or => {
            if let Some(flag) = constant_bool(&a) {
                return if flag { a } else { b };
            }
            if let Some(flag) = constant_bool(&b) {
                return if flag { b } else { a };
            }
        }
        _ => {}
    }
    Expr::Arith(op, Box::new(a), Box::new(b))
}

/// `(x / y + k) * y + x % y` is `x + k * y`: the floored quotient and its
/// remainder partition the dividend, so rebuilding the index loses nothing.
///
/// A stencil read of a neighbour row is the flattened lane coordinate with one
/// row added or subtracted, and the lane lowering re-derives the row and the
/// column from the flat index: `(x / y + k) * y + x % y`. Without the offset the
/// rebuilt index is the lane coordinate itself; with it the index is that
/// coordinate plus `k` rows, which the extent bounds keep in the signed word.
fn rebuild_lane(mul: &Expr, rem: &Expr) -> Option<Expr> {
    let (product, divisor) = match mul {
        Expr::Arith(ArithOp::Mul, a, b) => (a.as_ref(), b.as_ref()),
        _ => return None,
    };
    let (dividend, quotient_divisor, rows) = match product {
        Expr::Arith(ArithOp::Div, dividend, divisor) => (dividend.as_ref(), divisor.as_ref(), 0),
        Expr::Arith(ArithOp::Add, quotient, offset) if lane_offset(offset).is_some() => {
            let (quotient, offset) = (quotient.as_ref(), lane_offset(offset)?);
            let Expr::Arith(ArithOp::Div, dividend, divisor) = quotient else {
                return None;
            };
            (dividend.as_ref(), divisor.as_ref(), offset)
        }
        Expr::Arith(ArithOp::Add, offset, quotient) if lane_offset(offset).is_some() => {
            let (quotient, offset) = (quotient.as_ref(), lane_offset(offset)?);
            let Expr::Arith(ArithOp::Div, dividend, divisor) = quotient else {
                return None;
            };
            (dividend.as_ref(), divisor.as_ref(), offset)
        }
        Expr::Arith(ArithOp::Sub, quotient, offset) if lane_offset(offset).is_some() => {
            let (quotient, offset) = (quotient.as_ref(), lane_offset(offset)?);
            let Expr::Arith(ArithOp::Div, dividend, divisor) = quotient else {
                return None;
            };
            (dividend.as_ref(), divisor.as_ref(), -offset)
        }
        _ => return None,
    };
    if quotient_divisor != divisor {
        return None;
    }
    let (remainder_dividend, remainder_divisor) = match rem {
        Expr::Arith(ArithOp::Rem, dividend, divisor) => (dividend.as_ref(), divisor.as_ref()),
        _ => return None,
    };
    if dividend != remainder_dividend || divisor != remainder_divisor {
        return None;
    }
    Some(match rows {
        0 => dividend.clone(),
        1 => arith(ArithOp::Add, dividend.clone(), divisor.clone()),
        -1 => arith(ArithOp::Sub, dividend.clone(), divisor.clone()),
        rows => arith(
            ArithOp::Add,
            dividend.clone(),
            arith(
                ArithOp::Mul,
                Expr::Const(Constant::Int {
                    ty: ScalarType::I64,
                    value: i128::from(rows),
                }),
                divisor.clone(),
            ),
        ),
    })
}

/// The constant row offset of a quotient, when the product adds or subtracts one.
fn lane_offset(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => i64::try_from(*value).ok(),
        _ => None,
    }
}

fn fold_arith(op: ArithOp, a: &Expr, b: &Expr) -> Option<Expr> {
    let (Expr::Const(Constant::Int { value: a, .. }), Expr::Const(Constant::Int { value: b, .. })) =
        (a, b)
    else {
        return None;
    };
    let value = match op {
        ArithOp::Add => a.checked_add(*b)?,
        ArithOp::Sub => a.checked_sub(*b)?,
        ArithOp::Mul => a.checked_mul(*b)?,
        ArithOp::Div if *b != 0 => floor_div(*a, *b)?,
        ArithOp::Rem if *b != 0 => {
            let quotient = floor_div(*a, *b)?;
            a.checked_sub(quotient.checked_mul(*b)?)?
        }
        ArithOp::BitAnd => a & b,
        ArithOp::BitOr => a | b,
        ArithOp::BitXor => a ^ b,
        _ => return None,
    };
    // A folded value must still be a literal of a KIR integer type.
    if value < i128::from(i64::MIN) || value > i128::from(u64::MAX) {
        return None;
    }
    Some(Expr::Const(Constant::Int {
        ty: if value < 0 {
            ScalarType::I64
        } else if value > i128::from(i64::MAX) {
            ScalarType::U64
        } else {
            ScalarType::I64
        },
        value,
    }))
}

fn compare(op: CompareOp, a: Expr, b: Expr) -> Expr {
    if let (
        Expr::Const(Constant::Int { value: a, .. }),
        Expr::Const(Constant::Int { value: b, .. }),
    ) = (&a, &b)
    {
        let holds = match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            CompareOp::Lt => a < b,
            CompareOp::Le => a <= b,
            CompareOp::Gt => a > b,
            CompareOp::Ge => a >= b,
        };
        return Expr::Const(Constant::Bool(holds));
    }
    if let (Expr::Const(Constant::Bool(a_flag)), Expr::Const(Constant::Bool(b_flag))) = (&a, &b) {
        let holds = match op {
            CompareOp::Eq => a_flag == b_flag,
            CompareOp::Ne => a_flag != b_flag,
            _ => {
                return Expr::Compare(
                    op,
                    Box::new(Expr::Const(Constant::Bool(*a_flag))),
                    Box::new(Expr::Const(Constant::Bool(*b_flag))),
                );
            }
        };
        return Expr::Const(Constant::Bool(holds));
    }
    Expr::Compare(op, Box::new(a), Box::new(b))
}

fn constant_bool(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Const(Constant::Bool(value)) => Some(*value),
        _ => None,
    }
}

fn int_const(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

fn is_int(expr: &Expr, value: i128) -> bool {
    matches!(expr, Expr::Const(Constant::Int { value: found, .. }) if *found == value)
}

fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    let remainder = a.checked_rem(b)?;
    if remainder != 0 && ((remainder < 0) != (b < 0)) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

/// Whether an expression is integer arithmetic over variables, extents and
/// integer literals: the values safe to substitute without moving a load, a
/// float or a call.
fn integer_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Const(Constant::Int { .. }) => true,
        Expr::ThreadId(_) | Expr::GroupId(_) | Expr::GroupSize(_) | Expr::ExtentOf { .. } => true,
        Expr::Unary(UnaryOp::Neg, value) => integer_expr(value),
        Expr::Arith(op, a, b) => {
            !matches!(op, ArithOp::And | ArithOp::Or) && integer_expr(a) && integer_expr(b)
        }
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } => integer_scalar(*to) && integer_expr(value),
        // The predicate is part of the snapshot. A variable or a load it reads
        // must stay at this binding: substituting the select later would see a
        // later write or a later memory state.
        Expr::Select {
            cond,
            then,
            otherwise,
        } => boolean_expr(cond) && integer_expr(then) && integer_expr(otherwise),
        _ => false,
    }
}

fn boolean_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Const(Constant::Bool(_)) => true,
        Expr::Compare(_, a, b) => integer_expr(a) && integer_expr(b),
        Expr::Unary(UnaryOp::Not, value) => boolean_expr(value),
        Expr::Arith(ArithOp::And | ArithOp::Or, a, b) => boolean_expr(a) && boolean_expr(b),
        _ => false,
    }
}

fn integer_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::I64
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64
    )
}

fn reads_var(expr: &Expr, var: VarId) -> bool {
    match expr {
        Expr::Var(found) => *found == var,
        _ => expr
            .children()
            .into_iter()
            .any(|child| reads_var(child, var)),
    }
}

/// Drop a fault the enclosing guard or the value facts prove false.
fn prune_block(
    block: Block,
    facts: &mut Facts,
    assumed: &[(Expr, bool)],
    flow_bools: &mut HashMap<VarId, bool>,
) -> Block {
    let mut out = Vec::with_capacity(block.len());
    let mut live = assumed.to_vec();
    let mut marks = Vec::new();
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                let known_bool = truth(&value, facts, &live, flow_bools);
                facts.pin_let(var, &value);
                if let Some(known) = known_bool {
                    flow_bools.insert(var, known);
                } else {
                    flow_bools.remove(&var);
                }
                let stmt = Stmt::Let { var, value };
                let (written, memory) = writes_of(std::slice::from_ref(&stmt), &[]);
                out.push(stmt);
                invalidate(&mut live, &written, memory);
            }
            Stmt::Assign { var, value } => {
                let known_bool = truth(&value, facts, &live, flow_bools);
                // Keep constant assignment intervals, and pin copies so a
                // copied loop predicate can guard its branch until invalidated.
                // Do not otherwise infer dynamic assignment intervals here.
                if matches!(facts.range(&value), (Some(lo), Some(hi)) if lo == hi) {
                    facts.record_flow_assign(var, &value);
                } else {
                    facts.invalidate_flow_var(var);
                    // A copied predicate can still dominate the following branch.
                    // Pin it at this assignment; later writes invalidate its dependencies.
                    if matches!(&value, Expr::Var(source) if *source != var) {
                        facts.pin_let(var, &value);
                    }
                }
                if let Some(known) = known_bool {
                    flow_bools.insert(var, known);
                } else {
                    flow_bools.remove(&var);
                }
                let stmt = Stmt::Assign { var, value };
                let (written, memory) = writes_of(std::slice::from_ref(&stmt), &[]);
                out.push(stmt);
                invalidate(&mut live, &written, memory);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let (written, memory) = writes_of(&then_block, &else_block);
                match truth(&cond, facts, &live, flow_bools) {
                    Some(true) => {
                        marks.push(facts.push_flow_guard(&cond, true));
                        out.extend(prune_block(then_block, facts, &live, flow_bools));
                    }
                    Some(false) => {
                        marks.push(facts.push_flow_guard(&cond, false));
                        out.extend(prune_block(else_block, facts, &live, flow_bools));
                    }
                    None => {
                        let mut when_true = live.clone();
                        when_true.push((cond.clone(), true));
                        let mut when_false = live.clone();
                        when_false.push((cond.clone(), false));

                        let pre_flow = facts.snapshot_flow();
                        let then_mark = facts.push_flow_guard(&cond, true);
                        let mut then_bools = flow_bools.clone();
                        let then_block =
                            prune_block(then_block, facts, &when_true, &mut then_bools);
                        facts.pop_guards(then_mark);
                        facts.restore_flow(pre_flow);

                        let pre_flow = facts.snapshot_flow();
                        let else_mark = facts.push_flow_guard(&cond, false);
                        let mut else_bools = flow_bools.clone();
                        let else_block =
                            prune_block(else_block, facts, &when_false, &mut else_bools);
                        facts.pop_guards(else_mark);
                        facts.restore_flow(pre_flow);

                        for var in &written {
                            flow_bools.remove(var);
                        }

                        if then_block.is_empty() && else_block.is_empty() {
                            // Neither arm writes or faults, so the branch is a no-op;
                            // the condition itself cannot fault (operands are pure).
                        } else {
                            if radix_kir::range::block_exits_arm(&then_block)
                                && !radix_kir::range::block_exits_arm(&else_block)
                            {
                                marks.push(facts.push_flow_guard(&cond, false));
                                facts.invalidate_assigned_in(&else_block);
                                live.push((cond.clone(), false));
                            } else if radix_kir::range::block_exits_arm(&else_block)
                                && !radix_kir::range::block_exits_arm(&then_block)
                            {
                                marks.push(facts.push_flow_guard(&cond, true));
                                facts.invalidate_assigned_in(&then_block);
                                live.push((cond.clone(), true));
                            } else {
                                facts.invalidate_assigned_in(&then_block);
                                facts.invalidate_assigned_in(&else_block);
                            }
                            out.push(Stmt::If {
                                cond,
                                then_block,
                                else_block,
                            });
                        }
                    }
                }
                invalidate(&mut live, &written, memory);
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let (mut written, memory) = writes_of(&body, &[]);
                written.insert(var);
                let mut loop_live = live.clone();
                invalidate(&mut loop_live, &written, memory);
                let mut loop_bools = flow_bools.clone();
                for var in &written {
                    loop_bools.remove(var);
                }
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(&body);
                let loop_mark = facts.push_for_guard(var, &from, &to);
                let pruned = prune_block(body, facts, &loop_live, &mut loop_bools);
                facts.pop_guards(loop_mark);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(&pruned);
                facts.invalidate_flow_var(var);
                for var in &written {
                    flow_bools.remove(var);
                }
                out.push(Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body: pruned,
                });
                invalidate(&mut live, &written, memory);
            }
            Stmt::Loop { body } => {
                let (written, memory) = writes_of(&body, &[]);
                let mut loop_live = live.clone();
                invalidate(&mut loop_live, &written, memory);
                let mut loop_bools = flow_bools.clone();
                for var in &written {
                    loop_bools.remove(var);
                }
                let pre_flow = facts.snapshot_flow();
                facts.invalidate_assigned_in(&body);
                let pruned = prune_block(body, facts, &loop_live, &mut loop_bools);
                facts.restore_flow(pre_flow);
                facts.invalidate_assigned_in(&pruned);
                for var in &written {
                    flow_bools.remove(var);
                }
                out.push(Stmt::Loop { body: pruned });
                invalidate(&mut live, &written, memory);
            }
            other => {
                let (written, memory) = writes_of(std::slice::from_ref(&other), &[]);
                if let Stmt::Atomic {
                    result: Some(var), ..
                } = &other
                {
                    facts.invalidate_flow_var(*var);
                    flow_bools.remove(var);
                }
                out.push(other);
                invalidate(&mut live, &written, memory);
            }
        }
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
    out
}

/// The variables a block writes and whether it writes memory.
fn writes_of(block: &[Stmt], nested: &[Stmt]) -> (HashSet<VarId>, bool) {
    fn walk(block: &[Stmt], vars: &mut HashSet<VarId>, memory: &mut bool) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, .. } | Stmt::Assign { var, .. } => {
                    vars.insert(*var);
                }
                Stmt::Store { .. }
                | Stmt::Atomic { .. }
                | Stmt::Fold(_)
                | Stmt::Scan(_)
                | Stmt::FragStore { .. } => *memory = true,
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk(then_block, vars, memory);
                    walk(else_block, vars, memory);
                }
                Stmt::For { var, body, .. } => {
                    vars.insert(*var);
                    walk(body, vars, memory);
                }
                Stmt::Loop { body } => walk(body, vars, memory),
                _ => {}
            }
        }
    }
    let mut vars = HashSet::new();
    let mut memory = false;
    walk(block, &mut vars, &mut memory);
    walk(nested, &mut vars, &mut memory);
    (vars, memory)
}

/// Forget an assumption a write can invalidate: one that reads a variable the
/// write binds, or memory the write may change.
fn invalidate(live: &mut Vec<(Expr, bool)>, written: &HashSet<VarId>, memory: bool) {
    if memory {
        live.retain(|(guard, _)| !guard.reads_memory());
    }
    if !written.is_empty() {
        live.retain(|(guard, _)| !written.iter().any(|var| reads_var(guard, *var)));
    }
}

/// Whether `cond` is true or false on every path that reaches it.
fn truth(
    cond: &Expr,
    facts: &mut Facts,
    assumed: &[(Expr, bool)],
    flow_bools: &HashMap<VarId, bool>,
) -> Option<bool> {
    if let Some(value) = constant_bool(cond) {
        return Some(value);
    }
    for (guard, value) in assumed {
        if same_condition(guard, cond, facts) {
            return Some(*value);
        }
    }
    match cond {
        Expr::Var(var) => flow_bools.get(var).copied(),
        Expr::Unary(UnaryOp::Not, value) => {
            truth(value, facts, assumed, flow_bools).map(|value| !value)
        }
        Expr::Compare(op, a, b) => fact_compare(*op, a, b, facts),
        Expr::Arith(ArithOp::And, a, b) => match (
            truth(a, facts, assumed, flow_bools),
            truth(b, facts, assumed, flow_bools),
        ) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        Expr::Arith(ArithOp::Or, a, b) => match (
            truth(a, facts, assumed, flow_bools),
            truth(b, facts, assumed, flow_bools),
        ) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Whether two conditions state the same comparison, ignoring an integer
/// literal's width and a conversion that does not change its value. The
/// lowering writes a lane guard against a widened element count and the bounds
/// check it dominates against the index's own carrier, so the same bound can
/// appear as `20i64` in one and `20u64` in the other, or as a product with its
/// widening on different factors.
fn same_condition(a: &Expr, b: &Expr, facts: &mut Facts) -> bool {
    a == b
        || match (a, b) {
            (Expr::Compare(a_op, a_left, a_right), Expr::Compare(b_op, b_left, b_right)) => {
                a_op == b_op
                    && same_operand(a_left, b_left, facts)
                    && same_operand(a_right, b_right, facts)
            }
            _ => false,
        }
}

/// Expression equality, with an integer literal's declared type ignored and a
/// value-preserving integer conversion stripped from either side.
fn same_operand(a: &Expr, b: &Expr, facts: &mut Facts) -> bool {
    let a = strip_identity_conversion(a, facts);
    let b = strip_identity_conversion(b, facts);
    match (a, b) {
        (
            Expr::Const(Constant::Int { value: a, .. }),
            Expr::Const(Constant::Int { value: b, .. }),
        ) => a == b,
        (Expr::Unary(a_op, a_value), Expr::Unary(b_op, b_value)) => {
            a_op == b_op && same_operand(a_value, b_value, facts)
        }
        (Expr::Arith(a_op, a_left, a_right), Expr::Arith(b_op, b_left, b_right)) => {
            a_op == b_op
                && same_operand(a_left, b_left, facts)
                && same_operand(a_right, b_right, facts)
        }
        (Expr::Compare(a_op, a_left, a_right), Expr::Compare(b_op, b_left, b_right)) => {
            a_op == b_op
                && same_operand(a_left, b_left, facts)
                && same_operand(a_right, b_right, facts)
        }
        (
            Expr::Select {
                cond: a_cond,
                then: a_then,
                otherwise: a_otherwise,
            },
            Expr::Select {
                cond: b_cond,
                then: b_then,
                otherwise: b_otherwise,
            },
        ) => {
            same_operand(a_cond, b_cond, facts)
                && same_operand(a_then, b_then, facts)
                && same_operand(a_otherwise, b_otherwise, facts)
        }
        _ => a == b,
    }
}

/// An integer conversion whose value is proven inside its target's range, so
/// it is the value itself.
fn strip_identity_conversion<'a>(expr: &'a Expr, facts: &mut Facts) -> &'a Expr {
    let mut expr = expr;
    loop {
        let Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain,
            ..
        } = expr
        else {
            return expr;
        };
        if !integer_scalar(*to) || !fits_scalar(value, *to, facts) {
            return expr;
        }
        expr = value;
    }
}

fn fact_compare(op: CompareOp, a: &Expr, b: &Expr, facts: &mut Facts) -> Option<bool> {
    let (a_low, a_high) = facts.range(a);
    let (b_low, b_high) = facts.range(b);
    let (a_low, a_high, b_low, b_high) = (a_low?, a_high?, b_low?, b_high?);
    let always = match op {
        CompareOp::Eq => (a_low == a_high && b_low == b_high).then_some(a_low == b_low),
        CompareOp::Ne => (a_low == a_high && b_low == b_high).then_some(a_low != b_low),
        CompareOp::Lt => (a_high < b_low).then_some(true),
        CompareOp::Le => (a_high <= b_low).then_some(true),
        CompareOp::Gt => (a_low > b_high).then_some(true),
        CompareOp::Ge => (a_low >= b_high).then_some(true),
    };
    if let Some(value) = always {
        return Some(value);
    }
    match op {
        CompareOp::Lt if a_low >= b_high => Some(false),
        CompareOp::Le if a_low > b_high => Some(false),
        CompareOp::Gt if a_high <= b_low => Some(false),
        CompareOp::Ge if a_high < b_low => Some(false),
        CompareOp::Eq if a_high < b_low || b_high < a_low => Some(false),
        CompareOp::Ne if a_high < b_low || b_high < a_low => Some(true),
        _ => None,
    }
}

/// Divide in 32-bit unsigned arithmetic where both operands and the divisor
/// are proven inside the index domain, while preserving every expression's
/// original KIR scalar type.
fn narrow_block(block: Block, facts: &mut Facts, params: &[Param]) -> Block {
    let mut vars = HashMap::new();
    narrow_block_with_types(block, facts, params, &mut vars)
}

fn narrow_block_with_types(
    block: Block,
    facts: &mut Facts,
    params: &[Param],
    vars: &mut HashMap<VarId, ScalarType>,
) -> Block {
    let mut marks = Vec::new();
    let mut out = Vec::with_capacity(block.len());
    for stmt in block {
        let narrowed = narrow_stmt(stmt, facts, params, vars);
        if let Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } = &narrowed
        {
            if radix_kir::range::block_exits_arm(then_block)
                && !radix_kir::range::block_exits_arm(else_block)
            {
                marks.push(facts.push_flow_guard(cond, false));
                facts.invalidate_assigned_in(else_block);
            } else if radix_kir::range::block_exits_arm(else_block)
                && !radix_kir::range::block_exits_arm(then_block)
            {
                marks.push(facts.push_flow_guard(cond, true));
                facts.invalidate_assigned_in(then_block);
            } else {
                facts.invalidate_assigned_in(then_block);
                facts.invalidate_assigned_in(else_block);
            }
        }
        out.push(narrowed);
    }
    for mark in marks.into_iter().rev() {
        facts.pop_guards(mark);
    }
    out
}

fn narrow_stmt(
    stmt: Stmt,
    facts: &mut Facts,
    params: &[Param],
    vars: &mut HashMap<VarId, ScalarType>,
) -> Stmt {
    match stmt {
        Stmt::Var { var, ty } => {
            if let radix_kir::types::Type::Scalar(scalar) = ty {
                vars.insert(var, scalar);
            }
            Stmt::Var { var, ty }
        }
        Stmt::Let { var, value } => {
            let value = narrow_expr(value, facts, params, vars);
            if let Some(scalar) = infer_scalar(&value, params, vars) {
                vars.insert(var, scalar);
            }
            facts.pin_let(var, &value);
            Stmt::Let { var, value }
        }
        Stmt::Assign { var, value } => {
            let value = narrow_expr(value, facts, params, vars);
            facts.record_flow_assign(var, &value);
            Stmt::Assign { var, value }
        }
        Stmt::Store {
            target,
            value,
            width,
            policy,
            align,
        } => {
            let cell = match &target {
                Place::Buffer { param, .. } => buffer_scalar(params, param),
                _ => None,
            };
            let mut value = narrow_expr(value, facts, params, vars);
            let mut policy = policy;
            if policy.kind() == StorePolicyKind::Trapping
                && let Some(ty) = cell
                && fits_policy(&value, ty, policy, facts)
            {
                value = Expr::Convert {
                    value: Box::new(value),
                    to: ty,
                    policy: StorePolicy::Plain,
                    rounding: radix_kir::ir::Rounding::NearestEven,
                };
                policy = StorePolicy::Plain;
            }
            Stmt::Store {
                target: narrow_place(target, facts, params, vars),
                value,
                width,
                policy,
                align,
            }
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            let cond = narrow_expr(cond, facts, params, vars);
            let pre_flow = facts.snapshot_flow();
            let then_mark = facts.push_flow_guard(&cond, true);
            let mut then_vars = vars.clone();
            let then_block = narrow_block_with_types(then_block, facts, params, &mut then_vars);
            facts.pop_guards(then_mark);
            facts.restore_flow(pre_flow);

            let pre_flow = facts.snapshot_flow();
            let else_mark = facts.push_flow_guard(&cond, false);
            let mut else_vars = vars.clone();
            let else_block = narrow_block_with_types(else_block, facts, params, &mut else_vars);
            facts.pop_guards(else_mark);
            facts.restore_flow(pre_flow);
            Stmt::If {
                cond,
                then_block,
                else_block,
            }
        }
        Stmt::For {
            var,
            from,
            to,
            step,
            law,
            body,
        } => {
            let from = narrow_expr(from, facts, params, vars);
            let to = narrow_expr(to, facts, params, vars);
            let pre_flow = facts.snapshot_flow();
            facts.invalidate_assigned_in(&body);
            let loop_mark = facts.push_for_guard(var, &from, &to);
            let mut loop_vars = vars.clone();
            if let Some(scalar) = infer_scalar(&from, params, vars) {
                loop_vars.insert(var, scalar);
            }
            let body = narrow_block_with_types(body, facts, params, &mut loop_vars);
            facts.pop_guards(loop_mark);
            facts.restore_flow(pre_flow);
            facts.invalidate_assigned_in(&body);
            facts.invalidate_flow_var(var);
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            }
        }
        Stmt::Loop { body } => {
            let pre_flow = facts.snapshot_flow();
            facts.invalidate_assigned_in(&body);
            let mut loop_vars = vars.clone();
            let body = narrow_block_with_types(body, facts, params, &mut loop_vars);
            facts.restore_flow(pre_flow);
            facts.invalidate_assigned_in(&body);
            Stmt::Loop { body }
        }
        Stmt::Atomic {
            op,
            target,
            value,
            expected,
            scope,
            order,
            result,
        } => {
            let target = narrow_place(target, facts, params, vars);
            let value = narrow_expr(value, facts, params, vars);
            let expected = expected.map(|value| narrow_expr(value, facts, params, vars));
            if let Some(var) = result {
                if let Place::Buffer { param, .. } = &target
                    && let Some(scalar) = buffer_scalar(params, param)
                {
                    vars.insert(var, scalar);
                }
                facts.invalidate_flow_var(var);
            }
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            }
        }
        Stmt::Fault(mut record) => {
            if let Some(detail) = record.detail.take() {
                record.detail = Some(narrow_expr(detail, facts, params, vars));
            }
            Stmt::Fault(record)
        }
        Stmt::Fold(mut fold) => {
            let mut fold_vars = vars.clone();
            fold_vars.insert(fold.domain.index, ScalarType::U32);
            fold.domain.elem = Box::new(narrow_expr(*fold.domain.elem, facts, params, &fold_vars));
            vars.insert(fold.result, fold.ty);
            Stmt::Fold(fold)
        }
        Stmt::Scan(mut scan) => {
            let mut scan_vars = vars.clone();
            scan_vars.insert(scan.domain.index, ScalarType::U32);
            scan.domain.elem = Box::new(narrow_expr(*scan.domain.elem, facts, params, &scan_vars));
            Stmt::Scan(scan)
        }
        Stmt::FragFill { frag, spec, value } => Stmt::FragFill {
            frag,
            spec,
            value: narrow_expr(value, facts, params, vars),
        },
        Stmt::FragLoad {
            frag,
            spec,
            from,
            pitch,
            transpose,
        } => Stmt::FragLoad {
            frag,
            spec,
            from: narrow_place(from, facts, params, vars),
            pitch: narrow_expr(pitch, facts, params, vars),
            transpose,
        },
        Stmt::FragStore {
            frag,
            to,
            pitch,
            epilogue,
        } => Stmt::FragStore {
            frag,
            to: narrow_place(to, facts, params, vars),
            pitch: narrow_expr(pitch, facts, params, vars),
            epilogue: epilogue.map(|ep| narrow_epilogue(ep, facts, params, vars)),
        },
        other => other,
    }
}

/// Narrow constant non-negative `u32`-fitting memory indices in `block` to
/// `ScalarType::U32` for 32-bit-index targets (WGSL) that carry no `i64`
/// scalar type.
pub(super) fn narrow_wgsl_place_indices(block: &mut Block) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                narrow_wgsl_expr_place_indices(value);
            }
            Stmt::Store { target, value, .. } => {
                narrow_wgsl_place(target);
                narrow_wgsl_expr_place_indices(value);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                narrow_wgsl_expr_place_indices(cond);
                narrow_wgsl_place_indices(then_block);
                narrow_wgsl_place_indices(else_block);
            }
            Stmt::For { from, to, body, .. } => {
                narrow_wgsl_expr_place_indices(from);
                narrow_wgsl_expr_place_indices(to);
                narrow_wgsl_place_indices(body);
            }
            Stmt::Loop { body } => narrow_wgsl_place_indices(body),
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                narrow_wgsl_place(target);
                narrow_wgsl_expr_place_indices(value);
                if let Some(expected) = expected {
                    narrow_wgsl_expr_place_indices(expected);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &mut record.detail {
                    narrow_wgsl_expr_place_indices(detail);
                }
            }
            Stmt::Fold(fold) => narrow_wgsl_expr_place_indices(&mut fold.domain.elem),
            Stmt::Scan(scan) => narrow_wgsl_expr_place_indices(&mut scan.domain.elem),
            Stmt::FragFill { value, .. } => narrow_wgsl_expr_place_indices(value),
            Stmt::FragLoad { from, pitch, .. } => {
                narrow_wgsl_place(from);
                narrow_wgsl_expr_place_indices(pitch);
            }
            Stmt::FragStore {
                to,
                pitch,
                epilogue,
                ..
            } => {
                narrow_wgsl_place(to);
                narrow_wgsl_expr_place_indices(pitch);
                if let Some(epilogue) = epilogue {
                    *epilogue = std::mem::replace(epilogue, FragEpilogue::Silu).map_operands(
                        |mut place| {
                            narrow_wgsl_place(&mut place);
                            place
                        },
                        |mut expr| {
                            narrow_wgsl_expr_place_indices(&mut expr);
                            expr
                        },
                    );
                }
            }
            Stmt::Matmul2d {
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                for place in [a, b, c] {
                    narrow_wgsl_place(place);
                }
                for expr in [m, n, k, tile_row, tile_col] {
                    narrow_wgsl_expr_place_indices(expr);
                }
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
        }
    }
}

fn narrow_wgsl_place(place: &mut Place) {
    let index = match place {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => index,
    };
    narrow_wgsl_expr_place_indices(index);
    if let Expr::Const(Constant::Int { ty, value }) = index.as_mut()
        && *ty != ScalarType::U32
        && (0..=i128::from(u32::MAX)).contains(value)
    {
        *ty = ScalarType::U32;
    }
}

fn narrow_wgsl_expr_place_indices(expr: &mut Expr) {
    match expr {
        Expr::Unary(_, value)
        | Expr::Convert { value, .. }
        | Expr::Bitcast { value, .. }
        | Expr::FloatToBits { value, .. }
        | Expr::FloatFromBits { bits: value, .. }
        | Expr::WorkgroupBroadcast { value }
        | Expr::Extract { vector: value, .. } => narrow_wgsl_expr_place_indices(value),
        Expr::Arith(_, a, b)
        | Expr::Compare(_, a, b)
        | Expr::MulHi(a, b)
        | Expr::Dot { a, b, .. }
        | Expr::Word { a, b, .. }
        | Expr::Overflows { a, b, .. } => {
            narrow_wgsl_expr_place_indices(a);
            narrow_wgsl_expr_place_indices(b);
        }
        Expr::Fma(a, b, c) => {
            narrow_wgsl_expr_place_indices(a);
            narrow_wgsl_expr_place_indices(b);
            narrow_wgsl_expr_place_indices(c);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            narrow_wgsl_expr_place_indices(cond);
            narrow_wgsl_expr_place_indices(then);
            narrow_wgsl_expr_place_indices(otherwise);
        }
        Expr::Math { args, .. } | Expr::Decimal { args, .. } => {
            for arg in args {
                narrow_wgsl_expr_place_indices(arg);
            }
        }
        Expr::IntDot { a, b, acc, .. } => {
            narrow_wgsl_expr_place_indices(a);
            narrow_wgsl_expr_place_indices(b);
            narrow_wgsl_expr_place_indices(acc);
        }
        Expr::SubgroupBroadcast { value, lane } => {
            narrow_wgsl_expr_place_indices(value);
            narrow_wgsl_expr_place_indices(lane);
        }
        Expr::SubgroupShuffle { value, src_lane } => {
            narrow_wgsl_expr_place_indices(value);
            narrow_wgsl_expr_place_indices(src_lane);
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => narrow_wgsl_place(from),
        Expr::Pack { lanes } => {
            for lane in lanes {
                narrow_wgsl_expr_place_indices(lane);
            }
        }
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::FieldOf { .. } => {}
    }
}

fn narrow_place(
    place: Place,
    facts: &mut Facts,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
) -> Place {
    match place {
        Place::Buffer { param, index } => Place::Buffer {
            param,
            index: Box::new(narrow_expr(*index, facts, params, vars)),
        },
        Place::Shared { array, index } => Place::Shared {
            array,
            index: Box::new(narrow_expr(*index, facts, params, vars)),
        },
        Place::Private { array, index } => Place::Private {
            array,
            index: Box::new(narrow_expr(*index, facts, params, vars)),
        },
        Place::Scratch { name, index } => Place::Scratch {
            name,
            index: Box::new(narrow_expr(*index, facts, params, vars)),
        },
    }
}

// Only discard a condition whose evaluation cannot itself fault or read memory.
fn total_range_condition(expr: &Expr) -> bool {
    match expr {
        Expr::Const(_) | Expr::Var(_) | Expr::ScalarOf(_) => true,
        Expr::Arith(ArithOp::BitAnd | ArithOp::Or | ArithOp::And, a, b)
        | Expr::Compare(_, a, b) => total_range_condition(a) && total_range_condition(b),
        _ => false,
    }
}

fn narrow_expr(
    expr: Expr,
    facts: &mut Facts,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
) -> Expr {
    match expr {
        Expr::Unary(op, value) => {
            Expr::Unary(op, Box::new(narrow_expr(*value, facts, params, vars)))
        }
        Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), a, b) => {
            let a = narrow_expr(*a, facts, params, vars);
            let b = narrow_expr(*b, facts, params, vars);
            if let Some(orig_ty) =
                infer_scalar(&a, params, vars).or_else(|| infer_scalar(&b, params, vars))
                && fits_u32(&a, facts)
                && fits_u32(&b, facts)
                && facts.proven_nonzero(&b)
            {
                let power = match &b {
                    Expr::Const(Constant::Int { value, .. }) => {
                        u32::try_from(*value).ok().filter(|n| n.is_power_of_two())
                    }
                    _ => None,
                };
                let narrowed = if let Some(divisor) = power {
                    let (op, constant) = if op == ArithOp::Div {
                        (ArithOp::Shr, divisor.trailing_zeros())
                    } else {
                        (ArithOp::BitAnd, divisor - 1)
                    };
                    Expr::Arith(op, Box::new(to_u32(a)), Box::new(Expr::u32(constant)))
                } else {
                    Expr::Arith(op, Box::new(to_u32(a)), Box::new(to_u32(b)))
                };
                // WHY: narrowing operands to `u32` changes the KIR type of `Div`/`Rem`
                // from `orig_ty` (typically `i64`) to `u32`. Restore `orig_ty` with a
                // plain conversion so type-exact consumers like `Expr::Select` keep
                // matching arm types while the division itself still executes in `u32`.
                if orig_ty != ScalarType::U32 {
                    Expr::Convert {
                        value: Box::new(narrowed),
                        to: orig_ty,
                        policy: StorePolicy::Plain,
                        rounding: Rounding::NearestEven,
                    }
                } else {
                    narrowed
                }
            } else if op == ArithOp::Rem
                && infer_scalar(&a, params, vars) == Some(ScalarType::I64)
                && infer_scalar(&b, params, vars) == Some(ScalarType::I64)
                && let Expr::Const(Constant::Int { value, .. }) = &b
                && let Ok(divisor) = i64::try_from(*value)
                && divisor > 0
                && (divisor & (divisor - 1)) == 0
            {
                // Under two's-complement floor remainder, `a % 2^k` equals
                // `a & (2^k - 1)` for every signed `i64` (including negative
                // dividends and `i64::MIN`) when `0 <= k <= 62`. Keep `a` so
                // its evaluation, type identity, and prior faults stay intact.
                Expr::Arith(
                    ArithOp::BitAnd,
                    Box::new(a),
                    Box::new(Expr::Const(Constant::Int {
                        ty: ScalarType::I64,
                        value: i128::from(divisor - 1),
                    })),
                )
            } else if infer_scalar(&a, params, vars) == Some(ScalarType::I64)
                && infer_scalar(&b, params, vars) == Some(ScalarType::I64)
                && facts.range(&a).0.is_some_and(|low| low >= 0)
                && facts.range(&b).0.is_some_and(|low| low >= 1)
            {
                let unsigned = |value| Expr::Convert {
                    value: Box::new(value),
                    to: ScalarType::U64,
                    policy: StorePolicy::Plain,
                    rounding: Rounding::NearestEven,
                };
                Expr::Convert {
                    value: Box::new(Expr::Arith(
                        op,
                        Box::new(unsigned(a)),
                        Box::new(unsigned(b)),
                    )),
                    to: ScalarType::I64,
                    policy: StorePolicy::Plain,
                    rounding: Rounding::NearestEven,
                }
            } else {
                Expr::Arith(op, Box::new(a), Box::new(b))
            }
        }
        Expr::Arith(op, a, b) => Expr::Arith(
            op,
            Box::new(narrow_expr(*a, facts, params, vars)),
            Box::new(narrow_expr(*b, facts, params, vars)),
        ),
        Expr::Compare(op, a, b) => {
            let mut a = narrow_expr(*a, facts, params, vars);
            let mut b = narrow_expr(*b, facts, params, vars);
            let a_ty = infer_scalar(&a, params, vars);
            let b_ty = infer_scalar(&b, params, vars);
            let signed = |ty| matches!(ty, Some(ScalarType::I32 | ScalarType::I64));
            let unsigned = |value| Expr::Convert {
                value: Box::new(value),
                to: ScalarType::U64,
                policy: StorePolicy::Plain,
                rounding: Rounding::NearestEven,
            };
            if a_ty == Some(ScalarType::U64)
                && signed(b_ty)
                && facts.range(&b).0.is_some_and(|lo| lo >= 0)
            {
                b = unsigned(b);
            } else if b_ty == Some(ScalarType::U64)
                && signed(a_ty)
                && facts.range(&a).0.is_some_and(|lo| lo >= 0)
            {
                a = unsigned(a);
            }
            Expr::Compare(op, Box::new(a), Box::new(b))
        }
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(narrow_expr(*a, facts, params, vars)),
            Box::new(narrow_expr(*b, facts, params, vars)),
            Box::new(narrow_expr(*c, facts, params, vars)),
        ),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            let cond = narrow_expr(*cond, facts, params, vars);
            if total_range_condition(&cond) {
                match truth(&cond, facts, &[], &HashMap::new()) {
                    Some(true) => return narrow_expr(*then, facts, params, vars),
                    Some(false) => return narrow_expr(*otherwise, facts, params, vars),
                    None => {}
                }
            }
            Expr::Select {
                cond: Box::new(cond),
                then: Box::new(narrow_expr(*then, facts, params, vars)),
                otherwise: Box::new(narrow_expr(*otherwise, facts, params, vars)),
            }
        }
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => {
            let value = narrow_expr(*value, facts, params, vars);
            let policy = if policy.kind() == StorePolicyKind::Trapping
                && integer_scalar(to)
                && fits_policy(&value, to, policy, facts)
            {
                StorePolicy::Plain
            } else {
                policy
            };
            Expr::Convert {
                value: Box::new(value),
                to,
                policy,
                rounding,
            }
        }
        Expr::Math { func, args } => Expr::Math {
            func,
            args: args
                .into_iter()
                .map(|arg| narrow_expr(arg, facts, params, vars))
                .collect(),
        },
        Expr::IntDot {
            a,
            b,
            acc,
            a_signed,
            b_signed,
        } => Expr::IntDot {
            a: Box::new(narrow_expr(*a, facts, params, vars)),
            b: Box::new(narrow_expr(*b, facts, params, vars)),
            acc: Box::new(narrow_expr(*acc, facts, params, vars)),
            a_signed,
            b_signed,
        },
        Expr::MulHi(a, b) => Expr::MulHi(
            Box::new(narrow_expr(*a, facts, params, vars)),
            Box::new(narrow_expr(*b, facts, params, vars)),
        ),
        Expr::Decimal { op, args } => Expr::Decimal {
            op,
            args: args
                .into_iter()
                .map(|arg| narrow_expr(arg, facts, params, vars))
                .collect(),
        },
        Expr::SubgroupBroadcast { value, lane } => Expr::SubgroupBroadcast {
            value: Box::new(narrow_expr(*value, facts, params, vars)),
            lane: Box::new(narrow_expr(*lane, facts, params, vars)),
        },
        Expr::SubgroupShuffle { value, src_lane } => Expr::SubgroupShuffle {
            value: Box::new(narrow_expr(*value, facts, params, vars)),
            src_lane: Box::new(narrow_expr(*src_lane, facts, params, vars)),
        },
        Expr::WorkgroupBroadcast { value } => Expr::WorkgroupBroadcast {
            value: Box::new(narrow_expr(*value, facts, params, vars)),
        },
        Expr::Load { from, width, align } => Expr::Load {
            from: narrow_place(from, facts, params, vars),
            width,
            align,
        },
        Expr::PackedLoad { from, width, align } => Expr::PackedLoad {
            from: narrow_place(from, facts, params, vars),
            width,
            align,
        },
        Expr::Bitcast { value, to } => Expr::Bitcast {
            value: Box::new(narrow_expr(*value, facts, params, vars)),
            to,
        },
        Expr::FloatFromBits { bits, format } => Expr::FloatFromBits {
            bits: Box::new(narrow_expr(*bits, facts, params, vars)),
            format,
        },
        Expr::FloatToBits { value, format } => Expr::FloatToBits {
            value: Box::new(narrow_expr(*value, facts, params, vars)),
            format,
        },
        other => other,
    }
}

/// Infer the scalar KIR type of `expr` from lexical bindings and parameters.
fn infer_scalar(
    expr: &Expr,
    params: &[Param],
    vars: &HashMap<VarId, ScalarType>,
) -> Option<ScalarType> {
    match expr {
        Expr::Const(Constant::Int { ty, .. } | Constant::Float { ty, .. }) => Some(*ty),
        Expr::Const(Constant::Bool(_)) | Expr::Compare(..) | Expr::Overflows { .. } => {
            Some(ScalarType::Bool)
        }
        Expr::Var(var) => vars.get(var).copied(),
        Expr::ScalarOf(name) => params.iter().find_map(|param| match param {
            Param::Scalar {
                name: found,
                ty: radix_kir::types::Type::Scalar(ty),
            } if found == name => Some(*ty),
            _ => None,
        }),
        Expr::FieldOf { param, field } => params.iter().find_map(|p| match p {
            Param::Scalar {
                name,
                ty: radix_kir::types::Type::Record(record),
            } if name == param => record.fields.iter().find_map(|f| {
                if f.name == *field
                    && let radix_kir::types::Type::Scalar(ty) = f.ty
                {
                    Some(ty)
                } else {
                    None
                }
            }),
            _ => None,
        }),
        Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::PackedLoad { .. }
        | Expr::FloatToBits { .. } => Some(ScalarType::U32),
        Expr::Extract { vector, .. }
            if matches!(vector.as_ref(), Expr::RangeOf(_) | Expr::SlabOriginOf(_)) =>
        {
            Some(ScalarType::U32)
        }
        Expr::Unary(_, value) => infer_scalar(value, params, vars),
        Expr::Arith(ArithOp::And | ArithOp::Or, _, _) => Some(ScalarType::Bool),
        Expr::Arith(_, a, _) | Expr::MulHi(a, _) => infer_scalar(a, params, vars),
        Expr::Select {
            then, otherwise, ..
        } => infer_scalar(then, params, vars).or_else(|| infer_scalar(otherwise, params, vars)),
        Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => Some(*to),
        Expr::Word { carrier, .. } => Some(*carrier),
        Expr::IntDot { .. } => Some(ScalarType::I32),
        Expr::FloatFromBits { .. } => Some(ScalarType::F32),
        Expr::Load {
            from: Place::Buffer { param, .. },
            width,
            ..
        } if width.lanes() == 1 => buffer_scalar(params, param),
        Expr::SubgroupBroadcast { value, .. } | Expr::SubgroupShuffle { value, .. } => {
            infer_scalar(value, params, vars)
        }
        Expr::WorkgroupBroadcast { value } => infer_scalar(value, params, vars),
        Expr::Decimal {
            op: radix_kir::ir::DecimalOp::Mantissa(to),
            ..
        } => Some(*to),
        _ => None,
    }
}

fn fits_u32(expr: &Expr, facts: &mut Facts) -> bool {
    matches!(facts.range(expr), (Some(low), Some(high)) if low >= 0 && high <= i128::from(u32::MAX))
}

/// The scalar element type of a buffer parameter.
fn buffer_scalar(params: &[Param], name: &str) -> Option<ScalarType> {
    params.iter().find_map(|param| match param {
        Param::Buffer {
            name: found,
            elem: radix_kir::types::ElemType::Value(radix_kir::types::Type::Scalar(ty)),
            ..
        } if found == name => Some(*ty),
        _ => None,
    })
}

/// Whether an integer expression is proven inside a scalar type's range.
fn fits_scalar(expr: &Expr, ty: ScalarType, facts: &mut Facts) -> bool {
    fits_policy(expr, ty, StorePolicy::Plain, facts)
}

/// Whether an integer expression is proven inside a scalar type's range
/// intersected with any `StorePolicy::Ranged` bounds.
fn fits_policy(expr: &Expr, ty: ScalarType, policy: StorePolicy, facts: &mut Facts) -> bool {
    let Some((width_low, width_high)) = radix_kir::semantics::integer_range(ty) else {
        return false;
    };
    let (low, high) = match policy.bounds() {
        Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
        None => (width_low, width_high),
    };
    low <= high && matches!(facts.range(expr), (Some(a), Some(b)) if a >= low && b <= high)
}

fn to_u32(expr: Expr) -> Expr {
    Expr::Convert {
        value: Box::new(expr),
        to: ScalarType::U32,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    }
}

/// Every variable read by a surviving statement.
fn read_vars(block: &Block) -> HashSet<VarId> {
    let mut reads = HashSet::new();
    collect_reads(block, &mut reads);
    reads
}

fn collect_reads(block: &Block, reads: &mut HashSet<VarId>) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => read_expr(value, reads),
            Stmt::Var { .. } => {}
            Stmt::Store { target, value, .. } => {
                read_expr(target.index(), reads);
                read_expr(value, reads);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                read_expr(cond, reads);
                collect_reads(then_block, reads);
                collect_reads(else_block, reads);
            }
            Stmt::For { from, to, body, .. } => {
                read_expr(from, reads);
                read_expr(to, reads);
                collect_reads(body, reads);
            }
            Stmt::Loop { body } => collect_reads(body, reads),
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                read_expr(target.index(), reads);
                read_expr(value, reads);
                if let Some(expected) = expected {
                    read_expr(expected, reads);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    read_expr(detail, reads);
                }
            }
            Stmt::Fold(fold) => read_expr(&fold.domain.elem, reads),
            Stmt::Scan(scan) => {
                read_expr(&scan.domain.elem, reads);
                read_expr(scan.output.index(), reads);
            }
            Stmt::FragFill { value, .. } => read_expr(value, reads),
            Stmt::FragLoad { from, pitch, .. } => {
                read_expr(from.index(), reads);
                read_expr(pitch, reads);
            }
            Stmt::FragStore {
                to,
                pitch,
                epilogue,
                ..
            } => {
                read_expr(to.index(), reads);
                read_expr(pitch, reads);
                if let Some(epilogue) = epilogue {
                    for place in epilogue.places() {
                        read_expr(place.index(), reads);
                    }
                    for expr in epilogue.exprs() {
                        read_expr(expr, reads);
                    }
                }
            }
            _ => {}
        }
    }
}

fn read_expr(expr: &Expr, reads: &mut HashSet<VarId>) {
    if let Expr::Var(var) = expr {
        reads.insert(*var);
    }
    for child in expr.children() {
        read_expr(child, reads);
    }
}

/// Drop a definition no statement reads. Repeat while the removed values stop
/// naming other definitions.
fn drop_dead(block: Block, reads: &HashSet<VarId>) -> (Block, bool) {
    let mut changed = false;
    let mut out = Vec::with_capacity(block.len());
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                if reads.contains(&var) {
                    out.push(Stmt::Let { var, value });
                } else {
                    changed = true;
                }
            }
            Stmt::Assign { var, value } => {
                if reads.contains(&var) {
                    out.push(Stmt::Assign { var, value });
                } else {
                    changed = true;
                }
            }
            Stmt::Var { var, ty } => {
                if reads.contains(&var) {
                    out.push(Stmt::Var { var, ty });
                } else {
                    changed = true;
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let (then_block, then_changed) = drop_dead(then_block, reads);
                let (else_block, else_changed) = drop_dead(else_block, reads);
                changed |= then_changed || else_changed;
                if !(then_block.is_empty() && else_block.is_empty()) {
                    out.push(Stmt::If {
                        cond,
                        then_block,
                        else_block,
                    });
                } else {
                    changed = true;
                }
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => {
                let (body, body_changed) = drop_dead(body, reads);
                changed |= body_changed;
                out.push(Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body,
                });
            }
            Stmt::Loop { body } => {
                let (body, body_changed) = drop_dead(body, reads);
                changed |= body_changed;
                out.push(Stmt::Loop { body });
            }
            other => out.push(other),
        }
    }
    (out, changed)
}

/// Promote single-assignment MIR temporaries (`Stmt::Var` + one `Stmt::Assign`)
/// to `Stmt::Let` when every read of the temporary follows that assignment in
/// the same block, so KIR's wide-carrier check sees them as intermediate `Let`
/// bindings rather than mutable `i64` variable landings.
pub(super) fn promote_single_assign_temps(
    mut body: Block,
    temp_results: &HashMap<VarId, VarId>,
) -> Block {
    if temp_results.is_empty() {
        return body;
    }
    let mut def_counts = HashMap::new();
    let mut values = HashMap::new();
    let mut declared = HashMap::new();
    collect_definitions(&body, &mut def_counts, &mut values, &mut declared);
    let candidates: HashSet<VarId> = temp_results
        .keys()
        .copied()
        .filter(|var| def_counts.get(var) == Some(&1) && declared.contains_key(var))
        .collect();
    if candidates.is_empty() {
        return body;
    }
    let mut total_reads = HashMap::new();
    collect_read_counts(&body, &mut total_reads);
    let mut promoted = HashSet::new();
    promote_in_block(&mut body, &candidates, &total_reads, &mut promoted);
    if !promoted.is_empty() {
        strip_promoted_vars(&mut body, &promoted);
    }
    body
}

fn collect_read_counts(block: &[Stmt], counts: &mut HashMap<VarId, usize>) {
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                count_expr_reads(value, counts);
            }
            Stmt::Store { target, value, .. } => {
                count_expr_reads(target.index(), counts);
                count_expr_reads(value, counts);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                count_expr_reads(cond, counts);
                collect_read_counts(then_block, counts);
                collect_read_counts(else_block, counts);
            }
            Stmt::For { from, to, body, .. } => {
                count_expr_reads(from, counts);
                count_expr_reads(to, counts);
                collect_read_counts(body, counts);
            }
            Stmt::Loop { body } => collect_read_counts(body, counts),
            Stmt::Atomic {
                target,
                value,
                expected,
                ..
            } => {
                count_expr_reads(target.index(), counts);
                count_expr_reads(value, counts);
                if let Some(expected) = expected {
                    count_expr_reads(expected, counts);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    count_expr_reads(detail, counts);
                }
            }
            Stmt::Fold(fold) => count_expr_reads(&fold.domain.elem, counts),
            Stmt::Scan(scan) => {
                count_expr_reads(&scan.domain.elem, counts);
                count_expr_reads(scan.output.index(), counts);
            }
            Stmt::FragFill { value, .. } => count_expr_reads(value, counts),
            Stmt::FragLoad { from, pitch, .. } => {
                count_expr_reads(from.index(), counts);
                count_expr_reads(pitch, counts);
            }
            Stmt::FragStore {
                to,
                pitch,
                epilogue,
                ..
            } => {
                count_expr_reads(to.index(), counts);
                count_expr_reads(pitch, counts);
                if let Some(epilogue) = epilogue {
                    for place in epilogue.places() {
                        count_expr_reads(place.index(), counts);
                    }
                    for expr in epilogue.exprs() {
                        count_expr_reads(expr, counts);
                    }
                }
            }
            Stmt::Matmul2d {
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
                ..
            } => {
                for expr in [a.index(), b.index(), c.index(), m, n, k, tile_row, tile_col] {
                    count_expr_reads(expr, counts);
                }
            }
            Stmt::Var { .. }
            | Stmt::Break
            | Stmt::Return
            | Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::TileMma { .. } => {}
        }
    }
}

fn count_expr_reads(expr: &Expr, counts: &mut HashMap<VarId, usize>) {
    if let Expr::Var(var) = expr {
        *counts.entry(*var).or_default() += 1;
    }
    for child in expr.children() {
        count_expr_reads(child, counts);
    }
}

fn promote_in_block(
    block: &mut Block,
    candidates: &HashSet<VarId>,
    total_reads: &HashMap<VarId, usize>,
    promoted: &mut HashSet<VarId>,
) {
    for idx in 0..block.len() {
        let should_promote = match &block[idx] {
            Stmt::Assign { var, .. } if candidates.contains(var) => {
                let mut after_reads = HashMap::new();
                collect_read_counts(&block[idx + 1..], &mut after_reads);
                after_reads.get(var).copied().unwrap_or(0)
                    == total_reads.get(var).copied().unwrap_or(0)
            }
            _ => false,
        };
        if should_promote {
            if let Stmt::Assign { var, value } = std::mem::replace(&mut block[idx], Stmt::Break) {
                promoted.insert(var);
                block[idx] = Stmt::Let { var, value };
            }
            continue;
        }
        match &mut block[idx] {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                promote_in_block(then_block, candidates, total_reads, promoted);
                promote_in_block(else_block, candidates, total_reads, promoted);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                promote_in_block(body, candidates, total_reads, promoted);
            }
            _ => {}
        }
    }
}

fn strip_promoted_vars(block: &mut Block, promoted: &HashSet<VarId>) {
    block.retain(|stmt| !matches!(stmt, Stmt::Var { var, .. } if promoted.contains(var)));
    for stmt in block {
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                strip_promoted_vars(then_block, promoted);
                strip_promoted_vars(else_block, promoted);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                strip_promoted_vars(body, promoted);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "simplify_test.rs"]
mod tests;

#[cfg(test)]
#[path = "simplify_bitwise_test.rs"]
mod bitwise_tests;

#[cfg(test)]
#[path = "simplify_division_test.rs"]
mod division_tests;

#[cfg(test)]
#[path = "simplify_coords_test.rs"]
mod coords_tests;

#[path = "simplify_if_convert.rs"]
mod if_convert;

#[cfg(test)]
#[path = "simplify_if_convert_test.rs"]
mod if_convert_tests;
