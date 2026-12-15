//! Resumable statement and structured-control continuations (`StoreFrame`,
//! `BindingFrame`, `StmtFrame`, `BlockFrame`, `BlockActive`) for the
//! cooperative scheduler.
//!
//! Driven with no suspension these frames perform the same effects in the same
//! order, with the same flows, ticks, faults, and errors as lockstep execution
//! (`Group::block` and `Lane::stmt`).

use super::expr_frame::{ExprFrame, ExprWait};
use super::lane::{Lane, bool_of, int_of, mismatch};
use super::unsupported::not_yet;
use super::{FaultKind, Flow, OracleError, Stop};
use crate::memory::Value;
use radix_kir::fold::Fold;
use radix_kir::ir::{AtomicOp, Expr, Place, Stmt, StorePolicy, VarId};
use radix_kir::types::{AccessWidth, Type};
use std::collections::BTreeSet;

/// A store's evaluated index must survive while its value is evaluated. Keeping
/// these phases separate also ensures that a write cannot precede either operand.
pub(super) enum StoreFrame<'a> {
    Index {
        target: &'a Place,
        value: &'a Expr,
        width: AccessWidth,
        policy: StorePolicy,
    },
    Value {
        target: &'a Place,
        value: &'a Expr,
        width: AccessWidth,
        policy: StorePolicy,
        index: i128,
    },
    Write {
        target: &'a Place,
        width: AccessWidth,
        policy: StorePolicy,
        index: i128,
        value: Value,
    },
}

impl StoreFrame<'_> {
    pub(super) fn step(self, lane: &mut Lane<'_>) -> Result<Option<Self>, Stop> {
        Ok(match self {
            Self::Index {
                target,
                value,
                width,
                policy,
            } => {
                let index = int_of(&lane.eval(target.index())?, "a store index")?;
                Some(Self::Value {
                    target,
                    value,
                    width,
                    policy,
                    index,
                })
            }
            Self::Value {
                target,
                value,
                width,
                policy,
                index,
            } => {
                let value = lane.eval(value)?;
                Some(Self::Write {
                    target,
                    width,
                    policy,
                    index,
                    value,
                })
            }
            Self::Write {
                target,
                width,
                policy,
                index,
                value,
            } => {
                lane.store_value(target, index, value, width, policy)?;
                None
            }
        })
    }
}

/// Separate operand evaluation from the binding update so the evaluated value
/// can be retained across a future scheduler suspension.
pub(super) enum BindingFrame<'a> {
    Eval {
        var: VarId,
        value: &'a Expr,
        assign: bool,
    },
    Write {
        var: VarId,
        value: Value,
        assign: bool,
    },
}

impl BindingFrame<'_> {
    pub(super) fn step(self, lane: &mut Lane<'_>) -> Result<Option<Self>, Stop> {
        match self {
            Self::Eval { var, value, assign } => Ok(Some(Self::Write {
                var,
                value: lane.eval(value)?,
                assign,
            })),
            Self::Write { var, value, assign } => {
                if assign {
                    lane.assign_value(var, value)?;
                } else {
                    lane.vars.insert(var, value);
                }
                Ok(None)
            }
        }
    }
}

/// What a resumable statement or block produced: a node the scheduler must
/// resolve (with [`StmtFrame::deliver`] or [`BlockFrame::deliver`]), or the
/// completed flow (`Next` when the block fell off its end, or the break or
/// return that left it).
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
pub(super) enum FrameProgress<'a> {
    /// An expression node the scheduler must resolve, wherever it sits in
    /// the frame: a leaf statement, a branch condition, a loop bound.
    Wait(ExprWait<'a>),
    /// A test-controlled store phase pause, distinct from expression delivery.
    #[cfg(test)]
    Pause,
    /// The frame completed with this flow.
    Done(Flow),
}

/// One-shot instrumentation points between the phases of a store.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StorePause {
    #[cfg(test)]
    Value,
    #[cfg(test)]
    Write,
}

/// Outcome of advancing one phase of a resumable store statement.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
enum StoreStep<'a> {
    Continue,
    #[cfg(test)]
    Pause,
    Progress(FrameProgress<'a>),
}

/// Target description carried across a resumable store's phases.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
#[derive(Clone, Copy)]
pub(super) struct StoreTarget<'a> {
    target: &'a Place,
    width: AccessWidth,
    policy: StorePolicy,
}

/// A resumable statement continuation.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
pub(super) enum StmtFrame<'a> {
    /// The statement's one-time tick, then its work.
    Enter { stmt: &'a Stmt },
    /// A `Let` or `Assign` mid-evaluation; the value binds when it completes.
    Binding {
        var: VarId,
        assign: bool,
        expr: ExprFrame<'a>,
    },
    /// The binding's write phase, through the existing frame.
    BindingWrite(BindingFrame<'a>),
    /// A store's index mid-evaluation; the value evaluates only once the
    /// index is kept, so nothing the value's evaluation does can move it.
    StoreIndex {
        dest: StoreTarget<'a>,
        value: &'a Expr,
        index: ExprFrame<'a>,
    },
    /// A store's value mid-evaluation, its index already kept.
    StoreValue {
        dest: StoreTarget<'a>,
        index: i128,
        value: ExprFrame<'a>,
    },
    /// The store's write phase, through the existing frame.
    StoreWrite(StoreFrame<'a>),
    /// An atomic's index mid-evaluation; the operands evaluate only once the
    /// index is kept, so nothing they do can move it.
    AtomicIndex {
        op: AtomicOp,
        target: &'a Place,
        value: &'a Expr,
        expected: Option<&'a Expr>,
        result: Option<VarId>,
        index: ExprFrame<'a>,
    },
    /// The atomic's value mid-evaluation, its index already kept.
    AtomicValue {
        op: AtomicOp,
        target: &'a Place,
        expected: Option<&'a Expr>,
        result: Option<VarId>,
        index: i128,
        value: ExprFrame<'a>,
    },
    /// The atomic's expected value mid-evaluation, index and value kept.
    AtomicExpected {
        op: AtomicOp,
        target: &'a Place,
        result: Option<VarId>,
        index: i128,
        value: Value,
        expected: ExprFrame<'a>,
    },
    /// The atomic's read-modify-write phase, its operands kept.
    AtomicWrite {
        op: AtomicOp,
        target: &'a Place,
        result: Option<VarId>,
        index: i128,
        value: Value,
        expected: Option<Value>,
    },
    /// A fault record's detail mid-evaluation; the fault raises when it
    /// completes, with the evaluated detail beside the code.
    FaultDetail { code: u32, detail: ExprFrame<'a> },
    /// Fold elements collected so far and the current resumable element.
    Fold {
        fold: &'a Fold,
        count: u64,
        index: u64,
        elements: Vec<Value>,
        expr: Option<ExprFrame<'a>>,
    },
    /// The statement completed. A continuation is never resumed after its
    /// statement completes; the variant only keeps the machine total.
    Done,
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
impl<'a> StmtFrame<'a> {
    /// Arm a statement's continuation. Its one-time tick is charged on the
    /// first [`Self::resume`], before any effect.
    pub(super) fn new(stmt: &'a Stmt) -> Self {
        Self::Enter { stmt }
    }

    /// Run pending work until the statement completes
    /// ([`FrameProgress::Done`]), a fault or error surfaces, or an expression
    /// node needs the scheduler ([`FrameProgress::Wait`]; the scheduler
    /// resolves the [`ExprWait`] with [`Self::deliver`] and calls again).
    ///
    /// # Errors
    ///
    /// The same [`Stop`] [`Lane::stmt`] returns for the statement.
    pub(super) fn resume(&mut self, lane: &mut Lane<'_>) -> Result<FrameProgress<'a>, Stop> {
        self.resume_with_pause(lane, &mut None)
            .and_then(|progress| progress.ok_or_else(|| mismatch("unarmed statement cannot pause")))
    }

    // A hook is consumed only after the corresponding continuation is installed.
    pub(super) fn resume_with_pause(
        &mut self,
        lane: &mut Lane<'_>,
        pause: &mut Option<StorePause>,
    ) -> Result<Option<FrameProgress<'a>>, Stop> {
        loop {
            match std::mem::replace(self, Self::Done) {
                Self::Done => {
                    return Err(mismatch(
                        "a completed statement continuation is never resumed",
                    ));
                }
                Self::Enter { stmt } => {
                    if let Some(done) = self.enter_stmt(stmt, lane)? {
                        return Ok(Some(done));
                    }
                }
                Self::Fold {
                    fold,
                    count,
                    index,
                    elements,
                    expr,
                } => {
                    if let Some(progress) =
                        self.resume_fold(fold, count, index, elements, expr, lane)?
                    {
                        return Ok(Some(progress));
                    }
                }
                Self::Binding {
                    var,
                    assign,
                    mut expr,
                } => {
                    if let Some(wait) = expr.resume(lane)? {
                        *self = Self::Binding { var, assign, expr };
                        return Ok(Some(FrameProgress::Wait(wait)));
                    }
                    let value = completed_expr_result(&expr)?;
                    *self = Self::BindingWrite(BindingFrame::Write { var, value, assign });
                }
                Self::BindingWrite(frame) => {
                    frame.step(lane)?;
                    return Ok(Some(FrameProgress::Done(Flow::Next)));
                }
                Self::StoreIndex { dest, value, index } => {
                    match self.resume_store_index(dest, value, index, lane, pause)? {
                        StoreStep::Continue => {}
                        #[cfg(test)]
                        StoreStep::Pause => return Ok(None),
                        StoreStep::Progress(progress) => return Ok(Some(progress)),
                    }
                }
                Self::StoreValue { dest, index, value } => {
                    match self.resume_store_value(dest, index, value, lane, pause)? {
                        StoreStep::Continue => {}
                        #[cfg(test)]
                        StoreStep::Pause => return Ok(None),
                        StoreStep::Progress(progress) => return Ok(Some(progress)),
                    }
                }
                Self::StoreWrite(frame) => {
                    frame.step(lane)?;
                    return Ok(Some(FrameProgress::Done(Flow::Next)));
                }
                Self::AtomicIndex {
                    op,
                    target,
                    value,
                    expected,
                    result,
                    mut index,
                } => {
                    if let Some(wait) = index.resume(lane)? {
                        *self = Self::AtomicIndex {
                            op,
                            target,
                            value,
                            expected,
                            result,
                            index,
                        };
                        return Ok(Some(FrameProgress::Wait(wait)));
                    }
                    let index = int_of(&completed_expr_result(&index)?, "an atomic index")?;
                    *self = Self::AtomicValue {
                        op,
                        target,
                        expected,
                        result,
                        index,
                        value: ExprFrame::new(value),
                    };
                }
                Self::AtomicValue {
                    op,
                    target,
                    expected,
                    result,
                    index,
                    mut value,
                } => {
                    if let Some(wait) = value.resume(lane)? {
                        *self = Self::AtomicValue {
                            op,
                            target,
                            expected,
                            result,
                            index,
                            value,
                        };
                        return Ok(Some(FrameProgress::Wait(wait)));
                    }
                    let value = completed_expr_result(&value)?;
                    match expected {
                        Some(expected) => {
                            *self = Self::AtomicExpected {
                                op,
                                target,
                                result,
                                index,
                                value,
                                expected: ExprFrame::new(expected),
                            }
                        }
                        None => {
                            *self = Self::AtomicWrite {
                                op,
                                target,
                                result,
                                index,
                                value,
                                expected: None,
                            }
                        }
                    }
                }
                Self::AtomicExpected {
                    op,
                    target,
                    result,
                    index,
                    value,
                    mut expected,
                } => {
                    if let Some(wait) = expected.resume(lane)? {
                        *self = Self::AtomicExpected {
                            op,
                            target,
                            result,
                            index,
                            value,
                            expected,
                        };
                        return Ok(Some(FrameProgress::Wait(wait)));
                    }
                    *self = Self::AtomicWrite {
                        op,
                        target,
                        result,
                        index,
                        value,
                        expected: Some(completed_expr_result(&expected)?),
                    };
                }
                Self::AtomicWrite {
                    op,
                    target,
                    result,
                    index,
                    value,
                    expected,
                } => {
                    let old = lane.atomic_rmw(op, target, index, value, expected)?;
                    if let Some(var) = result {
                        lane.vars.insert(var, old);
                    }
                    return Ok(Some(FrameProgress::Done(Flow::Next)));
                }
                Self::FaultDetail { code, mut detail } => {
                    if let Some(wait) = detail.resume(lane)? {
                        *self = Self::FaultDetail { code, detail };
                        return Ok(Some(FrameProgress::Wait(wait)));
                    }
                    let value = completed_expr_result(&detail)?;
                    return Err(Stop::Fault(FaultKind::Explicit {
                        code,
                        detail: Some(value),
                    }));
                }
            }
        }
    }

    fn enter_stmt(
        &mut self,
        stmt: &'a Stmt,
        lane: &mut Lane<'_>,
    ) -> Result<Option<FrameProgress<'a>>, Stop> {
        lane.tick()?;
        match stmt {
            Stmt::Let { var, value } => {
                *self = Self::Binding {
                    var: *var,
                    assign: false,
                    expr: ExprFrame::new(value),
                };
            }
            Stmt::Assign { var, value } => {
                *self = Self::Binding {
                    var: *var,
                    assign: true,
                    expr: ExprFrame::new(value),
                };
            }
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => {
                *self = Self::StoreIndex {
                    dest: StoreTarget {
                        target,
                        width: *width,
                        policy: *policy,
                    },
                    value,
                    index: ExprFrame::new(target.index()),
                };
            }
            Stmt::Fault(record) => match &record.detail {
                Some(detail) => {
                    *self = Self::FaultDetail {
                        code: record.code,
                        detail: ExprFrame::new(detail),
                    };
                }
                None => {
                    return Err(Stop::Fault(FaultKind::Explicit {
                        code: record.code,
                        detail: None,
                    }));
                }
            },
            Stmt::Var { var, ty } => {
                if !matches!(ty, Type::Scalar(_) | Type::Decimal128) {
                    return Err(Stop::Error(not_yet("non-scalar local variables")));
                }
                lane.vars.remove(var);
                lane.var_types.insert(*var, ty.clone());
                return Ok(Some(FrameProgress::Done(Flow::Next)));
            }
            Stmt::Break => return Ok(Some(FrameProgress::Done(Flow::Break))),
            Stmt::Return => return Ok(Some(FrameProgress::Done(Flow::Return))),
            Stmt::Fold(fold) => {
                *self = Self::Fold {
                    fold,
                    count: lane.size(&fold.domain.count)?,
                    index: 0,
                    elements: Vec::new(),
                    expr: None,
                };
            }
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                result,
                ..
            } => {
                *self = Self::AtomicIndex {
                    op: *op,
                    target,
                    value,
                    expected: expected.as_ref(),
                    result: *result,
                    index: ExprFrame::new(target.index()),
                };
            }
            Stmt::If { .. } | Stmt::For { .. } | Stmt::Loop { .. } => {
                return Err(mismatch(
                    "structured control must execute at workgroup scope",
                ));
            }
            Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. } => {
                return Err(Stop::Error(OracleError::Unsupported {
                    constructs: vec!["a construct refused up front".into()],
                }));
            }
        }
        Ok(None)
    }

    fn resume_fold(
        &mut self,
        fold: &'a Fold,
        count: u64,
        mut index: u64,
        mut elements: Vec<Value>,
        mut expr: Option<ExprFrame<'a>>,
        lane: &mut Lane<'_>,
    ) -> Result<Option<FrameProgress<'a>>, Stop> {
        if let Some(mut current) = expr.take() {
            if let Some(wait) = current.resume(lane)? {
                *self = Self::Fold {
                    fold,
                    count,
                    index,
                    elements,
                    expr: Some(current),
                };
                return Ok(Some(FrameProgress::Wait(wait)));
            }
            elements.push(completed_expr_result(&current)?);
            index += 1;
        }
        if index == count {
            lane.finish_fold(fold, &elements)?;
            return Ok(Some(FrameProgress::Done(Flow::Next)));
        }
        lane.tick()?;
        lane.vars
            .insert(fold.domain.index, Value::Int(i128::from(index)));
        *self = Self::Fold {
            fold,
            count,
            index,
            elements,
            expr: Some(ExprFrame::new(&fold.domain.elem)),
        };
        Ok(None)
    }

    fn resume_store_index(
        &mut self,
        dest: StoreTarget<'a>,
        value: &'a Expr,
        mut index: ExprFrame<'a>,
        lane: &mut Lane<'_>,
        pause: &mut Option<StorePause>,
    ) -> Result<StoreStep<'a>, Stop> {
        if let Some(wait) = index.resume(lane)? {
            *self = Self::StoreIndex { dest, value, index };
            return Ok(StoreStep::Progress(FrameProgress::Wait(wait)));
        }
        let at = completed_expr_result(&index)?;
        let at = int_of(&at, "a store index")?;
        *self = Self::StoreValue {
            dest,
            index: at,
            value: ExprFrame::new(value),
        };
        #[cfg(test)]
        if *pause == Some(StorePause::Value) {
            *pause = None;
            return Ok(StoreStep::Pause);
        }
        #[cfg(not(test))]
        if pause.is_some() {
            return Err(mismatch("test pause is disabled"));
        }
        Ok(StoreStep::Continue)
    }

    fn resume_store_value(
        &mut self,
        dest: StoreTarget<'a>,
        index: i128,
        mut value: ExprFrame<'a>,
        lane: &mut Lane<'_>,
        pause: &mut Option<StorePause>,
    ) -> Result<StoreStep<'a>, Stop> {
        if let Some(wait) = value.resume(lane)? {
            *self = Self::StoreValue { dest, index, value };
            return Ok(StoreStep::Progress(FrameProgress::Wait(wait)));
        }
        let written = completed_expr_result(&value)?;
        *self = Self::StoreWrite(StoreFrame::Write {
            target: dest.target,
            width: dest.width,
            policy: dest.policy,
            index,
            value: written,
        });
        #[cfg(test)]
        if *pause == Some(StorePause::Write) {
            *pause = None;
            return Ok(StoreStep::Pause);
        }
        #[cfg(not(test))]
        if pause.is_some() {
            return Err(mismatch("test pause is disabled"));
        }
        Ok(StoreStep::Continue)
    }

    /// Supply a suspended node's result; the next [`Self::resume`] goes on.
    ///
    /// # Errors
    ///
    /// A state that cannot receive a delivery: the scheduler delivers only
    /// after a [`FrameProgress::Wait`].
    pub(super) fn deliver(&mut self, value: Value) -> Result<(), Stop> {
        match self {
            Self::Binding { expr, .. }
            | Self::StoreIndex { index: expr, .. }
            | Self::StoreValue { value: expr, .. }
            | Self::FaultDetail { detail: expr, .. }
            | Self::AtomicIndex { index: expr, .. }
            | Self::AtomicValue { value: expr, .. }
            | Self::AtomicExpected { expected: expr, .. }
            | Self::Fold {
                expr: Some(expr), ..
            } => {
                expr.deliver(value);
                Ok(())
            }
            Self::Fold { expr: None, .. }
            | Self::Enter { .. }
            | Self::BindingWrite(_)
            | Self::StoreWrite(_)
            | Self::AtomicWrite { .. }
            | Self::Done => Err(mismatch(
                "a statement continuation that is not waiting cannot receive a delivery",
            )),
        }
    }
}

/// What driving one armed structured-control continuation produced.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
enum StepOutcome<'a> {
    /// The continuation stays armed and needs no scheduler input: drive it
    /// on (a branch whose condition completed, a loop bound, a fresh
    /// iteration).
    Kept(BlockActive<'a>),
    /// The continuation needs the scheduler to resolve the node first.
    Wait(BlockActive<'a>, ExprWait<'a>),
    /// A store phase is parked with its continuation intact.
    #[cfg(test)]
    Pause(BlockActive<'a>),
    /// The block goes on to its next statement (a leaf statement's `Next`,
    /// a branch whose chosen block fell through, a loop whose bounds or a
    /// break ended it).
    Advance,
    /// The block's own flow: a break or return that leaves it.
    Flow(Flow),
}

// A key identifies a loop iteration and every enclosing loop iteration.
// The scheduler can run one lane ahead without charging the same workgroup
// iteration again when another lane reaches it.
pub(super) type LoopTicks = BTreeSet<Vec<(usize, u64)>>;

fn loop_tick(
    lane: &mut Lane<'_>,
    path: &[(usize, u64)],
    site: usize,
    iteration: u64,
    ticks: &mut Option<&mut LoopTicks>,
) -> Result<Vec<(usize, u64)>, Stop> {
    let mut key = path.to_vec();
    key.push((site, iteration));
    if ticks.as_mut().is_none_or(|seen| seen.insert(key.clone())) {
        lane.tick()?;
    }
    Ok(key)
}

/// The test route's resumable block: the scopes it is inside and where each
/// stands.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
pub(super) struct BlockFrame<'a> {
    scopes: Vec<BlockScope<'a>>,
    path: Vec<(usize, u64)>,
}

/// One nested block a [`BlockFrame`] is executing.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
struct BlockScope<'a> {
    stmts: &'a [Stmt],
    pc: usize,
    /// The statement or structured construct the scope is suspended inside.
    active: Option<BlockActive<'a>>,
}

/// Static shape of a counted loop carried across its resumable phases.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
#[derive(Clone, Copy)]
struct ForLoopSpec<'a> {
    var: VarId,
    step: u64,
    body: &'a [Stmt],
    site: usize,
}

/// Runtime context passed through block-continuation resumption.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
struct ResumeCtx<'l, 'm, 'p, 't, 'u> {
    lane: &'l mut Lane<'m>,
    path: &'p [(usize, u64)],
    ticks: &'t mut Option<&'u mut LoopTicks>,
    pause: &'t mut Option<StorePause>,
}

/// Iteration state of a counted `for` loop.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
struct ForIteration<'a> {
    spec: ForLoopSpec<'a>,
    at: i128,
    end: i128,
    body_frame: Option<Box<BlockFrame<'a>>>,
    iteration: u64,
}

/// Iteration state of an uncounted `loop`.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
struct LoopCycle<'a> {
    body: &'a [Stmt],
    frame: Box<BlockFrame<'a>>,
    site: usize,
    iteration: u64,
}

/// What a block scope is suspended inside.
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
enum BlockActive<'a> {
    /// A leaf statement's continuation.
    Stmt(StmtFrame<'a>),
    /// A branch condition mid-evaluation; the chosen block follows.
    Branch {
        cond: ExprFrame<'a>,
        then_block: &'a [Stmt],
        else_block: &'a [Stmt],
    },
    /// The block a completed branch condition chose.
    Chosen(Box<BlockFrame<'a>>),
    /// A counted loop's `from` bound mid-evaluation.
    RangeFrom {
        spec: ForLoopSpec<'a>,
        to: &'a Expr,
        from: ExprFrame<'a>,
    },
    /// A counted loop's `to` bound mid-evaluation, `from` already kept.
    RangeTo {
        spec: ForLoopSpec<'a>,
        start: Value,
        to: ExprFrame<'a>,
    },
    /// A counted loop's iterations: the bounds kept across them, the current
    /// index, and the body frame of the iteration in progress (armed fresh
    /// per iteration, as the production loop runs its block fresh).
    Iterations(ForIteration<'a>),
    /// An uncounted loop's iteration in progress, armed with one tick per
    /// iteration. A break ends the loop; a return leaves it.
    Cycles(LoopCycle<'a>),
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
impl<'a> BlockActive<'a> {
    /// Drive the continuation until its block moves on, it needs the
    /// scheduler, or a break or return leaves it.
    fn resume(self, ctx: &mut ResumeCtx<'_, '_, '_, '_, '_>) -> Result<StepOutcome<'a>, Stop> {
        match self {
            Self::Stmt(stmt) => resume_stmt_active(stmt, ctx.lane, ctx.pause),
            Self::Branch {
                cond,
                then_block,
                else_block,
            } => resume_branch_active(cond, then_block, else_block, ctx.lane, ctx.path),
            Self::Chosen(chosen) => resume_chosen_active(chosen, ctx.lane, ctx.ticks, ctx.pause),
            Self::RangeFrom { spec, to, from } => resume_range_from(spec, to, from, ctx.lane),
            Self::RangeTo { spec, start, to } => resume_range_to(spec, &start, to, ctx.lane),
            Self::Iterations(state) => resume_iterations(state, ctx),
            Self::Cycles(state) => resume_cycles(state, ctx),
        }
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_stmt_active<'a>(
    mut stmt: StmtFrame<'a>,
    lane: &mut Lane<'_>,
    pause: &mut Option<StorePause>,
) -> Result<StepOutcome<'a>, Stop> {
    match stmt.resume_with_pause(lane, pause)? {
        #[cfg(test)]
        None => Ok(StepOutcome::Pause(BlockActive::Stmt(stmt))),
        #[cfg(not(test))]
        None => Err(mismatch("test pause is disabled")),
        #[cfg(test)]
        Some(FrameProgress::Pause) => Err(mismatch("unexpected statement pause")),
        Some(FrameProgress::Wait(wait)) => Ok(StepOutcome::Wait(BlockActive::Stmt(stmt), wait)),
        Some(FrameProgress::Done(Flow::Next)) => Ok(StepOutcome::Advance),
        Some(FrameProgress::Done(flow)) => Ok(StepOutcome::Flow(flow)),
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_branch_active<'a>(
    mut cond: ExprFrame<'a>,
    then_block: &'a [Stmt],
    else_block: &'a [Stmt],
    lane: &mut Lane<'_>,
    path: &[(usize, u64)],
) -> Result<StepOutcome<'a>, Stop> {
    if let Some(wait) = cond.resume(lane)? {
        return Ok(StepOutcome::Wait(
            BlockActive::Branch {
                cond,
                then_block,
                else_block,
            },
            wait,
        ));
    }
    let value = completed_expr_result(&cond)?;
    let chosen = if bool_of(&value, "if")? {
        then_block
    } else {
        else_block
    };
    Ok(StepOutcome::Kept(BlockActive::Chosen(Box::new(
        BlockFrame::with_path(chosen, path.to_vec()),
    ))))
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_chosen_active<'a>(
    mut chosen: Box<BlockFrame<'a>>,
    lane: &mut Lane<'_>,
    ticks: &mut Option<&mut LoopTicks>,
    pause: &mut Option<StorePause>,
) -> Result<StepOutcome<'a>, Stop> {
    match chosen.resume_with_pause(lane, ticks, pause)? {
        FrameProgress::Wait(wait) => Ok(StepOutcome::Wait(BlockActive::Chosen(chosen), wait)),
        #[cfg(test)]
        FrameProgress::Pause => Ok(StepOutcome::Pause(BlockActive::Chosen(chosen))),
        // A break or return inside a branch leaves the whole branch,
        // as the production block's flow filter does.
        FrameProgress::Done(Flow::Next) => Ok(StepOutcome::Advance),
        FrameProgress::Done(flow) => Ok(StepOutcome::Flow(flow)),
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_range_from<'a>(
    spec: ForLoopSpec<'a>,
    to: &'a Expr,
    mut from: ExprFrame<'a>,
    lane: &mut Lane<'_>,
) -> Result<StepOutcome<'a>, Stop> {
    if let Some(wait) = from.resume(lane)? {
        return Ok(StepOutcome::Wait(
            BlockActive::RangeFrom { spec, to, from },
            wait,
        ));
    }
    let start = completed_expr_result(&from)?;
    Ok(StepOutcome::Kept(BlockActive::RangeTo {
        spec,
        start,
        to: ExprFrame::new(to),
    }))
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_range_to<'a>(
    spec: ForLoopSpec<'a>,
    start: &Value,
    mut to: ExprFrame<'a>,
    lane: &mut Lane<'_>,
) -> Result<StepOutcome<'a>, Stop> {
    if let Some(wait) = to.resume(lane)? {
        return Ok(StepOutcome::Wait(
            BlockActive::RangeTo {
                spec,
                start: start.clone(),
                to,
            },
            wait,
        ));
    }
    let value = completed_expr_result(&to)?;
    let start = int_of(start, "loop")?;
    let end = int_of(&value, "loop")?;
    Ok(StepOutcome::Kept(BlockActive::Iterations(ForIteration {
        spec,
        at: start,
        end,
        body_frame: None,
        iteration: 0,
    })))
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_iterations<'a>(
    mut state: ForIteration<'a>,
    ctx: &mut ResumeCtx<'_, '_, '_, '_, '_>,
) -> Result<StepOutcome<'a>, Stop> {
    if let Some(frame) = state.body_frame.as_mut() {
        let flow = match frame.resume_with_pause(ctx.lane, ctx.ticks, ctx.pause)? {
            FrameProgress::Wait(wait) => {
                return Ok(StepOutcome::Wait(BlockActive::Iterations(state), wait));
            }
            #[cfg(test)]
            FrameProgress::Pause => {
                return Ok(StepOutcome::Pause(BlockActive::Iterations(state)));
            }
            FrameProgress::Done(flow) => flow,
        };
        // The iteration ran: advance past it, as the production loop does after
        // every body run. An index past the top of the exact range is past every
        // bound: it ends the lane's loop, it is not an overflow.
        state.at = state.at.saturating_add(i128::from(state.spec.step));
        state.iteration += 1;
        match flow {
            Flow::Next => {}
            // A break ends the lane's loop; the `for` itself completes, as the
            // production loop's retain does.
            Flow::Break => return Ok(StepOutcome::Advance),
            Flow::Return => return Ok(StepOutcome::Flow(Flow::Return)),
        }
    }
    // Arm the next iteration while the bounds hold: the loop variable takes the
    // current index, then one tick, then the body, like the production loop.
    if state.at < state.end {
        ctx.lane.vars.insert(state.spec.var, Value::Int(state.at));
        let child_path = loop_tick(
            ctx.lane,
            ctx.path,
            state.spec.site,
            state.iteration,
            ctx.ticks,
        )?;
        state.body_frame = Some(Box::new(BlockFrame::with_path(state.spec.body, child_path)));
        return Ok(StepOutcome::Kept(BlockActive::Iterations(state)));
    }
    Ok(StepOutcome::Advance)
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn resume_cycles<'a>(
    mut state: LoopCycle<'a>,
    ctx: &mut ResumeCtx<'_, '_, '_, '_, '_>,
) -> Result<StepOutcome<'a>, Stop> {
    let flow = match state
        .frame
        .resume_with_pause(ctx.lane, ctx.ticks, ctx.pause)?
    {
        FrameProgress::Wait(wait) => {
            return Ok(StepOutcome::Wait(BlockActive::Cycles(state), wait));
        }
        #[cfg(test)]
        FrameProgress::Pause => return Ok(StepOutcome::Pause(BlockActive::Cycles(state))),
        FrameProgress::Done(flow) => flow,
    };
    match flow {
        // The iteration completed: charge the next one and arm it.
        Flow::Next => {
            state.iteration += 1;
            let child_path = loop_tick(ctx.lane, ctx.path, state.site, state.iteration, ctx.ticks)?;
            state.frame = Box::new(BlockFrame::with_path(state.body, child_path));
            Ok(StepOutcome::Kept(BlockActive::Cycles(state)))
        }
        Flow::Break => Ok(StepOutcome::Advance),
        Flow::Return => Ok(StepOutcome::Flow(Flow::Return)),
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn completed_expr_result(expr: &ExprFrame<'_>) -> Result<Value, Stop> {
    expr.result()
        .ok_or_else(|| mismatch("a completed expression has no result"))
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
impl<'a> BlockFrame<'a> {
    /// Arm a block's continuation.
    pub(super) fn new(block: &'a [Stmt]) -> Self {
        Self::with_path(block, Vec::new())
    }

    fn with_path(block: &'a [Stmt], path: Vec<(usize, u64)>) -> Self {
        Self {
            scopes: vec![BlockScope {
                stmts: block,
                pc: 0,
                active: None,
            }],
            path,
        }
    }

    /// Run pending work until the block completes ([`FrameProgress::Done`]:
    /// `Next` when it fell off its end, or the break or return that left it),
    /// a fault or error surfaces, or an expression node needs the scheduler
    /// ([`FrameProgress::Wait`]; the scheduler resolves the [`ExprWait`] with
    /// [`Self::deliver`] and calls again).
    ///
    /// # Errors
    ///
    /// The [`Stop`] of the statement or expression it drives.
    pub(super) fn resume(&mut self, lane: &mut Lane<'_>) -> Result<FrameProgress<'a>, Stop> {
        self.resume_with_ticks(lane, &mut None)
    }

    pub(super) fn resume_with_ticks(
        &mut self,
        lane: &mut Lane<'_>,
        ticks: &mut Option<&mut LoopTicks>,
    ) -> Result<FrameProgress<'a>, Stop> {
        self.resume_with_pause(lane, ticks, &mut None)
    }

    pub(super) fn resume_with_pause(
        &mut self,
        lane: &mut Lane<'_>,
        ticks: &mut Option<&mut LoopTicks>,
        pause: &mut Option<StorePause>,
    ) -> Result<FrameProgress<'a>, Stop> {
        loop {
            let Some(scope) = self.scopes.last_mut() else {
                return Ok(FrameProgress::Done(Flow::Next));
            };
            if let Some(active) = scope.active.take() {
                let mut ctx = ResumeCtx {
                    lane,
                    path: &self.path,
                    ticks,
                    pause,
                };
                match active.resume(&mut ctx)? {
                    StepOutcome::Kept(active) => scope.active = Some(active),
                    StepOutcome::Wait(active, wait) => {
                        scope.active = Some(active);
                        return Ok(FrameProgress::Wait(wait));
                    }
                    #[cfg(test)]
                    StepOutcome::Pause(active) => {
                        scope.active = Some(active);
                        return Ok(FrameProgress::Pause);
                    }
                    StepOutcome::Advance => {}
                    StepOutcome::Flow(flow) => return Ok(FrameProgress::Done(flow)),
                }
                continue;
            }
            // The block's next statement, or its end.
            let stmts = scope.stmts;
            let pc = scope.pc;
            scope.pc += 1;
            let Some(stmt) = stmts.get(pc) else {
                self.scopes.pop();
                continue;
            };
            match arm_block_stmt(stmt, lane, &self.path, ticks)? {
                ArmedStmt::Active(active) => scope.active = Some(active),
                ArmedStmt::Done(flow) => return Ok(FrameProgress::Done(flow)),
            }
        }
    }

    /// Supply a suspended node's result, wherever it sits in the frame; the
    /// next [`Self::resume`] goes on.
    ///
    /// # Errors
    ///
    /// A state that cannot receive a delivery: the scheduler delivers only
    /// after a [`FrameProgress::Wait`].
    pub(super) fn deliver(&mut self, value: Value) -> Result<(), Stop> {
        let Some(scope) = self.scopes.last_mut() else {
            return Err(mismatch(
                "a completed block continuation cannot receive a delivery",
            ));
        };
        match scope.active.as_mut() {
            Some(BlockActive::Stmt(stmt)) => stmt.deliver(value),
            Some(BlockActive::Branch { cond, .. }) => {
                cond.deliver(value);
                Ok(())
            }
            Some(BlockActive::Chosen(chosen)) => chosen.deliver(value),
            Some(BlockActive::RangeFrom { from, .. }) => {
                from.deliver(value);
                Ok(())
            }
            Some(BlockActive::RangeTo { to, .. }) => {
                to.deliver(value);
                Ok(())
            }
            Some(BlockActive::Iterations(ForIteration { body_frame, .. })) => match body_frame {
                Some(frame) => frame.deliver(value),
                None => Err(mismatch(
                    "an iteration without a body cannot receive a delivery",
                )),
            },
            Some(BlockActive::Cycles(LoopCycle { frame, .. })) => frame.deliver(value),
            None => Err(mismatch("an idle block cannot receive a delivery")),
        }
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
enum ArmedStmt<'a> {
    Active(BlockActive<'a>),
    Done(Flow),
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn arm_block_stmt<'a>(
    stmt: &'a Stmt,
    lane: &mut Lane<'_>,
    path: &[(usize, u64)],
    ticks: &mut Option<&mut LoopTicks>,
) -> Result<ArmedStmt<'a>, Stop> {
    match stmt {
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => Ok(ArmedStmt::Active(BlockActive::Branch {
            cond: ExprFrame::new(cond),
            then_block,
            else_block,
        })),
        Stmt::For {
            var,
            from,
            to,
            step,
            body,
            ..
        } => {
            // The step is a size, not an expression: it cannot suspend.
            let step = step
                .eval(lane.bindings)
                .map_err(|error| Stop::Error(OracleError::Size(error)))?;
            if step == 0 {
                return Err(Stop::Error(OracleError::ZeroStep));
            }
            Ok(ArmedStmt::Active(BlockActive::RangeFrom {
                spec: ForLoopSpec {
                    var: *var,
                    step,
                    body,
                    site: std::ptr::from_ref::<Stmt>(stmt) as usize,
                },
                to,
                from: ExprFrame::new(from),
            }))
        }
        Stmt::Loop { body } => {
            // Every iteration charges one tick, the first included; an empty
            // body still consumes budget, like the production loop.
            let site = std::ptr::from_ref::<Stmt>(stmt) as usize;
            let child_path = loop_tick(lane, path, site, 0, ticks)?;
            Ok(ArmedStmt::Active(BlockActive::Cycles(LoopCycle {
                body,
                frame: Box::new(BlockFrame::with_path(body, child_path)),
                site,
                iteration: 0,
            })))
        }
        // A leaf statement ticks inside its own continuation; a break or return
        // is one like [`Lane::stmt`] charges.
        Stmt::Break => {
            lane.tick()?;
            Ok(ArmedStmt::Done(Flow::Break))
        }
        Stmt::Return => {
            lane.tick()?;
            Ok(ArmedStmt::Done(Flow::Return))
        }
        stmt => Ok(ArmedStmt::Active(BlockActive::Stmt(StmtFrame::new(stmt)))),
    }
}
