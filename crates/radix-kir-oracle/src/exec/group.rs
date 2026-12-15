//! Structured lockstep workgroup execution and a cooperative scheduler
//! over resumable KIR continuations.

use super::expr_frame::ExprWait;
use super::lane::{Lane, bool_of, int_of, same_values};
use super::stmt_frame::{BlockFrame, FrameProgress, LoopTicks, StorePause};
use super::{Config, FaultReport, Flow, Mode, OracleError, Stop, unlinear};
use crate::memory::{Memory, Value};
use radix_kir::fold::{Fold, FoldScope};
use radix_kir::ir::Expr;
use radix_kir::ir::{Stmt, VarId};
use radix_kir::param::Param;
use radix_kir::scan::Scan;
use radix_kir::types::Type;
use radix_kir::{NamedExtents, Size};
use std::collections::BTreeMap;

pub(super) struct State {
    pub(super) vars: BTreeMap<VarId, Value>,
    pub(super) var_types: BTreeMap<VarId, Type>,
    pub(super) private: Memory,
}

struct ForStmt<'a> {
    var: VarId,
    from: &'a radix_kir::ir::Expr,
    to: &'a radix_kir::ir::Expr,
    step: &'a Size,
    body: &'a [Stmt],
}

/// Structured lockstep execution. No lane advances past a statement until its
/// peers finish it; barriers reject partial participation instead of hanging.
pub(super) struct Group<'a> {
    pub(super) kernel_params: &'a [Param],
    pub(super) memory: &'a mut Memory,
    pub(super) shared: &'a mut Memory,
    pub(super) scratch: &'a mut Memory,
    pub(super) bindings: &'a NamedExtents,
    pub(super) workgroup: [u64; 3],
    pub(super) coordinates: [u64; 3],
    pub(super) states: Vec<State>,
    pub(super) steps: &'a mut u64,
    pub(super) config: Config,
    pub(super) fault: &'a mut Option<FaultReport>,
    pub(super) lane_base: u64,
    pub(super) subgroup_width: usize,
    pub(super) legalized: bool,
}

pub(super) enum SchedulerStatus<'a> {
    Runnable,
    Waiting(ExprWait<'a>, usize),
    #[cfg(test)]
    Parked,
    Exited,
}

pub(super) struct TestScheduler<'a> {
    frames: Vec<BlockFrame<'a>>,
    pub(super) states: Vec<SchedulerStatus<'a>>,
    // Immutable node addresses identify sites; occurrences belong to each lane.
    occurrences: Vec<BTreeMap<usize, usize>>,
    pub(super) exits: Vec<(usize, Flow)>,
    loop_ticks: LoopTicks,
    hooks: Vec<Option<StorePause>>,
}

impl<'a> TestScheduler<'a> {
    pub(super) fn new(block: &'a [Stmt], count: usize, active: &[usize]) -> Self {
        Self {
            frames: (0..count).map(|_| BlockFrame::new(block)).collect(),
            states: (0..count)
                .map(|i| {
                    if active.contains(&i) {
                        SchedulerStatus::Runnable
                    } else {
                        SchedulerStatus::Exited
                    }
                })
                .collect(),
            occurrences: (0..count).map(|_| BTreeMap::new()).collect(),
            exits: Vec::new(),
            loop_ticks: LoopTicks::new(),
            hooks: vec![None; count],
        }
    }

    #[cfg(test)]
    pub(super) fn arm(&mut self, lane: usize, phase: StorePause) {
        self.hooks[lane] = Some(phase);
    }

    #[cfg(test)]
    pub(super) fn release(&mut self, lane: usize) {
        assert!(matches!(self.states[lane], SchedulerStatus::Parked));
        self.states[lane] = SchedulerStatus::Runnable;
    }
}

impl Group<'_> {
    pub(super) fn lane<T>(
        &mut self,
        index: usize,
        f: impl FnOnce(&mut Lane<'_>) -> Result<T, Stop>,
    ) -> Result<Option<T>, OracleError> {
        let state = &mut self.states[index];
        let mut lane = Lane {
            kernel_params: self.kernel_params,
            memory: self.memory,
            shared: self.shared,
            scratch: self.scratch,
            private: &mut state.private,
            bindings: self.bindings,
            thread: unlinear(index as u64, self.workgroup),
            group: self.coordinates,
            workgroup: self.workgroup,
            vars: &mut state.vars,
            var_types: &mut state.var_types,
            steps: self.steps,
            step_limit: self.config.step_limit,
            reference: self.config.mode == Mode::Reference,
            legalized: self.legalized,
        };
        match f(&mut lane) {
            Ok(value) => Ok(Some(value)),
            Err(Stop::Error(error)) => Err(error),
            Err(Stop::Fault(kind)) => {
                let id = self.lane_base + index as u64;
                if self.fault.as_ref().is_none_or(|old| id < old.lane) {
                    *self.fault = Some(FaultReport { lane: id, kind });
                }
                Ok(None)
            }
        }
    }

    /// Test driver for a complete block of KIR continuations.
    #[cfg(test)]
    pub(super) fn scheduler_block(
        &mut self,
        block: &[Stmt],
    ) -> Result<Vec<(usize, Flow)>, OracleError> {
        let active: Vec<_> = (0..self.states.len()).collect();
        self.scheduler_block_active(block, &active)
    }

    pub(super) fn scheduler_block_active(
        &mut self,
        block: &[Stmt],
        active: &[usize],
    ) -> Result<Vec<(usize, Flow)>, OracleError> {
        let mut scheduler = TestScheduler::new(block, self.states.len(), active);
        assert!(!self.scheduler_run(&mut scheduler)?);
        Ok(scheduler.exits)
    }

    /// Run to quiescence: true means lanes are parked; false means all exited.
    /// Resolve complete subgroups first, and defer mismatch while a lane is parked.
    pub(super) fn scheduler_run<'a>(
        &mut self,
        scheduler: &mut TestScheduler<'a>,
    ) -> Result<bool, OracleError> {
        if self.subgroup_width == 0 {
            return Err(OracleError::TypeMismatch {
                context: "zero subgroup width".into(),
            });
        }
        let count = self.states.len();
        loop {
            resolve_ready_workgroups(&mut scheduler.frames, &mut scheduler.states)?;
            resolve_ready_subgroups(
                &mut scheduler.frames,
                &mut scheduler.states,
                count,
                self.subgroup_width,
            )?;
            let Some(index) = scheduler
                .states
                .iter()
                .position(|state| matches!(state, SchedulerStatus::Runnable))
            else {
                return finish_quiescent_scheduler(&scheduler.states);
            };
            self.step_scheduled_lane(scheduler, index, count)?;
        }
    }

    fn step_scheduled_lane<'a>(
        &mut self,
        scheduler: &mut TestScheduler<'a>,
        index: usize,
        count: usize,
    ) -> Result<(), OracleError> {
        let TestScheduler {
            frames,
            states,
            occurrences,
            exits,
            loop_ticks,
            hooks,
        } = scheduler;
        match self.lane(index, |lane| {
            frames[index].resume_with_pause(lane, &mut Some(&mut *loop_ticks), &mut hooks[index])
        })? {
            None => {
                states[index] = SchedulerStatus::Exited;
                exits.push((index, Flow::Return));
            }
            #[cfg(test)]
            Some(FrameProgress::Pause) => states[index] = SchedulerStatus::Parked,
            Some(FrameProgress::Done(flow)) => {
                states[index] = SchedulerStatus::Exited;
                exits.push((index, flow));
            }
            Some(FrameProgress::Wait(wait)) => {
                handle_scheduler_wait(
                    wait,
                    index,
                    count,
                    self.subgroup_width,
                    &mut frames[index],
                    &mut states[index],
                    &mut occurrences[index],
                )?;
            }
        }
        Ok(())
    }

    fn collective(&self, active: &[usize], scope: FoldScope) -> Result<(), OracleError> {
        let complete = match scope {
            FoldScope::Serial => true,
            FoldScope::Subgroup => active.iter().all(|i| {
                let start = i / self.subgroup_width * self.subgroup_width;
                (start..(start + self.subgroup_width).min(self.states.len()))
                    .all(|j| active.contains(&j))
            }),
            _ => active.len() == self.states.len(),
        };
        if complete {
            Ok(())
        } else {
            Err(OracleError::Unsupported {
                constructs: vec![format!("divergent {} collective", scope.name())],
            })
        }
    }

    /// A cooperative fold folds one domain: every lane of the workgroup (or
    /// of the subgroup) must see the same elements, as a scan does. Lanes
    /// that would each fold their own values have no single fold to run.
    fn uniform_fold_domain(&mut self, live: &[usize], fold: &Fold) -> Result<(), OracleError> {
        if !matches!(fold.scope, FoldScope::Workgroup | FoldScope::Subgroup) {
            return Ok(());
        }
        let mut expected: BTreeMap<usize, Vec<Value>> = BTreeMap::new();
        for &i in live {
            let Some(elements) = self.lane(i, |l| l.fold_elements(fold))? else {
                continue;
            };
            let group = if fold.scope == FoldScope::Subgroup {
                i / self.subgroup_width
            } else {
                0
            };
            match expected.get(&group) {
                Some(previous) if !same_values(previous, &elements) => {
                    return Err(OracleError::Fold {
                        reason: format!(
                            "lanes disagree on the elements of a {} fold",
                            fold.scope.name()
                        ),
                    });
                }
                Some(_) => {}
                None => {
                    expected.insert(group, elements);
                }
            }
        }
        Ok(())
    }

    pub(super) fn block(
        &mut self,
        block: &[Stmt],
        active: &[usize],
    ) -> Result<Vec<(usize, Flow)>, OracleError> {
        let mut live = active.to_vec();
        let mut exited = Vec::new();
        for stmt in block {
            if live.is_empty() {
                break;
            }
            match stmt {
                Stmt::Barrier => self.collective(&live, FoldScope::Workgroup)?,
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } if expr_has_exchange(cond) => {
                    // A collective condition resolves in the scheduler, where
                    // every live lane waits at the same site and takes lane
                    // 0's value before any branch runs.
                    exited.extend(
                        self.scheduler_block_active(std::slice::from_ref(stmt), &live)?
                            .into_iter()
                            .filter(|(_, flow)| !matches!(flow, Flow::Next)),
                    );
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => self.exec_if(cond, then_block, else_block, &live, &mut exited)?,
                Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    body,
                    ..
                } if expr_has_exchange(from) || expr_has_exchange(to) => {
                    exited.extend(
                        self.scheduler_block_active(std::slice::from_ref(stmt), &live)?
                            .into_iter()
                            .filter(|(_, flow)| !matches!(flow, Flow::Next)),
                    );
                }
                Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    body,
                    ..
                } => self.exec_for(
                    ForStmt {
                        var: *var,
                        from,
                        to,
                        step,
                        body,
                    },
                    &live,
                    &mut exited,
                )?,
                Stmt::Loop { body } => self.exec_loop(body, &live, &mut exited)?,
                Stmt::Scan(scan) => self.exec_scan(scan, &live, &mut exited)?,
                _ => self.exec_leaf_stmt(stmt, &live, &mut exited)?,
            }
            live.retain(|i| !exited.iter().any(|(j, _)| i == j));
        }
        exited.extend(live.into_iter().map(|i| (i, Flow::Next)));
        Ok(exited)
    }

    fn exec_if(
        &mut self,
        cond: &radix_kir::ir::Expr,
        then_block: &[Stmt],
        else_block: &[Stmt],
        live: &[usize],
        exited: &mut Vec<(usize, Flow)>,
    ) -> Result<(), OracleError> {
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for &i in live {
            match self.lane(i, |l| {
                let v = l.eval(cond)?;
                bool_of(&v, "if")
            })? {
                Some(true) => yes.push(i),
                Some(false) => no.push(i),
                None => exited.push((i, Flow::Return)),
            }
        }
        for (branch, lanes) in [(then_block, yes), (else_block, no)] {
            exited.extend(
                self.block(branch, &lanes)?
                    .into_iter()
                    .filter(|(_, f)| !matches!(f, Flow::Next)),
            );
        }
        Ok(())
    }

    fn exec_for(
        &mut self,
        loop_stmt: ForStmt<'_>,
        live: &[usize],
        exited: &mut Vec<(usize, Flow)>,
    ) -> Result<(), OracleError> {
        let step = loop_stmt
            .step
            .eval(self.bindings)
            .map_err(OracleError::Size)?;
        if step == 0 {
            return Err(OracleError::ZeroStep);
        }
        let mut bounds = Vec::new();
        for &i in live {
            match self.lane(i, |l| {
                let a = l.eval(loop_stmt.from)?;
                let b = l.eval(loop_stmt.to)?;
                Ok((int_of(&a, "loop")?, int_of(&b, "loop")?))
            })? {
                Some((a, b)) => bounds.push((i, a, b)),
                None => exited.push((i, Flow::Return)),
            }
        }
        loop {
            let mut iteration = Vec::new();
            for &(i, a, b) in &bounds {
                if a < b {
                    self.states[i].vars.insert(loop_stmt.var, Value::Int(a));
                    iteration.push(i);
                }
            }
            if iteration.is_empty() {
                break;
            }
            self.tick_lane(iteration[0])?;
            for (i, f) in self.block(loop_stmt.body, &iteration)? {
                match f {
                    Flow::Next => {}
                    Flow::Break => bounds.retain(|(j, _, _)| *j != i),
                    Flow::Return => {
                        exited.push((i, f));
                        bounds.retain(|(j, _, _)| *j != i);
                    }
                }
            }
            // An index past the top of the exact range is past every bound:
            // it ends the lane's loop, it is not an overflow.
            for (_, a, _) in &mut bounds {
                *a = a.saturating_add(i128::from(step));
            }
        }
        Ok(())
    }

    fn tick_lane(&mut self, index: usize) -> Result<(), OracleError> {
        self.lane(index, |l| {
            l.tick()?;
            Ok(())
        })?;
        Ok(())
    }

    fn exec_loop(
        &mut self,
        body: &[Stmt],
        live: &[usize],
        exited: &mut Vec<(usize, Flow)>,
    ) -> Result<(), OracleError> {
        let mut iteration = live.to_vec();
        while !iteration.is_empty() {
            // Empty loops must consume the same global budget too.
            self.tick_lane(iteration[0])?;
            let flow = self.block(body, &iteration)?;
            iteration.clear();
            for (i, f) in flow {
                match f {
                    Flow::Next => iteration.push(i),
                    Flow::Break => {}
                    Flow::Return => exited.push((i, f)),
                }
            }
        }
        Ok(())
    }

    fn exec_scan(
        &mut self,
        scan: &Scan,
        live: &[usize],
        exited: &mut Vec<(usize, Flow)>,
    ) -> Result<(), OracleError> {
        self.collective(live, FoldScope::Workgroup)?;
        let mut expected: Option<Vec<Value>> = None;
        for &i in live {
            let Some(snapshot) = self.lane(i, |l| l.scan_snapshot(scan))? else {
                return Err(OracleError::Unsupported {
                    constructs: vec!["fault in cooperative scan domain".into()],
                });
            };
            if let Some(previous) = &expected {
                if !same_values(previous, &snapshot) {
                    return Err(OracleError::Unsupported {
                        constructs: vec!["lane-dependent scan domain or output".into()],
                    });
                }
            } else {
                expected = Some(snapshot);
            }
        }
        if self.lane(live[0], |l| l.scan(scan))?.is_none() {
            exited.extend(live.iter().map(|&i| (i, Flow::Return)));
        }
        Ok(())
    }

    fn exec_leaf_stmt(
        &mut self,
        stmt: &Stmt,
        live: &[usize],
        exited: &mut Vec<(usize, Flow)>,
    ) -> Result<(), OracleError> {
        if statement_has_exchange(stmt) {
            exited.extend(
                self.scheduler_block_active(std::slice::from_ref(stmt), live)?
                    .into_iter()
                    .filter(|(_, flow)| !matches!(flow, Flow::Next)),
            );
            return Ok(());
        }
        if let Stmt::Fold(fold) = stmt {
            self.collective(live, fold.scope)?;
            self.uniform_fold_domain(live, fold)?;
        }
        for &i in live {
            match self.lane(i, |l| l.stmt(stmt))? {
                Some(Flow::Next) => {}
                Some(flow) => exited.push((i, flow)),
                None => exited.push((i, Flow::Return)),
            }
        }
        Ok(())
    }
}

fn delivery_error(stop: Stop) -> OracleError {
    match stop {
        Stop::Error(error) => error,
        Stop::Fault(_) => OracleError::TypeMismatch {
            context: "unexpected scheduler delivery fault".into(),
        },
    }
}

fn resolve_ready_workgroups(
    frames: &mut [BlockFrame<'_>],
    states: &mut [SchedulerStatus<'_>],
) -> Result<(), OracleError> {
    // All lanes must wait at the same broadcast site (occurrence) before it
    // resolves; the lowest waiting lane's value is shared, which is lane 0
    // when the whole workgroup is live.
    loop {
        let Some(start) = states.iter().position(|state| {
            matches!(
                state,
                SchedulerStatus::Waiting(wait, _)
                    if matches!(wait.node, Expr::WorkgroupBroadcast { .. })
            )
        }) else {
            return Ok(());
        };
        let SchedulerStatus::Waiting(wait, occurrence) = &states[start] else {
            return Ok(());
        };
        let key = (wait.node as *const Expr as usize, *occurrence);
        let ready = states.iter().all(|state| match state {
            SchedulerStatus::Waiting(wait, occurrence) => {
                (wait.node as *const Expr as usize, *occurrence) == key
            }
            SchedulerStatus::Exited => true,
            _ => false,
        });
        if !ready {
            return Ok(());
        }
        let SchedulerStatus::Waiting(first, _) = &states[0] else {
            return Err(OracleError::Unsupported {
                constructs: vec!["divergent workgroup broadcast".into()],
            });
        };
        let Some(value) = first.operands.first().cloned() else {
            return Err(OracleError::Unsupported {
                constructs: vec!["workgroup broadcast without lane zero".into()],
            });
        };
        for (index, state) in states.iter_mut().enumerate() {
            if matches!(state, SchedulerStatus::Waiting(..)) {
                frames[index]
                    .deliver(value.clone())
                    .map_err(delivery_error)?;
                *state = SchedulerStatus::Runnable;
            }
        }
    }
}

fn resolve_ready_subgroups(
    frames: &mut [BlockFrame<'_>],
    states: &mut [SchedulerStatus<'_>],
    count: usize,
    subgroup_width: usize,
) -> Result<(), OracleError> {
    for start in (0..count).step_by(subgroup_width) {
        let end = (start + subgroup_width).min(count);
        let SchedulerStatus::Waiting(wait, occurrence) = &states[start] else {
            continue;
        };
        if matches!(wait.node, Expr::WorkgroupBroadcast { .. }) {
            continue;
        }
        let key = (wait.node as *const Expr as usize, *occurrence);
        let ready = states[start..end].iter().all(|state| {
            matches!(
                state,
                SchedulerStatus::Waiting(wait, occurrence)
                    if (wait.node as *const Expr as usize, *occurrence) == key
            )
        });
        if !ready {
            continue;
        }
        let values = gather_subgroup_exchange(&states[start..end])?;
        for (index, value) in (start..end).zip(values) {
            frames[index].deliver(value).map_err(delivery_error)?;
            states[index] = SchedulerStatus::Runnable;
        }
    }
    Ok(())
}

fn gather_subgroup_exchange(subgroup: &[SchedulerStatus<'_>]) -> Result<Vec<Value>, OracleError> {
    let mut values = Vec::with_capacity(subgroup.len());
    for state in subgroup {
        let SchedulerStatus::Waiting(wait, _) = state else {
            return Err(OracleError::TypeMismatch {
                context: "missing subgroup wait".into(),
            });
        };
        let source = int_of(&wait.operands[1], "subgroup source").map_err(delivery_error)?;
        let source = usize::try_from(source)
            .ok()
            .filter(|source| *source < subgroup.len())
            .ok_or_else(|| OracleError::TypeMismatch {
                context: "subgroup source outside subgroup".into(),
            })?;
        let SchedulerStatus::Waiting(source_wait, _) = &subgroup[source] else {
            return Err(OracleError::TypeMismatch {
                context: "missing subgroup source wait".into(),
            });
        };
        values.push(source_wait.operands[0].clone());
    }
    Ok(values)
}

fn finish_quiescent_scheduler(states: &[SchedulerStatus<'_>]) -> Result<bool, OracleError> {
    if states
        .iter()
        .all(|state| matches!(state, SchedulerStatus::Exited))
    {
        return Ok(false);
    }
    #[cfg(test)]
    if states
        .iter()
        .any(|state| matches!(state, SchedulerStatus::Parked))
    {
        return Ok(true);
    }
    Err(OracleError::Unsupported {
        constructs: vec!["incomplete or mismatched subgroup waits".into()],
    })
}

fn handle_scheduler_wait<'a>(
    wait: ExprWait<'a>,
    index: usize,
    count: usize,
    subgroup_width: usize,
    frame: &mut BlockFrame<'a>,
    status: &mut SchedulerStatus<'a>,
    occurrences: &mut BTreeMap<usize, usize>,
) -> Result<(), OracleError> {
    let immediate = match wait.node {
        Expr::SubgroupLane => Some(Value::Int((index % subgroup_width) as i128)),
        Expr::SubgroupWidth => Some(Value::Int(
            subgroup_width.min(count - index / subgroup_width * subgroup_width) as i128,
        )),
        Expr::SubgroupBroadcast { .. } | Expr::SubgroupShuffle { .. } => None,
        Expr::WorkgroupBroadcast { .. } => None,
        _ => {
            return Err(OracleError::TypeMismatch {
                context: "unknown scheduler suspension".into(),
            });
        }
    };
    if let Some(value) = immediate {
        frame.deliver(value).map_err(delivery_error)?;
    } else {
        let site = wait.node as *const Expr as usize;
        let occurrence = occurrences.entry(site).or_default();
        *status = SchedulerStatus::Waiting(wait, *occurrence);
        *occurrence += 1;
    }
    Ok(())
}

fn statement_has_exchange(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => has_exchange(value),
        Stmt::Store { target, value, .. } => has_exchange(target.index()) || has_exchange(value),
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            has_exchange(target.index())
                || has_exchange(value)
                || expected
                    .as_ref()
                    .is_some_and(|expected| has_exchange(expected))
        }
        Stmt::Fault(record) => record.detail.as_ref().is_some_and(has_exchange),
        _ => false,
    }
}

fn expr_has_exchange(expr: &Expr) -> bool {
    has_exchange(expr)
}

fn has_exchange(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::SubgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::WorkgroupBroadcast { .. }
    ) || expr.children().into_iter().any(has_exchange)
}
