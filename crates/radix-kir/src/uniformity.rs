//! The uniformity lattice and its computation over a kernel.
//!
//! Three levels, ordered `Uniform < SubgroupUniform < Varying`; the join of
//! two levels is the larger.
//!
//! * **`Uniform`** (workgroup-uniform: every thread of a workgroup sees the
//!   same value): literals, `Size`s, extents, ranges, scalar parameters,
//!   `GroupId`, `GroupSize` and `SubgroupWidth`.
//! * **`Varying`:** `ThreadId`, `SubgroupLane`, and loads, except the two
//!   uniform sources below.
//! * **Uniform loads:** a `Load` is as uniform as its index when it reads a
//!   buffer parameter with `Read` access (nobody writes it during the launch),
//!   or a program scratch buffer that the stage's kernel never writes (it is
//!   written only by earlier stages, if at all; stages run in list order with
//!   a full sync between them). Loads from shared and private arrays, from
//!   written buffers and from scratch the stage itself writes stay varying.
//! * `Compare`, `Select`, arithmetic and the other pure operations are as
//!   uniform as the join of their operands.
//! * **`SubgroupUniform`:** a `SubgroupBroadcast` whose lane is subgroup
//!   uniform (unless the value is already uniform), and the result of a
//!   subgroup-scope `Fold`. Workgroup- and grid-scope folds return a `Uniform`
//!   result: every cooperating thread holds it. A `WorkgroupBroadcast` is
//!   `Uniform` whatever its operand: the value is lane 0's, and a barrier
//!   hands it to every lane.
//!
//! Mutable locals take the join of everything assigned to them *and* of the
//! control that guards each assignment, computed to a fixed point, so a value
//! assigned under a varying branch is varying afterwards. A counted loop's
//! variable takes the join of its bounds; a loop whose trip count or exit
//! condition varies makes its body's control varying. An atomic's result is
//! varying.
//!
//! The validator builds the barrier and subgroup rules on this analysis (see
//! [`crate::validate`](mod@crate::validate)).

use crate::fold::FoldScope;
use crate::ir::{Block, Expr, FragEpilogue, Place, Stmt, VarId};
use crate::param::{Access, Param};
use crate::program::{Kernel, Program};
use crate::size::Size;
use crate::walk::for_each_stmt;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Uniformity {
    Uniform,
    SubgroupUniform,
    Varying,
}

impl Uniformity {
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::SubgroupUniform => "subgroup-uniform",
            Self::Varying => "varying",
        }
    }
}

/// The uniformity of every local in a kernel.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelUniformity {
    vars: BTreeMap<VarId, Uniformity>,
    /// Buffer parameters with `Read` access: loads from them are as uniform as
    /// their index.
    read_buffers: BTreeSet<String>,
    /// Buffer parameters with `ReadWrite` access in a single-workgroup
    /// (`1×1×1` grid) launch whose every write follows a barrier: stable for a
    /// pure entry-guard load (no sibling simdgroup can mutate the value before
    /// every lane has passed the guard and the first barrier).
    single_workgroup_rw_buffers: BTreeSet<String>,
    /// Program scratch buffers the stage's kernel never writes.
    stable_scratch: BTreeSet<String>,
    /// Private arrays initialized with compile-time constants (immutable).
    const_private: BTreeSet<String>,
}

/// Whether the kernel's body writes the scratch buffer `name` (a store, an
/// atomic, a scan output or a fragment store).
fn writes_scratch(kernel: &Kernel, name: &str) -> bool {
    let mut written = false;
    for_each_stmt(&kernel.body, &mut |stmt| {
        let target = match stmt {
            Stmt::Store { target, .. } | Stmt::Atomic { target, .. } => Some(target),
            Stmt::Scan(scan) => Some(&scan.output),
            Stmt::FragStore { to, .. } => Some(to),
            Stmt::Matmul2d { c, .. } => Some(c),
            _ => None,
        };
        if let Some(Place::Scratch {
            name: written_name, ..
        }) = target
            && written_name == name
        {
            written = true;
        }
    });
    written
}

/// Whether `place` is a store/atomic/scan/frag target naming buffer `name`.
fn writes_buffer_place(place: &Place, name: &str) -> bool {
    matches!(place, Place::Buffer { param, .. } if param == name)
}

/// Whether some path through `block` can write buffer `name` before hitting a
/// barrier. Barriers inside one branch of an `If` do not cover the other, and
/// do not cover statements that follow the `If` (not every lane executed them).
fn buffer_write_before_barrier(block: &[Stmt], name: &str, mut seen_barrier: bool) -> bool {
    for stmt in block {
        match stmt {
            Stmt::Barrier => seen_barrier = true,
            Stmt::Store { target, .. } | Stmt::Atomic { target, .. } => {
                if !seen_barrier && writes_buffer_place(target, name) {
                    return true;
                }
            }
            Stmt::Scan(scan) => {
                if !seen_barrier && writes_buffer_place(&scan.output, name) {
                    return true;
                }
            }
            Stmt::FragStore { to, epilogue, .. } => {
                // `to` is the primary store; ScaledResidual also RMW-stores its
                // residual place (simdgroup_store), so that must count too.
                if !seen_barrier
                    && (writes_buffer_place(to, name)
                        || matches!(
                            epilogue,
                            Some(FragEpilogue::ScaledResidual { residual, .. })
                                if writes_buffer_place(residual, name)
                        ))
                {
                    return true;
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if buffer_write_before_barrier(then_block, name, seen_barrier)
                    || buffer_write_before_barrier(else_block, name, seen_barrier)
                {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                if buffer_write_before_barrier(body, name, seen_barrier) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// A single-workgroup `ReadWrite` buffer is entry-stable only when every write
/// to it follows a barrier (or the kernel never writes it). A pre-barrier write
/// lets a fast simdgroup mutate the flag while a slower one is still evaluating
/// an entry guard that loads it, so the guard exit can diverge at the barrier.
fn entry_stable_rw_buffer(kernel: &Kernel, name: &str) -> bool {
    !buffer_write_before_barrier(&kernel.body, name, false)
}

/// Compute the uniformity facts of a kernel on its own: loads from `Read`
/// buffers are uniform sources, scratch is not known.
pub fn analyze(kernel: &Kernel) -> KernelUniformity {
    analyze_with(kernel, &[])
}

/// Compute the uniformity facts of stage `stage` of `program`: as [`analyze`],
/// plus every scratch buffer the stage's kernel does not write is a uniform
/// source (earlier stages wrote it, or nobody did).
///
/// # Panics
///
/// `stage` is out of range.
pub fn analyze_stage(program: &Program, stage: usize) -> KernelUniformity {
    let Some(kernel) = program.stages[stage].kernel() else {
        // A routine stage has no body: nothing in it is non-uniform.
        return KernelUniformity::default();
    };
    let stable: Vec<String> = program
        .scratch
        .iter()
        .filter(|scratch| !writes_scratch(kernel, &scratch.name))
        .map(|scratch| scratch.name.clone())
        .collect();
    let single_workgroup =
        program.stages[stage].launch.grid == [Size::Literal(1), Size::Literal(1), Size::Literal(1)];
    analyze_with_options(kernel, &stable, single_workgroup)
}

/// Compute the uniformity facts of a kernel, treating the named scratch
/// buffers as stable (not written by this kernel).
pub fn analyze_with(kernel: &Kernel, stable_scratch: &[String]) -> KernelUniformity {
    analyze_with_options(kernel, stable_scratch, false)
}

fn analyze_with_options(
    kernel: &Kernel,
    stable_scratch: &[String],
    single_workgroup: bool,
) -> KernelUniformity {
    let single_workgroup_rw_buffers = if single_workgroup {
        kernel
            .params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer {
                    name,
                    access: Access::ReadWrite,
                    ..
                } if entry_stable_rw_buffer(kernel, name) => Some(name.clone()),
                _ => None,
            })
            .collect()
    } else {
        BTreeSet::new()
    };
    let mut facts = KernelUniformity {
        vars: BTreeMap::new(),
        read_buffers: kernel
            .params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer {
                    name,
                    access: Access::Read,
                    ..
                } => Some(name.clone()),
                _ => None,
            })
            .collect(),
        single_workgroup_rw_buffers,
        stable_scratch: stable_scratch.iter().cloned().collect(),
        const_private: kernel
            .private
            .iter()
            .filter(|a| a.init.is_some())
            .map(|a| a.name.clone())
            .collect(),
    };
    // Each pass can only raise levels, and there are three levels, so the
    // number of passes is bounded; the extra pass confirms the fixed point.
    loop {
        let mut changed = false;
        facts.walk(&kernel.body, Uniformity::Uniform, &mut changed);
        if !changed {
            return facts;
        }
    }
}

impl KernelUniformity {
    /// The level of a local; locals never assigned are `Uniform`.
    pub fn var(&self, var: VarId) -> Uniformity {
        self.vars.get(&var).copied().unwrap_or(Uniformity::Uniform)
    }

    /// The level of an expression.
    pub fn of_expr(&self, expr: &Expr) -> Uniformity {
        self.of_expr_inner(expr, false)
    }

    /// The level of a pure entry-guard expression evaluated before any effectful
    /// statement in the launch. In a single-workgroup (`1×1×1` grid) launch, a
    /// load from a `ReadWrite` buffer is workgroup-uniform only when every write
    /// to that buffer follows a barrier (so no sibling simdgroup can change the
    /// value before every lane has passed the guard).
    pub fn of_entry_expr(&self, expr: &Expr) -> Uniformity {
        self.of_expr_inner(expr, true)
    }

    fn of_expr_inner(&self, expr: &Expr, pre_write_entry: bool) -> Uniformity {
        match expr {
            Expr::Const(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::SlabOriginOf(_) => Uniformity::Uniform,
            Expr::ThreadId(_) | Expr::SubgroupLane => Uniformity::Varying,
            Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => {
                let stable = match from {
                    Place::Buffer { param, .. } => {
                        self.read_buffers.contains(param)
                            || (pre_write_entry && self.single_workgroup_rw_buffers.contains(param))
                    }
                    Place::Scratch { name, .. } => self.stable_scratch.contains(name),
                    Place::Private { array, .. } => self.const_private.contains(array),
                    Place::Shared { .. } => false,
                };
                if stable {
                    self.of_expr_inner(from.index(), pre_write_entry)
                } else {
                    Uniformity::Varying
                }
            }
            Expr::Var(var) => self.var(*var),
            Expr::SubgroupBroadcast { value, lane } => {
                let value = self.of_expr_inner(value, pre_write_entry);
                if value == Uniformity::Uniform {
                    Uniformity::Uniform
                } else if self.of_expr_inner(lane, pre_write_entry) <= Uniformity::SubgroupUniform {
                    Uniformity::SubgroupUniform
                } else {
                    Uniformity::Varying
                }
            }
            Expr::SubgroupShuffle { value, .. } => {
                let value = self.of_expr_inner(value, pre_write_entry);
                if value == Uniformity::Uniform {
                    Uniformity::Uniform
                } else {
                    Uniformity::Varying
                }
            }
            // The value is lane 0's, and every lane holds it.
            Expr::WorkgroupBroadcast { .. } => Uniformity::Uniform,
            other => other
                .children()
                .into_iter()
                .fold(Uniformity::Uniform, |level, child| {
                    level.join(self.of_expr_inner(child, pre_write_entry))
                }),
        }
    }

    /// The level of the exit condition of a `Loop` body: the join of the
    /// control levels at which a `Break` for this loop sits, relative to the
    /// loop itself. A loop with a varying break condition is a varying loop.
    pub fn loop_exit(&self, body: &Block) -> Uniformity {
        self.break_level(body, Uniformity::Uniform)
    }

    fn break_level(&self, block: &Block, ctrl: Uniformity) -> Uniformity {
        let mut level = Uniformity::Uniform;
        for stmt in block {
            match stmt {
                Stmt::Break => level = level.join(ctrl),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let inner = ctrl.join(self.of_expr(cond));
                    level = level
                        .join(self.break_level(then_block, inner))
                        .join(self.break_level(else_block, inner));
                }
                // A `Break` inside a nested `Loop` belongs to that loop, and a
                // counted `For` cannot contain one.
                _ => {}
            }
        }
        level
    }

    fn raise(&mut self, var: VarId, level: Uniformity, changed: &mut bool) {
        let entry = self.vars.entry(var).or_insert(Uniformity::Uniform);
        let joined = entry.join(level);
        if joined != *entry {
            *entry = joined;
            *changed = true;
        }
    }

    fn walk(&mut self, block: &Block, ctrl: Uniformity, changed: &mut bool) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value } => {
                    let level = self.of_expr(value);
                    self.raise(*var, level, changed);
                }
                Stmt::Assign { var, value } => {
                    let level = self.of_expr(value).join(ctrl);
                    self.raise(*var, level, changed);
                }
                Stmt::Atomic {
                    result: Some(var), ..
                } => self.raise(*var, Uniformity::Varying, changed),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let inner = ctrl.join(self.of_expr(cond));
                    self.walk(then_block, inner, changed);
                    self.walk(else_block, inner, changed);
                }
                Stmt::For {
                    var,
                    from,
                    to,
                    body,
                    ..
                } => {
                    let bounds = self.of_expr(from).join(self.of_expr(to));
                    self.raise(*var, bounds, changed);
                    self.walk(body, ctrl.join(bounds), changed);
                }
                Stmt::Loop { body } => {
                    let inner = ctrl.join(self.loop_exit(body));
                    self.walk(body, inner, changed);
                }
                Stmt::Fold(fold) => {
                    let level = match fold.scope {
                        // The index variable is as uniform as the count (a `Size`,
                        // so uniform); the element adds its own variation.
                        FoldScope::Serial => self.of_expr(&fold.domain.elem).join(ctrl),
                        FoldScope::Subgroup => {
                            self.raise(fold.domain.index, Uniformity::Varying, changed);
                            Uniformity::SubgroupUniform
                        }
                        FoldScope::Workgroup | FoldScope::Grid => {
                            self.raise(fold.domain.index, Uniformity::Varying, changed);
                            Uniformity::Uniform
                        }
                    };
                    self.raise(fold.result, level, changed);
                }
                Stmt::Scan(scan) => self.raise(scan.domain.index, Uniformity::Varying, changed),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ArithOp, Axis, CompareOp};
    use crate::program::Kernel;
    use crate::types::{ScalarType, Type};

    fn kernel(body: Block) -> Kernel {
        Kernel {
            signature: vec![],
            domain: crate::program::KernelDomain::default(),
            name: "k".into(),
            params: vec![],
            shared: vec![],
            private: vec![],
            body,
            assumptions: vec![],
        }
    }

    fn lit(v: u32) -> Expr {
        Expr::u32(v)
    }

    #[test]
    fn leaves_classify_per_the_lattice() {
        let facts = KernelUniformity::default();
        for uniform in [
            lit(1),
            Expr::GroupId(Axis::X),
            Expr::GroupSize(Axis::Y),
            Expr::SubgroupWidth,
            Expr::ScalarOf("n".into()),
            Expr::ExtentOf {
                buffer: "a".into(),
                axis: 0,
            },
            Expr::RangeOf("r".into()),
        ] {
            assert_eq!(facts.of_expr(&uniform), Uniformity::Uniform, "{uniform:?}");
        }
        assert_eq!(facts.of_expr(&Expr::ThreadId(Axis::X)), Uniformity::Varying);
        assert_eq!(facts.of_expr(&Expr::SubgroupLane), Uniformity::Varying);
    }

    #[test]
    fn operations_join_their_operands() {
        let facts = KernelUniformity::default();
        let sum = Expr::arith(ArithOp::Add, Expr::GroupId(Axis::X), lit(1));
        assert_eq!(facts.of_expr(&sum), Uniformity::Uniform);
        let mixed = Expr::arith(
            ArithOp::Add,
            Expr::GroupId(Axis::X),
            Expr::ThreadId(Axis::X),
        );
        assert_eq!(facts.of_expr(&mixed), Uniformity::Varying);
        let cmp = Expr::compare(CompareOp::Lt, Expr::ThreadId(Axis::X), lit(4));
        assert_eq!(facts.of_expr(&cmp), Uniformity::Varying);
    }

    #[test]
    fn broadcast_is_subgroup_uniform_and_shuffle_stays_varying() {
        let facts = KernelUniformity::default();
        let broadcast = Expr::SubgroupBroadcast {
            value: Box::new(Expr::ThreadId(Axis::X)),
            lane: Box::new(lit(0)),
        };
        assert_eq!(facts.of_expr(&broadcast), Uniformity::SubgroupUniform);
        let divergent_lane = Expr::SubgroupBroadcast {
            value: Box::new(Expr::ThreadId(Axis::X)),
            lane: Box::new(Expr::ThreadId(Axis::X)),
        };
        assert_eq!(facts.of_expr(&divergent_lane), Uniformity::Varying);
        let shuffle = Expr::SubgroupShuffle {
            value: Box::new(Expr::ThreadId(Axis::X)),
            src_lane: Box::new(lit(0)),
        };
        assert_eq!(facts.of_expr(&shuffle), Uniformity::Varying);
        let uniform_value = Expr::SubgroupBroadcast {
            value: Box::new(lit(3)),
            lane: Box::new(Expr::ThreadId(Axis::X)),
        };
        assert_eq!(facts.of_expr(&uniform_value), Uniformity::Uniform);
    }

    #[test]
    fn workgroup_broadcast_is_uniform_whatever_its_value() {
        let facts = KernelUniformity::default();
        let broadcast = Expr::WorkgroupBroadcast {
            value: Box::new(Expr::ThreadId(Axis::X)),
        };
        assert_eq!(facts.of_expr(&broadcast), Uniformity::Uniform);
        let nested = Expr::WorkgroupBroadcast {
            value: Box::new(Expr::arith(ArithOp::Add, Expr::ThreadId(Axis::X), lit(1))),
        };
        assert_eq!(facts.of_expr(&nested), Uniformity::Uniform);
    }

    #[test]
    fn assignment_under_a_varying_branch_makes_the_variable_varying() {
        let (v, w) = (VarId(0), VarId(1));
        let body = vec![
            Stmt::Var {
                var: v,
                ty: Type::Scalar(ScalarType::U32),
            },
            Stmt::Assign {
                var: v,
                value: lit(0),
            },
            Stmt::If {
                cond: Expr::compare(CompareOp::Lt, Expr::ThreadId(Axis::X), lit(4)),
                then_block: vec![Stmt::Assign {
                    var: v,
                    value: lit(1),
                }],
                else_block: vec![],
            },
            Stmt::Let {
                var: w,
                value: Expr::var(v),
            },
        ];
        let facts = analyze(&kernel(body));
        assert_eq!(facts.var(v), Uniformity::Varying);
        assert_eq!(facts.var(w), Uniformity::Varying);
    }

    #[test]
    fn uniform_branch_keeps_variables_uniform() {
        let v = VarId(0);
        let body = vec![
            Stmt::Var {
                var: v,
                ty: Type::Scalar(ScalarType::U32),
            },
            Stmt::If {
                cond: Expr::compare(CompareOp::Lt, Expr::GroupId(Axis::X), lit(4)),
                then_block: vec![Stmt::Assign {
                    var: v,
                    value: lit(1),
                }],
                else_block: vec![Stmt::Assign {
                    var: v,
                    value: lit(2),
                }],
            },
        ];
        assert_eq!(analyze(&kernel(body)).var(v), Uniformity::Uniform);
    }

    #[test]
    fn loop_carried_variation_reaches_a_fixed_point() {
        // b is assigned from a before a becomes varying later in the loop body.
        let (a, b) = (VarId(0), VarId(1));
        let body = vec![
            Stmt::Var {
                var: a,
                ty: Type::Scalar(ScalarType::U32),
            },
            Stmt::Var {
                var: b,
                ty: Type::Scalar(ScalarType::U32),
            },
            Stmt::Assign {
                var: a,
                value: lit(0),
            },
            Stmt::Loop {
                body: vec![
                    Stmt::Assign {
                        var: b,
                        value: Expr::var(a),
                    },
                    Stmt::Assign {
                        var: a,
                        value: Expr::ThreadId(Axis::X),
                    },
                    Stmt::Break,
                ],
            },
        ];
        let facts = analyze(&kernel(body));
        assert_eq!(facts.var(a), Uniformity::Varying);
        assert_eq!(facts.var(b), Uniformity::Varying);
    }

    #[test]
    fn counted_loop_variable_follows_its_bounds() {
        let i = VarId(0);
        let body = vec![Stmt::For {
            var: i,
            from: Expr::ThreadId(Axis::X),
            to: lit(8),
            step: crate::size::Size::lit(1),
            law: None,
            body: vec![],
        }];
        assert_eq!(analyze(&kernel(body)).var(i), Uniformity::Varying);
    }

    #[test]
    fn loop_exit_level_follows_break_conditions() {
        let facts = KernelUniformity::default();
        let uniform_break = vec![Stmt::If {
            cond: Expr::compare(CompareOp::Ge, Expr::GroupId(Axis::X), lit(2)),
            then_block: vec![Stmt::Break],
            else_block: vec![],
        }];
        assert_eq!(facts.loop_exit(&uniform_break), Uniformity::Uniform);
        let varying_break = vec![Stmt::If {
            cond: Expr::compare(CompareOp::Ge, Expr::ThreadId(Axis::X), lit(2)),
            then_block: vec![Stmt::Break],
            else_block: vec![],
        }];
        assert_eq!(facts.loop_exit(&varying_break), Uniformity::Varying);
    }

    // ---- uniform load sources -------------------------------------------------

    use crate::ir::{MemoryOrder, Scope, StorePolicy};
    use crate::param::AlignFact;
    use crate::program::{Launch, Scratch, ScratchInit, Stage, StageWork};
    use crate::target::TargetId;
    use crate::types::AccessWidth;
    use radix_syntax::KernelTier;

    fn buffer_load(name: &str, index: Expr) -> Expr {
        Expr::load(
            Place::Buffer {
                param: name.to_owned(),
                index: Box::new(index),
            },
            AccessWidth::W1,
            AlignFact::Element,
        )
    }

    fn scratch_load(name: &str, index: Expr) -> Expr {
        Expr::load(
            Place::Scratch {
                name: name.to_owned(),
                index: Box::new(index),
            },
            AccessWidth::W1,
            AlignFact::Element,
        )
    }

    fn kernel_with(params: Vec<Param>, body: Block) -> Kernel {
        Kernel {
            signature: vec![],
            domain: crate::program::KernelDomain::default(),
            name: "k".into(),
            params,
            shared: vec![],
            private: vec![],
            body,
            assumptions: vec![],
        }
    }

    #[test]
    fn a_uniform_index_load_from_a_read_buffer_is_uniform() {
        let (a, b, c) = (VarId(0), VarId(1), VarId(2));
        let params = vec![
            Param::buffer("cfg", ScalarType::U32, Access::Read),
            Param::buffer("data", ScalarType::U32, Access::ReadWrite),
        ];
        let body = vec![
            Stmt::Let {
                var: a,
                value: buffer_load("cfg", lit(0)),
            },
            // A varying index makes the load varying, even from a read buffer.
            Stmt::Let {
                var: b,
                value: buffer_load("cfg", Expr::ThreadId(Axis::X)),
            },
            // A buffer the kernel may write is not a uniform source.
            Stmt::Let {
                var: c,
                value: buffer_load("data", lit(0)),
            },
        ];
        let facts = analyze(&kernel_with(params, body));
        assert_eq!(facts.var(a), Uniformity::Uniform);
        assert_eq!(facts.var(b), Uniformity::Varying);
        assert_eq!(facts.var(c), Uniformity::Varying);
    }

    #[test]
    fn shared_and_private_loads_stay_varying() {
        let (s, p) = (VarId(0), VarId(1));
        let body = vec![
            Stmt::Let {
                var: s,
                value: Expr::load(
                    Place::Shared {
                        array: "t".into(),
                        index: Box::new(lit(0)),
                    },
                    AccessWidth::W1,
                    AlignFact::Element,
                ),
            },
            Stmt::Let {
                var: p,
                value: Expr::load(
                    Place::Private {
                        array: "t".into(),
                        index: Box::new(lit(0)),
                    },
                    AccessWidth::W1,
                    AlignFact::Element,
                ),
            },
        ];
        let facts = analyze(&kernel(body));
        assert_eq!(facts.var(s), Uniformity::Varying);
        assert_eq!(facts.var(p), Uniformity::Varying);
    }

    fn two_stage_program(first: Block, second: Block) -> Program {
        let stage = |body| Stage {
            wide_buffers: Vec::new(),
            span: crate::program::StageSpan::default(),
            work: StageWork::Kernel(Kernel {
                signature: vec![],
                domain: crate::program::KernelDomain::default(),
                name: "k".into(),
                params: vec![Param::buffer("out", ScalarType::U32, Access::Write)],
                shared: vec![],
                private: vec![],
                body,
                assumptions: vec![],
            }),
            launch: Launch::linear(crate::size::Size::lit(1), crate::size::Size::lit(1)),
        };
        Program {
            name: "p".into(),
            target: TargetId::new("metal"),
            tier: KernelTier::Default,
            determinism: crate::program::Determinism::default(),
            stages: vec![stage(first), stage(second)],
            scratch: vec![Scratch {
                name: "partials".into(),
                elem: ScalarType::U32.into(),
                len: crate::size::Size::lit(4),
                init: ScratchInit::Zero,
            }],
            selection: None,
            extent_map: crate::param::ExtentMap::default(),
        }
    }

    fn write_scratch() -> Stmt {
        Stmt::Store {
            target: Place::Scratch {
                name: "partials".into(),
                index: Box::new(Expr::ThreadId(Axis::X)),
            },
            value: lit(1),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        }
    }

    #[test]
    fn scratch_written_only_by_an_earlier_stage_is_uniform_in_a_later_one() {
        let x = VarId(0);
        let read = vec![Stmt::Let {
            var: x,
            value: scratch_load("partials", lit(0)),
        }];
        let program = two_stage_program(vec![write_scratch()], read);
        // Phase 1 never writes `partials`: its loads are uniform sources.
        assert_eq!(analyze_stage(&program, 1).var(x), Uniformity::Uniform);
        // The kernel on its own does not know about scratch, so it stays varying.
        let StageWork::Kernel(second) = &program.stages[1].work else {
            return; // two_stage_program only builds kernel stages
        };
        assert_eq!(analyze(second).var(x), Uniformity::Varying);
    }

    #[test]
    fn scratch_the_stage_itself_writes_stays_varying() {
        let x = VarId(0);
        let body = vec![
            write_scratch(),
            Stmt::Let {
                var: x,
                value: scratch_load("partials", lit(0)),
            },
        ];
        let program = two_stage_program(body, vec![]);
        assert_eq!(analyze_stage(&program, 0).var(x), Uniformity::Varying);
        // An atomic on the scratch counts as a write, too.
        let atomic = Stmt::Atomic {
            op: crate::ir::AtomicOp::Add,
            target: Place::Scratch {
                name: "partials".into(),
                index: Box::new(lit(0)),
            },
            value: lit(1),
            expected: None,
            scope: Scope::Device,
            order: MemoryOrder::Relaxed,
            result: None,
        };
        let body = vec![
            atomic,
            Stmt::Let {
                var: x,
                value: scratch_load("partials", lit(0)),
            },
        ];
        assert_eq!(
            analyze_stage(&two_stage_program(body, vec![]), 0).var(x),
            Uniformity::Varying
        );
    }

    fn single_workgroup_rw_program(body: Block) -> Program {
        Program {
            name: "p".into(),
            target: TargetId::new("metal"),
            tier: KernelTier::Default,
            determinism: crate::program::Determinism::default(),
            stages: vec![Stage {
                wide_buffers: Vec::new(),
                span: crate::program::StageSpan::default(),
                work: StageWork::Kernel(kernel_with(
                    vec![Param::buffer("state", ScalarType::U32, Access::ReadWrite)],
                    body,
                )),
                launch: Launch::linear(crate::size::Size::lit(32), crate::size::Size::lit(1)),
            }],
            scratch: vec![],
            selection: None,
            extent_map: crate::param::ExtentMap::default(),
        }
    }

    fn store_state(index: u32, value: u32) -> Stmt {
        Stmt::Store {
            target: Place::Buffer {
                param: "state".into(),
                index: Box::new(lit(index)),
            },
            value: lit(value),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        }
    }

    #[test]
    fn entry_load_of_rw_buffer_is_uniform_when_writes_follow_barrier() {
        let program = single_workgroup_rw_program(vec![Stmt::Barrier, store_state(1, 1)]);
        let facts = analyze_stage(&program, 0);
        assert_eq!(
            facts.of_entry_expr(&buffer_load("state", lit(1))),
            Uniformity::Uniform
        );
        assert!(facts.single_workgroup_rw_buffers.contains("state"));
    }

    #[test]
    fn entry_load_of_rw_buffer_is_varying_when_write_precedes_barrier() {
        let program = single_workgroup_rw_program(vec![store_state(1, 1), Stmt::Barrier]);
        let facts = analyze_stage(&program, 0);
        assert_eq!(
            facts.of_entry_expr(&buffer_load("state", lit(1))),
            Uniformity::Varying
        );
        assert!(!facts.single_workgroup_rw_buffers.contains("state"));
    }

    fn frag_store_scaled_residual_to_state() -> Stmt {
        use crate::fragment::FragId;
        Stmt::FragStore {
            frag: FragId(0),
            to: Place::Buffer {
                param: "out".into(),
                index: Box::new(lit(0)),
            },
            pitch: lit(8),
            epilogue: Some(FragEpilogue::ScaledResidual {
                residual: Place::Buffer {
                    param: "state".into(),
                    index: Box::new(lit(0)),
                },
                scale: lit(1),
            }),
        }
    }

    #[test]
    fn entry_load_of_rw_buffer_is_varying_when_fragstore_scaled_residual_precedes_barrier() {
        // FragStore's `to` is a different buffer; the ScaledResidual epilogue
        // still mutates `state` via simdgroup_store before the barrier.
        let program =
            single_workgroup_rw_program(vec![frag_store_scaled_residual_to_state(), Stmt::Barrier]);
        let facts = analyze_stage(&program, 0);
        assert_eq!(
            facts.of_entry_expr(&buffer_load("state", lit(1))),
            Uniformity::Varying
        );
        assert!(!facts.single_workgroup_rw_buffers.contains("state"));
    }

    #[test]
    fn entry_load_of_rw_buffer_is_varying_when_write_has_no_barrier() {
        let program = single_workgroup_rw_program(vec![store_state(1, 1)]);
        let facts = analyze_stage(&program, 0);
        assert_eq!(
            facts.of_entry_expr(&buffer_load("state", lit(1))),
            Uniformity::Varying
        );
        assert!(!facts.single_workgroup_rw_buffers.contains("state"));
    }
}
