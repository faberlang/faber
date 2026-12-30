//! Load vectorization of proven unit-stride walks, once for every printer.
//!
//! A serial loop of a lane body that reads `buffer[base + k]` while its counter
//! `k` steps by one walks the buffer's last axis in unit stride. When the
//! compiler has proven each of those reads in range (the checker's
//! `ProvenIndex`), the walk is read four elements at a time: the loop is
//! split into a **vector loop**, which runs while a whole group of four
//! iterations is left. For the newly supported types a two-wide loop follows,
//! then the original loop runs the tail. Each group loads once per walk and
//! its copies of the body read the lanes with `Extract`.
//!
//! # What is proven, and what is never assumed
//!
//! * **In range.** A load joins a walk only when the lowering recorded its
//!   index as proven in range ([`ReadFacts`]) and never as unproven. A vector
//!   load then reads four elements that the scalar loads would each read. A
//!   read the scalar body would not reach (an earlier copy returned or
//!   faulted) is still in range, and a load has no effect: no fault changes.
//! * **Unit stride.** The loop's condition is `k < end` over a loop-invariant
//!   `end`; its only write to `k` is the last statement of the body, `k + 1`
//!   (the step is a variable that holds the literal `1`); and the load's index
//!   resolves to `base + k` with `base` invariant in the loop.
//! * **No stale reads.** A buffer the loop stores into (at any depth) is never
//!   vectorized: the load would move ahead of the store.
//! * **Nothing read ahead of a guard.** A load joins a walk only when no
//!   statement before it in the iteration can return or fault: the proof that
//!   a read is in range may rest on such a guard, and the group reads ahead of
//!   it. (A return after the load does not matter: the load is in range
//!   wherever the iteration is reached, and a load has no effect.)
//! * **No lost header.** The vector loop does not run the loop header, so the
//!   header may hold only pure temporaries of the condition, none of which
//!   reads a variable it writes.
//! * **No overflow.** The test that a whole group is left never forms
//!   `counter + 3`, which overflows near the top of the range.
//! * **No lost exits.** A body with a `Break` of its own loop is left alone,
//!   because a copy that broke would hand the rest of the walk to the tail
//!   loop.
//! * **Alignment.** A group's first element is aligned to the vector (an
//!   [`AlignFact::Bytes`] of element size times group width) only when the
//!   buffer parameter proves that alignment and `base` and the counter start
//!   are multiples of the group width. A four-wide load of an 8-byte cell
//!   whose parameter proves 16 bytes, but not 32, keeps `Bytes(16)` when
//!   `base` and the start are even: each 128-bit half is aligned, and the
//!   fact does not claim 32. A weaker or missing proof stays `Element`, which
//!   a printer prints as it can prove: Metal as a packed vector load, the
//!   others as one element load per lane.
//!
//! Only `f32`, `f64`, `i32`, `u32`, `i64`, `u64`, `i16`, `u16`, `i8`, `u8`,
//! `f16`, and `bf16` cells are walked.
//! Other forms are left exactly as the body lowering wrote them.

use super::body::{Bindings, IndexBounds, LoweringFacts};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Place, StorePolicy};
use radix_kir::param::{AlignFact, Param};
use radix_kir::range::{Facts, block_exits_arm};
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{Block, Expr, FAULT_FATAL_BOUNDS, Launch, ScalarType, Stmt, VarId};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Elements per vector load.
const GROUP: i128 = 4;

/// The largest loop body the vectorizing unroller replays per lane of a group.
///
/// Each vector loop copies the whole body once per lane of its group, so a
/// body over this count (or any body that itself loops) stays scalar: the
/// copy would multiply code size and live register pressure by the group
/// width to save at most three scalar loads per walk and iteration
/// (`PERF`, prior work). Elementwise bodies are a handful of statements, and
/// 4-way tiled multi-row inner loops (e.g. 4-row dot products or weighted
/// accumulations over 2D slices) sit around 70-95 statements; nested-loop
/// group kernels are excluded by `body_has_nested_loop` and sit far above it.
const UNROLL_BODY_STATEMENTS: usize = 128;

/// Which tensor reads the lowering proved in range, and which it did not.
///
/// A read is named by its buffer and the variable that holds its index. A read
/// whose index is not a variable is never recorded and never joins a walk, and
/// a name with both a proven and an unproven read counts as unproven.
#[derive(Debug, Default)]
pub(super) struct ReadFacts {
    proven: HashSet<(String, VarId)>,
    unproven: HashSet<(String, VarId)>,
}

impl ReadFacts {
    pub(super) fn record(&mut self, buffer: &str, index: &Expr, proven: bool) {
        let Expr::Var(var) = index else {
            return;
        };
        let key = (buffer.to_owned(), *var);
        if proven {
            self.proven.insert(key);
        } else {
            self.unproven.insert(key);
        }
    }

    fn is_proven(&self, buffer: &str, var: VarId) -> bool {
        let key = (buffer.to_owned(), var);
        self.proven.contains(&key) && !self.unproven.contains(&key)
    }

    fn promote(&mut self, key: &(String, VarId)) {
        self.unproven.remove(key);
        self.proven.insert(key.clone());
    }

    /// Refresh [`ReadFacts`] from post-simplify KIR interval proofs before load
    /// vectorization runs.
    ///
    /// WHY: Body lowering records [`ReadFacts`] before KIR simplification (`simplify.rs`),
    /// so reads whose bounds checks are later eliminated by KIR interval proofs
    /// (from `assumptions`, specialization, or `assert`s) remain marked unproven.
    ///
    /// EDGE: Uses `analyze_without_checks_with_assumptions` and declines to push flow
    /// guards from surviving `FAULT_FATAL_BOUNDS` checks so un-eliminated checks
    /// never self-prove; only plain scalar-element buffers are promoted.
    pub(super) fn refresh(
        &mut self,
        body: &Block,
        params: &[Param],
        launch: &Launch,
        assumptions: &[Expr],
        bindings: &Bindings,
    ) {
        if self.unproven.is_empty() {
            return;
        }
        let Some(counts) = scalar_checked_counts(bindings) else {
            return;
        };
        let facts =
            Facts::analyze_without_checks_with_assumptions(body, params, Some(launch), assumptions);
        let mut walk = ReadRefreshWalk {
            facts,
            counts,
            unproven: &self.unproven,
            seen_proven: HashSet::new(),
            seen_failed: HashSet::new(),
        };
        walk.walk_block(body);
        let ReadRefreshWalk {
            seen_proven,
            seen_failed,
            ..
        } = walk;
        for key in seen_proven {
            if !seen_failed.contains(&key) {
                self.promote(&key);
            }
        }
    }
}

impl LoweringFacts {
    pub(super) fn refresh_reads(
        &mut self,
        body: &Block,
        params: &[Param],
        launch: &Launch,
        assumptions: &[Expr],
        bindings: &Bindings,
    ) {
        self.reads
            .refresh(body, params, launch, assumptions, bindings);
    }
}

fn scalar_checked_counts(bindings: &Bindings) -> Option<HashMap<String, Expr>> {
    let counts = match &bindings.policy.bounds {
        IndexBounds::Checked(counts) => counts,
        IndexBounds::Printer | IndexBounds::Unchecked => return None,
    };
    let mut out = HashMap::new();
    for buffer in bindings.buffers.map.values() {
        if buffer.packed.is_none()
            && buffer.lanes.is_none()
            && buffer.record.is_none()
            && let Some(count) = counts.get(&buffer.name)
        {
            out.insert(buffer.name.clone(), count.clone());
        }
    }
    Some(out)
}

fn is_bounds_check_arm(block: &Block) -> bool {
    matches!(
        block.last(),
        Some(Stmt::Fault(record))
            if record.code == FAULT_FATAL_BOUNDS && record.detail.is_some()
    )
}

struct ReadRefreshWalk<'a> {
    facts: Facts,
    counts: HashMap<String, Expr>,
    unproven: &'a HashSet<(String, VarId)>,
    seen_proven: HashSet<(String, VarId)>,
    seen_failed: HashSet<(String, VarId)>,
}

impl ReadRefreshWalk<'_> {
    fn walk_block(&mut self, block: &Block) {
        let mut marks = Vec::new();
        for stmt in block {
            self.walk_stmt(stmt, &mut marks);
        }
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
    }

    fn walk_stmt(&mut self, stmt: &Stmt, marks: &mut Vec<radix_kir::range::GuardMark>) {
        match stmt {
            Stmt::Let { var, value } => {
                self.check_expr(value);
                self.facts.pin_let(*var, value);
            }
            Stmt::Assign { var, value } => self.walk_assign(*var, value),
            Stmt::Store {
                target,
                value,
                width: _,
                policy: _,
                align: _,
            } => {
                self.check_expr(target.index());
                self.check_expr(value);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => self.walk_if(cond, then_block, else_block, marks),
            Stmt::For {
                var,
                from,
                to,
                step: _,
                law: _,
                body,
            } => self.walk_for(*var, from, to, body),
            Stmt::Loop { body } => {
                let snap = self.facts.snapshot_flow();
                self.facts.invalidate_assigned_in(body);
                self.walk_block(body);
                self.facts.restore_flow(snap);
                self.facts.invalidate_assigned_in(body);
            }
            Stmt::Atomic {
                op: _,
                target,
                value,
                expected,
                scope: _,
                order: _,
                result: _,
            } => {
                self.check_expr(target.index());
                self.check_expr(value);
                if let Some(exp) = expected {
                    self.check_expr(exp);
                }
            }
            Stmt::Fold(fold) => self.check_expr(&fold.domain.elem),
            Stmt::Scan(scan) => {
                self.check_expr(&scan.domain.elem);
                self.check_expr(scan.output.index());
            }
            Stmt::FragFill {
                frag: _,
                spec: _,
                value,
            } => self.check_expr(value),
            Stmt::FragLoad {
                frag: _,
                spec: _,
                from,
                pitch,
                transpose: _,
            } => {
                self.check_expr(from.index());
                self.check_expr(pitch);
            }
            Stmt::FragStore {
                frag: _,
                to,
                pitch,
                epilogue,
            } => {
                self.check_expr(to.index());
                self.check_expr(pitch);
                if let Some(epi) = epilogue {
                    for place in epi.places() {
                        self.check_expr(place.index());
                    }
                    for expr in epi.exprs() {
                        self.check_expr(expr);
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
                self.check_expr(a.index());
                self.check_expr(b.index());
                self.check_expr(c.index());
                self.check_expr(m);
                self.check_expr(n);
                self.check_expr(k);
                self.check_expr(tile_row);
                self.check_expr(tile_col);
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    self.check_expr(detail);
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

    fn walk_assign(&mut self, var: VarId, value: &Expr) {
        self.check_expr(value);
        let (lo, hi) = self.facts.range(value);
        if lo.is_some() && lo == hi {
            self.facts.record_flow_assign(var, value);
        } else {
            self.facts.invalidate_flow_var(var);
            if let Expr::Var(src) = value
                && *src != var
            {
                self.facts.pin_let(var, value);
            }
        }
    }

    fn walk_if(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        else_block: &Block,
        marks: &mut Vec<radix_kir::range::GuardMark>,
    ) {
        self.check_expr(cond);
        let then_snap = self.facts.snapshot_flow();
        let then_mark = self.facts.push_flow_guard(cond, true);
        self.walk_block(then_block);
        self.facts.pop_guards(then_mark);
        self.facts.restore_flow(then_snap);

        let else_snap = self.facts.snapshot_flow();
        let else_mark = self.facts.push_flow_guard(cond, false);
        self.walk_block(else_block);
        self.facts.pop_guards(else_mark);
        self.facts.restore_flow(else_snap);

        let then_exits = block_exits_arm(then_block);
        let else_exits = block_exits_arm(else_block);
        if !then_exits {
            self.facts.invalidate_assigned_in(then_block);
        }
        if !else_exits {
            self.facts.invalidate_assigned_in(else_block);
        }
        if then_exits && !else_exits && !is_bounds_check_arm(then_block) {
            marks.push(self.facts.push_flow_guard(cond, false));
        } else if else_exits && !then_exits && !is_bounds_check_arm(else_block) {
            marks.push(self.facts.push_flow_guard(cond, true));
        }
    }

    fn walk_for(&mut self, var: VarId, from: &Expr, to: &Expr, body: &Block) {
        self.check_expr(from);
        self.check_expr(to);
        let snap = self.facts.snapshot_flow();
        self.facts.invalidate_assigned_in(body);
        let mark = self.facts.push_for_guard(var, from, to);
        self.walk_block(body);
        self.facts.pop_guards(mark);
        self.facts.restore_flow(snap);
        self.facts.invalidate_assigned_in(body);
        self.facts.invalidate_flow_var(var);
    }

    fn check_expr(&mut self, expr: &Expr) {
        self.check_load(expr);
        for child in expr.children() {
            self.check_expr(child);
        }
    }

    fn check_load(&mut self, expr: &Expr) {
        let Expr::Load {
            from: Place::Buffer { param, index },
            width: AccessWidth::W1,
            align: _,
        } = expr
        else {
            return;
        };
        let Some((var, _)) = slp::unwrap_slab_load_index(param, index) else {
            return;
        };
        let Some(extent) = self.counts.get(param) else {
            return;
        };
        let key = (param.clone(), var);
        if !self.unproven.contains(&key) {
            return;
        }
        let var_expr = Expr::Var(var);
        if self.facts.proven_index(&var_expr, extent) {
            self.seen_proven.insert(key);
        } else {
            self.seen_failed.insert(key);
        }
    }
}

pub(super) use advice::DeclinedVectorization;
pub use advice::VectorizeDeclineReason;

/// `body` with every proven unit-stride walk read through vector loads.
#[cfg(test)]
pub(super) fn vectorize(body: Block, facts: &ReadFacts, params: &[Param]) -> Block {
    vectorize_with_zero_slab_origins(body, facts, params, &HashSet::new())
}

#[cfg(test)]
pub(super) fn vectorize_with_zero_slab_origins(
    body: Block,
    facts: &ReadFacts,
    params: &[Param],
    zero_slab_origins: &HashSet<String>,
) -> Block {
    vectorize_with_advisories(body, facts, params, zero_slab_origins).0
}

pub(super) fn vectorize_with_advisories(
    body: Block,
    facts: &ReadFacts,
    params: &[Param],
    zero_slab_origins: &HashSet<String>,
) -> (Block, Vec<DeclinedVectorization>) {
    let elems = params
        .iter()
        .filter_map(|param| match param {
            Param::Buffer {
                name,
                elem: ElemType::Value(Type::Scalar(scalar)),
                ..
            } if matches!(
                scalar,
                ScalarType::F32
                    | ScalarType::F64
                    | ScalarType::I32
                    | ScalarType::U32
                    | ScalarType::I64
                    | ScalarType::U64
                    | ScalarType::I16
                    | ScalarType::U16
                    | ScalarType::I8
                    | ScalarType::U8
                    | ScalarType::F16
                    | ScalarType::Bf16
            ) =>
            {
                Some((name.clone(), *scalar))
            }
            _ => None,
        })
        .collect();
    let aligns = params
        .iter()
        .filter_map(|param| match param {
            Param::Buffer { name, align, .. } => Some((name.clone(), *align)),
            _ => None,
        })
        .collect();
    let mut cx = Cx {
        facts,
        elems,
        aligns,
        var_types: HashMap::new(),
        next: 0,
        declined: Vec::new(),
    };
    cx.scan(&body);
    cx.next += 1;
    let body = cx.block(body);
    let declined = cx.declined;
    let body = slp::coalesce(body, facts, params, zero_slab_origins, &mut cx.next);
    (body, declined)
}

struct Cx<'a> {
    facts: &'a ReadFacts,
    /// The supported buffers.
    elems: HashMap<String, ScalarType>,
    /// Proven alignment of each buffer base.
    aligns: HashMap<String, AlignFact>,
    /// The declared type of each mutable local.
    var_types: HashMap<VarId, Type>,
    /// The next unused variable id.
    next: u32,
    /// Counted-loop scalar-buffer walks that declined load widening.
    declined: Vec<DeclinedVectorization>,
}

/// The values the straight-line statements of one loop iteration give the
/// variables they bind, as expressions over what is invariant or carried.
#[derive(Default, Clone)]
struct Env {
    values: HashMap<VarId, Expr>,
}

impl Env {
    fn subst(&self, expr: &Expr) -> Option<Expr> {
        map_expr(expr, &mut |e| match e {
            Expr::Var(var) => self.values.get(var).cloned(),
            _ => None,
        })
    }
}

/// What a loop's body does, at any depth.
#[derive(Default)]
struct Summary {
    /// Variables bound by a `Let` or written by an `Assign`, with the number
    /// of `Assign`s each gets.
    assigns: HashMap<VarId, u32>,
    /// The loop's `Let`s, in id order: fresh ids are handed out while copying
    /// the body, so the walk's printed variables must not follow a hash order.
    lets: BTreeSet<VarId>,
    /// Buffers stored into.
    stored: HashSet<String>,
}

impl Summary {
    /// Whether the loop writes or binds `var`.
    fn writes(&self, var: VarId) -> bool {
        self.assigns.contains_key(&var) || self.lets.contains(&var)
    }
}

/// One walk: loads of `param` at `base + k`.
struct Walk {
    param: String,
    base: Expr,
    wrapping: bool,
    /// The variable that holds the group's vector load.
    var: VarId,
}

impl Cx<'_> {
    fn scan(&mut self, block: &Block) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                    self.next = self.next.max(var.0);
                    self.scan_expr(value);
                }
                Stmt::Var { var, ty } => {
                    self.next = self.next.max(var.0);
                    self.var_types.insert(*var, ty.clone());
                }
                Stmt::Store { target, value, .. } => {
                    self.scan_expr(target.index());
                    self.scan_expr(value);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    self.scan_expr(cond);
                    self.scan(then_block);
                    self.scan(else_block);
                }
                Stmt::Loop { body } => self.scan(body),
                Stmt::For {
                    var,
                    from,
                    to,
                    body,
                    ..
                } => {
                    self.next = self.next.max(var.0);
                    self.scan_expr(from);
                    self.scan_expr(to);
                    self.scan(body);
                }
                Stmt::Fault(record) => {
                    if let Some(detail) = &record.detail {
                        self.scan_expr(detail);
                    }
                }
                _ => {}
            }
        }
    }

    fn scan_expr(&mut self, expr: &Expr) {
        if let Expr::Var(var) = expr {
            self.next = self.next.max(var.0);
        }
        for child in expr.children() {
            self.scan_expr(child);
        }
    }

    fn fresh(&mut self) -> VarId {
        let var = VarId(self.next);
        self.next += 1;
        var
    }

    /// Process `block` and everything nested in it, putting the vector loop of
    /// each vectorizable loop in front of it.
    fn block(&mut self, block: Block) -> Block {
        let mut out: Block = Vec::with_capacity(block.len());
        for stmt in block {
            match stmt {
                Stmt::Loop { body } => {
                    // PERF: the vector loop replays the body once per lane, so
                    // a body that is itself large or loops (its whole inner
                    // body would be copied group-width times) stays scalar and
                    // the original loop reads its walk one element at a time.
                    let splittable = body_statements(&body) <= UNROLL_BODY_STATEMENTS
                        && !body_has_nested_loop(&body);
                    let wide = splittable
                        .then(|| self.vector_loop(&out, &body, 4))
                        .flatten();
                    let pair = splittable
                        .then(|| self.vector_loop(&out, &body, 2))
                        .flatten();
                    advice::diagnose_loop_declines(
                        &out,
                        &body,
                        splittable,
                        wide.as_ref(),
                        pair.as_ref(),
                        self.facts,
                        &self.elems,
                        &self.var_types,
                        &mut self.declined,
                    );
                    if let Some(vector) = wide {
                        out.push(vector);
                    }
                    if let Some(vector) = pair {
                        out.push(vector);
                    }
                    let body = self.block(body);
                    out.push(Stmt::Loop { body });
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let then_block = self.block(then_block);
                    let else_block = self.block(else_block);
                    out.push(Stmt::If {
                        cond,
                        then_block,
                        else_block,
                    });
                }
                other => out.push(other),
            }
        }
        out
    }

    /// Bind what `stmt` gives its variable in `env`: a `Let`, or the one
    /// `Assign` of a variable this iteration writes once (never the counter).
    fn bind(
        &self,
        env: &mut Env,
        stmt: &Stmt,
        summary: &Summary,
        counter: Option<VarId>,
    ) -> Option<()> {
        match stmt {
            Stmt::Let { var, value } => {
                let value = env.subst(value)?;
                env.values.insert(*var, value);
            }
            Stmt::Assign { var, value }
                if Some(*var) != counter && summary.assigns.get(var) == Some(&1) =>
            {
                let value = env.subst(value)?;
                env.values.insert(*var, value);
            }
            _ => {}
        }
        Some(())
    }

    /// The vector loop of the loop `body` that follows `before`, when it is a
    /// proven unit-stride walk.
    fn vector_loop(&mut self, before: &[Stmt], body: &Block, group_size: i128) -> Option<Stmt> {
        // The shape the lane lowering writes: the condition's temporaries,
        // then `if cond { body; step } else { break }`.
        let (
            Stmt::If {
                cond,
                then_block,
                else_block,
            },
            pre,
        ) = body.split_last()?
        else {
            return None;
        };
        if else_block.as_slice() != [Stmt::Break] {
            return None;
        }
        let (step, then) = then_block.split_last()?;
        let mut summary = Summary::default();
        if !summarize(body, &mut summary) || breaks_own_loop(then_block) {
            return None;
        }

        // The condition: `counter < end`, over what the loop does not write.
        let mut env = Env::default();
        let mut pre_defs = HashSet::new();
        for stmt in pre {
            let (Stmt::Let { var, .. } | Stmt::Assign { var, .. }) = stmt else {
                return None;
            };
            pre_defs.insert(*var);
            self.bind(&mut env, stmt, &summary, None)?;
        }
        let Expr::Compare(CompareOp::Lt, counter, end) = env.subst(cond)? else {
            return None;
        };
        let Expr::Var(counter) = *counter else {
            return None;
        };
        if !matches!(
            self.var_types.get(&counter),
            Some(Type::Scalar(ScalarType::I64))
        ) || !invariant(&end, &summary, counter)
        {
            return None;
        }
        // The condition's temporaries serve the condition only.
        if reads_any(then_block, &pre_defs) {
            return None;
        }
        // The vector loop does not run the header, so each header statement
        // must be a pure temporary of the condition: total arithmetic over
        // what is invariant, the counter, and the header's own earlier
        // temporaries. One that reads what it writes (a count of header
        // evaluations) or a variable the body writes would be lost, and its
        // value read after the loop would change.
        let mut defined = HashSet::new();
        for stmt in pre {
            let (Stmt::Let { var, value } | Stmt::Assign { var, value }) = stmt else {
                return None;
            };
            if !header_pure(value, &summary, counter, &defined) {
                return None;
            }
            defined.insert(*var);
        }

        // The step: the body's last statement, `counter = counter + 1`, the
        // counter's only write.
        let Stmt::Assign { var, value } = step else {
            return None;
        };
        if *var != counter || summary.assigns.get(&counter) != Some(&1) {
            return None;
        }
        let mut step_env = env.clone();
        for stmt in then {
            self.bind(&mut step_env, stmt, &summary, Some(counter))?;
        }
        let Expr::Arith(ArithOp::Add, a, b) = step_env.subst(value)? else {
            return None;
        };
        if *a != Expr::Var(counter) || !is_one(&b, before, &summary) {
            return None;
        }
        let start = match last_assign(before, counter) {
            LastAssign::Top(Expr::Const(Constant::Int { value, .. })) => Some(*value),
            _ => None,
        };
        let start_aligned = start.is_some_and(|value| value % group_size == 0);

        // The walks: loads the iteration makes unconditionally.
        let mut walks: Vec<Walk> = Vec::new();
        // Once a statement may return or fault, what follows it is conditional
        // on a guard (the proof that a read is in range may rest on that
        // guard): no later load joins a walk, and the group never reads ahead
        // of it.
        let mut exited = false;
        for stmt in then {
            for expr in direct_exprs(stmt) {
                if exited {
                    break;
                }
                let mut loads = Vec::new();
                visit_loads(expr, &mut |load| loads.push(load.clone()));
                for load in loads {
                    let Some((param, base, wrapping)) =
                        self.classify(&load, &env, &summary, counter)
                    else {
                        continue;
                    };
                    if !walks
                        .iter()
                        .any(|w| w.param == param && w.base == base && w.wrapping == wrapping)
                    {
                        walks.push(Walk {
                            param,
                            base,
                            wrapping,
                            var: VarId(u32::MAX),
                        });
                    }
                }
            }
            exited |= may_exit(stmt);
            self.bind(&mut env, stmt, &summary, Some(counter))?;
        }
        if walks.is_empty()
            || (group_size == 2
                && !walks.iter().any(|walk| {
                    matches!(
                        self.elems[&walk.param],
                        ScalarType::F64
                            | ScalarType::U32
                            | ScalarType::I64
                            | ScalarType::U64
                            | ScalarType::I16
                            | ScalarType::U16
                            | ScalarType::I8
                            | ScalarType::U8
                            | ScalarType::F16
                            | ScalarType::Bf16
                    )
                }))
        {
            return None;
        }
        for walk in &mut walks {
            walk.var = self.fresh();
        }

        let defs = alignment_defs(before, body);
        let types: HashMap<_, _> = before
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Var {
                    var,
                    ty: Type::Scalar(ty),
                } => Some((*var, *ty)),
                _ => None,
            })
            .collect();

        // The group: one vector load per walk, then one body copy per lane.
        let mut group: Block = Vec::new();
        for walk in &walks {
            let elem_bytes = self.elems[&walk.param].size_bytes();
            let bytes = group_size as u32 * elem_bytes;
            let proven = match self.aligns.get(&walk.param) {
                Some(AlignFact::Bytes(n)) => *n,
                _ => 0,
            };
            let group_index = start_aligned
                && multiple_of(&walk.base, &defs, &types, &mut HashSet::new(), group_size);
            // A 64-bit W4 is two 16-byte pairs. `Bytes(16)` covers each pair
            // when the index is even; a multiple of 32 stays the stronger fact.
            let pair_aligned = group_size == 4
                && elem_bytes == 8
                && proven >= 16
                && proven.is_multiple_of(16)
                && start.is_some_and(|value| value.rem_euclid(2) == 0)
                && multiple_of(&walk.base, &defs, &types, &mut HashSet::new(), 2);
            let align = if proven != 0 && proven.is_multiple_of(bytes) && group_index {
                AlignFact::Bytes(bytes)
            } else if pair_aligned {
                AlignFact::Bytes(16)
            } else {
                AlignFact::Element
            };
            let index = if !walk.wrapping
                && matches!(walk.base, Expr::Const(Constant::Int { value: 0, .. }))
            {
                Expr::Var(counter)
            } else if walk.wrapping {
                expr::wrap_add(walk.base.clone(), Expr::Var(counter))
            } else {
                expr::add(walk.base.clone(), Expr::Var(counter))
            };
            group.push(Stmt::Let {
                var: walk.var,
                value: Expr::Load {
                    from: Place::Buffer {
                        param: walk.param.clone(),
                        index: Box::new(index),
                    },
                    width: if group_size == 4 {
                        AccessWidth::W4
                    } else {
                        AccessWidth::W2
                    },
                    align,
                },
            });
        }
        let mut pre_env = Env::default();
        for stmt in pre {
            self.bind(&mut pre_env, stmt, &summary, None)?;
        }
        for lane in 0..group_size as u8 {
            group.extend(self.copy(then_block, lane, &walks, &pre_env, &summary, counter)?);
        }
        // A whole group is left: compare `counter < end - (group_size - 1)`
        // behind a guard that prevents the subtraction overflowing.
        let min = i128::from(i64::MIN);
        let room = expr::gt(
            (*end).clone(),
            expr::lit_int(ScalarType::I64, min + group_size - 1),
        );
        let fits = expr::lt(
            Expr::Var(counter),
            expr::sub(*end, expr::lit_int(ScalarType::I64, group_size - 1)),
        );
        Some(Stmt::If {
            cond: room,
            then_block: vec![Stmt::Loop {
                body: vec![Stmt::If {
                    cond: fits,
                    then_block: group,
                    else_block: vec![Stmt::Break],
                }],
            }],
            else_block: vec![],
        })
    }

    /// The walk a load belongs to: its buffer and the invariant base, when the
    /// load is proven in range and its index is `base + counter`.
    fn classify(
        &self,
        load: &Expr,
        env: &Env,
        summary: &Summary,
        counter: VarId,
    ) -> Option<(String, Expr, bool)> {
        let Expr::Load {
            from: Place::Buffer { param, index },
            width: AccessWidth::W1,
            ..
        } = load
        else {
            return None;
        };
        let Expr::Var(index_var) = index.as_ref() else {
            return None;
        };
        if !self.facts.is_proven(param, *index_var)
            || !self.elems.contains_key(param)
            || summary.stored.contains(param)
        {
            return None;
        }
        let substituted = env.subst(index)?;
        let (base, wrapping) = decompose_unit_stride(&substituted, counter, summary)?;
        Some((param.clone(), base, wrapping))
    }

    /// One copy of the iteration's statements for `lane`: the loads of a walk
    /// read the group's vector, and every `Let` binds a fresh variable.
    fn copy(
        &mut self,
        block: &Block,
        lane: u8,
        walks: &[Walk],
        pre_env: &Env,
        summary: &Summary,
        counter: VarId,
    ) -> Option<Block> {
        let mut renames = HashMap::new();
        for var in &summary.lets {
            renames.insert(*var, self.fresh());
        }
        let this = &*self;
        let mut env = pre_env.clone();
        let mut out = Vec::with_capacity(block.len());
        for stmt in block {
            let mut top = |e: &Expr| -> Option<Expr> {
                if let Some((param, base, wrapping)) = this.classify(e, &env, summary, counter) {
                    let walk = walks
                        .iter()
                        .find(|w| w.param == param && w.base == base && w.wrapping == wrapping)?;
                    return Some(Expr::Extract {
                        vector: Box::new(Expr::Var(walk.var)),
                        lane,
                    });
                }
                rename(e, &renames)
            };
            out.push(map_stmt(stmt, &mut top, &renames)?);
            this.bind(&mut env, stmt, summary, Some(counter))?;
        }
        Some(out)
    }
}

/// `e` with a renamed variable, when `e` is one.
fn rename(e: &Expr, renames: &HashMap<VarId, VarId>) -> Option<Expr> {
    match e {
        Expr::Var(var) => renames.get(var).map(|new| Expr::Var(*new)),
        _ => None,
    }
}

/// Whether `before` leaves `var` holding the literal one: the last top-level
/// write is a constant one and no nested statement writes it after that, and
/// the loop does not write it.
fn is_one(step: &Expr, before: &[Stmt], summary: &Summary) -> bool {
    match step {
        Expr::Const(Constant::Int { value: 1, .. }) => true,
        Expr::Var(var) => {
            !summary.writes(*var)
                && matches!(
                    last_assign(before, *var),
                    LastAssign::Top(Expr::Const(Constant::Int { value: 1, .. }))
                )
        }
        _ => false,
    }
}

/// The last write of `var` in `before`.
enum LastAssign<'a> {
    /// No statement writes `var`.
    Never,
    /// The last write is a top-level assignment, holding this value.
    Top(&'a Expr),
    /// A nested statement writes `var`.
    Nested,
}

/// The last write of `var` in `before`: [`LastAssign::Never`] when none, [`LastAssign::Top`] with
/// the assigned value when the last is a top-level assignment, and [`LastAssign::Nested`] when a
/// nested statement writes it.
fn last_assign<'a>(before: &'a [Stmt], var: VarId) -> LastAssign<'a> {
    for stmt in before.iter().rev() {
        match stmt {
            Stmt::Assign { var: v, value } if *v == var => return LastAssign::Top(value),
            Stmt::If { .. } | Stmt::Loop { .. } if writes_var(stmt, var) => {
                return LastAssign::Nested;
            }
            _ => {}
        }
    }
    LastAssign::Never
}

fn writes_var(stmt: &Stmt, var: VarId) -> bool {
    match stmt {
        Stmt::Assign { var: v, .. } => *v == var,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => then_block
            .iter()
            .chain(else_block)
            .any(|s| writes_var(s, var)),
        Stmt::Loop { body } => body.iter().any(|s| writes_var(s, var)),
        _ => false,
    }
}

/// Decompose an additive index expression into `(invariant_base, wrapping)`
/// for a unit-stride walk on `counter`, reassociating nested invariant offsets
/// such as `(row * stride) + (col_base + counter)` into `((row * stride) + col_base) + counter`.
fn decompose_unit_stride(expr: &Expr, counter: VarId, summary: &Summary) -> Option<(Expr, bool)> {
    match expr {
        Expr::Var(var) if *var == counter => Some((expr::lit_int(ScalarType::I64, 0), false)),
        Expr::Arith(op @ (ArithOp::Add | ArithOp::WrapAdd), a, b) => {
            let wrap = *op == ArithOp::WrapAdd;
            if **b == Expr::Var(counter) && invariant(a, summary, counter) {
                return Some((a.as_ref().clone(), wrap));
            }
            if **a == Expr::Var(counter) && invariant(b, summary, counter) {
                return Some((b.as_ref().clone(), wrap));
            }
            if invariant(a, summary, counter)
                && let Some((inner_base, inner_wrap)) = decompose_unit_stride(b, counter, summary)
                && inner_wrap == wrap
            {
                let base = if matches!(inner_base, Expr::Const(Constant::Int { value: 0, .. })) {
                    a.as_ref().clone()
                } else {
                    Expr::Arith(*op, a.clone(), Box::new(inner_base))
                };
                return Some((base, wrap));
            }
            if invariant(b, summary, counter)
                && let Some((inner_base, inner_wrap)) = decompose_unit_stride(a, counter, summary)
                && inner_wrap == wrap
            {
                let base = if matches!(inner_base, Expr::Const(Constant::Int { value: 0, .. })) {
                    b.as_ref().clone()
                } else {
                    Expr::Arith(*op, b.clone(), Box::new(inner_base))
                };
                return Some((base, wrap));
            }
            None
        }
        _ => None,
    }
}

/// Fill `summary` from `block`; `false` when it holds a statement the lane
/// lowering does not write.
fn summarize(block: &Block, summary: &mut Summary) -> bool {
    block.iter().all(|stmt| match stmt {
        Stmt::Let { var, .. } => {
            summary.lets.insert(*var);
            true
        }
        Stmt::Assign { var, .. } => {
            *summary.assigns.entry(*var).or_insert(0) += 1;
            true
        }
        Stmt::Store { target, .. } => {
            summary.stored.insert(target.name().to_owned());
            true
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => summarize(then_block, summary) && summarize(else_block, summary),
        Stmt::Loop { body } => summarize(body, summary),
        Stmt::Break | Stmt::Return | Stmt::Fault(_) => true,
        _ => false,
    })
}

/// Whether `stmt` holds a `Return` or a `Fault` at any depth.
fn may_exit(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Return | Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => then_block.iter().chain(else_block).any(may_exit),
        Stmt::Loop { body } => body.iter().any(may_exit),
        _ => false,
    }
}

/// The statement count a vector loop would replay once per lane of its group.
///
/// A statement is one unit whatever it binds; a fold is one statement on the
/// same terms. The count measures the copy cost, not the printer's output
/// size, and it is deterministic and target-independent.
fn body_statements(block: &Block) -> usize {
    block
        .iter()
        .map(|stmt| {
            1 + match stmt {
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => body_statements(then_block) + body_statements(else_block),
                Stmt::Loop { body } => body_statements(body),
                Stmt::For { body, .. } => body_statements(body),
                _ => 0,
            }
        })
        .sum()
}

/// Whether the body loops at any depth: each vector lane would then replay
/// the whole inner loop, so the walk stays scalar. A loop statement counts
/// whatever its body holds.
fn body_has_nested_loop(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Loop { .. } | Stmt::For { .. } => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => body_has_nested_loop(then_block) || body_has_nested_loop(else_block),
        _ => false,
    })
}

/// Whether `block` has a `Break` that leaves the loop it is the body of (one
/// in a nested loop leaves that loop).
fn breaks_own_loop(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Break => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => breaks_own_loop(then_block) || breaks_own_loop(else_block),
        _ => false,
    })
}

/// Whether any expression in `block` reads a variable of `vars`.
fn reads_any(block: &Block, vars: &HashSet<VarId>) -> bool {
    fn reads(expr: &Expr, vars: &HashSet<VarId>) -> bool {
        matches!(expr, Expr::Var(var) if vars.contains(var))
            || expr.children().into_iter().any(|child| reads(child, vars))
    }
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => reads(value, vars),
        Stmt::Store { target, value, .. } => reads(target.index(), vars) || reads(value, vars),
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => reads(cond, vars) || reads_any(then_block, vars) || reads_any(else_block, vars),
        Stmt::Loop { body } => reads_any(body, vars),
        Stmt::Fault(record) => record.detail.as_ref().is_some_and(|d| reads(d, vars)),
        _ => false,
    })
}

/// The expressions a statement evaluates on every pass over it (not those of
/// the statements nested in it).
fn direct_exprs(stmt: &Stmt) -> Vec<&Expr> {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => vec![value],
        Stmt::Store { target, value, .. } => vec![target.index(), value],
        Stmt::If { cond, .. } => vec![cond],
        _ => Vec::new(),
    }
}

/// Call `f` on every load `expr` makes unconditionally. The arms of a
/// `Select` and the right operand of a boolean `and` or `or` are not visited.
fn visit_loads(expr: &Expr, f: &mut dyn FnMut(&Expr)) {
    match expr {
        Expr::Load { .. } => f(expr),
        Expr::Select { cond, .. } => visit_loads(cond, f),
        Expr::Arith(ArithOp::And | ArithOp::Or, a, _) => visit_loads(a, f),
        _ => {
            for child in expr.children() {
                visit_loads(child, f);
            }
        }
    }
}

/// Whether `expr` is invariant in the loop: it reads no variable the loop
/// writes (or the counter), no memory, and is plain integer arithmetic.
fn invariant(expr: &Expr, summary: &Summary, counter: VarId) -> bool {
    match expr {
        Expr::Const(_) | Expr::ScalarOf(_) | Expr::FieldOf { .. } | Expr::ExtentOf { .. } => true,
        Expr::Var(var) => *var != counter && !summary.writes(*var),
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, a, b) => {
            invariant(a, summary, counter) && invariant(b, summary, counter)
        }
        Expr::Convert { value, .. } => invariant(value, summary, counter),
        _ => false,
    }
}

/// Whether a header expression is total and reads only the invariant, the
/// counter, and the `defined` temporaries the header wrote before it.
fn header_pure(expr: &Expr, summary: &Summary, counter: VarId, defined: &HashSet<VarId>) -> bool {
    match expr {
        Expr::Const(_) | Expr::ScalarOf(_) | Expr::FieldOf { .. } | Expr::ExtentOf { .. } => true,
        Expr::Var(var) => *var == counter || defined.contains(var) || !summary.writes(*var),
        Expr::Compare(_, a, b)
        | Expr::Arith(
            ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::And | ArithOp::Or,
            a,
            b,
        ) => header_pure(a, summary, counter, defined) && header_pure(b, summary, counter, defined),
        Expr::Convert { value, .. } | Expr::Unary(_, value) => {
            header_pure(value, summary, counter, defined)
        }
        _ => false,
    }
}

/// Collect only dominating, uniquely bound immutable locals. Any unsupported
/// statement makes the analysis conservative rather than overlooking a binder.
fn alignment_defs(before: &[Stmt], body: &Block) -> HashMap<VarId, Expr> {
    fn visit(block: &[Stmt], counts: &mut HashMap<VarId, usize>) -> bool {
        for stmt in block {
            match stmt {
                Stmt::Let { var, .. } | Stmt::Var { var, .. } | Stmt::Assign { var, .. } => {
                    *counts.entry(*var).or_default() += 1;
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !visit(then_block, counts) || !visit(else_block, counts) {
                        return false;
                    }
                }
                Stmt::Loop { body } => {
                    if !visit(body, counts) {
                        return false;
                    }
                }
                Stmt::Store { .. } | Stmt::Break | Stmt::Return | Stmt::Fault(_) => {}
                _ => return false,
            }
        }
        true
    }
    let mut counts = HashMap::new();
    if !visit(before, &mut counts) || !visit(body, &mut counts) {
        return HashMap::new();
    }
    before
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Let { var, value } if counts.get(var) == Some(&1) => Some((*var, value.clone())),
            _ => None,
        })
        .collect()
}

fn integer_type(ty: ScalarType) -> bool {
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

/// Whether `base` is a multiple of the group by its form.
///
/// This proves an element-index property only. Callers must separately prove
/// the buffer base and element size before claiming byte alignment.
pub(super) fn multiple_of_group(
    base: &Expr,
    defs: &HashMap<VarId, Expr>,
    types: &HashMap<VarId, ScalarType>,
    seen: &mut HashSet<VarId>,
) -> bool {
    multiple_of(base, defs, types, seen, GROUP)
}

fn multiple_of(
    base: &Expr,
    defs: &HashMap<VarId, Expr>,
    types: &HashMap<VarId, ScalarType>,
    seen: &mut HashSet<VarId>,
    group_size: i128,
) -> bool {
    match base {
        Expr::Const(Constant::Int { value, .. }) => value % group_size == 0,
        Expr::Var(var) => {
            if !seen.insert(*var) {
                return false;
            }
            let result = defs
                .get(var)
                .is_some_and(|value| multiple_of(value, defs, types, seen, group_size));
            seen.remove(var);
            result
        }
        Expr::Convert {
            value,
            to,
            policy: StorePolicy::Plain | StorePolicy::Wrapping | StorePolicy::Trapping,
            ..
        } if integer_type(*to) && integer_expr(value, defs, types, &mut HashSet::new()) => {
            multiple_of(value, defs, types, seen, group_size)
        }
        Expr::Arith(ArithOp::Mul, a, b) => {
            multiple_of(a, defs, types, seen, group_size)
                || multiple_of(b, defs, types, seen, group_size)
        }
        Expr::Arith(ArithOp::Add, a, b) => {
            multiple_of(a, defs, types, seen, group_size)
                && multiple_of(b, defs, types, seen, group_size)
        }
        _ => false,
    }
}

fn integer_expr(
    expr: &Expr,
    defs: &HashMap<VarId, Expr>,
    types: &HashMap<VarId, ScalarType>,
    seen: &mut HashSet<VarId>,
) -> bool {
    match expr {
        Expr::Const(Constant::Int { ty, .. }) => integer_type(*ty),
        Expr::Var(var) => {
            if !seen.insert(*var) {
                return false;
            }
            let result = types.get(var).is_some_and(|ty| integer_type(*ty))
                || defs
                    .get(var)
                    .is_some_and(|value| integer_expr(value, defs, types, seen));
            seen.remove(var);
            result
        }
        Expr::Arith(_, a, b) => {
            integer_expr(a, defs, types, seen) && integer_expr(b, defs, types, seen)
        }
        Expr::Convert { value, to, .. } => {
            integer_type(*to) && integer_expr(value, defs, types, seen)
        }
        _ => false,
    }
}

/// `expr` with `f` applied pre-order: where `f` gives a replacement it is
/// used whole, and otherwise the children are mapped. `None` when `expr` holds
/// a form the lane lowering does not write.
fn map_expr(expr: &Expr, f: &mut dyn FnMut(&Expr) -> Option<Expr>) -> Option<Expr> {
    if let Some(replacement) = f(expr) {
        return Some(replacement);
    }
    fn boxed(expr: &Expr, f: &mut dyn FnMut(&Expr) -> Option<Expr>) -> Option<Box<Expr>> {
        map_expr(expr, f).map(Box::new)
    }
    Some(match expr {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => expr.clone(),
        Expr::Unary(op, a) => Expr::Unary(*op, boxed(a, f)?),
        Expr::Arith(op, a, b) => Expr::Arith(*op, boxed(a, f)?, boxed(b, f)?),
        Expr::Fma(a, b, c) => Expr::Fma(boxed(a, f)?, boxed(b, f)?, boxed(c, f)?),
        Expr::Compare(op, a, b) => Expr::Compare(*op, boxed(a, f)?, boxed(b, f)?),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => Expr::Select {
            cond: boxed(cond, f)?,
            then: boxed(then, f)?,
            otherwise: boxed(otherwise, f)?,
        },
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => Expr::Convert {
            value: boxed(value, f)?,
            to: *to,
            policy: *policy,
            rounding: *rounding,
        },
        Expr::Math { func, args } => Expr::Math {
            func: *func,
            args: args
                .iter()
                .map(|arg| map_expr(arg, f))
                .collect::<Option<Vec<_>>>()?,
        },
        Expr::Load { from, width, align } => Expr::Load {
            from: map_place(from, f)?,
            width: *width,
            align: *align,
        },
        Expr::Extract { vector, lane } => Expr::Extract {
            vector: boxed(vector, f)?,
            lane: *lane,
        },
        _ => return None,
    })
}

fn map_place(place: &Place, f: &mut dyn FnMut(&Expr) -> Option<Expr>) -> Option<Place> {
    match place {
        Place::Buffer { param, index } => Some(Place::Buffer {
            param: param.clone(),
            index: Box::new(map_expr(index, f)?),
        }),
        _ => None,
    }
}

/// `stmt` with `top` applied to the expressions it evaluates itself and only
/// the renames to everything inside the blocks it holds; a `Let` binds its
/// renamed variable.
fn map_stmt(
    stmt: &Stmt,
    top: &mut dyn FnMut(&Expr) -> Option<Expr>,
    renames: &HashMap<VarId, VarId>,
) -> Option<Stmt> {
    fn block(block: &Block, renames: &HashMap<VarId, VarId>) -> Option<Block> {
        block
            .iter()
            .map(|stmt| map_stmt(stmt, &mut |e: &Expr| rename(e, renames), renames))
            .collect()
    }
    Some(match stmt {
        Stmt::Let { var, value } => Stmt::Let {
            var: *renames.get(var)?,
            value: map_expr(value, top)?,
        },
        Stmt::Assign { var, value } => Stmt::Assign {
            var: *var,
            value: map_expr(value, top)?,
        },
        Stmt::Store {
            target,
            value,
            width,
            policy,
            align,
        } => Stmt::Store {
            target: map_place(target, top)?,
            value: map_expr(value, top)?,
            width: *width,
            policy: *policy,
            align: *align,
        },
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => Stmt::If {
            cond: map_expr(cond, top)?,
            then_block: block(then_block, renames)?,
            else_block: block(else_block, renames)?,
        },
        Stmt::Loop { body } => Stmt::Loop {
            body: block(body, renames)?,
        },
        Stmt::Break => Stmt::Break,
        Stmt::Return => Stmt::Return,
        Stmt::Fault(record) => Stmt::Fault(radix_kir::ir::FaultRecord {
            code: record.code,
            detail: match &record.detail {
                Some(detail) => Some(map_expr(detail, top)?),
                None => None,
            },
        }),
        _ => return None,
    })
}

#[path = "vectorize_advice.rs"]
mod advice;

#[cfg(test)]
#[path = "vectorize_test.rs"]
mod tests;

#[path = "vectorize_slp.rs"]
mod slp;

#[cfg(test)]
#[path = "vectorize_slp_test.rs"]
mod slp_tests;
