//! Statements for the PTX printer.
//!
//! Control flow is structured in the IR and predicated branches here: an `If`
//! branches around its blocks, a `For` is a head label, a compare and a
//! branch, and a `Loop` is a label and a back edge.

use crate::kernel::{KernelPrinter, Local};
use crate::types::{Class, Ty};
use crate::{impossible, internal, not_yet};
use radix_kir::ir::{ArithOp, AtomicOp, MemoryOrder, Scope, UnaryOp};
use radix_kir::printer::PrintError;
use radix_kir::types::{AccessWidth, Type};
use radix_kir::{Expr, Stmt, VarId};

/// The PTX spelling of a memory order, as an atomic's `.sem` or a fence's.
fn semantics(order: MemoryOrder) -> &'static str {
    match order {
        MemoryOrder::Relaxed => "relaxed",
        MemoryOrder::Acquire => "acquire",
        MemoryOrder::Release => "release",
        MemoryOrder::AcquireRelease => "acq_rel",
    }
}

/// The PTX spelling of a scope.
fn scope(scope: Scope) -> &'static str {
    match scope {
        Scope::Workgroup => "cta",
        Scope::Device => "gpu",
    }
}

// Re-evaluating a load or subgroup operation in an arm need not produce the
// value tested before the branch; only propagate stable, scalar expressions.
fn stable_predicate(expr: &Expr) -> bool {
    match expr {
        Expr::Compare(_, a, b) => guard_without_memory(a) && guard_without_memory(b),
        Expr::Arith(ArithOp::And | ArithOp::Or, a, b) => stable_predicate(a) && stable_predicate(b),
        Expr::Unary(UnaryOp::Not, value) => stable_predicate(value),
        _ => false,
    }
}

fn guard_without_memory(expr: &Expr) -> bool {
    match expr {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => true,
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => {
            guard_without_memory(a) && guard_without_memory(b)
        }
        Expr::Unary(_, value) | Expr::Convert { value, .. } => guard_without_memory(value),
        _ => false,
    }
}

impl KernelPrinter<'_> {
    pub(crate) fn flow_block(&mut self, block: &[Stmt]) -> Result<(), PrintError> {
        self.load_bases.clear();
        self.index_offsets.clear();
        self.swar_facts.clear();
        let mut marks = Vec::new();
        let mut iter = block.iter().peekable();
        while let Some(stmt) = iter.next() {
            if !self.fast()
                && let Some(next) = iter.peek().copied()
                && let Some((first, second, input, sine_first)) =
                    radix_kir::ir::adjacent_sincos(stmt, next)
            {
                let x = self.expr(&Expr::Var(input))?;
                if matches!(x.ty, Ty::F32 | Ty::F64) {
                    let prog = if x.ty == Ty::F32 {
                        radix_kir_math::f32::sincos()
                    } else {
                        radix_kir_math::circular::sincos()
                    };
                    let outputs = self.expansion(&prog, &[x]);
                    let (a, b) = if sine_first {
                        (outputs[0].clone(), outputs[1].clone())
                    } else {
                        (outputs[1].clone(), outputs[0].clone())
                    };
                    self.load_bases
                        .retain(|(_, base, _), _| *base != first && *base != second);
                    self.index_offsets.retain(|k, (base, _)| {
                        *k != first && *k != second && *base != first && *base != second
                    });
                    self.swar_facts.retain(|k, fact| {
                        *k != first && *k != second && fact.root() != first && fact.root() != second
                    });
                    self.locals.insert(first, Local::Value(a));
                    self.locals.insert(second, Local::Value(b));
                    if let Stmt::Let { value, .. } = stmt {
                        self.facts.pin_let(first, value);
                    }
                    if let Stmt::Let { value, .. } = next {
                        self.facts.pin_let(second, value);
                    }
                    iter.next();
                    continue;
                }
            }
            if let Stmt::Let { var, .. }
            | Stmt::Var { var, .. }
            | Stmt::Assign { var, .. }
            | Stmt::Atomic {
                result: Some(var), ..
            } = stmt
            {
                self.load_bases.retain(|(_, base, _), _| base != var);
                self.index_offsets
                    .retain(|k, (base, _)| k != var && base != var);
                self.swar_facts
                    .retain(|k, fact| k != var && fact.root() != *var);
            }
            self.stmt(stmt)?;
            match stmt {
                Stmt::Let { var, value } => {
                    self.facts.pin_let(*var, value);
                    self.record_index_offset(*var, value);
                    self.record_swar_fact(*var, value);
                }
                Stmt::Assign { var, value } => {
                    self.facts.invalidate_flow_var(*var);
                    self.record_index_offset(*var, value);
                    self.record_swar_fact(*var, value);
                }
                Stmt::Atomic {
                    result: Some(var), ..
                } => self.facts.invalidate_flow_var(*var),
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let then_exits = radix_kir::range::block_exits_arm(then_block);
                    let else_exits = radix_kir::range::block_exits_arm(else_block);
                    if then_exits && !else_exits {
                        marks.push(self.facts.push_flow_guard(cond, false));
                        self.facts.invalidate_assigned_in(else_block);
                    } else if else_exits && !then_exits {
                        marks.push(self.facts.push_flow_guard(cond, true));
                        self.facts.invalidate_assigned_in(then_block);
                    } else {
                        self.facts.invalidate_assigned_in(then_block);
                        self.facts.invalidate_assigned_in(else_block);
                    }
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => {
                    self.facts.invalidate_assigned_in(body)
                }
                _ => {}
            }
        }
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
        self.load_bases.clear();
        self.index_offsets.clear();
        self.swar_facts.clear();
        Ok(())
    }

    pub(crate) fn block(&mut self, block: &[Stmt]) -> Result<(), PrintError> {
        let saved = self.locals.clone();
        self.flow_block(block)?;
        self.locals = saved;
        Ok(())
    }

    /// `mov` of `value` into the register of `into`.
    fn assign(&mut self, into: &crate::types::Value, value: &crate::types::Value) {
        let suffix = if into.ty == Ty::Bool {
            "pred"
        } else {
            into.ty.suffix()
        };
        self.line(format!("mov.{suffix} {}, {};", into.reg, value.reg));
    }

    pub(crate) fn stmt(&mut self, stmt: &Stmt) -> Result<(), PrintError> {
        match stmt {
            Stmt::Let {
                var,
                value:
                    Expr::Math {
                        func: radix_kir::ir::MathFn::SinCos,
                        args,
                    },
            } => {
                let [arg] = args.as_slice() else {
                    return Err(internal("sincos arity"));
                };
                let x = self.expr(arg)?;
                let prog = match x.ty {
                    Ty::F32 => radix_kir_math::f32::sincos(),
                    Ty::F64 => radix_kir_math::circular::sincos(),
                    _ => return Err(internal("sincos of a non-float")),
                };
                let outputs = self.expansion(&prog, &[x]);
                self.wide_vars.insert(*var, outputs);
            }
            Stmt::Let {
                var,
                value:
                    value @ Expr::Load {
                        width: AccessWidth::W2 | AccessWidth::W4,
                        ..
                    },
            } => self.wide_let(*var, value)?,
            Stmt::Let { var, value } if self.reduced_bindings.contains(var) => {
                let word = if matches!(value, Expr::Arith(..)) {
                    self.word_arith(value)?
                } else {
                    self.expr_reduced(value)?
                };
                self.facts.pin_let(*var, value);
                self.locals.insert(*var, Local::ReducedWord(word));
            }
            Stmt::Let {
                var,
                value: Expr::Var(source),
            } if matches!(
                self.locals.get(source),
                Some(Local::Widened(..) | Local::HalfBits(_))
            ) =>
            {
                let Some(local) = self.locals.get(source).cloned() else {
                    return Err(internal("missing word-backed local"));
                };
                self.facts.pin_let(*var, &Expr::Var(*source));
                self.locals.insert(*var, local);
            }
            Stmt::Let {
                var,
                value:
                    Expr::FloatToBits {
                        value,
                        format: radix_kir::ir::FloatBits::Half,
                    },
            } => {
                let half = self.float_to_half(value)?;
                self.facts.pin_let(
                    *var,
                    &Expr::FloatToBits {
                        value: value.clone(),
                        format: radix_kir::ir::FloatBits::Half,
                    },
                );
                self.locals.insert(*var, Local::HalfBits(half));
            }
            Stmt::Let { var, value } => {
                // Keep a zero-extended word in its original register until a
                // consumer actually needs the 64-bit value.
                let (mut result, widened) = if let Some(out) = self.try_funnel_shift_b32(value) {
                    (out, self.word_wide_type(value).is_some())
                } else if matches!(
                    value,
                    Expr::Arith(
                        radix_kir::ir::ArithOp::BitAnd
                            | radix_kir::ir::ArithOp::BitOr
                            | radix_kir::ir::ArithOp::BitXor,
                        _,
                        _
                    )
                ) && self.is_word_bitwise(value)
                {
                    (self.word_bitwise(value)?, true)
                } else if let Expr::Arith(radix_kir::ir::ArithOp::Shr, input, count) = value
                    && crate::expressions::immediate_count(count) == Some(16)
                    && let Some(out) = self.try_swar_byte_sum_dp4a(input)
                {
                    (out, self.word_wide_type(value).is_some())
                } else if let Some(out) = self.try_swar_byte_sum_add_dp4a(value)? {
                    (out, self.word_wide_type(value).is_some())
                } else if let Expr::Arith(radix_kir::ir::ArithOp::Shr, input, count) = value
                    && crate::expressions::immediate_count(count).is_some_and(|count| count < 32)
                    && self.is_word_bitwise(input)
                {
                    (self.expr_reduced(value)?, true)
                } else if let Expr::Arith(
                    op @ (ArithOp::Add | ArithOp::WrapAdd | ArithOp::Sub | ArithOp::WrapSub),
                    a,
                    b,
                ) = value
                    && self.word_wide_type(a).is_some()
                    && self.word_wide_type(a) == self.word_wide_type(b)
                    && (self.facts.proven_in(value, 0, i128::from(u32::MAX))
                        || matches!(op, ArithOp::WrapAdd | ArithOp::WrapSub)
                            && self.facts.proven_in(
                                &Expr::Arith(
                                    if *op == ArithOp::WrapAdd {
                                        ArithOp::Add
                                    } else {
                                        ArithOp::Sub
                                    },
                                    a.clone(),
                                    b.clone(),
                                ),
                                0,
                                i128::from(u32::MAX),
                            ))
                {
                    (self.word_arith(value)?, true)
                } else if let Some((input, count)) = crate::expressions::masked_word_shift(value) {
                    (self.masked_shift_word(input, count)?, true)
                } else if let Expr::Convert {
                    value: inner,
                    to: to @ (radix_kir::ScalarType::U64 | radix_kir::ScalarType::I64),
                    policy: radix_kir::ir::StorePolicy::Plain,
                    rounding,
                } = value
                {
                    let inner = self.expr(inner)?;
                    if inner.ty == Ty::U32 {
                        (inner, true)
                    } else {
                        (
                            self.convert_with(
                                &inner,
                                if *to == radix_kir::ScalarType::I64 {
                                    Ty::I64
                                } else {
                                    Ty::U64
                                },
                                radix_kir::ir::StorePolicy::Plain,
                                *rounding,
                            )?,
                            false,
                        )
                    }
                } else {
                    (self.expr(value)?, false)
                };
                self.facts.pin_let(*var, value);
                let wide_ty = self.word_wide_type(value).unwrap_or(Ty::U64);
                let value = &mut result;
                if self.var_regs.contains(&value.reg) {
                    // An immutable binding must not follow a later `Assign`.
                    *value = if value.ty == Ty::Decimal {
                        self.copy_decimal(value)?
                    } else {
                        let copy = self.fresh(value.ty);
                        self.assign(&copy, value);
                        copy
                    };
                }
                self.locals.insert(
                    *var,
                    if widened {
                        Local::Widened(result, wide_ty)
                    } else {
                        Local::Value(result)
                    },
                );
            }
            Stmt::Var {
                var,
                ty: Type::Decimal128,
            } => {
                let value = self.new_decimal();
                let parts = self.decimal_parts(&value)?;
                self.var_regs.insert(value.reg.clone());
                self.var_regs.extend(parts);
                self.locals.insert(*var, Local::Var(value));
            }
            Stmt::Var { var, ty } => {
                let ty = Ty::of_type(ty)?.value()?;
                let value = self.fresh(ty);
                self.var_regs.insert(value.reg.clone());
                self.locals.insert(*var, Local::Var(value));
            }
            Stmt::Assign { var, value } => {
                let value = if let Some(crate::kernel::Local::Var(target)) =
                    self.locals.get(var).cloned()
                    && matches!(target.ty, Ty::I32 | Ty::U32)
                {
                    self.expr_stored_narrow(value, target.ty)?
                } else {
                    self.expr(value)?
                };
                self.facts.invalidate_flow_var(*var);
                let Some(Local::Var(target)) = self.locals.get(var).cloned() else {
                    return Err(internal(format!(
                        "an assignment to v{}, which is not a mutable local",
                        var.0
                    )));
                };
                // KIR allows an integer into an integer local and a float into a float one: the
                // local keeps its own width, as a conversion to it would.
                let value = if value.ty != target.ty
                    && value.ty.is_number()
                    && target.ty.is_number()
                    && value.ty.is_integer() == target.ty.is_integer()
                {
                    self.convert_assigned(&value, target.ty)?
                } else {
                    value
                };
                if value.ty != target.ty {
                    return Err(internal("an assignment between different types"));
                }
                if target.ty == Ty::Decimal {
                    self.assign_decimal(&target, &value)?;
                } else {
                    self.assign(&target, &value);
                }
            }
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align,
            } => {
                // A scalar store shares the loads' base and byte displacement;
                // a wide store keeps the plain address, its lane offsets come
                // from `Self::operand`.
                let addr = if *width == AccessWidth::W1 {
                    self.store_place(target)?
                } else {
                    self.place(target)?
                };
                if addr.space == crate::memory::Space::Const {
                    return Err(internal(format!(
                        "store into constant private array `{}`",
                        target.name()
                    )));
                }
                if *width != AccessWidth::W1 {
                    self.wide_store(&addr, value, *width, *policy, *align)?;
                    return Ok(());
                }
                let value = self.expr(value)?;
                self.store_policy(&addr, &value, *policy)?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let predicate = self.expr(cond)?;
                if predicate.ty != Ty::Bool {
                    return Err(internal("an if condition that is not a bool"));
                }
                let end = self.label();
                let before = self.facts.snapshot_flow();
                let mark = stable_predicate(cond).then(|| self.facts.push_flow_guard(cond, true));
                if else_block.is_empty() {
                    self.line(format!("@!{} bra {end};", predicate.reg));
                    self.block(then_block)?;
                    if let Some(mark) = mark {
                        self.facts.pop_guards(mark);
                    }
                    self.facts.restore_flow(before);
                } else {
                    let otherwise = self.label();
                    self.line(format!("@!{} bra {otherwise};", predicate.reg));
                    self.block(then_block)?;
                    if let Some(mark) = mark {
                        self.facts.pop_guards(mark);
                    }
                    self.facts.restore_flow(before);
                    self.line(format!("bra {end};"));
                    self.start_block(&otherwise);
                    let before = self.facts.snapshot_flow();
                    let mark =
                        stable_predicate(cond).then(|| self.facts.push_flow_guard(cond, false));
                    self.block(else_block)?;
                    if let Some(mark) = mark {
                        self.facts.pop_guards(mark);
                    }
                    self.facts.restore_flow(before);
                }
                self.facts.invalidate_assigned_in(then_block);
                self.facts.invalidate_assigned_in(else_block);
                self.start_block(&end);
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => {
                self.facts.invalidate_assigned_in(body);
                self.counted_loop(*var, from, to, step, body)?;
                self.facts.invalidate_assigned_in(body);
            }
            Stmt::Loop { body } => {
                self.facts.invalidate_assigned_in(body);
                let head = self.label();
                let exit = self.label();
                self.start_block(&head);
                self.loop_exits.push(exit.clone());
                let snapshot = self.facts.snapshot_flow();
                self.facts.invalidate_assigned_in(body);
                self.block(body)?;
                self.facts.restore_flow(snapshot);
                self.loop_exits.pop();
                self.line(format!("bra {head};"));
                self.start_block(&exit);
                self.facts.invalidate_assigned_in(body);
            }
            Stmt::Break => {
                let Some(exit) = self.loop_exits.last().cloned() else {
                    return Err(internal("a break outside a loop"));
                };
                self.line(format!("bra {exit};"));
            }
            Stmt::Return => self.line("ret;"),
            Stmt::Barrier => self.line("bar.sync 0;"),
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Scan(_) => return Err(not_yet("scan statements")),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope: reach,
                order,
                result,
            } => {
                if *op != AtomicOp::Add || expected.is_some() {
                    return Err(not_yet(format!("an atomic {}", op.name())));
                }
                if matches!(target, radix_kir::Place::Private { .. }) {
                    return Err(not_yet("an atomic on private memory"));
                }
                let addr = self.place(target)?;
                if !addr.elem.is_word() {
                    return Err(not_yet("an atomic add on anything but a 32-bit integer"));
                }
                let value = self.expr(value)?;
                if value.ty != addr.elem {
                    return Err(internal(
                        "an atomic operand of a different type than its cell",
                    ));
                }
                let old = self.fresh(addr.elem);
                self.line(format!(
                    "atom.{}.{}.{}.add.u32 {}, [{}], {};",
                    semantics(*order),
                    scope(*reach),
                    addr.space.name(),
                    old.reg,
                    addr.reg,
                    value.reg
                ));
                if let Some(var) = result {
                    self.locals.insert(*var, Local::Value(old));
                }
            }
            Stmt::Fence {
                scope: reach,
                order,
            } => {
                if *order == MemoryOrder::Relaxed {
                    // target: PTX has no relaxed fence
                    return Err(impossible("a relaxed fence"));
                }
                // Acquire, release and acquire-release fences are the one
                // `fence.acq_rel`: PTX has no weaker fence.
                self.line(format!("fence.acq_rel.{};", scope(*reach)));
            }
            Stmt::FragFill { frag, spec, value } => self.frag_fill(*frag, *spec, value)?,
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                transpose,
            } => self.frag_load(*frag, *spec, from, pitch, *transpose)?,
            Stmt::FragStore {
                frag,
                to,
                pitch,
                epilogue,
            } => {
                if epilogue.is_some() {
                    return Err(not_yet("a fragment store epilogue"));
                }
                self.frag_store(*frag, to, pitch)?
            }
            Stmt::TileMma { spec, a, b, acc } => self.tile_mma(*spec, *a, *b, *acc)?,
            Stmt::Matmul2d { .. } => return Err(not_yet("matmul2d")),
            Stmt::Fault(record) => self.fault(record)?,
        }
        Ok(())
    }

    /// A device fault: the thread writes the fault record and exits. The
    /// record's lane word (`lane + 1`, zero for no fault) is won by the lowest
    /// faulting lane with a compare-and-swap loop that also locks the code and
    /// detail words while the winner writes them ([`radix_kir::printer::BindingSource::FaultRecord`],
    /// the layout of [`radix_kir::fault_record_layout`]: code at 0, lane at 8,
    /// detail at 16). A fault's lane is one-dimensional, so a launch with a Y
    /// or Z extent is refused.
    pub(crate) fn fault(&mut self, record: &radix_kir::ir::FaultRecord) -> Result<(), PrintError> {
        let flat = [&self.launch.workgroup, &self.launch.grid]
            .into_iter()
            .all(|shape| {
                shape[1..]
                    .iter()
                    .all(|size| matches!(size.literal(), Ok(Some(1))))
            });
        if !flat {
            return Err(not_yet("a fault in a launch with a Y or Z extent"));
        }
        self.launch
            .check_literal_fault_lanes()
            .map_err(|error| not_yet(error.to_string()))?;
        if self.fault.is_none() {
            return Err(internal("a fault with no bound fault record"));
        }
        let (target, code, detail) = if let Some(target) = &self.fault_target {
            target.clone()
        } else {
            let target = (self.label(), self.reg(Class::Word), self.reg(Class::Double));
            self.fault_target = Some(target.clone());
            target
        };
        self.line(format!("mov.u32 {code}, {};", record.code));
        if let Some(value) = &record.detail {
            let value = self.expr(value)?;
            match value.ty {
                Ty::I64 | Ty::U64 => self.line(format!("mov.b64 {detail}, {};", value.reg)),
                Ty::U32 => self.line(format!("cvt.u64.u32 {detail}, {};", value.reg)),
                Ty::I32 => self.line(format!("cvt.s64.s32 {detail}, {};", value.reg)),
                _ => return Err(internal("a fault detail that is not an integer")),
            }
        } else {
            self.line(format!("mov.u64 {detail}, 0;"));
        }
        self.line(format!("bra {target};"));
        Ok(())
    }

    pub(crate) fn fault_block(&mut self) -> Result<(), PrintError> {
        let Some((target, code, detail)) = self.fault_target.clone() else {
            return Ok(());
        };
        let Some(base) = self.fault.clone() else {
            return Err(internal("a fault with no bound fault record"));
        };
        self.start_block(&target);
        let group = self.special("%ctaid.x");
        let want = self.reg(Class::Double);
        if self.kernel.domain == radix_kir::KernelDomain::CooperativeOuter {
            // One workgroup represents one outer lane in a cooperative kernel.
            self.line(format!("cvt.u64.u32 {want}, {};", group.reg));
        } else {
            let size = self.special("%ntid.x");
            let thread = self.special("%tid.x");
            let thread64 = self.reg(Class::Double);
            self.line(format!("cvt.u64.u32 {thread64}, {};", thread.reg));
            self.line(format!(
                "mad.wide.u32 {want}, {}, {}, {thread64};",
                group.reg, size.reg
            ));
        }
        // A stage that splits its lanes numbers a fault's lane by the window's
        // `first` plus the grid position: the lowest lane across partitions.
        if let Some(window) = self.lane_window.clone() {
            let first = self
                .ranges
                .get(&window)
                .map(|words| words[0].clone())
                .ok_or_else(|| internal(format!("range `{window}` is not a parameter")))?;
            let first64 = self.reg(Class::Double);
            self.line(format!("cvt.u64.u32 {first64}, {first};"));
            self.line(format!("add.u64 {want}, {want}, {first64};"));
        }
        self.line(format!("add.u64 {want}, {want}, 1;"));
        let old = self.reg(Class::Double);
        self.line(format!("ld.relaxed.gpu.global.u64 {old}, [{base}+8];"));
        // The lane word is also the lock on the code and detail words: its top
        // bit is set while one lane writes them, so the record never mixes
        // the words of two lanes. A lane waits only for a higher lane, which
        // it will replace; the winner writes without waiting for anything, so
        // the waiting lanes cannot starve it.
        let head = self.label();
        let wait = self.label();
        let done = self.label();
        self.start_block(&head);
        let low = self.reg(Class::Double);
        self.line(format!("and.b64 {low}, {old}, 0x7fffffffffffffff;"));
        let set = self.reg(Class::Pred);
        let not_higher = self.reg(Class::Pred);
        let settled = self.reg(Class::Pred);
        self.line(format!("setp.ne.u64 {set}, {low}, 0;"));
        self.line(format!("setp.le.u64 {not_higher}, {low}, {want};"));
        self.line(format!("and.pred {settled}, {set}, {not_higher};"));
        self.line(format!("@{settled} bra {done};"));
        let bits = self.reg(Class::Double);
        let locked = self.reg(Class::Pred);
        self.line(format!("and.b64 {bits}, {old}, 0x8000000000000000;"));
        self.line(format!("setp.ne.u64 {locked}, {bits}, 0;"));
        self.line(format!("@{locked} bra {wait};"));
        let lock = self.reg(Class::Double);
        self.line(format!("or.b64 {lock}, {want}, 0x8000000000000000;"));
        let seen = self.reg(Class::Double);
        self.line(format!(
            "atom.acquire.gpu.global.cas.b64 {seen}, [{base}+8], {old}, {lock};"
        ));
        let won = self.reg(Class::Pred);
        self.line(format!("setp.eq.u64 {won}, {seen}, {old};"));
        self.line(format!("mov.u64 {old}, {seen};"));
        self.line(format!("@!{won} bra {head};"));
        self.line(format!("st.relaxed.gpu.global.u32 [{base}], {code};"));
        self.line(format!("st.relaxed.gpu.global.u64 [{base}+16], {detail};"));
        // The release store is the unlock: it publishes the lane word with
        // the code and detail words written above.
        self.line(format!("st.release.gpu.global.u64 [{base}+8], {want};"));
        self.line(format!("bra {done};"));
        self.start_block(&wait);
        self.line(format!("ld.relaxed.gpu.global.u64 {old}, [{base}+8];"));
        self.line(format!("bra {head};"));
        self.start_block(&done);
        self.line("ret;");
        Ok(())
    }

    /// A counted loop: a head label, a compare and a branch.
    fn counted_loop(
        &mut self,
        var: VarId,
        from: &radix_kir::Expr,
        to: &radix_kir::Expr,
        step: &radix_kir::Size,
        body: &[Stmt],
    ) -> Result<(), PrintError> {
        let from = self.expr(from)?;
        let to = self.expr(to)?;
        if from.ty != to.ty || !(from.ty.is_word() || from.ty.is_double_word()) {
            return Err(not_yet(
                "a counted loop whose bounds are not 32- or 64-bit integers of one type",
            ));
        }
        let step = self.size(step)?;
        // target: a size is a 32-bit register; a double-word counter adds a
        // widened copy, so the add's operands keep its width
        let step = if from.ty.is_double_word() {
            let widened = self.fresh(from.ty);
            self.line(format!(
                "cvt.{}.u32 {}, {step};",
                from.ty.suffix(),
                widened.reg
            ));
            widened.reg
        } else {
            step
        };
        let counter = self.fresh(from.ty);
        self.assign(&counter, &from);
        let head = self.label();
        let exit = self.label();
        self.start_block(&head);
        let more = self.fresh(Ty::Bool);
        self.line(format!(
            "setp.lt.{} {}, {}, {};",
            from.ty.suffix(),
            more.reg,
            counter.reg,
            to.reg
        ));
        self.line(format!("@!{} bra {exit};", more.reg));
        let saved = self.locals.clone();
        self.locals.insert(var, Local::Value(counter.clone()));
        let snapshot = self.facts.snapshot_flow();
        self.facts.invalidate_assigned_in(body);
        self.block(body)?;
        self.facts.restore_flow(snapshot);
        self.locals = saved;
        let add = if from.ty.is_double_word() {
            format!("add.{}", from.ty.suffix())
        } else {
            "add.u32".to_owned()
        };
        self.line(format!("{add} {0}, {0}, {step};", counter.reg));
        self.line(format!("bra {head};"));
        self.start_block(&exit);
        Ok(())
    }
}
