//! Resumable expression continuation stack (`ExprFrame`, `ExprTask`, `ExprWait`)
//! for the cooperative scheduler.
//!
//! Driven with no suspension it computes the same result, order, short-circuits,
//! conversions, and errors as `Lane::eval`.

use super::Stop;
use super::lane::{Lane, axis_of, bool_of, int_of, mismatch};
use super::ops::{
    compare, eval_arith_checked, eval_bitcast, eval_const, eval_convert, eval_decimal, eval_dot,
    eval_extract, eval_float_from_bits, eval_float_to_bits, eval_fma, eval_int_dot, eval_mul_hi,
    eval_overflows, eval_word, math, unary,
};
use crate::memory::Value;
use radix_kir::ir::{
    ArithOp, CompareOp, DecimalOp, Expr, FloatBits, MathFn, Place, Rounding, StorePolicy, UnaryOp,
    WordOp,
};
use radix_kir::types::{AccessWidth, ScalarType};
use std::collections::BTreeMap;

/// What a scheduler must resolve to resume a suspended expression: the
/// structural path from the root to the suspended node, how often that path
/// suspended before (dynamic occurrences of one site are distinct), the node
/// itself, and the operands the frame evaluated for it (a collective's value,
/// then its lane or source lane). The scheduler resolves the node and hands
/// its result back with [`ExprFrame::deliver`].
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
#[derive(Debug)]
pub(super) struct ExprWait<'a> {
    pub(super) path: Vec<usize>,
    pub(super) occurrence: usize,
    pub(super) node: &'a Expr,
    pub(super) operands: Vec<Value>,
}

/// One pending step of a resumable expression: evaluate a node, or combine
/// the operands its children left on the value stack.
#[derive(Clone, Debug)]
#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
pub(super) enum ExprTask<'a> {
    /// Evaluate `expr`, which sits at `path` from the root.
    Eval {
        expr: &'a Expr,
        path: Vec<usize>,
    },
    Unary {
        op: UnaryOp,
    },
    /// The left operand of a short-circuiting operator is evaluated: on
    /// `&& false` or `|| true` it is the whole result and the right operand
    /// (and any suspension inside it) is never reached, like `eval`;
    /// otherwise the right operand is queued here.
    ArithLeft {
        op: ArithOp,
        rhs: &'a Expr,
        rhs_path: Vec<usize>,
    },
    /// Both operands are on the stack; combine them.
    Arith {
        op: ArithOp,
        carrier: Option<ScalarType>,
    },
    Fma,
    Compare {
        op: CompareOp,
    },
    /// The condition is on the stack: exactly one branch follows, like
    /// `eval`; the other is never evaluated.
    Select {
        then: &'a Expr,
        then_path: Vec<usize>,
        otherwise: &'a Expr,
        otherwise_path: Vec<usize>,
    },
    Convert {
        to: ScalarType,
        policy: StorePolicy,
        rounding: Rounding,
    },
    Math {
        func: MathFn,
        count: usize,
    },
    Load {
        from: &'a Place,
        width: AccessWidth,
    },
    PackedLoad {
        from: &'a Place,
        width: AccessWidth,
    },
    IntDot {
        a_signed: bool,
        b_signed: bool,
    },
    /// Validate the latest operand without consuming it before the next child.
    ValidateInt {
        what: &'static str,
        u32_word: bool,
    },
    Bitcast {
        to: ScalarType,
    },
    FloatFromBits {
        format: FloatBits,
    },
    FloatToBits {
        format: FloatBits,
    },
    Extract {
        lane: u8,
    },
    /// The lane values are on the stack in lane order; gather them.
    Pack {
        count: usize,
    },
    Dot,
    MulHi,
    Word {
        op: WordOp,
        carrier: ScalarType,
    },
    Overflows {
        op: WordOp,
        carrier: ScalarType,
    },
    Decimal {
        op: DecimalOp,
        count: usize,
    },
    /// A broadcast or shuffle: the operands are retained and the scheduler
    /// supplies every lane's result with `deliver`.
    Collective {
        node: &'a Expr,
        path: Vec<usize>,
    },
    /// A workgroup broadcast: the value is retained and the scheduler
    /// supplies lane 0's value to every lane with `deliver`.
    WorkgroupBroadcast {
        first: bool,
        node: &'a Expr,
        path: Vec<usize>,
    },
}

pub(super) struct ExprFrame<'a> {
    tasks: Vec<ExprTask<'a>>,
    values: Vec<Value>,
    occurrences: BTreeMap<Vec<usize>, usize>,
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
impl<'a> ExprFrame<'a> {
    pub(super) fn new(expr: &'a Expr) -> Self {
        Self {
            tasks: vec![ExprTask::Eval {
                expr,
                path: Vec::new(),
            }],
            values: Vec::new(),
            occurrences: BTreeMap::new(),
        }
    }

    /// Run pending tasks until the expression completes (`Ok(None)`; the
    /// result is [`Self::result`]) or a node needs the scheduler
    /// (`Ok(Some(wait))`; resume by calling [`Self::deliver`] with the node's
    /// result and this method again). A collective-free expression never
    /// suspends and never touches the occurrences.
    ///
    /// # Errors
    ///
    /// The same [`Stop`] [`Lane::eval`] returns for the expression: an
    /// operand fault or error surfaces before any suspension past it.
    pub(super) fn resume(&mut self, lane: &mut Lane<'_>) -> Result<Option<ExprWait<'a>>, Stop> {
        while let Some(task) = self.tasks.pop() {
            if let Some(wait) = self.step(task, lane)? {
                return Ok(Some(wait));
            }
        }
        Ok(None)
    }

    /// Supply a suspended node's result and continue the expression.
    pub(super) fn deliver(&mut self, value: Value) {
        self.values.push(value);
    }

    /// The completed expression's value, once [`Self::resume`] returned
    /// `Ok(None)`.
    pub(super) fn result(&self) -> Option<Value> {
        self.values.last().cloned()
    }

    fn occurrence(&mut self, path: &[usize]) -> usize {
        let slot = self.occurrences.entry(path.to_vec()).or_default();
        let occurrence = *slot;
        *slot += 1;
        occurrence
    }

    fn step(
        &mut self,
        task: ExprTask<'a>,
        lane: &mut Lane<'_>,
    ) -> Result<Option<ExprWait<'a>>, Stop> {
        match task {
            ExprTask::Eval { expr, path } => return self.step_eval(expr, path, lane),
            ExprTask::Unary { op } => {
                let a = self.pop("a unary operand")?;
                self.values.push(unary(op, a)?);
            }
            ExprTask::ArithLeft { op, rhs, rhs_path } => {
                self.step_arith_left(op, rhs, rhs_path)?;
            }
            ExprTask::Arith { op, carrier } => {
                let b = self.pop("an arithmetic right operand")?;
                let a = self.pop("an arithmetic left operand")?;
                self.values.push(eval_arith_checked(op, a, b, carrier)?);
            }
            ExprTask::Fma => {
                let c = self.pop("an fma addend")?;
                let b = self.pop("an fma multiplicand")?;
                let a = self.pop("an fma multiplicand")?;
                self.values.push(eval_fma(a, b, c)?);
            }
            ExprTask::Compare { op } => {
                let b = self.pop("a comparison right operand")?;
                let a = self.pop("a comparison left operand")?;
                self.values.push(compare(op, &a, &b).map(Value::Bool)?);
            }
            ExprTask::Select {
                then,
                then_path,
                otherwise,
                otherwise_path,
            } => {
                self.step_select(then, then_path, otherwise, otherwise_path)?;
            }
            ExprTask::Convert {
                to,
                policy,
                rounding,
            } => {
                let value = self.pop("a conversion operand")?;
                self.values
                    .push(eval_convert(&value, to, policy, rounding, lane.reference)?);
            }
            ExprTask::Math { func, count } => {
                let args = self.pop_all(count, "a math argument")?;
                self.values.push(math(func, &args)?);
            }
            ExprTask::Load { from, width } => {
                let index = self.pop("a load index")?;
                let index = int_of(&index, "a load index")?;
                self.values.push(lane.eval_load(from, index, width)?);
            }
            ExprTask::PackedLoad { from, width } => {
                let index = self.pop("a packed load offset")?;
                let offset = int_of(&index, "a packed load offset")?;
                self.values
                    .push(lane.eval_packed_load(from, offset, width)?);
            }
            ExprTask::ValidateInt { what, u32_word } => {
                self.step_validate_int(what, u32_word)?;
            }
            ExprTask::IntDot { a_signed, b_signed } => {
                let acc = self.pop("an signed dot accumulator")?;
                let b = self.pop("an signed dot operand")?;
                let a = self.pop("an signed dot operand")?;
                self.values
                    .push(eval_int_dot(&a, &b, &acc, a_signed, b_signed)?);
            }
            ExprTask::Bitcast { to } => {
                let value = self.pop("a bitcast operand")?;
                self.values.push(eval_bitcast(value, to, lane.reference)?);
            }
            ExprTask::FloatFromBits { format } => {
                let bits = self.pop("float from bits")?;
                self.values
                    .push(eval_float_from_bits(&bits, format, lane.reference)?);
            }
            ExprTask::FloatToBits { format } => {
                let value = self.pop("float to bits")?;
                self.values
                    .push(eval_float_to_bits(value, format, lane.reference)?);
            }
            ExprTask::Extract { lane: at } => {
                let vector = self.pop("an extract operand")?;
                self.values.push(eval_extract(vector, at)?);
            }
            ExprTask::Pack { count } => {
                let lanes = self.pop_all(count, "a pack lane")?;
                self.values.push(Value::Vector(lanes));
            }
            ExprTask::Dot => {
                let b = self.pop("a dot right operand")?;
                let a = self.pop("a dot left operand")?;
                self.values.push(eval_dot(a, b)?);
            }
            ExprTask::MulHi => {
                let y = self.pop("mul-hi")?;
                let x = self.pop("mul-hi")?;
                self.values.push(eval_mul_hi(&x, &y)?);
            }
            ExprTask::Word { op, carrier } => {
                let y = self.pop("word")?;
                let x = self.pop("word")?;
                self.values.push(eval_word(op, carrier, &x, &y)?);
            }
            ExprTask::Overflows { op, carrier } => {
                let y = self.pop("overflows")?;
                let x = self.pop("overflows")?;
                self.values.push(eval_overflows(op, carrier, &x, &y)?);
            }
            ExprTask::Decimal { op, count } => {
                let args = self.pop_all(count, "a decimal argument")?;
                self.values.push(eval_decimal(op, &args)?);
            }
            ExprTask::Collective { node, path } => {
                let source = self.pop("a collective lane operand")?;
                let payload = self.pop("a collective value operand")?;
                let occurrence = self.occurrence(&path);
                return Ok(Some(ExprWait {
                    path,
                    occurrence,
                    node,
                    operands: vec![payload, source],
                }));
            }
            ExprTask::WorkgroupBroadcast { node, path, first } => {
                let operands = if first {
                    vec![self.pop("a workgroup broadcast value")?]
                } else {
                    vec![]
                };
                let occurrence = self.occurrence(&path);
                return Ok(Some(ExprWait {
                    path,
                    occurrence,
                    node,
                    operands,
                }));
            }
        }
        Ok(None)
    }

    fn step_eval(
        &mut self,
        expr: &'a Expr,
        path: Vec<usize>,
        lane: &Lane<'_>,
    ) -> Result<Option<ExprWait<'a>>, Stop> {
        match expr {
            Expr::Const(constant) => self.values.push(eval_const(constant, lane.reference)),
            Expr::Var(var) => self.values.push(lane.eval_var(*var)?),
            Expr::ScalarOf(name) => self.values.push(lane.eval_scalar_of(name)?),
            Expr::FieldOf { param, field } => self.values.push(lane.eval_field_of(param, field)?),
            Expr::ThreadId(axis) => self.values.push(axis_of(lane.thread, *axis)),
            Expr::GroupId(axis) => self.values.push(axis_of(lane.group, *axis)),
            Expr::GroupSize(axis) => self.values.push(axis_of(lane.workgroup, *axis)),
            Expr::ExtentOf { buffer, axis } => {
                self.values.push(lane.eval_extent_of(buffer, *axis)?);
            }
            Expr::RangeOf(name) => self.values.push(lane.eval_range_of(name)?),
            Expr::SlabOriginOf(buffer) => self.values.push(lane.eval_slab_origin_of(buffer)?),
            // The subgroup readings are suspension sites: the scheduler
            // supplies their values, as it resolves the collectives.
            Expr::SubgroupLane | Expr::SubgroupWidth => {
                let occurrence = self.occurrence(&path);
                return Ok(Some(ExprWait {
                    path,
                    occurrence,
                    node: expr,
                    operands: Vec::new(),
                }));
            }
            _ => self.schedule_compound_eval(expr, &path, lane),
        }
        Ok(None)
    }

    fn schedule_compound_eval(&mut self, expr: &'a Expr, path: &[usize], lane: &Lane<'_>) {
        match expr {
            Expr::Unary(op, a) => {
                self.tasks.push(ExprTask::Unary { op: *op });
                self.push_child(a, path, 0);
            }
            Expr::Arith(op, a, b) => {
                let carrier = lane.arith_carrier(*op, expr);
                self.tasks.push(ExprTask::Arith { op: *op, carrier });
                if matches!(op, ArithOp::And | ArithOp::Or) {
                    self.tasks.push(ExprTask::ArithLeft {
                        op: *op,
                        rhs: b,
                        rhs_path: child_path(path, 1),
                    });
                    self.push_child(a, path, 0);
                } else {
                    self.push_child(b, path, 1);
                    self.push_child(a, path, 0);
                }
            }
            Expr::Fma(a, b, c) => {
                self.tasks.push(ExprTask::Fma);
                self.push_child(c, path, 2);
                self.push_child(b, path, 1);
                self.push_child(a, path, 0);
            }
            Expr::Compare(op, a, b) => {
                self.tasks.push(ExprTask::Compare { op: *op });
                self.push_child(b, path, 1);
                self.push_child(a, path, 0);
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                self.tasks.push(ExprTask::Select {
                    then,
                    then_path: child_path(path, 1),
                    otherwise,
                    otherwise_path: child_path(path, 2),
                });
                self.push_child(cond, path, 0);
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                self.tasks.push(ExprTask::Convert {
                    to: *to,
                    policy: *policy,
                    rounding: *rounding,
                });
                self.push_child(value, path, 0);
            }
            Expr::Math { func, args } => {
                self.tasks.push(ExprTask::Math {
                    func: *func,
                    count: args.len(),
                });
                self.push_children_rev(args, path);
            }
            Expr::Load { from, width, .. } => {
                self.tasks.push(ExprTask::Load {
                    from,
                    width: *width,
                });
                self.push_child(from.index(), path, 0);
            }
            Expr::PackedLoad { from, width, .. } => {
                self.tasks.push(ExprTask::PackedLoad {
                    from,
                    width: *width,
                });
                self.push_child(from.index(), path, 0);
            }
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => {
                self.tasks.push(ExprTask::IntDot {
                    a_signed: *a_signed,
                    b_signed: *b_signed,
                });
                self.push_child(acc, path, 2);
                self.tasks.push(ExprTask::ValidateInt {
                    what: "an signed dot operand",
                    u32_word: true,
                });
                self.push_child(b, path, 1);
                self.tasks.push(ExprTask::ValidateInt {
                    what: "an signed dot operand",
                    u32_word: true,
                });
                self.push_child(a, path, 0);
            }
            Expr::Bitcast { value, to } => {
                self.tasks.push(ExprTask::Bitcast { to: *to });
                self.push_child(value, path, 0);
            }
            Expr::FloatFromBits { bits, format } => {
                self.tasks.push(ExprTask::FloatFromBits { format: *format });
                self.push_child(bits, path, 0);
            }
            Expr::FloatToBits { value, format } => {
                self.tasks.push(ExprTask::FloatToBits { format: *format });
                self.push_child(value, path, 0);
            }
            Expr::Extract { vector, lane: at } => {
                self.tasks.push(ExprTask::Extract { lane: *at });
                self.push_child(vector, path, 0);
            }
            Expr::Pack { lanes } => {
                self.tasks.push(ExprTask::Pack { count: lanes.len() });
                self.push_children_rev(lanes, path);
            }
            Expr::Dot { a, b, .. } => {
                self.tasks.push(ExprTask::Dot);
                self.push_child(b, path, 1);
                self.push_child(a, path, 0);
            }
            Expr::MulHi(a, b) => {
                self.push_validated_binary(ExprTask::MulHi, "mul-hi", a, b, path);
            }
            Expr::Word { op, carrier, a, b } => {
                self.push_validated_binary(
                    ExprTask::Word {
                        op: *op,
                        carrier: *carrier,
                    },
                    "word",
                    a,
                    b,
                    path,
                );
            }
            Expr::Overflows { op, carrier, a, b } => {
                self.push_validated_binary(
                    ExprTask::Overflows {
                        op: *op,
                        carrier: *carrier,
                    },
                    "overflows",
                    a,
                    b,
                    path,
                );
            }
            Expr::Decimal { op, args } => {
                self.tasks.push(ExprTask::Decimal {
                    op: *op,
                    count: args.len(),
                });
                self.push_children_rev(args, path);
            }
            Expr::SubgroupBroadcast { value, lane }
            | Expr::SubgroupShuffle {
                value,
                src_lane: lane,
            } => {
                // The apply task sits below its children's evaluations, so
                // it runs only once both operands are on the stack.
                self.tasks.push(ExprTask::Collective {
                    node: expr,
                    path: path.to_vec(),
                });
                self.push_child(lane, path, 1);
                self.push_child(value, path, 0);
            }
            Expr::WorkgroupBroadcast { value } => {
                let first = lane.thread == [0, 0, 0];
                self.tasks.push(ExprTask::WorkgroupBroadcast {
                    first,
                    node: expr,
                    path: path.to_vec(),
                });
                if first {
                    self.push_child(value, path, 0);
                }
            }
            Expr::Const(_)
            | Expr::Var(_)
            | Expr::ScalarOf(_)
            | Expr::FieldOf { .. }
            | Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::ExtentOf { .. }
            | Expr::RangeOf(_)
            | Expr::SlabOriginOf(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth => {}
        }
    }

    fn step_arith_left(
        &mut self,
        op: ArithOp,
        rhs: &'a Expr,
        rhs_path: Vec<usize>,
    ) -> Result<(), Stop> {
        let a = self.pop("a short-circuit left operand")?;
        match (op, &a) {
            (ArithOp::And, Value::Bool(false)) | (ArithOp::Or, Value::Bool(true)) => {
                // The left value is the whole result; discard the
                // combine step with the unevaluated right operand.
                self.tasks.pop();
                self.values.push(a);
            }
            _ => {
                self.values.push(a);
                self.tasks.push(ExprTask::Eval {
                    expr: rhs,
                    path: rhs_path,
                });
            }
        }
        Ok(())
    }

    fn step_select(
        &mut self,
        then: &'a Expr,
        then_path: Vec<usize>,
        otherwise: &'a Expr,
        otherwise_path: Vec<usize>,
    ) -> Result<(), Stop> {
        let cond = self.pop("a select condition")?;
        let (expr, path) = if bool_of(&cond, "a select condition")? {
            (then, then_path)
        } else {
            (otherwise, otherwise_path)
        };
        self.tasks.push(ExprTask::Eval { expr, path });
        Ok(())
    }

    fn step_validate_int(&self, what: &'static str, u32_word: bool) -> Result<(), Stop> {
        let value = self
            .values
            .last()
            .ok_or_else(|| mismatch(format!("the resumable expression lost a {what}")))?;
        let integer = int_of(value, what)?;
        if u32_word {
            u32::try_from(integer).map_err(|_| mismatch(format!("{what} is not a u32 word")))?;
        }
        Ok(())
    }

    fn push_validated_binary(
        &mut self,
        task: ExprTask<'a>,
        what: &'static str,
        a: &'a Expr,
        b: &'a Expr,
        path: &[usize],
    ) {
        self.tasks.push(task);
        self.push_child(b, path, 1);
        self.tasks.push(ExprTask::ValidateInt {
            what,
            u32_word: false,
        });
        self.push_child(a, path, 0);
    }

    fn push_children_rev(&mut self, args: &'a [Expr], path: &[usize]) {
        for (index, arg) in args.iter().enumerate().rev() {
            self.push_child(arg, path, index);
        }
    }

    fn push_child(&mut self, expr: &'a Expr, path: &[usize], index: usize) {
        self.tasks.push(ExprTask::Eval {
            expr,
            path: child_path(path, index),
        });
    }

    fn pop(&mut self, what: &str) -> Result<Value, Stop> {
        self.values
            .pop()
            .ok_or_else(|| mismatch(format!("the resumable expression lost a {what}")))
    }

    fn pop_all(&mut self, count: usize, what: &str) -> Result<Vec<Value>, Stop> {
        let Some(args) = self.values.len().checked_sub(count) else {
            return Err(mismatch(format!("the resumable expression lost a {what}")));
        };
        Ok(self.values.split_off(args))
    }
}

#[allow(dead_code)] // WHY: some continuation variants are only exercised by tests
fn child_path(path: &[usize], index: usize) -> Vec<usize> {
    let mut child = path.to_vec();
    child.push(index);
    child
}
