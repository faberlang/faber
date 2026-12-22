//! Expressions for the LLVM KIR printer.

use radix_kir::ir::StorePolicyKind;

use super::numbers::Typed;
use super::{
    AccessWidth, ArithOp, Axis, CompareOp, Expr, KernelPrinter, PrintError, Rounding, Ty, UnaryOp,
    WorkItem, internal, not_yet,
};

impl KernelPrinter<'_> {
    pub(super) fn expr(&mut self, expr: &Expr) -> Result<(String, Ty), PrintError> {
        match expr {
            Expr::Const(constant) => Self::constant(constant),
            Expr::Var(var) => self.local(*var),
            Expr::ScalarOf(name) => self
                .scalars
                .get(name)
                .cloned()
                .ok_or_else(|| internal(format!("scalar `{name}` is not a parameter"))),
            Expr::FieldOf { param, field } => self
                .fields
                .get(&(param.clone(), field.clone()))
                .cloned()
                .ok_or_else(|| internal(format!("record field `{param}.{field}` is not bound"))),
            Expr::Unary(op, a) => {
                let (a, ty) = self.expr(a)?;
                match (op, ty) {
                    (UnaryOp::Neg, Ty::F32 | Ty::F64) => {
                        Ok(self.bind(&format!("fneg {} {a}", ty.llvm()), ty))
                    }
                    (UnaryOp::Neg, Ty::I64) => {
                        Ok(self.bind(&format!("sub {} 0, {a}", ty.llvm()), ty))
                    }
                    // Negating the lowest 32-bit value is not a 32-bit value.
                    (UnaryOp::Neg, Ty::I8 | Ty::I16 | Ty::I32 | Ty::U8 | Ty::U16 | Ty::U32) => {
                        let wide = self.int_cast(&a, ty, Ty::I64);
                        Ok(self.bind(&format!("sub i64 0, {wide}"), Ty::I64))
                    }
                    (UnaryOp::Not, Ty::Bool) => Ok(self.bind(&format!("xor i1 {a}, true"), ty)),
                    (UnaryOp::BitNot, _) => Err(not_yet("bitnot (raw-bits types)")),
                    (op, _) => Err(not_yet(format!("{} of this type", op.name()))),
                }
            }
            Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), a, b) => {
                let a = self.expr(a)?;
                let b_proven = self.facts.proven_nonzero(b);
                let b = self.expr(b)?;
                if a.1.is_integer() && b.1.is_integer() {
                    let (a, b, ty) = self.unify_integers(a, b, "integer division")?;
                    let quotient = *op == ArithOp::Div;
                    return match ty {
                        Ty::I64 => Ok((self.floor_divide(quotient, &a, &b), Ty::I64)),
                        // `i32::MIN / -1` is not an `i32`: the quotient of two 32-bit signed
                        // operands is exact at 64 bits, and a remainder (smaller than its
                        // divisor) narrows back to 32.
                        Ty::I32 => {
                            let (a, b) = (
                                self.int_cast(&a, Ty::I32, Ty::I64),
                                self.int_cast(&b, Ty::I32, Ty::I64),
                            );
                            let result = self.floor_divide(quotient, &a, &b);
                            if quotient {
                                Ok((result, Ty::I64))
                            } else {
                                Ok((self.int_cast(&result, Ty::I64, Ty::I32), Ty::I32))
                            }
                        }
                        Ty::U32 | Ty::U64 => {
                            Ok((self.unsigned_divide(quotient, ty, &a, &b, b_proven), ty))
                        }
                        _ => Err(not_yet(
                            "integer division and remainder of a type that is neither 32-bit nor 64-bit",
                        )),
                    };
                }
                if !a.1.is_float() || a.1 != b.1 || *op != ArithOp::Div {
                    return Err(not_yet(format!("{} of this type", op.name())));
                }
                let flags = self.fp_flags(false);
                Ok(self.bind(&format!("fdiv {flags}{} {}, {}", a.1.llvm(), a.0, b.0), a.1))
            }
            // `And` and `Or` stop at the left operand: a right operand that
            // reads memory is evaluated only where the left operand lets it.
            Expr::Arith(op @ (ArithOp::And | ArithOp::Or), a, b) if b.reads_memory() => {
                let (a, a_ty) = self.expr(a)?;
                if a_ty != Ty::Bool {
                    return Err(not_yet(format!("{} of this type", op.name())));
                }
                let result = self.slot(Ty::Bool);
                self.line(&format!("store i1 {a}, ptr {result}, align 1"));
                let (right, end) = (self.label("sc.rhs"), self.label("sc.end"));
                let (taken, skipped) = if *op == ArithOp::And {
                    (&right, &end)
                } else {
                    (&end, &right)
                };
                self.line(&format!("br i1 {a}, label %{taken}, label %{skipped}"));
                self.start_block(&right);
                let (b, b_ty) = self.expr(b)?;
                if b_ty != Ty::Bool {
                    return Err(not_yet(format!("{} of this type", op.name())));
                }
                self.line(&format!("store i1 {b}, ptr {result}, align 1"));
                self.line(&format!("br label %{end}"));
                self.start_block(&end);
                let value = self.fresh("sc");
                self.line(&format!("{value} = load i1, ptr {result}, align 1"));
                Ok((value, Ty::Bool))
            }
            Expr::Arith(op, a, b) => {
                let checked = self.checked_site(expr);
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.arith(*op, checked, a, b)
            }
            Expr::Fma(a, b, c) => {
                let (a, a_ty) = self.expr(a)?;
                let (b, b_ty) = self.expr(b)?;
                let (c, c_ty) = self.expr(c)?;
                if !a_ty.is_float() || b_ty != a_ty || c_ty != a_ty {
                    return Err(internal("fma of anything but one float type"));
                }
                let (ty, name) = (a_ty.llvm(), a_ty.name());
                self.module
                    .declarations
                    .insert(format!("declare {ty} @llvm.fma.{name}({ty}, {ty}, {ty})"));
                Ok(self.bind(
                    &format!("call {ty} @llvm.fma.{name}({ty} {a}, {ty} {b}, {ty} {c})"),
                    a_ty,
                ))
            }
            Expr::Compare(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.1.is_integer() && b.1.is_integer() && (a.1 == Ty::U64) != (b.1 == Ty::U64) {
                    return Ok(self.compare_u64_mixed(*op, a, b));
                }
                let (a, b, a_ty) = if a.1.is_integer() && b.1.is_integer() {
                    self.unify_integers(a, b, "a comparison")?
                } else if a.1 == b.1 {
                    (a.0, b.0, a.1)
                } else {
                    return Err(internal(format!(
                        "a comparison between different types {} and {}",
                        a.1.name(),
                        b.1.name(),
                    )));
                };
                let instruction = match (a_ty, op) {
                    (Ty::F32 | Ty::F64, CompareOp::Eq) => "fcmp oeq",
                    (Ty::F32 | Ty::F64, CompareOp::Ne) => "fcmp une",
                    (Ty::F32 | Ty::F64, CompareOp::Lt) => "fcmp olt",
                    (Ty::F32 | Ty::F64, CompareOp::Le) => "fcmp ole",
                    (Ty::F32 | Ty::F64, CompareOp::Gt) => "fcmp ogt",
                    (Ty::F32 | Ty::F64, CompareOp::Ge) => "fcmp oge",
                    (_, CompareOp::Eq) => "icmp eq",
                    (_, CompareOp::Ne) => "icmp ne",
                    (Ty::Bool, _) => {
                        return Err(not_yet("an ordering comparison of bools"));
                    }
                    (ty, CompareOp::Lt) if ty.is_signed() => "icmp slt",
                    (ty, CompareOp::Le) if ty.is_signed() => "icmp sle",
                    (ty, CompareOp::Gt) if ty.is_signed() => "icmp sgt",
                    (ty, CompareOp::Ge) if ty.is_signed() => "icmp sge",
                    (_, CompareOp::Lt) => "icmp ult",
                    (_, CompareOp::Le) => "icmp ule",
                    (_, CompareOp::Gt) => "icmp ugt",
                    (_, CompareOp::Ge) => "icmp uge",
                };
                Ok(self.bind(&format!("{instruction} {} {a}, {b}", a_ty.llvm()), Ty::Bool))
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                let (cond, cond_ty) = self.expr(cond)?;
                let (then, otherwise) = if then.reads_memory() || otherwise.reads_memory() {
                    // Only the taken arm is evaluated: each arm runs in its own
                    // block and leaves its value in a slot, which the join
                    // reads (the arm not taken leaves its slot undefined, and
                    // the select below does not choose it).
                    let (then_label, else_label, join) = (
                        self.label("sel.then"),
                        self.label("sel.else"),
                        self.label("sel.end"),
                    );
                    self.line(&format!(
                        "br i1 {cond}, label %{then_label}, label %{else_label}"
                    ));
                    let mut slots = Vec::new();
                    for (label, arm) in [(&then_label, then), (&else_label, otherwise)] {
                        self.start_block(label);
                        let (value, ty) = self.expr(arm)?;
                        let slot = self.slot(ty);
                        self.line(&format!(
                            "store {} {value}, ptr {slot}, align {}",
                            ty.llvm(),
                            ty.align()
                        ));
                        self.line(&format!("br label %{join}"));
                        slots.push((slot, ty));
                    }
                    self.start_block(&join);
                    let mut arms = Vec::new();
                    for (slot, ty) in slots {
                        let value = self.fresh("sel");
                        self.line(&format!(
                            "{value} = load {}, ptr {slot}, align {}",
                            ty.llvm(),
                            ty.align()
                        ));
                        arms.push((value, ty));
                    }
                    let mut arms = arms.into_iter();
                    let (Some(then), Some(otherwise)) = (arms.next(), arms.next()) else {
                        return Err(super::internal("a select without both arms"));
                    };
                    (then, otherwise)
                } else {
                    let then = self.expr(then)?;
                    (then, self.expr(otherwise)?)
                };
                let (then, otherwise, then_ty) = if then.1.is_integer() && otherwise.1.is_integer()
                {
                    self.unify_integers(then, otherwise, "a select")?
                } else if then.1 == otherwise.1 {
                    (then.0, otherwise.0, then.1)
                } else {
                    return Err(internal("a select with branches of different types"));
                };
                if cond_ty != Ty::Bool {
                    return Err(internal("a select with a non-bool condition"));
                }
                let ty = then_ty.llvm();
                Ok(self.bind(
                    &format!("select i1 {cond}, {ty} {then}, {ty} {otherwise}"),
                    then_ty,
                ))
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let to = Ty::of_scalar(*to)?.value()?;
                // A plain or wrapping conversion to a 32-bit integer reduces
                // the exact value: arithmetic under it runs at 32 bits.
                let (value, from) = if matches!(to, Ty::I32 | Ty::U32)
                    && matches!(
                        policy.kind(),
                        StorePolicyKind::Plain | StorePolicyKind::Wrapping
                    )
                    && policy.bounds().is_none()
                {
                    self.expr_reduced(value)?
                } else {
                    self.expr(value)?
                };
                if !from.is_number() || !to.is_number() {
                    return Err(not_yet("a conversion to or from bool"));
                }
                if from.is_integer() && to.is_integer() {
                    return self.convert_integer((value, from), to, *policy);
                }
                if from.is_float()
                    && to.is_integer()
                    && policy.kind() == StorePolicyKind::Saturating
                    && policy.bounds().is_none()
                {
                    return Ok(self.saturate_float(&value, from, to));
                }
                if policy.kind() != StorePolicyKind::Plain {
                    return Err(not_yet(format!(
                        "convert with the {} policy",
                        policy.name()
                    )));
                }
                if *rounding != Rounding::NearestEven {
                    return Err(not_yet("convert with toward-zero rounding"));
                }
                let instruction = match (from, to) {
                    (a, b) if a == b => return Ok((value, to)),
                    (from, to) if from.is_integer() && to.is_float() => {
                        if from.is_signed() {
                            "sitofp"
                        } else {
                            "uitofp"
                        }
                    }
                    (from, to) if from.is_float() && to.is_integer() => {
                        if to.is_signed() {
                            "fptosi"
                        } else {
                            "fptoui"
                        }
                    }
                    (Ty::F32, Ty::F64) => "fpext",
                    (Ty::F64, Ty::F32) => "fptrunc",
                    _ => return Err(not_yet("this conversion")),
                };
                Ok(self.bind(
                    &format!("{instruction} {} {value} to {}", from.llvm(), to.llvm()),
                    to,
                ))
            }
            Expr::Math { func, args } => self.math(*func, args),
            Expr::Load { from, width, .. } => {
                if *width != AccessWidth::W1 {
                    return Err(not_yet("vector loads"));
                }
                let (pointer, elem) = self.place(from)?;
                if elem == Ty::Bool {
                    // A bool cell is a byte: nonzero is true.
                    let (byte, _) = self.bind(&format!("load i8, {pointer}, align 1"), Ty::U8);
                    return Ok(self.bind(&format!("icmp ne i8 {byte}, 0"), Ty::Bool));
                }
                let (value, _) = self.bind(
                    &format!("load {}, {pointer}, align {}", elem.llvm(), elem.align()),
                    elem,
                );
                if matches!(elem, Ty::F16 | Ty::Bf16) {
                    // f16 and bf16 are storage only: a load widens them to f32 exactly.
                    return Ok(
                        self.bind(&format!("fpext {} {value} to float", elem.llvm()), Ty::F32)
                    );
                }
                Ok((value, elem))
            }
            Expr::Extract { vector, lane } => match vector.as_ref() {
                Expr::RangeOf(name) => {
                    let value =
                        self.ranges.get(name).cloned().ok_or_else(|| {
                            internal(format!("range `{name}` is not a parameter"))
                        })?;
                    if *lane > 1 {
                        return Err(internal("a range lane past 1"));
                    }
                    Ok(self.bind(
                        &format!("extractelement <2 x i32> {value}, i32 {lane}"),
                        Ty::U32,
                    ))
                }
                Expr::SlabOriginOf(buffer) => {
                    let value = self.slab_origins.get(buffer).cloned().ok_or_else(|| {
                        internal(format!("slab origin `{buffer}` is not a parameter"))
                    })?;
                    if *lane > 1 {
                        return Err(internal("a slab origin lane past 1"));
                    }
                    Ok(self.bind(
                        &format!("extractelement <2 x i64> {value}, i32 {lane}"),
                        Ty::U64,
                    ))
                }
                Expr::Var(var) => self.wide_lane(*var, *lane),
                Expr::FieldOf { param, field } => self
                    .vector_fields
                    .get(&(param.clone(), field.clone()))
                    .and_then(|lanes| lanes.get(usize::from(*lane)))
                    .cloned()
                    .ok_or_else(|| {
                        internal(format!(
                            "vector record field `{param}.{field}` lane {lane} is not bound"
                        ))
                    }),
                _ => Err(not_yet("extract (vector values)")),
            },
            Expr::PackedLoad { from, width, .. } => self.packed_load(from, *width),
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => self.int_dot((a, b, acc), (*a_signed, *b_signed)),
            Expr::Bitcast { value, to } => {
                let (value, from) = self.expr(value)?;
                let to = Ty::of_scalar(*to)?;
                let pair = matches!(
                    (from, to),
                    (Ty::F32, Ty::U32)
                        | (Ty::U32, Ty::F32)
                        | (Ty::F64, Ty::U64)
                        | (Ty::U64, Ty::F64)
                );
                if !pair {
                    return Err(not_yet("a bitcast between these types"));
                }
                Ok(self.bind(
                    &format!("bitcast {} {value} to {}", from.llvm(), to.llvm()),
                    to,
                ))
            }
            Expr::FloatFromBits { bits, format } => self.float_from_bits(bits, *format),
            Expr::FloatToBits { value, format } => self.float_to_bits(value, *format),
            Expr::Dot { a, b, width, .. } => self.dot(a, b, *width),
            Expr::MulHi(a, b) => {
                let (a, a_ty) = self.expr(a)?;
                let (b, b_ty) = self.expr(b)?;
                if a_ty != b_ty || !matches!(a_ty, Ty::I64 | Ty::U64) {
                    return Err(not_yet("mul-hi of anything but two i64 or two u64"));
                }
                let ext = if a_ty == Ty::I64 { "sext" } else { "zext" };
                let (wa, _) = self.bind(&format!("{ext} i64 {a} to i128"), a_ty);
                let (wb, _) = self.bind(&format!("{ext} i64 {b} to i128"), a_ty);
                let (prod, _) = self.bind(&format!("mul i128 {wa}, {wb}"), a_ty);
                let (high, _) = self.bind(&format!("lshr i128 {prod}, 64"), a_ty);
                Ok(self.bind(&format!("trunc i128 {high} to i64"), a_ty))
            }
            Expr::Decimal { op, args } => self.decimal(*op, args),
            Expr::Word { .. } => Err(not_yet("legal word arithmetic")),
            Expr::Overflows { .. } => Err(not_yet("legal overflow test")),
            Expr::SubgroupBroadcast { value, lane }
            | Expr::SubgroupShuffle {
                value,
                src_lane: lane,
            } => {
                let value = self.expr(value)?;
                let lane = self.expr(lane)?;
                self.subgroup_exchange(value, lane)
            }
            Expr::WorkgroupBroadcast { value } => {
                let (x, _) = self.work_item(WorkItem::ThreadId, Axis::X);
                let (y, _) = self.work_item(WorkItem::ThreadId, Axis::Y);
                let (z, _) = self.work_item(WorkItem::ThreadId, Axis::Z);
                let xy = self.fresh("wbxy");
                self.line(&format!("{xy} = or i32 {x}, {y}"));
                let xyz = self.fresh("wbxyz");
                self.line(&format!("{xyz} = or i32 {xy}, {z}"));
                let first = self.fresh("wbfirst");
                self.line(&format!("{first} = icmp eq i32 {xyz}, 0"));
                let store = self.label("wb.store");
                let done = self.label("wb.done");
                self.line(&format!("br i1 {first}, label %{store}, label %{done}"));
                self.start_block(&store);
                let (value, ty) = self.expr(value)?;
                let (t, align) = (ty.llvm(), ty.align());
                self.next += 1;
                let id = self.next;
                let global = format!("@kir.wb.{}.{id}", self.entry);
                self.module.globals.push(format!(
                    "{global} = internal addrspace(3) global [1 x {t}] poison, align {align}"
                ));
                self.line(&format!(
                    "store {t} {value}, ptr addrspace(3) {global}, align {align}"
                ));
                self.line(&format!("br label %{done}"));
                self.start_block(&done);
                let barrier = self.gpu.barrier();
                self.line(&barrier);
                let out = self.fresh("wb");
                self.line(&format!(
                    "{out} = load {t}, ptr addrspace(3) {global}, align {align}"
                ));
                self.line(&barrier);
                Ok((out, ty))
            }
            Expr::SubgroupLane => Ok(self.subgroup_lane()),
            Expr::SubgroupWidth => Ok((self.subgroup.to_string(), Ty::U32)),
            Expr::RangeOf(_) => Err(internal("a range value outside extract")),
            Expr::SlabOriginOf(_) => Err(internal("a slab origin value outside extract")),
            Expr::ThreadId(axis) => Ok(self.work_item(WorkItem::ThreadId, *axis)),
            Expr::GroupId(axis) => Ok(self.work_item(WorkItem::WorkgroupId, *axis)),
            Expr::GroupSize(axis) => Ok(self.work_item(WorkItem::WorkgroupSize, *axis)),
            Expr::ExtentOf { buffer, axis } => {
                let read = self
                    .extents
                    .get(&(buffer.clone(), *axis))
                    .cloned()
                    .ok_or_else(|| {
                        internal(format!("extent {buffer}.{axis} is not a parameter"))
                    })?;
                Ok((read, Ty::U32))
            }
            // A pack is a vector value; the wide store gathers its lanes.
            Expr::Pack { .. } => Err(internal("a pack value outside a wide store")),
        }
    }

    /// `a op b` over two printed operands: integers exact, floats at their
    /// own precision, booleans short of `&&` and `||`.
    fn arith(
        &mut self,
        op: ArithOp,
        checked: bool,
        a: Typed,
        b: Typed,
    ) -> Result<Typed, PrintError> {
        if a.1.is_integer() && b.1.is_integer() {
            if matches!(op, ArithOp::Shr | ArithOp::WrapShl) {
                return Ok(self.shift(op, a, b));
            }
            if matches!(op, ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul) {
                return Ok(self.ring(op, a, b));
            }
            let instruction = match op {
                ArithOp::Add => "add ",
                ArithOp::Sub => "sub ",
                ArithOp::Mul => "mul ",
                ArithOp::BitAnd => "and ",
                ArithOp::BitOr => "or ",
                ArithOp::BitXor => "xor ",
                ArithOp::Shl => {
                    return Err(not_yet("an exact left shift (its lost bits need a fault)"));
                }
                op => return Err(not_yet(format!("{} of this type", op.name()))),
            };
            let (a_ty, b_ty) = (a.1, b.1);
            let (a, b, ty) = if matches!(op, ArithOp::Add | ArithOp::Sub | ArithOp::Mul) {
                self.unify_arithmetic(a, b, op.name())?
            } else {
                self.unify_integers(a, b, op.name())?
            };
            if ty == Ty::I64
                && (checked || (self.fault_record && Self::can_overflow_signed_64(op, a_ty, b_ty)))
            {
                if !self.fault_record {
                    return Err(not_yet(
                        "a 64-bit signed arithmetic overflow with no fault record",
                    ));
                }
                return self.checked_signed_64(op, &a, &b);
            }
            return Ok(self.bind(&format!("{instruction}{} {a}, {b}", ty.llvm()), ty));
        }
        let (a, a_ty) = a;
        let (b, b_ty) = b;
        if a_ty != b_ty {
            return Err(internal(format!(
                "arithmetic between different types {} and {}",
                a_ty.name(),
                b_ty.name(),
            )));
        }
        let instruction = match (op, a_ty) {
            (ArithOp::Add, ty) if ty.is_float() => format!("fadd {}", self.fp_flags(true)),
            (ArithOp::Sub, ty) if ty.is_float() => format!("fsub {}", self.fp_flags(true)),
            (ArithOp::Mul, ty) if ty.is_float() => format!("fmul {}", self.fp_flags(true)),
            (ArithOp::Div, ty) if ty.is_float() => format!("fdiv {}", self.fp_flags(false)),
            (ArithOp::And, Ty::Bool) => "and ".to_owned(),
            (ArithOp::Or, Ty::Bool) => "or ".to_owned(),
            (op, _) => return Err(not_yet(format!("{} of this type", op.name()))),
        };
        Ok(self.bind(&format!("{instruction}{} {a}, {b}", a_ty.llvm()), a_ty))
    }

    /// Whether typing flagged this exact expression as able to leave the
    /// signed 64-bit word: the same classification that makes the stage's
    /// fault record exist, so a flagged site always has the record to fault
    /// through. An unflagged site needs no check when there is no record.
    pub(super) fn checked_site(&self, expr: &Expr) -> bool {
        self.signed_sites
            .contains(&(std::ptr::from_ref(expr) as usize))
    }

    /// `expr` reduced modulo 2^32 when it is integer arithmetic of `+`, `-`
    /// and `*`: each operand is reduced and the operation runs on `i32`,
    /// where overflow wraps. Reducing each operand first gives the same word
    /// as reducing the exact result once, so a conversion to a 32-bit type
    /// (which reduces the exact value) computes a 32-bit index at 32 bits
    /// instead of at 64 and narrowing after. Every other expression prints as
    /// itself.
    pub(super) fn expr_reduced(&mut self, expr: &Expr) -> Result<Typed, PrintError> {
        let Expr::Arith(op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul), a, b) = expr else {
            return self.expr(expr);
        };
        let a = self.expr_reduced(a)?;
        let b = self.expr_reduced(b)?;
        if !a.1.is_integer() || !b.1.is_integer() {
            return self.arith(*op, self.checked_site(expr), a, b);
        }
        let a = self.int_cast(&a.0, a.1, Ty::U32);
        let b = self.int_cast(&b.0, b.1, Ty::U32);
        let instruction = match op {
            ArithOp::Add => "add",
            ArithOp::Sub => "sub",
            _ => "mul",
        };
        Ok(self.bind(&format!("{instruction} i32 {a}, {b}"), Ty::U32))
    }
}
