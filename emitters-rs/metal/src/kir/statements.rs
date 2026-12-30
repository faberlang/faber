//! Statements, places, sizes and constants for the MSL KIR printer.

use super::*;
use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};

impl KernelPrinter<'_> {
    pub(super) fn stmt(&mut self, stmt: &Stmt) -> Result<(), PrintError> {
        match stmt {
            Stmt::Let {
                var,
                value:
                    Expr::Math {
                        func: MathFn::SinCos,
                        args,
                    },
            } => {
                let [arg] = args.as_slice() else {
                    return Err(internal("sincos arity"));
                };
                let (x, ty) = self.expr(arg)?;
                if ty != Ty::F32 {
                    return Err(internal("sincos of anything but f32"));
                }
                self.helpers.insert(Helper::SinCosPair);
                self.wide_vars.insert(*var, (Ty::F32, 2));
                self.line(&format!(
                    "const float2 v{} = kir_math_sincos_pair({x});",
                    var.0
                ));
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
                if let Some(word) = self.reduced_ring_word(value)? {
                    self.var_types.insert(*var, Ty::U32);
                    self.reduced_words.insert(*var);
                    self.line(&format!("const uint v{} = {word};", var.0));
                    return Ok(());
                }
                if let Expr::Var(src) = value
                    && self.reduced_words.contains(src)
                {
                    self.var_types.insert(*var, Ty::U32);
                    self.reduced_words.insert(*var);
                    self.line(&format!("const uint v{} = v{};", var.0, src.0));
                    return Ok(());
                }
                let (text, ty) = self.expr(value)?;
                self.var_types.insert(*var, ty);
                self.line(&format!("const {} v{} = {text};", ty.msl(), var.0));
            }
            Stmt::Let { var, value } => {
                if matches!(
                    value,
                    Expr::Arith(ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor, _, _)
                ) && self.is_word_bitwise(value)
                {
                    let (_, ty) = self.expr(value)?;
                    let text = self.word_bitwise(value)?;
                    self.var_types.insert(*var, ty);
                    self.widened_words.insert(*var);
                    self.line(&format!("const uint v{} = {text};", var.0));
                    return Ok(());
                }
                if let Expr::Arith(ArithOp::Shr, input, count) = value
                    && let Some(count) = super::expressions::immediate_count(count)
                    && count < 32
                    && self.is_word_bitwise(input)
                {
                    let (_, ty) = self.expr(input)?;
                    let input = self.word_bitwise(input)?;
                    self.var_types.insert(*var, ty);
                    self.widened_words.insert(*var);
                    self.line(&format!("const uint v{} = ({input} >> {count});", var.0));
                    return Ok(());
                }
                if let Some((input, count)) = super::expressions::masked_word_shift(value) {
                    let text = self.masked_shift_word(input, count)?;
                    self.var_types.insert(*var, Ty::U64);
                    self.widened_words.insert(*var);
                    self.line(&format!("const uint v{} = {text};", var.0));
                    return Ok(());
                }
                if let Expr::Convert {
                    value: inner,
                    to: to @ (ScalarType::U64 | ScalarType::I64),
                    policy: StorePolicy::Plain,
                    rounding,
                } = value
                {
                    let target = Ty::of_scalar(*to)?;
                    let (text, ty) = self.expr(inner)?;
                    // Signed wide literals need no register-saving materialization.
                    if ty == Ty::U32
                        && (*to == ScalarType::U64 || !matches!(inner.as_ref(), Expr::Const(_)))
                    {
                        self.var_types.insert(*var, target);
                        self.widened_words.insert(*var);
                        self.line(&format!("const uint v{} = {text};", var.0));
                    } else {
                        let (text, ty) =
                            self.convert_value((text, ty), target, StorePolicy::Plain, *rounding)?;
                        self.var_types.insert(*var, ty);
                        self.line(&format!("const {} v{} = {text};", ty.msl(), var.0));
                    }
                    return Ok(());
                }
                let (text, ty) = self.expr(value)?;
                self.var_types.insert(*var, ty);
                self.line(&format!("const {} v{} = {text};", ty.msl(), var.0));
            }
            Stmt::Var { var, ty } => {
                let ty = if *ty == Type::Decimal128 {
                    Ty::Decimal
                } else {
                    Ty::of_type(ty)?.value()?
                };
                self.var_types.insert(*var, ty);
                self.line(&format!("{} v{};", ty.msl(), var.0));
            }
            Stmt::Assign { var, value } => {
                let (text, ty) = self.expr(value)?;
                if !Self::assignable(ty, self.var_ty(*var)?) {
                    return Err(internal(
                        "an assignment of a value that may not fit its variable (state the narrowing with a conversion)",
                    ));
                }
                self.line(&format!("v{} = {text};", var.0));
            }
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => {
                if let Place::Private { array, .. } = target
                    && self
                        .private
                        .get(array)
                        .is_some_and(|(_, _, read_only)| *read_only)
                {
                    return Err(internal(format!(
                        "store into constant private array `{array}`"
                    )));
                }
                let (place, elem) = self.place(target)?;
                if *width != AccessWidth::W1 {
                    self.wide_store(target, &place, elem, value, *width, *policy)?;
                    return Ok(());
                }
                if matches!(elem, Ty::I32 | Ty::U32)
                    && *policy == StorePolicy::Wrapping
                    && let Some(word) = self.reduced_ring_word(value)?
                {
                    self.store_cell(&place, (word, Ty::U32), elem)?;
                    return Ok(());
                }
                let value = self.expr(value)?;
                self.store_cell(&place, value, elem)?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let (text, ty) = self.expr(cond)?;
                if ty != Ty::Bool {
                    return Err(internal("an if condition that is not a bool"));
                }
                self.line(&format!("if ({text}) {{"));
                let snapshot = self.facts.snapshot_flow();
                self.facts.push_flow_guard(cond, true);
                self.block(then_block)?;
                self.facts.restore_flow(snapshot);
                if else_block.is_empty() {
                    self.line("}");
                } else {
                    self.line("} else {");
                    let snapshot = self.facts.snapshot_flow();
                    self.facts.push_flow_guard(cond, false);
                    self.block(else_block)?;
                    self.facts.restore_flow(snapshot);
                    self.line("}");
                }
            }
            Stmt::For {
                var,
                from,
                to,
                step,
                body,
                ..
            } => {
                let (from, from_ty) = self.expr(from)?;
                let invariants = if self.word_induction {
                    self.loop_word_invariants(body)
                } else {
                    Vec::new()
                };
                // The bound is reevaluated on every iteration, after body mutations.
                let snapshot = self.facts.snapshot_flow();
                self.facts.invalidate_assigned_in(body);
                for invariant in &invariants {
                    self.facts.push_flow_guard(invariant, true);
                }
                let (to, to_ty) = self.expr(to)?;
                if from_ty != to_ty || !matches!(from_ty, Ty::I32 | Ty::U32 | Ty::I64 | Ty::U64) {
                    return Err(not_yet(
                        "a counted loop whose bounds are not 32- or 64-bit integers of one type",
                    ));
                }
                let step = self.size(step)?;
                let step = match from_ty {
                    Ty::I32 => format!("(int)({step})"),
                    Ty::I64 => format!("(long)({step})"),
                    _ => step,
                };
                self.var_types.insert(*var, from_ty);
                let name = format!("v{}", var.0);
                self.line(&format!(
                    "for ({} {name} = {from}; {name} < {to}; {name} += {step}) {{",
                    from_ty.msl()
                ));
                self.block(body)?;
                self.facts.restore_flow(snapshot);
                self.line("}");
            }
            Stmt::Loop { body } => {
                self.line("while (true) {");
                let invariants = if self.word_induction {
                    self.loop_word_invariants(body)
                } else {
                    Vec::new()
                };
                let snapshot = self.facts.snapshot_flow();
                self.facts.invalidate_assigned_in(body);
                for invariant in &invariants {
                    self.facts.push_flow_guard(invariant, true);
                }
                self.block(body)?;
                self.facts.restore_flow(snapshot);
                self.line("}");
            }
            Stmt::Break => self.line("break;"),
            Stmt::Return => self.line("return;"),
            Stmt::Barrier => self.line("threadgroup_barrier(mem_flags::mem_threadgroup);"),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            } => self.atomic(
                *op,
                target,
                value,
                expected.as_ref(),
                *scope,
                *order,
                *result,
            )?,
            Stmt::Fence { scope, .. } => {
                // MSL names a fence by the memory it orders and has no
                // acquire/release forms: the sequentially consistent fence
                // orders both ways. It is a per-thread fence, as in the other
                // printers: never a barrier, so a lane may fence alone.
                match scope {
                    Scope::Workgroup => self.line(
                        "atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);",
                    ),
                    Scope::Device => self.line(
                        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);",
                    ),
                }
            }
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Scan(_) => return Err(not_yet("scans")),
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
            } => self.frag_store(*frag, to, pitch, epilogue.as_ref())?,
            Stmt::TileMma { spec, a, b, acc } => self.tile_mma(*spec, *a, *b, *acc)?,
            Stmt::Matmul2d {
                tile_m,
                tile_n,
                simdgroups,
                transpose_right,
                elem,
                acc,
                out_elem,
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
            } => self.matmul2d(
                *tile_m,
                *tile_n,
                *simdgroups,
                *transpose_right,
                *elem,
                *acc,
                *out_elem,
                a,
                b,
                c,
                m,
                n,
                k,
                tile_row,
                tile_col,
            )?,
            Stmt::Fault(record) => self.fault(record)?,
        }
        Ok(())
    }

    /// A device fault: the thread writes the fault record and exits. The
    /// record's lane word (`lane + 1`, zero for no fault) is won by the lowest
    /// faulting lane with a compare-exchange loop that also locks the code and
    /// detail words while the winner writes them
    /// ([`radix_kir::BindingSource::FaultRecord`]).
    fn fault(&mut self, record: &radix_kir::ir::FaultRecord) -> Result<(), PrintError> {
        let detail = match &record.detail {
            Some(detail) => {
                let (text, ty) = self.expr(detail)?;
                if !ty.is_integer() {
                    return Err(internal("a fault detail that is not an integer"));
                }
                format!("ulong({text})")
            }
            None => "0ul".to_owned(),
        };
        self.fault_with(record.code, &detail)
    }

    /// The fault record write for `code`, with `detail` an MSL `ulong`
    /// expression.
    pub(super) fn fault_with(&mut self, code: u32, detail: &str) -> Result<(), PrintError> {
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
            .check_literal_fault_lanes_with_limit(i32::MAX as u64)
            .map_err(|error| not_yet(error.to_string()))?;
        self.line("{");
        self.depth += 1;
        // A stage that splits its lanes numbers a fault's lane by the window's
        // `first` plus the grid position: the lowest lane across partitions.
        let base = match &self.lane_window {
            Some(window) => {
                let msl = self
                    .ranges
                    .get(window)
                    .ok_or_else(|| internal(format!("range `{window}` is not a parameter")))?;
                format!(" + {msl}.x")
            }
            None => String::new(),
        };
        self.line(&format!(
            "const uint kir_f_want = kir_gid.x * kir_gsz.x + kir_tid.x{base} + 1u;"
        ));
        self.helpers.insert(Helper::FaultWrite);
        self.line(&format!(
            "kir_fault_write(kir_fault, kir_f_want, {code}u, {detail});"
        ));
        self.line("return;");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// An atomic add on a `u32` or `i32` cell, relaxed (MSL's only order; the
    /// fences around it carry the ordering), returning the old value when
    /// the program binds it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the statement's own fields, unpacked"
    )]
    fn atomic(
        &mut self,
        op: AtomicOp,
        target: &Place,
        value: &Expr,
        expected: Option<&Expr>,
        scope: Scope,
        order: MemoryOrder,
        result: Option<VarId>,
    ) -> Result<(), PrintError> {
        if op != AtomicOp::Add || expected.is_some() {
            return Err(not_yet(format!("an atomic {}", op.name())));
        }
        if order != MemoryOrder::Relaxed {
            // target: MSL atomics are relaxed
            return Err(impossible(format!(
                "an atomic with {} order (MSL atomics are relaxed; order them with fences)",
                order.name()
            )));
        }
        let (place, elem) = self.place(target)?;
        let (space, expected_scope) = match target {
            Place::Shared { .. } => ("threadgroup", Scope::Workgroup),
            Place::Buffer { .. } | Place::Scratch { .. } => ("device", Scope::Device),
            Place::Private { .. } => return Err(not_yet("an atomic on private memory")),
        };
        if scope != expected_scope {
            return Err(not_yet("an atomic whose scope is not its memory's"));
        }
        let atomic = match elem {
            Ty::U32 => "atomic_uint",
            Ty::I32 => "atomic_int",
            _ => {
                return Err(not_yet("an atomic add on anything but a 32-bit integer"));
            }
        };
        let (value, value_ty) = self.expr(value)?;
        if value_ty != elem {
            return Err(internal(
                "an atomic operand of a different type than its cell",
            ));
        }
        let call = format!(
            "atomic_fetch_add_explicit(({space} {atomic}*)(&{place}), {value}, memory_order_relaxed)"
        );
        match result {
            Some(var) => {
                self.var_types.insert(var, elem);
                self.line(&format!("const {} v{} = {call};", elem.msl(), var.0));
            }
            None => self.line(&format!("{call};")),
        }
        Ok(())
    }

    /// Record `var == base + offset` for straight-line bounded buffer index folding.
    pub(super) fn record_index_offset(&mut self, var: VarId, value: &Expr) {
        let candidate = match value {
            Expr::Var(src) => Some((*src, 0_u32)),
            Expr::Arith(ArithOp::Add, a, b) => match (a.as_ref(), b.as_ref()) {
                (Expr::Var(src), Expr::Const(Constant::Int { value: c, .. }))
                | (Expr::Const(Constant::Int { value: c, .. }), Expr::Var(src))
                    if *c >= 0 =>
                {
                    u32::try_from(*c).ok().map(|off| (*src, off))
                }
                _ => None,
            },
            _ => None,
        };
        let Some((src, delta)) = candidate else {
            return;
        };
        if src == var
            || !self.facts.proven_in(value, 0, i128::from(u32::MAX))
            || !self
                .facts
                .proven_in(&Expr::Var(src), 0, i128::from(u32::MAX))
        {
            return;
        }
        let (base, base_off) = self.index_offsets.get(&src).copied().unwrap_or((src, 0));
        if base == var || !self.var_types.contains_key(&base) {
            return;
        }
        if let Some(total_off) = base_off.checked_add(delta)
            && self
                .facts
                .proven_in(&Expr::Var(base), 0, i128::from(u32::MAX))
        {
            self.index_offsets.insert(var, (base, total_off));
        }
    }

    fn folded_buffer_index(&mut self, index: &Expr) -> Option<String> {
        let (raw_var, raw_off) = match index {
            Expr::Var(v) => (*v, 0_u32),
            Expr::Arith(ArithOp::Add, a, b) => match (a.as_ref(), b.as_ref()) {
                (Expr::Var(v), Expr::Const(Constant::Int { value: c, .. }))
                | (Expr::Const(Constant::Int { value: c, .. }), Expr::Var(v))
                    if *c >= 0 =>
                {
                    (*v, u32::try_from(*c).ok()?)
                }
                _ => return None,
            },
            _ => return None,
        };
        let (base, total_off) = if let Some(&(b, off)) = self.index_offsets.get(&raw_var) {
            (b, off.checked_add(raw_off)?)
        } else {
            (raw_var, raw_off)
        };
        if total_off == 0
            || !self.facts.proven_in(index, 0, i128::from(u32::MAX))
            || !self
                .facts
                .proven_in(&Expr::Var(base), 0, i128::from(u32::MAX))
        {
            return None;
        }
        let base_ty = *self.var_types.get(&base)?;
        let expr = if self.widened_words.contains(&base) || base_ty == Ty::U32 {
            format!("((ulong)v{} + {}ul)", base.0, total_off)
        } else {
            match base_ty {
                Ty::I64 => format!("(v{} + {}l)", base.0, total_off),
                Ty::U64 => format!("(v{} + {}ul)", base.0, total_off),
                Ty::I32 => format!("((long)v{} + {}l)", base.0, total_off),
                _ => return None,
            }
        };
        Some(expr)
    }

    /// A buffer place as an MSL lvalue, and its element type.
    pub(super) fn place(&mut self, place: &Place) -> Result<(String, Ty), PrintError> {
        match place {
            Place::Buffer { param, index } => {
                if let Some(folded) = self.folded_buffer_index(index) {
                    let info = self
                        .buffers
                        .get(param)
                        .ok_or_else(|| internal(format!("buffer `{param}` is not a parameter")))?;
                    return Ok((format!("{}[{folded}]", info.name), info.elem));
                }
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a buffer index that is not an integer"));
                }
                let info = self
                    .buffers
                    .get(param)
                    .ok_or_else(|| internal(format!("buffer `{param}` is not a parameter")))?;
                Ok((format!("{}[{index}]", info.name), info.elem))
            }
            Place::Shared { array, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a shared index that is not an integer"));
                }
                let (name, elem) = self
                    .shared
                    .get(array)
                    .ok_or_else(|| internal(format!("shared array `{array}` is not declared")))?;
                Ok((format!("{name}[{index}]"), *elem))
            }
            Place::Private { array, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a private index that is not an integer"));
                }
                let (name, elem, _) = self
                    .private
                    .get(array)
                    .ok_or_else(|| internal(format!("private array `{array}` is not declared")))?;
                Ok((format!("{name}[{index}]"), *elem))
            }
            Place::Scratch { name, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a scratch index that is not an integer"));
                }
                let (msl, elem) = self
                    .scratch
                    .get(name)
                    .ok_or_else(|| internal(format!("scratch `{name}` is not bound")))?;
                Ok((format!("{msl}[{index}]"), *elem))
            }
        }
    }

    pub(super) fn size(&mut self, size: &Size) -> Result<String, PrintError> {
        Ok(match size {
            Size::Literal(value) => {
                // target: GPU sizes are 32-bit
                let value = u32::try_from(*value).map_err(|_| impossible("a size literal above 2^32 - 1"))?;
                format!("{value}u")
            }
            Size::Extent { buffer, axis } => self
                .extents
                .get(&(buffer.clone(), *axis))
                .cloned()
                .ok_or_else(|| internal(format!("a size that reads extent {buffer}.{axis}, which the kernel does not declare")))?,
            Size::Add(a, b) => format!("({} + {})", self.size(a)?, self.size(b)?),
            Size::Sub(a, b) => format!("({} - {})", self.size(a)?, self.size(b)?),
            Size::Mul(a, b) => format!("({} * {})", self.size(a)?, self.size(b)?),
            Size::DivCeil(a, b) => {
                let divisor = self.size(b)?;
                let value = self.size(a)?;
                if let Size::Literal(n) = b.as_ref() {
                    if let Ok(n) = u32::try_from(*n) {
                        if n.is_power_of_two() {
                            return Ok(format!("(({value} >> {}u) + (({value} & {}u) != 0u ? 1u : 0u))", n.trailing_zeros(), n - 1));
                        }
                    }
                }
                self.helpers.insert(Helper::DivCeil);
                format!("kir_div_ceil({value}, {divisor})")
            }
            Size::RoundDown { value, multiple } => {
                let multiple = self.size(multiple)?;
                format!("(({} / {multiple}) * {multiple})", self.size(value)?)
            }
            Size::Min(a, b) => format!("min({}, {})", self.size(a)?, self.size(b)?),
            Size::Max(a, b) => format!("max({}, {})", self.size(a)?, self.size(b)?),
        })
    }

    pub(super) fn constant(constant: &Constant) -> Result<(String, Ty), PrintError> {
        match constant {
            Constant::Bool(value) => Ok((value.to_string(), Ty::Bool)),
            Constant::Int {
                ty: ScalarType::I8,
                value,
            } => {
                let value =
                    i8::try_from(*value).map_err(|_| internal("an i8 constant out of range"))?;
                Ok((format!("char({value})"), Ty::I8))
            }
            Constant::Int {
                ty: ScalarType::U8,
                value,
            } => {
                let value =
                    u8::try_from(*value).map_err(|_| internal("a u8 constant out of range"))?;
                Ok((format!("uchar({value}u)"), Ty::U8))
            }
            Constant::Int {
                ty: ScalarType::I16,
                value,
            } => {
                let value =
                    i16::try_from(*value).map_err(|_| internal("an i16 constant out of range"))?;
                Ok((format!("short({value})"), Ty::I16))
            }
            Constant::Int {
                ty: ScalarType::U16,
                value,
            } => {
                let value =
                    u16::try_from(*value).map_err(|_| internal("a u16 constant out of range"))?;
                Ok((format!("ushort({value}u)"), Ty::U16))
            }
            Constant::Int {
                ty: ScalarType::U32,
                value,
            } => {
                let value =
                    u32::try_from(*value).map_err(|_| internal("a u32 constant out of range"))?;
                Ok((format!("{value}u"), Ty::U32))
            }
            Constant::Int {
                ty: ScalarType::I32,
                value,
            } => {
                let value =
                    i32::try_from(*value).map_err(|_| internal("an i32 constant out of range"))?;
                // `-2147483648` is not a valid int literal; build the minimum from its parts.
                let text = if value == i32::MIN {
                    "(-2147483647 - 1)".to_owned()
                } else if value < 0 {
                    format!("({value})")
                } else {
                    value.to_string()
                };
                Ok((text, Ty::I32))
            }
            Constant::Int {
                ty: ScalarType::I64,
                value,
            } => {
                let value =
                    i64::try_from(*value).map_err(|_| internal("an i64 constant out of range"))?;
                Ok((super::numbers::literal(i128::from(value), Ty::I64), Ty::I64))
            }
            Constant::Int {
                ty: ScalarType::U64,
                value,
            } => {
                let value =
                    u64::try_from(*value).map_err(|_| internal("a u64 constant out of range"))?;
                Ok((format!("{value}ul"), Ty::U64))
            }
            Constant::Float {
                ty: ScalarType::F32,
                value,
            } => {
                let value = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
                Ok((float_literal(value), Ty::F32))
            }
            Constant::Int { ty, .. } | Constant::Float { ty, .. } => {
                Err(not_yet(format!("constants of type {ty}")))
            }
        }
    }

    pub(super) fn const_array_item(
        constant: &Constant,
        target_ty: Ty,
    ) -> Result<String, PrintError> {
        match (constant, target_ty) {
            (Constant::Bool(value), Ty::Bool) => Ok(value.to_string()),
            (Constant::Int { value, .. }, Ty::I8) => {
                let v = i8::try_from(*value)
                    .map_err(|_| internal("an i8 constant array item out of range"))?;
                Ok(super::numbers::literal(i128::from(v), Ty::I8))
            }
            (Constant::Int { value, .. }, Ty::U8) => {
                let v = u8::try_from(*value)
                    .map_err(|_| internal("a u8 constant array item out of range"))?;
                Ok(format!("{v}u"))
            }
            (Constant::Int { value, .. }, Ty::I16) => {
                let v = i16::try_from(*value)
                    .map_err(|_| internal("an i16 constant array item out of range"))?;
                Ok(super::numbers::literal(i128::from(v), Ty::I16))
            }
            (Constant::Int { value, .. }, Ty::U16) => {
                let v = u16::try_from(*value)
                    .map_err(|_| internal("a u16 constant array item out of range"))?;
                Ok(format!("{v}u"))
            }
            (Constant::Int { value, .. }, Ty::I32) => {
                let v = i32::try_from(*value)
                    .map_err(|_| internal("an i32 constant array item out of range"))?;
                Ok(super::numbers::literal(i128::from(v), Ty::I32))
            }
            (Constant::Int { value, .. }, Ty::U32) => {
                let v = u32::try_from(*value)
                    .map_err(|_| internal("a u32 constant array item out of range"))?;
                Ok(format!("{v}u"))
            }
            (Constant::Int { value, .. }, Ty::I64) => {
                let v = i64::try_from(*value)
                    .map_err(|_| internal("an i64 constant array item out of range"))?;
                Ok(super::numbers::literal(i128::from(v), Ty::I64))
            }
            (Constant::Int { value, .. }, Ty::U64) => {
                let v = u64::try_from(*value)
                    .map_err(|_| internal("a u64 constant array item out of range"))?;
                Ok(format!("{v}ul"))
            }
            (Constant::Float { value, .. }, Ty::F32) => {
                let v = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
                Ok(float_literal(v))
            }
            (Constant::Float { value, .. }, Ty::F16) => {
                let v = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
                Ok(format!("half({})", float_literal(v)))
            }
            (Constant::Float { value, .. }, Ty::Bf16) => {
                let v = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
                let bits = radix_kir::semantics::f32_to_bf16(v, Rounding::NearestEven);
                Ok(format!(
                    "as_type<bfloat>(static_cast<ushort>(0x{bits:04x}u))"
                ))
            }
            (_, Ty::Decimal) => Err(not_yet("constant private arrays of type decimal128")),
            _ => Err(internal(format!(
                "constant private array element mismatch for {}",
                target_ty.name()
            ))),
        }
    }
}
