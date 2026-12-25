//! Statements, places, sizes, constants and locals for the LLVM KIR printer.

use super::{
    AccessWidth, Axis, Constant, Expr, KernelPrinter, Local, Place, PrintError, Rounding,
    ScalarType, Size, Stmt, Ty, Type, VarId, WorkItem, double_literal, float_literal, impossible,
    internal, not_yet,
};
use radix_kir::ir::{AtomicOp, MemoryOrder};

/// The LLVM spelling of a memory order.
fn atomic_order(order: MemoryOrder) -> &'static str {
    match order {
        MemoryOrder::Relaxed => "monotonic",
        MemoryOrder::Acquire => "acquire",
        MemoryOrder::Release => "release",
        MemoryOrder::AcquireRelease => "acq_rel",
    }
}

impl KernelPrinter<'_> {
    pub(super) fn stmt(&mut self, stmt: &Stmt) -> Result<(), PrintError> {
        match stmt {
            Stmt::Let {
                var,
                value:
                    value @ Expr::Load {
                        width: AccessWidth::W2 | AccessWidth::W4,
                        ..
                    },
            } => self.wide_let(*var, value)?,
            Stmt::Let { var, value } => {
                let (text, ty) = self.expr(value)?;
                self.locals.insert(*var, Local::Value(text, ty));
            }
            Stmt::Var { var, ty } => {
                let ty = if *ty == Type::Decimal128 {
                    Ty::Decimal
                } else {
                    Ty::of_type(ty)?.value()?
                };
                let slot = self.slot(ty);
                self.locals.insert(*var, Local::Slot(slot, ty));
            }
            Stmt::Assign { var, value } => {
                let (text, ty) = self.expr(value)?;
                let Some(Local::Slot(slot, slot_ty)) = self.locals.get(var).cloned() else {
                    return Err(internal(format!(
                        "an assignment to v{}, which is not a mutable local",
                        var.0
                    )));
                };
                if !Self::assignable(ty, slot_ty) {
                    return Err(internal(
                        "an assignment of a value that may not fit its variable (state the narrowing with a conversion)",
                    ));
                }
                // An integer that fits is extended to the variable's type.
                let text = if ty == slot_ty {
                    text
                } else {
                    self.int_cast(&text, ty, slot_ty)
                };
                self.store_value(&format!("ptr {slot}"), &text, slot_ty);
            }
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => {
                let (pointer, elem) = self.place(target)?;
                if *width != AccessWidth::W1 {
                    self.wide_store(&pointer, elem, value, *width, *policy)?;
                    return Ok(());
                }
                let value = self.expr(value)?;
                // The destination's type and policy apply at the store.
                self.store_cell(&pointer, value, elem, *policy)?;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let (cond, ty) = self.expr(cond)?;
                if ty != Ty::Bool {
                    return Err(internal("an if condition that is not a bool"));
                }
                let then_label = self.label("then");
                let else_label = self.label("else");
                let end_label = self.label("endif");
                self.line(&format!(
                    "br i1 {cond}, label %{then_label}, label %{else_label}"
                ));
                self.start_block(&then_label);
                self.block(then_block)?;
                self.line(&format!("br label %{end_label}"));
                self.start_block(&else_label);
                self.block(else_block)?;
                self.line(&format!("br label %{end_label}"));
                self.start_block(&end_label);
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
                let (to, to_ty) = self.expr(to)?;
                if from_ty != to_ty || !matches!(from_ty, Ty::I32 | Ty::U32) {
                    return Err(not_yet(
                        "a counted loop whose bounds are not 32-bit integers of one type (state a 32-bit bound with a conversion to u32)",
                    ));
                }
                let step = self.size(step)?;
                let slot = self.slot(from_ty);
                self.line(&format!("store i32 {from}, ptr {slot}, align 4"));
                let head = self.label("for.head");
                let enter = self.label("for.body");
                let exit = self.label("for.exit");
                self.line(&format!("br label %{head}"));
                self.start_block(&head);
                let current = self.fresh("i");
                self.line(&format!("{current} = load i32, ptr {slot}, align 4"));
                let more = self.fresh("more");
                let predicate = if from_ty == Ty::I32 { "slt" } else { "ult" };
                self.line(&format!("{more} = icmp {predicate} i32 {current}, {to}"));
                self.line(&format!("br i1 {more}, label %{enter}, label %{exit}"));
                self.start_block(&enter);
                self.locals
                    .insert(*var, Local::Value(current.clone(), from_ty));
                self.loop_exits.push(exit.clone());
                self.block(body)?;
                self.loop_exits.pop();
                let again = self.fresh("i");
                self.line(&format!("{again} = load i32, ptr {slot}, align 4"));
                let next = self.fresh("next");
                self.line(&format!("{next} = add i32 {again}, {step}"));
                self.line(&format!("store i32 {next}, ptr {slot}, align 4"));
                self.line(&format!("br label %{head}"));
                self.start_block(&exit);
            }
            Stmt::Return => {
                self.line("ret void");
                let dead = self.label("after.return");
                self.start_block(&dead);
            }
            Stmt::Barrier => {
                let barrier = self.gpu.barrier();
                self.line(&barrier);
            }
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Loop { body } => {
                let head = self.label("loop.head");
                let exit = self.label("loop.exit");
                self.line(&format!("br label %{head}"));
                self.start_block(&head);
                self.loop_exits.push(exit.clone());
                self.block(body)?;
                self.loop_exits.pop();
                self.line(&format!("br label %{head}"));
                self.start_block(&exit);
            }
            Stmt::Break => {
                let Some(exit) = self.loop_exits.last().cloned() else {
                    return Err(internal("a break outside a loop"));
                };
                self.line(&format!("br label %{exit}"));
                let dead = self.label("after.break");
                self.start_block(&dead);
            }
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                order,
                result,
                ..
            } => {
                if *op != AtomicOp::Add || expected.is_some() {
                    return Err(not_yet(format!("an atomic {}", op.name())));
                }
                let (pointer, elem) = self.place(target)?;
                if !matches!(elem, Ty::U32 | Ty::I32) {
                    return Err(not_yet("an atomic add on anything but a 32-bit integer"));
                }
                let (value, value_ty) = self.expr(value)?;
                if value_ty != elem {
                    return Err(internal(
                        "an atomic operand of a different type than its cell",
                    ));
                }
                // No sync scope is printed: the default is the widest, which
                // is correct for every KIR scope (a narrower scope is a later
                // optimization).
                let old = self.fresh("old");
                self.line(&format!(
                    "{old} = atomicrmw add {pointer}, i32 {value} {}",
                    atomic_order(*order)
                ));
                if let Some(var) = result {
                    self.locals.insert(*var, Local::Value(old, elem));
                }
            }
            Stmt::Fence { order, .. } => {
                if *order == MemoryOrder::Relaxed {
                    return Err(not_yet("a relaxed fence"));
                }
                self.line(&format!("fence {}", atomic_order(*order)));
            }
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
                Some(self.index64(&text, ty))
            }
            None => None,
        };
        self.fault_with(record.code, detail.as_deref())
    }

    /// The fault record write for `code`, with `detail` an `i64` value.
    pub(super) fn fault_with(&mut self, code: u32, detail: Option<&str>) -> Result<(), PrintError> {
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
        let (group, _) = self.work_item(WorkItem::WorkgroupId, Axis::X);
        let group = self.index64(&group, Ty::U32);
        let local = if self.kernel.domain == radix_kir::KernelDomain::CooperativeOuter {
            group
        } else {
            let (size, _) = self.work_item(WorkItem::WorkgroupSize, Axis::X);
            let (thread, _) = self.work_item(WorkItem::ThreadId, Axis::X);
            let size = self.index64(&size, Ty::U32);
            let thread = self.index64(&thread, Ty::U32);
            let base = self.fresh("fb");
            self.line(&format!("{base} = mul i64 {group}, {size}"));
            let local = self.fresh("fl");
            self.line(&format!("{local} = add i64 {base}, {thread}"));
            local
        };
        // A stage that splits its lanes numbers a fault's lane by the window's
        // `first` plus the grid position: the lowest lane across partitions.
        let lane = match self.lane_window.clone() {
            Some(window) => {
                let range = self
                    .ranges
                    .get(&window)
                    .cloned()
                    .ok_or_else(|| internal(format!("range `{window}` is not a parameter")))?;
                let first = self.fresh("ff");
                self.line(&format!(
                    "{first} = extractelement <2 x i32> {range}, i32 0"
                ));
                let first = self.index64(&first, Ty::U32);
                let lane = self.fresh("fg");
                self.line(&format!("{lane} = add i64 {local}, {first}"));
                lane
            }
            None => local,
        };
        let wanted = self.fresh("fw");
        self.line(&format!("{wanted} = add i64 {lane}, 1"));
        let word = self.fresh("fp");
        self.line(&format!(
            "{word} = getelementptr inbounds i64, ptr addrspace(1) %kir_fault, i32 1"
        ));
        let first = self.fresh("f0");
        self.line(&format!(
            "{first} = load atomic i64, ptr addrspace(1) {word} monotonic, align 8"
        ));
        // The lane word is also the lock on the code and detail words: its top
        // bit is set while one lane writes them, so the record never mixes
        // the words of two lanes. A lane waits only for a higher lane, which
        // it will replace; the winner writes without waiting for anything, so
        // the waiting lanes cannot starve it.
        let entry = self.label("fault.entry");
        let head = self.label("fault.head");
        let check = self.label("fault.check");
        let wait = self.label("fault.wait");
        let attempt = self.label("fault.try");
        let winner = self.label("fault.win");
        let done = self.label("fault.done");
        let after = self.label("after.fault");
        self.line(&format!("br label %{entry}"));
        self.start_block(&entry);
        self.line(&format!("br label %{head}"));
        self.start_block(&head);
        let old = self.fresh("fo");
        let seen = self.fresh("fs");
        let reload = self.fresh("fr");
        self.line(&format!(
            "{old} = phi i64 [ {first}, %{entry} ], [ {seen}, %{attempt} ], [ {reload}, %{wait} ]"
        ));
        let low = self.fresh("fm");
        self.line(&format!("{low} = and i64 {old}, 9223372036854775807"));
        let set = self.fresh("fu");
        self.line(&format!("{set} = icmp ne i64 {low}, 0"));
        let not_higher = self.fresh("fh");
        self.line(&format!("{not_higher} = icmp ule i64 {low}, {wanted}"));
        let settled = self.fresh("fg");
        self.line(&format!("{settled} = and i1 {set}, {not_higher}"));
        self.line(&format!("br i1 {settled}, label %{done}, label %{check}"));
        self.start_block(&check);
        let locked = self.fresh("fq");
        self.line(&format!("{locked} = icmp slt i64 {old}, 0"));
        self.line(&format!("br i1 {locked}, label %{wait}, label %{attempt}"));
        self.start_block(&wait);
        self.line(&format!(
            "{reload} = load atomic i64, ptr addrspace(1) {word} monotonic, align 8"
        ));
        self.line(&format!("br label %{head}"));
        self.start_block(&attempt);
        let lock = self.fresh("fb");
        self.line(&format!("{lock} = or i64 {wanted}, -9223372036854775808"));
        let pair = self.fresh("fx");
        self.line(&format!(
            "{pair} = cmpxchg weak ptr addrspace(1) {word}, i64 {old}, i64 {lock} acquire monotonic"
        ));
        self.line(&format!("{seen} = extractvalue {{ i64, i1 }} {pair}, 0"));
        let won = self.fresh("fk");
        self.line(&format!("{won} = extractvalue {{ i64, i1 }} {pair}, 1"));
        self.line(&format!("br i1 {won}, label %{winner}, label %{head}"));
        self.start_block(&winner);
        self.line(&format!(
            "store atomic i32 {code}, ptr addrspace(1) %kir_fault monotonic, align 4"
        ));
        let cell = self.fresh("fd");
        self.line(&format!(
            "{cell} = getelementptr inbounds i64, ptr addrspace(1) %kir_fault, i32 2"
        ));
        self.line(&format!(
            "store atomic i64 {}, ptr addrspace(1) {cell} monotonic, align 8",
            detail.unwrap_or("0")
        ));
        // The release store is the unlock: it publishes the lane word with the
        // code and detail words written above.
        self.line(&format!(
            "store atomic i64 {wanted}, ptr addrspace(1) {word} release, align 8"
        ));
        self.line(&format!("br label %{done}"));
        self.start_block(&done);
        self.line("ret void");
        self.start_block(&after);
        Ok(())
    }

    pub(super) fn block(&mut self, block: &[Stmt]) -> Result<(), PrintError> {
        let saved = self.locals.clone();
        for stmt in block {
            self.stmt(stmt)?;
        }
        self.locals = saved;
        Ok(())
    }

    /// A place as `ptr addrspace(N) %p`, and its element type.
    pub(super) fn place(&mut self, place: &Place) -> Result<(String, Ty), PrintError> {
        match place {
            Place::Buffer { param, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a buffer index that is not an integer"));
                }
                let (base, elem) = self
                    .buffers
                    .get(param)
                    .cloned()
                    .ok_or_else(|| internal(format!("buffer `{param}` is not a parameter")))?;
                let wide = self.index64(&index, index_ty);
                let pointer = self.fresh("p");
                self.line(&format!(
                    "{pointer} = getelementptr inbounds {}, ptr addrspace(1) {base}, i64 {wide}",
                    elem.storage_llvm()
                ));
                Ok((format!("ptr addrspace(1) {pointer}"), elem))
            }
            Place::Shared { array, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !matches!(index_ty, Ty::I32 | Ty::U32) {
                    return Err(internal("a shared index that is not a 32-bit integer"));
                }
                let (global, elem, len) =
                    self.shared.get(array).cloned().ok_or_else(|| {
                        internal(format!("shared array `{array}` is not declared"))
                    })?;
                let pointer = self.fresh("p");
                self.line(&format!(
                    "{pointer} = getelementptr inbounds [{len} x {}], ptr addrspace(3) {global}, i32 0, i32 {index}",
                    elem.storage_llvm()
                ));
                Ok((format!("ptr addrspace(3) {pointer}"), elem))
            }
            Place::Private { .. } => Err(not_yet("private memory")),
            Place::Scratch { name, index } => {
                let (index, index_ty) = self.expr(index)?;
                if !index_ty.is_integer() {
                    return Err(internal("a scratch index that is not an integer"));
                }
                let (base, elem) = self
                    .scratch
                    .get(name)
                    .cloned()
                    .ok_or_else(|| internal(format!("scratch `{name}` is not bound")))?;
                let wide = self.index64(&index, index_ty);
                let pointer = self.fresh("p");
                self.line(&format!(
                    "{pointer} = getelementptr inbounds {}, ptr addrspace(1) {base}, i64 {wide}",
                    elem.storage_llvm()
                ));
                Ok((format!("ptr addrspace(1) {pointer}"), elem))
            }
        }
    }

    /// An integer index as `i64`: sign-extended from a signed type,
    /// zero-extended from an unsigned one, as is from a 64-bit one.
    pub(super) fn index64(&mut self, index: &str, ty: Ty) -> String {
        self.int_cast(index, ty, Ty::I64)
    }

    pub(super) fn size(&mut self, size: &Size) -> Result<String, PrintError> {
        Ok(match size {
            Size::Literal(value) => u32::try_from(*value)
                // target: GPU sizes are 32-bit
                .map_err(|_| impossible("a size literal above 2^32 - 1"))?
                .to_string(),
            Size::Extent { buffer, axis } => self
                .extents
                .get(&(buffer.clone(), *axis))
                .cloned()
                .ok_or_else(|| {
                    internal(format!(
                        "a size that reads extent {buffer}.{axis}, which the kernel does not declare"
                    ))
                })?,
            Size::Add(a, b) => self.size_op("add", a, b)?,
            Size::Sub(a, b) => self.size_op("sub", a, b)?,
            Size::Mul(a, b) => self.size_op("mul", a, b)?,
            Size::DivCeil(a, b) => {
                let a = self.size(a)?;
                let b = self.size(b)?;
                // `a / b` and one more for a remainder: `a + b - 1` can pass 2^32.
                let (quotient, rest, inexact, carry, out) = (
                    self.fresh("sz"),
                    self.fresh("sz"),
                    self.fresh("sz"),
                    self.fresh("sz"),
                    self.fresh("sz"),
                );
                self.line(&format!("{quotient} = udiv i32 {a}, {b}"));
                self.line(&format!("{rest} = urem i32 {a}, {b}"));
                self.line(&format!("{inexact} = icmp ne i32 {rest}, 0"));
                self.line(&format!("{carry} = zext i1 {inexact} to i32"));
                self.line(&format!("{out} = add i32 {quotient}, {carry}"));
                out
            }
            Size::RoundDown { value, multiple } => {
                let value = self.size(value)?;
                let multiple = self.size(multiple)?;
                let quotient = self.fresh("sz");
                self.line(&format!("{quotient} = udiv i32 {value}, {multiple}"));
                let out = self.fresh("sz");
                self.line(&format!("{out} = mul i32 {quotient}, {multiple}"));
                out
            }
            Size::Min(a, b) => self.size_op("umin", a, b)?,
            Size::Max(a, b) => self.size_op("umax", a, b)?,
        })
    }

    pub(super) fn size_op(&mut self, op: &str, a: &Size, b: &Size) -> Result<String, PrintError> {
        let a = self.size(a)?;
        let b = self.size(b)?;
        let out = self.fresh("sz");
        if op == "umin" || op == "umax" {
            self.module
                .declarations
                .insert(format!("declare i32 @llvm.{op}.i32(i32, i32)"));
            self.line(&format!(
                "{out} = call i32 @llvm.{op}.i32(i32 {a}, i32 {b})"
            ));
        } else {
            self.line(&format!("{out} = {op} i32 {a}, {b}"));
        }
        Ok(out)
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
                Ok((value.to_string(), Ty::I8))
            }
            Constant::Int {
                ty: ScalarType::U8,
                value,
            } => {
                let value =
                    u8::try_from(*value).map_err(|_| internal("a u8 constant out of range"))?;
                // LLVM integers are sign-agnostic: print the i8 bit pattern.
                Ok((i8::from_ne_bytes(value.to_ne_bytes()).to_string(), Ty::U8))
            }
            Constant::Int {
                ty: ScalarType::I16,
                value,
            } => {
                let value =
                    i16::try_from(*value).map_err(|_| internal("an i16 constant out of range"))?;
                Ok((value.to_string(), Ty::I16))
            }
            Constant::Int {
                ty: ScalarType::U16,
                value,
            } => {
                let value =
                    u16::try_from(*value).map_err(|_| internal("a u16 constant out of range"))?;
                // LLVM integers are sign-agnostic: print the i16 bit pattern.
                Ok((i16::from_ne_bytes(value.to_ne_bytes()).to_string(), Ty::U16))
            }
            Constant::Int {
                ty: ScalarType::U32,
                value,
            } => {
                let value =
                    u32::try_from(*value).map_err(|_| internal("a u32 constant out of range"))?;
                // LLVM integers are sign-agnostic: print the i32 bit pattern.
                Ok((i32::from_ne_bytes(value.to_ne_bytes()).to_string(), Ty::U32))
            }
            Constant::Int {
                ty: ScalarType::I32,
                value,
            } => {
                let value =
                    i32::try_from(*value).map_err(|_| internal("an i32 constant out of range"))?;
                Ok((value.to_string(), Ty::I32))
            }
            Constant::Int {
                ty: ScalarType::I64,
                value,
            } => {
                let value =
                    i64::try_from(*value).map_err(|_| internal("an i64 constant out of range"))?;
                Ok((value.to_string(), Ty::I64))
            }
            Constant::Int {
                ty: ScalarType::U64,
                value,
            } => {
                let value =
                    u64::try_from(*value).map_err(|_| internal("a u64 constant out of range"))?;
                Ok((i64::from_ne_bytes(value.to_ne_bytes()).to_string(), Ty::U64))
            }
            Constant::Float {
                ty: ScalarType::F32,
                value,
            } => {
                let value = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
                Ok((float_literal(value), Ty::F32))
            }
            Constant::Float {
                ty: ScalarType::F64,
                value,
            } => Ok((double_literal(*value), Ty::F64)),
            Constant::Int { ty, .. } | Constant::Float { ty, .. } => {
                Err(not_yet(format!("constants of type {ty}")))
            }
        }
    }

    pub(super) fn local(&mut self, var: VarId) -> Result<(String, Ty), PrintError> {
        match self.locals.get(&var).cloned() {
            Some(Local::Value(value, ty)) => Ok((value, ty)),
            Some(Local::Slot(slot, ty)) => {
                let value = self.fresh("v");
                self.line(&format!(
                    "{value} = load {}, ptr {slot}, align {}",
                    ty.llvm(),
                    ty.align()
                ));
                Ok((value, ty))
            }
            None => Err(internal(format!("variable v{} with no known type", var.0))),
        }
    }

    pub(super) fn bind(&mut self, text: &str, ty: Ty) -> (String, Ty) {
        let value = self.fresh("t");
        self.line(&format!("{value} = {text}"));
        (value, ty)
    }
}
