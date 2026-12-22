//! Subgroup and workgroup folds for the LLVM KIR printer.

use super::{
    Axis, Fold, FoldOp, FoldOrder, FoldScope, Helper, KernelPrinter, Local, PrintError, Size, Ty,
    WorkItem, impossible, internal, not_yet, typed_float_literal,
};

impl KernelPrinter<'_> {
    /// The literal width of a one-dimensional workgroup launch.
    pub(super) fn workgroup_lanes(&self) -> Result<u32, PrintError> {
        let [Size::Literal(x), Size::Literal(1), Size::Literal(1)] = &self.launch.workgroup else {
            return Err(not_yet(
                "a workgroup fold under a launch that is not a literal one-dimensional workgroup",
            ));
        };
        // target: GPU workgroup extents are 32-bit
        u32::try_from(*x).map_err(|_| impossible("a workgroup wider than 2^32 - 1"))
    }

    /// Combine the value `(hv, hi)` of type `ty` into the accumulator
    /// slots `(av, ai)`; the accumulator wins a complete tie.
    pub(super) fn combine(&mut self, op: FoldOp, ty: Ty, acc: (&str, &str), high: (&str, &str)) {
        let (t, align) = (ty.llvm(), ty.align());
        let a = self.fresh("acc");
        self.line(&format!("{a} = load {t}, ptr {}, align {align}", acc.0));
        // A 64-bit integer fold: the sum and product are the ring arithmetic of
        // the word (`add` and `mul` wrap), and the extrema plain comparisons:
        // integers are totally ordered, so no float `Outranks` helper is used.
        // An arg fold still carries its winning index, and a tie goes to the
        // lower index.
        if ty.is_integer() {
            if matches!(op, FoldOp::ArgMax | FoldOp::ArgMin) {
                let ai = self.fresh("acc");
                self.line(&format!("{ai} = load i32, ptr {}, align 4", acc.1));
                let signed = if ty.is_signed() { 's' } else { 'u' };
                let pred = if op == FoldOp::ArgMax { "gt" } else { "lt" };
                let better = self.fresh("wins");
                self.line(&format!(
                    "{better} = icmp {signed}{pred} {t} {}, {a}",
                    high.0
                ));
                let same = self.fresh("same");
                self.line(&format!("{same} = icmp eq {t} {}, {a}", high.0));
                let first = self.fresh("first");
                self.line(&format!("{first} = icmp ult i32 {}, {ai}", high.1));
                let tie = self.fresh("tie");
                self.line(&format!("{tie} = and i1 {same}, {first}"));
                let wins = self.fresh("wins");
                self.line(&format!("{wins} = or i1 {better}, {tie}"));
                let v = self.fresh("acc");
                self.line(&format!("{v} = select i1 {wins}, {t} {}, {t} {a}", high.0));
                let i = self.fresh("acc");
                self.line(&format!("{i} = select i1 {wins}, i32 {}, i32 {ai}", high.1));
                self.line(&format!("store {t} {v}, ptr {}, align {align}", acc.0));
                self.line(&format!("store i32 {i}, ptr {}, align 4", acc.1));
                return;
            }
            let out = self.fresh("acc");
            match op {
                FoldOp::Sum => self.line(&format!("{out} = add {t} {a}, {}", high.0)),
                FoldOp::Product => self.line(&format!("{out} = mul {t} {a}, {}", high.0)),
                _ => {
                    let signed = if ty.is_signed() { 's' } else { 'u' };
                    let better = if op == FoldOp::Max { "gt" } else { "lt" };
                    let wins = self.fresh("wins");
                    self.line(&format!(
                        "{wins} = icmp {signed}{better} {t} {}, {a}",
                        high.0
                    ));
                    self.line(&format!(
                        "{out} = select i1 {wins}, {t} {}, {t} {a}",
                        high.0
                    ));
                }
            }
            self.line(&format!("store {t} {out}, ptr {}, align {align}", acc.0));
            return;
        }
        match op {
            FoldOp::Sum | FoldOp::Product => {
                let instruction = if op == FoldOp::Sum { "fadd" } else { "fmul" };
                let out = self.fresh("acc");
                self.line(&format!(
                    "{out} = {instruction} {}{t} {a}, {}",
                    self.fp_flags(false),
                    high.0
                ));
                self.line(&format!("store {t} {out}, ptr {}, align {align}", acc.0));
            }
            _ => {
                let helper = if matches!(op, FoldOp::Max | FoldOp::ArgMax) {
                    Helper::OutranksMax(ty)
                } else {
                    Helper::OutranksMin(ty)
                };
                let ai = self.fresh("acc");
                self.line(&format!("{ai} = load i32, ptr {}, align 4", acc.1));
                let wins = self.fresh("wins");
                self.line(&format!(
                    "{wins} = call i1 {}({t} {a}, i32 {ai}, {t} {}, i32 {})",
                    helper.symbol(),
                    high.0,
                    high.1
                ));
                let v = self.fresh("acc");
                self.line(&format!("{v} = select i1 {wins}, {t} {}, {t} {a}", high.0));
                let i = self.fresh("acc");
                self.line(&format!("{i} = select i1 {wins}, i32 {}, i32 {ai}", high.1));
                self.line(&format!("store {t} {v}, ptr {}, align {align}", acc.0));
                self.line(&format!("store i32 {i}, ptr {}, align 4", acc.1));
            }
        }
    }

    /// A fold in its defined order (see the module documentation), over
    /// `f32` or `f64` values.
    #[allow(
        clippy::too_many_lines,
        reason = "one defined-order fold: elements, register tree, then subgroup or shared tree"
    )]
    pub(super) fn fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if !matches!(fold.scope, FoldScope::Workgroup | FoldScope::Subgroup) {
            return Err(not_yet(format!("a {} fold", fold.scope.name())));
        }
        let subgroup = fold.scope == FoldScope::Subgroup;
        // The hardware's order on a subgroup is one partial per lane and the
        // shuffle tree: the defined order of as many partials as lanes.
        // A grid stage marks the lower stage of a grid fold: this fold is the
        // workgroup's own share, printed like any defined fold.
        let FoldOrder::Defined { partials, .. } = (if fold.order == FoldOrder::Target && subgroup {
            FoldOrder::defined(self.subgroup)
        } else {
            fold.order.clone()
        }) else {
            return Err(not_yet(
                "a fold whose order is not a defined order (a hardware-ordered fold needs a subgroup scope)",
            ));
        };
        if !matches!(
            fold.op,
            FoldOp::Sum
                | FoldOp::Product
                | FoldOp::Max
                | FoldOp::Min
                | FoldOp::ArgMax
                | FoldOp::ArgMin
        ) {
            return Err(not_yet(format!("a {} fold", fold.op.name())));
        }
        // An arg fold's elements are the source's values (an `f32`, or the
        // 64-bit integer the recipe widened them to) and its result is the
        // winning element's domain index (`u32::MAX` when no element was
        // seen); every other fold's result is the float or the 64-bit integer
        // it folds.
        let arg = matches!(fold.op, FoldOp::ArgMax | FoldOp::ArgMin);
        let ty = if arg {
            if !matches!(Ty::of_scalar(fold.ty)?, Ty::I32 | Ty::U32) {
                return Err(not_yet(format!("an arg fold of {}", fold.ty)));
            }
            let (body, next, allocas, locals) = (
                self.body.len(),
                self.next,
                self.allocas.len(),
                self.locals.clone(),
            );
            // The element reads its domain index, which the fold binds as a
            // `u32`; bind it for the probe too.
            self.locals
                .insert(fold.domain.index, Local::Value("0".into(), Ty::U32));
            let elem_ty = self.expr(&fold.domain.elem)?.1;
            self.body.truncate(body);
            self.next = next;
            self.allocas.truncate(allocas);
            self.locals = locals;
            if !matches!(elem_ty, Ty::F32 | Ty::I64 | Ty::U64) {
                return Err(not_yet(format!(
                    "an arg fold of {} elements",
                    elem_ty.name()
                )));
            }
            elem_ty
        } else {
            Ty::of_scalar(fold.ty)?
        };
        if !ty.is_float() && !matches!(ty, Ty::I64 | Ty::U64) {
            return Err(not_yet(format!("a fold of {}", fold.ty)));
        }
        let result_ty = Ty::of_scalar(fold.ty)?;
        let (t, align) = (ty.llvm(), ty.align());
        // A subgroup fold runs on one hardware subgroup (the target's warp
        // or wave); a workgroup fold on the whole literal workgroup.
        let lanes = if subgroup {
            self.subgroup
        } else {
            self.workgroup_lanes()?
        };
        if !lanes.is_power_of_two() || lanes < self.subgroup || lanes > partials {
            return Err(not_yet(format!(
                "a fold of {partials} partials on {lanes} lanes (needs a power of two from the subgroup width {} to the partial count)",
                self.subgroup
            )));
        }
        let ordered = !ty.is_integer()
            && matches!(
                fold.op,
                FoldOp::Max | FoldOp::Min | FoldOp::ArgMax | FoldOp::ArgMin
            );
        if ordered {
            self.module
                .helpers
                .insert(if matches!(fold.op, FoldOp::Max | FoldOp::ArgMax) {
                    Helper::OutranksMax(ty)
                } else {
                    Helper::OutranksMin(ty)
                });
        }
        let per_lane = partials / lanes;
        let identity = if ty.is_integer() {
            // The extrema's identities are the type's extremes, so a partial that
            // met no element never beats one that did.
            match (fold.op, ty) {
                (FoldOp::Product, _) => "1".to_owned(),
                (FoldOp::Max | FoldOp::ArgMax, Ty::I64) => i64::MIN.to_string(),
                (FoldOp::Min | FoldOp::ArgMin, Ty::I64) => i64::MAX.to_string(),
                (FoldOp::Sum | FoldOp::Max | FoldOp::ArgMax, _) => "0".to_owned(),
                _ => "-1".to_owned(),
            }
        } else {
            typed_float_literal(if fold.op == FoldOp::Product { 1.0 } else { 0.0 }, ty)
        };
        let mut values = Vec::new();
        let mut indices = Vec::new();
        for _ in 0..per_lane {
            let v = self.slot(ty);
            self.line(&format!("store {t} {identity}, ptr {v}, align {align}"));
            values.push(v);
            let i = self.slot(Ty::U32);
            self.line(&format!("store i32 -1, ptr {i}, align 4"));
            indices.push(i);
        }
        let count = self.size(&fold.domain.count)?;
        let (tid, _) = self.work_item(WorkItem::ThreadId, Axis::X);
        // The lane's position in the fold: its subgroup lane, or its
        // workgroup position.
        let lane = if subgroup {
            let lane = self.fresh("lane");
            self.line(&format!("{lane} = urem i32 {tid}, {lanes}"));
            lane
        } else {
            tid.clone()
        };
        // Element loop over bases `0, P, 2P, ...`.
        let base_slot = self.slot(Ty::U32);
        self.line(&format!("store i32 0, ptr {base_slot}, align 4"));
        let head = self.label("fold.head");
        let enter = self.label("fold.body");
        let exit = self.label("fold.exit");
        self.line(&format!("br label %{head}"));
        self.start_block(&head);
        let base = self.fresh("base");
        self.line(&format!("{base} = load i32, ptr {base_slot}, align 4"));
        let more = self.fresh("more");
        self.line(&format!("{more} = icmp ult i32 {base}, {count}"));
        self.line(&format!("br i1 {more}, label %{enter}, label %{exit}"));
        self.start_block(&enter);
        for j in 0..per_lane {
            let at = self.fresh("elem.at");
            let lane_base = self.fresh("elem.lane");
            self.line(&format!("{lane_base} = add i32 {base}, {lane}"));
            self.line(&format!("{at} = add i32 {lane_base}, {}", j * lanes));
            let inside = self.fresh("inside");
            self.line(&format!("{inside} = icmp ult i32 {at}, {count}"));
            let take = self.label("fold.take");
            let skip = self.label("fold.skip");
            self.line(&format!("br i1 {inside}, label %{take}, label %{skip}"));
            self.start_block(&take);
            let saved = self.locals.clone();
            self.locals
                .insert(fold.domain.index, Local::Value(at.clone(), Ty::U32));
            let (element, element_ty) = self.expr(&fold.domain.elem)?;
            self.locals = saved;
            if element_ty != ty {
                return Err(internal("a fold element of a different type than the fold"));
            }
            let (v, i) = (values[j as usize].clone(), indices[j as usize].clone());
            self.combine(fold.op, ty, (&v, &i), (&element, &at));
            self.line(&format!("br label %{skip}"));
            self.start_block(&skip);
        }
        let next = self.fresh("base");
        self.line(&format!("{next} = add i32 {base}, {partials}"));
        self.line(&format!("store i32 {next}, ptr {base_slot}, align 4"));
        self.line(&format!("br label %{head}"));
        self.start_block(&exit);
        // Per-lane tree steps P / 2 down to G.
        let mut step = per_lane / 2;
        while step >= 1 {
            for j in 0..step {
                let (hv, hi) = (
                    values[(j + step) as usize].clone(),
                    indices[(j + step) as usize].clone(),
                );
                let high_v = self.fresh("hv");
                self.line(&format!("{high_v} = load {t}, ptr {hv}, align {align}"));
                let high_i = self.fresh("hi");
                self.line(&format!("{high_i} = load i32, ptr {hi}, align 4"));
                let (v, i) = (values[j as usize].clone(), indices[j as usize].clone());
                self.combine(fold.op, ty, (&v, &i), (&high_v, &high_i));
            }
            step /= 2;
        }
        if subgroup {
            // Steps S / 2 down to 1 across the subgroup, then lane 0's value.
            let mut step = lanes / 2;
            while step >= 1 {
                let v0 = self.fresh("v0");
                self.line(&format!(
                    "{v0} = load {t}, ptr {}, align {align}",
                    values[0]
                ));
                let i0 = self.fresh("i0");
                self.line(&format!("{i0} = load i32, ptr {}, align 4", indices[0]));
                let high_v = self.move_float(&v0, ty, |p, bits| p.shuffle_down(bits, step));
                let high_i = self.shuffle_down(&i0, step);
                let (v, i) = (values[0].clone(), indices[0].clone());
                self.combine(fold.op, ty, (&v, &i), (&high_v, &high_i));
                step /= 2;
            }
            let result = if arg {
                let i0 = self.fresh("i0");
                self.line(&format!("{i0} = load i32, ptr {}, align 4", indices[0]));
                self.first_lane(&i0)
            } else {
                let v0 = self.fresh("v0");
                self.line(&format!(
                    "{v0} = load {t}, ptr {}, align {align}",
                    values[0]
                ));
                self.move_float(&v0, ty, Self::first_lane)
            };
            self.locals
                .insert(fold.result, Local::Value(result, result_ty));
            return Ok(());
        }
        // Cross-lane steps through shared memory.
        let (shared_v, shared_i) = match self.fold_arrays.get(&ty) {
            Some((v, i, width)) if *width == lanes => (v.clone(), i.clone()),
            Some(_) => {
                return Err(not_yet("workgroup folds of different widths in one kernel"));
            }
            None => {
                let v = format!("@kir.fold.v.{}.{}", ty.name(), self.entry);
                let i = format!("@kir.fold.i.{}.{}", ty.name(), self.entry);
                self.module.globals.push(format!(
                    "{v} = internal addrspace(3) global [{lanes} x {t}] poison, align {align}"
                ));
                self.module.globals.push(format!(
                    "{i} = internal addrspace(3) global [{lanes} x i32] poison, align 4"
                ));
                self.fold_arrays.insert(ty, (v.clone(), i.clone(), lanes));
                (v, i)
            }
        };
        let shared_at = |printer: &mut Self, array: &str, elem: &str, index: &str| -> String {
            let pointer = printer.fresh("sp");
            printer.line(&format!(
                "{pointer} = getelementptr inbounds [{lanes} x {elem}], ptr addrspace(3) {array}, i32 0, i32 {index}"
            ));
            pointer
        };
        let mine_v = shared_at(self, &shared_v, t, &tid);
        let mine_i = shared_at(self, &shared_i, "i32", &tid);
        let v0 = self.fresh("v0");
        self.line(&format!(
            "{v0} = load {t}, ptr {}, align {align}",
            values[0]
        ));
        self.line(&format!(
            "store {t} {v0}, ptr addrspace(3) {mine_v}, align {align}"
        ));
        let i0 = self.fresh("i0");
        self.line(&format!("{i0} = load i32, ptr {}, align 4", indices[0]));
        self.line(&format!(
            "store i32 {i0}, ptr addrspace(3) {mine_i}, align 4"
        ));
        let barrier = self.gpu.barrier();
        self.line(&barrier);
        let mut step = lanes / 2;
        while step >= 1 {
            let active = self.fresh("active");
            self.line(&format!("{active} = icmp ult i32 {tid}, {step}"));
            let take = self.label("tree.take");
            let done = self.label("tree.done");
            self.line(&format!("br i1 {active}, label %{take}, label %{done}"));
            self.start_block(&take);
            let partner = self.fresh("partner");
            self.line(&format!("{partner} = add i32 {tid}, {step}"));
            let partner_v = shared_at(self, &shared_v, t, &partner);
            let partner_i = shared_at(self, &shared_i, "i32", &partner);
            let hv = self.fresh("hv");
            self.line(&format!(
                "{hv} = load {t}, ptr addrspace(3) {partner_v}, align {align}"
            ));
            let hi = self.fresh("hi");
            self.line(&format!(
                "{hi} = load i32, ptr addrspace(3) {partner_i}, align 4"
            ));
            // Combine into the lane's slot, then publish it.
            let lv = self.fresh("lv");
            self.line(&format!(
                "{lv} = load {t}, ptr addrspace(3) {mine_v}, align {align}"
            ));
            let li = self.fresh("li");
            self.line(&format!(
                "{li} = load i32, ptr addrspace(3) {mine_i}, align 4"
            ));
            self.line(&format!("store {t} {lv}, ptr {}, align {align}", values[0]));
            self.line(&format!("store i32 {li}, ptr {}, align 4", indices[0]));
            let (v, i) = (values[0].clone(), indices[0].clone());
            self.combine(fold.op, ty, (&v, &i), (&hv, &hi));
            let nv = self.fresh("nv");
            self.line(&format!(
                "{nv} = load {t}, ptr {}, align {align}",
                values[0]
            ));
            let ni = self.fresh("ni");
            self.line(&format!("{ni} = load i32, ptr {}, align 4", indices[0]));
            self.line(&format!(
                "store {t} {nv}, ptr addrspace(3) {mine_v}, align {align}"
            ));
            self.line(&format!(
                "store i32 {ni}, ptr addrspace(3) {mine_i}, align 4"
            ));
            self.line(&format!("br label %{done}"));
            self.start_block(&done);
            self.line(&barrier);
            step /= 2;
        }
        let result = self.fresh("fold");
        let result_ty = if arg {
            let zero = shared_at(self, &shared_i, "i32", "0");
            self.line(&format!(
                "{result} = load i32, ptr addrspace(3) {zero}, align 4"
            ));
            result_ty
        } else {
            let zero = shared_at(self, &shared_v, t, "0");
            self.line(&format!(
                "{result} = load {t}, ptr addrspace(3) {zero}, align {align}"
            ));
            ty
        };
        // A later fold reuses the arrays: every lane must have read first.
        self.line(&barrier);
        self.locals
            .insert(fold.result, Local::Value(result, result_ty));
        Ok(())
    }
}
