//! Subgroup and workgroup folds for the PTX printer.
//!
//! The fold's order is data (see `radix_kir::fold`): element `i` goes to
//! partial `i mod P`, each partial folds its elements ascending, and a
//! halving tree combines the partials. A lane of `L` lanes holds partials
//! `lane + j * L` (`j` below `P / L`); the tree steps of at least `L` run in
//! registers, and the steps below it cross lanes: `shfl.sync.down.b32` within
//! a warp, or a `.shared` array with `bar.sync 0` after each step within a
//! workgroup. A workgroup keeps the shared steps only down to twice its
//! subgroup width; warp 0 reads the last shared step back, finishes the steps
//! below it in registers with `shfl.sync.down.b32`, and lane 0 broadcasts the
//! result through `[0]`. A workgroup no wider than a warp keeps the whole
//! shared tree. A warp and the lanes of a workgroup compute the same defined
//! order. The element loop runs full blocks of `P` elements without bounds
//! checks, then one checked block for the remainder.

use crate::kernel::{FoldArrays, KernelPrinter, Local};
use crate::types::{Class, Ty, Value};
use crate::{impossible, internal, not_yet};
use radix_kir::fold::{Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::printer::PrintError;
use radix_kir::{Determinism, Size, VarId};

/// One partial: its value register and, for an ordered fold, the register of
/// the element coordinate (`u32::MAX` is *unseen*).
#[derive(Debug, Clone)]
struct Partial {
    value: String,
    index: Option<String>,
}

struct OrderedConsts {
    zero: String,
    one: String,
    two: String,
}

impl KernelPrinter<'_> {
    /// The literal width of a one-dimensional workgroup launch.
    fn workgroup_lanes(&self) -> Result<u32, PrintError> {
        let [Size::Literal(x), Size::Literal(1), Size::Literal(1)] = &self.launch.workgroup else {
            return Err(not_yet(
                "a workgroup fold under a launch that is not a literal one-dimensional workgroup",
            ));
        };
        // target: PTX workgroup extents are 32-bit
        u32::try_from(*x).map_err(|_| impossible("a workgroup wider than 2^32 - 1"))
    }

    /// Whether `b` strictly outranks `a` under the ordered combine law: values
    /// descending (ascending for `Min`), then coordinates ascending, a number
    /// beats NaN, and NaN beats unseen. Native extrema do not preserve
    /// the coordinate tie rule.
    fn outranks(
        &mut self,
        op: FoldOp,
        ty: Ty,
        a: &Partial,
        b: &Partial,
        constants: Option<&OrderedConsts>,
    ) -> Value {
        let suffix = ty.suffix();
        let (av, bv) = (&a.value, &b.value);
        let (Some(ai), Some(bi), Some(constants)) = (&a.index, &b.index, constants) else {
            unreachable!("an ordered partial carries its coordinate and constants");
        };
        let (better, worse) = if matches!(op, FoldOp::Max | FoldOp::ArgMax) {
            ("gt", "lt")
        } else {
            ("lt", "gt")
        };
        let OrderedConsts { zero, one, two } = constants;
        let pred = |printer: &mut Self, text: String| {
            let out = printer.fresh(Ty::Bool);
            printer.line(text.replace("{}", &out.reg));
            out
        };
        let class = |printer: &mut Self, value: &str, index: &str| -> String {
            let unseen = pred(printer, format!("setp.eq.u32 {{}}, {index}, 4294967295;"));
            let nan = pred(
                printer,
                format!("setp.nan.{suffix} {{}}, {value}, {value};"),
            );
            let number = printer.reg(Class::Word);
            printer.line(format!("selp.u32 {number}, {one}, {two}, {};", nan.reg));
            let class = printer.reg(Class::Word);
            printer.line(format!(
                "selp.u32 {class}, {zero}, {number}, {};",
                unseen.reg
            ));
            class
        };
        let ca = class(self, av, ai);
        let cb = class(self, bv, bi);
        let differ = pred(self, format!("setp.ne.u32 {{}}, {ca}, {cb};"));
        let class_wins = pred(self, format!("setp.gt.u32 {{}}, {cb}, {ca};"));
        let first = pred(self, format!("setp.lt.u32 {{}}, {bi}, {ai};"));
        let better = pred(self, format!("setp.{better}.{suffix} {{}}, {bv}, {av};"));
        let worse = pred(self, format!("setp.{worse}.{suffix} {{}}, {bv}, {av};"));
        let not_worse = pred(self, format!("not.pred {{}}, {};", worse.reg));
        let tie_first = pred(
            self,
            format!("and.pred {{}}, {}, {};", not_worse.reg, first.reg),
        );
        let number_wins = pred(
            self,
            format!("or.pred {{}}, {}, {};", better.reg, tie_first.reg),
        );
        let is_nan = pred(self, format!("setp.eq.u32 {{}}, {ca}, 1;"));
        let same = self.select(&is_nan, &first, &number_wins);
        let is_unseen = pred(self, format!("setp.eq.u32 {{}}, {ca}, 0;"));
        let not_unseen = pred(self, format!("not.pred {{}}, {};", is_unseen.reg));
        let same_class = pred(
            self,
            format!("and.pred {{}}, {}, {};", not_unseen.reg, same.reg),
        );
        self.select(&differ, &class_wins, &same_class)
    }

    /// Combine `high` into `acc`; the accumulator wins a complete tie.
    fn combine(
        &mut self,
        op: FoldOp,
        ty: Ty,
        acc: &Partial,
        high: &Partial,
        constants: Option<&OrderedConsts>,
    ) -> Result<(), PrintError> {
        // A 64-bit integer fold: the sum and product are the ring arithmetic of
        // the word (`add` and `mul.lo` wrap), and the extrema plain comparisons:
        // integers are totally ordered, so `outranks` (a float coordinate law)
        // is never used. An arg fold still carries its winning index, and a
        // tie goes to the lower index.
        if ty.is_integer() {
            if matches!(op, FoldOp::ArgMax | FoldOp::ArgMin) {
                let (Some(ai), Some(hi)) = (&acc.index, &high.index) else {
                    return Err(internal("an integer arg partial without its index"));
                };
                let suffix = ty.suffix();
                let (av, bv) = (&acc.value, &high.value);
                let better_op = if op == FoldOp::ArgMax { "gt" } else { "lt" };
                let better = self.fresh(Ty::Bool);
                self.line(format!(
                    "setp.{better_op}.{suffix} {}, {bv}, {av};",
                    better.reg
                ));
                let same = self.fresh(Ty::Bool);
                self.line(format!("setp.eq.{suffix} {}, {bv}, {av};", same.reg));
                let first = self.fresh(Ty::Bool);
                self.line(format!("setp.lt.u32 {}, {hi}, {ai};", first.reg));
                let tie = self.fresh(Ty::Bool);
                self.line(format!(
                    "and.pred {}, {}, {};",
                    tie.reg, same.reg, first.reg
                ));
                let wins = self.fresh(Ty::Bool);
                self.line(format!(
                    "or.pred {}, {}, {};",
                    wins.reg, better.reg, tie.reg
                ));
                self.line(format!("selp.{suffix} {av}, {bv}, {av}, {};", wins.reg));
                self.line(format!("selp.b32 {ai}, {hi}, {ai}, {};", wins.reg));
                return Ok(());
            }
            let name = match op {
                FoldOp::Sum => "add",
                FoldOp::Product => "mul.lo",
                FoldOp::Max => "max",
                _ => "min",
            };
            self.line(format!(
                "{name}.{} {1}, {1}, {2};",
                ty.suffix(),
                acc.value,
                high.value
            ));
            return Ok(());
        }
        match op {
            FoldOp::Sum | FoldOp::Product => {
                let name = if op == FoldOp::Sum { "add" } else { "mul" };
                let text = self.contractible_op(name, ty);
                self.line(format!("{text} {0}, {0}, {1};", acc.value, high.value));
            }
            FoldOp::Max | FoldOp::Min if acc.index.is_none() => {
                let name = if op == FoldOp::Max { "max" } else { "min" };
                self.line(format!(
                    "{name}{2}.{3} {0}, {0}, {1};",
                    acc.value,
                    high.value,
                    self.ftz(ty),
                    ty.suffix()
                ));
            }
            _ => {
                let wins = self.outranks(op, ty, acc, high, constants);
                let suffix = ty.suffix();
                self.line(format!(
                    "selp.{suffix} {0}, {1}, {0}, {2};",
                    acc.value, high.value, wins.reg
                ));
                if let (Some(ai), Some(hi)) = (&acc.index, &high.index) {
                    self.line(format!("selp.b32 {ai}, {hi}, {ai}, {};", wins.reg));
                }
            }
        }
        Ok(())
    }

    /// A fold in its defined order (see the module documentation), over `f32`
    /// or `f64` values, or a boolean `All`/`Any` fold.
    pub(crate) fn fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if matches!(fold.op, FoldOp::All | FoldOp::Any) {
            return self.bool_fold(fold);
        }
        if !matches!(fold.scope, FoldScope::Workgroup | FoldScope::Subgroup) {
            return Err(not_yet(format!("a {} fold", fold.scope.name())));
        }
        let subgroup = fold.scope == FoldScope::Subgroup;
        // The hardware's order on a subgroup is one partial per lane and the
        // shuffle tree: the defined order of as many partials as lanes. A grid
        // stage marks the lower stage of a grid fold: this fold is the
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
            let elem_ty = {
                // The element reads its domain index, which the fold binds as
                // a `u32`; bind it for the probe too.
                let saved = self.locals.clone();
                self.locals
                    .insert(fold.domain.index, Local::Value(Value::new("0", Ty::U32)));
                let probed = self.probe(&fold.domain.elem);
                self.locals = saved;
                probed?.ty
            };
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
        // A bounded non-arg f32 extremum uses the hardware's `max`/`min`
        // with a NaN identity; a deterministic one keeps the ordered law.
        // PTX has no f64 `max`/`min`, so an f64 extremum always stays ordered.
        let native = matches!(fold.op, FoldOp::Max | FoldOp::Min)
            && ty == Ty::F32
            && self.determinism == Determinism::Bounded;
        // An integer arg fold carries its index too (a tie goes to the lower
        // one); a float ordered fold adds the coordinate law. Integer partials
        // keep an unseen index instead of the float coordinate constants.
        let ordered = arg || (fold.op.is_ordered() && !ty.is_integer() && !native);
        let constants = (ordered && !ty.is_integer()).then(|| OrderedConsts {
            zero: self.u32_const(0),
            one: self.u32_const(1),
            two: self.u32_const(2),
        });
        let per_lane = partials / lanes;
        // A NaN identity lets a number beat an empty partial and preserves
        // NaN for an all-NaN domain. Integer extrema use the type extremes,
        // so an unseen partial never beats an element: an arg partial's value
        // is the element's, so ArgMax starts at the Min side and ArgMin at
        // the Max side.
        let identity = match (ty, fold.op) {
            (Ty::F32, FoldOp::Max | FoldOp::Min) if native => "0f7FC00000",
            (Ty::I64, FoldOp::Sum)
            | (Ty::U64, FoldOp::Sum)
            | (Ty::U64, FoldOp::Max | FoldOp::ArgMax) => "0",
            (Ty::I64, FoldOp::Product) | (Ty::U64, FoldOp::Product) => "1",
            (Ty::I64, FoldOp::Max | FoldOp::ArgMax) => "-9223372036854775808",
            (Ty::I64, _) => "9223372036854775807",
            (Ty::U64, _) => "18446744073709551615",
            (Ty::F64, FoldOp::Product) => "0d3FF0000000000000",
            (Ty::F64, _) => "0d0000000000000000",
            (_, FoldOp::Product) => "0f3F800000",
            _ => "0f00000000",
        };
        let mut parts = Vec::new();
        for _ in 0..per_lane {
            let value = self.fresh(ty).reg;
            self.line(format!("mov.{} {value}, {identity};", ty.suffix()));
            let index = if ordered {
                let index = self.reg(Class::Word);
                self.line(format!("mov.u32 {index}, 4294967295;"));
                Some(index)
            } else {
                None
            };
            parts.push(Partial { value, index });
        }
        let count = self.size(&fold.domain.count)?;
        let tid = self.special("%tid.x");
        // The lane's position in the fold: its subgroup lane, or its
        // workgroup position.
        let lane = if subgroup {
            let lane = self.reg(Class::Word);
            self.line(format!("and.b32 {lane}, {}, {};", tid.reg, lanes - 1));
            lane
        } else {
            tid.reg.clone()
        };
        // Element loop over bases `0, P, 2P, ...`: full blocks run without
        // bounds checks, then one checked block for the remainder.
        let base = self.u32_const(0);
        let head = self.label();
        let tail = self.label();
        let exit = self.label();
        self.start_block(&head);
        let left = self.reg(Class::Word);
        self.line(format!("sub.u32 {left}, {count}, {base};"));
        let full = self.fresh(Ty::Bool);
        self.line(format!("setp.ge.u32 {}, {left}, {partials};", full.reg));
        self.line(format!("@!{} bra {tail};", full.reg));
        self.elements(
            fold,
            ty,
            &parts,
            lanes,
            &count,
            &lane,
            &base,
            false,
            constants.as_ref(),
        )?;
        self.line(format!("add.u32 {base}, {base}, {partials};"));
        self.line(format!("bra {head};"));
        self.start_block(&tail);
        let more = self.fresh(Ty::Bool);
        self.line(format!("setp.lt.u32 {}, {base}, {count};", more.reg));
        self.line(format!("@!{} bra {exit};", more.reg));
        self.elements(
            fold,
            ty,
            &parts,
            lanes,
            &count,
            &lane,
            &base,
            true,
            constants.as_ref(),
        )?;
        self.start_block(&exit);
        // Per-lane tree steps P / 2 down to the lane's own partial.
        let mut step = per_lane / 2;
        while step >= 1 {
            for j in 0..step {
                let (low, high) = (
                    parts[j as usize].clone(),
                    parts[(j + step) as usize].clone(),
                );
                self.combine(fold.op, ty, &low, &high, constants.as_ref())?;
            }
            step /= 2;
        }
        let acc = parts[0].clone();
        if subgroup {
            // Steps S / 2 down to 1 across the warp, then lane 0's value.
            self.shuffle_steps(fold.op, ty, &acc, lanes / 2, constants.as_ref())?;
            let result = if let (true, Some(index)) = (arg, acc.index.as_ref()) {
                Value::new(self.shfl_word("idx", index, "0"), result_ty)
            } else {
                let value = Value::new(acc.value.clone(), ty);
                self.move_across(&value, |printer, bits| printer.shfl_word("idx", bits, "0"))?
            };
            self.locals.insert(fold.result, Local::Value(result));
            return Ok(());
        }
        self.workgroup_tree(
            fold,
            ty,
            lanes,
            &tid,
            &acc,
            arg.then_some(result_ty),
            constants.as_ref(),
        )
    }

    /// Steps `from`, `from / 2`, ... 1 across the warp: lane `l` takes lane
    /// `l + step`'s value and coordinate and combines it in.
    fn shuffle_steps(
        &mut self,
        op: FoldOp,
        ty: Ty,
        acc: &Partial,
        from: u32,
        constants: Option<&OrderedConsts>,
    ) -> Result<(), PrintError> {
        let mut step = from;
        while step >= 1 {
            let value = Value::new(acc.value.clone(), ty);
            let moved = self.move_across(&value, |printer, bits| {
                printer.shfl_word("down", bits, &step.to_string())
            })?;
            let index = acc
                .index
                .as_ref()
                .map(|i| self.shfl_word("down", i, &step.to_string()));
            let high = Partial {
                value: moved.reg,
                index,
            };
            self.combine(op, ty, acc, &high, constants)?;
            step /= 2;
        }
        Ok(())
    }

    /// Combine the `partials` this lane holds under `base`; with `checked`,
    /// skip each element at or past `count` (the last, partial block).
    #[expect(
        clippy::too_many_arguments,
        reason = "a fold block names its domain, its lane plan and its bound"
    )]
    fn elements(
        &mut self,
        fold: &Fold,
        ty: Ty,
        parts: &[Partial],
        lanes: u32,
        count: &str,
        lane: &str,
        base: &str,
        checked: bool,
        constants: Option<&OrderedConsts>,
    ) -> Result<(), PrintError> {
        let ordered = parts.first().is_some_and(|part| part.index.is_some());
        let lane_base = self.reg(Class::Word);
        self.line(format!("add.u32 {lane_base}, {base}, {lane};"));
        for (j, part) in (0u32..).zip(parts) {
            let at = if j == 0 {
                lane_base.clone()
            } else {
                let at = self.reg(Class::Word);
                self.line(format!("add.u32 {at}, {lane_base}, {};", j * lanes));
                at
            };
            let skip = if checked {
                let inside = self.fresh(Ty::Bool);
                self.line(format!("setp.lt.u32 {}, {at}, {count};", inside.reg));
                let skip = self.label();
                self.line(format!("@!{} bra {skip};", inside.reg));
                Some(skip)
            } else {
                None
            };
            let element = self.element(fold.domain.index, &at, &fold.domain.elem)?;
            if element.ty != ty {
                return Err(internal("a fold element of a different type than the fold"));
            }
            let high = Partial {
                value: element.reg,
                index: ordered.then(|| at.clone()),
            };
            self.combine(fold.op, ty, part, &high, constants)?;
            if let Some(skip) = skip {
                self.start_block(&skip);
            }
        }
        Ok(())
    }

    /// Bind the domain index to `at` and evaluate the element expression.
    fn element(
        &mut self,
        index: VarId,
        at: &str,
        elem: &radix_kir::Expr,
    ) -> Result<Value, PrintError> {
        let saved = self.locals.clone();
        self.locals
            .insert(index, Local::Value(Value::new(at, Ty::U32)));
        let element = self.expr(elem);
        self.locals = saved;
        element
    }

    /// The cross-lane steps of a workgroup fold, through `.shared` arrays.
    fn workgroup_tree(
        &mut self,
        fold: &Fold,
        ty: Ty,
        lanes: u32,
        tid: &Value,
        acc: &Partial,
        arg: Option<Ty>,
        constants: Option<&OrderedConsts>,
    ) -> Result<(), PrintError> {
        let suffix = ty.suffix();
        let bytes = ty.bytes();
        let ordered = acc.index.is_some();
        if let Some(arrays) = self.fold_arrays.get(&ty)
            && arrays.lanes != lanes
        {
            return Err(not_yet("workgroup folds of different widths in one kernel"));
        }
        let entry = self.entry.to_owned();
        let mut arrays = if let Some(arrays) = self.fold_arrays.get(&ty).cloned() {
            arrays
        } else {
            let symbol = format!("{entry}_fold_v_{}", ty.name());
            self.module.shared(&symbol, bytes, u64::from(lanes * bytes));
            let values = self.shared_base(&symbol);
            FoldArrays {
                values,
                indices: None,
                lanes,
            }
        };
        if ordered && arrays.indices.is_none() {
            let symbol = format!("{entry}_fold_i_{}", ty.name());
            self.module.shared(&symbol, 4, u64::from(lanes * 4));
            arrays.indices = Some(self.shared_base(&symbol));
        }
        self.fold_arrays.insert(ty, arrays.clone());
        let mine_v = self.reg(Class::Word);
        self.line(format!(
            "mad.lo.s32 {mine_v}, {}, {bytes}, {};",
            tid.reg, arrays.values
        ));
        let mine_i = match (&arrays.indices, ordered) {
            (Some(base), true) => {
                let reg = self.reg(Class::Word);
                self.line(format!("mad.lo.s32 {reg}, {}, 4, {base};", tid.reg));
                Some(reg)
            }
            _ => None,
        };
        self.line(format!("st.shared.{suffix} [{mine_v}], {};", acc.value));
        if let (Some(mine), Some(index)) = (&mine_i, &acc.index) {
            self.line(format!("st.shared.u32 [{mine}], {index};"));
        }
        self.line("bar.sync 0;");
        // The shared steps end at twice the subgroup width; a workgroup no
        // wider than a warp keeps the whole shared tree.
        let last_shared = if lanes > self.subgroup {
            2 * self.subgroup
        } else {
            1
        };
        let mut step = lanes / 2;
        while step >= last_shared {
            let active = self.fresh(Ty::Bool);
            self.line(format!("setp.lt.u32 {}, {}, {step};", active.reg, tid.reg));
            let done = self.label();
            self.line(format!("@!{} bra {done};", active.reg));
            let hv = self.fresh(ty);
            self.line(format!(
                "ld.shared.{suffix} {}, [{mine_v}+{}];",
                hv.reg,
                step * bytes
            ));
            let hi = match &mine_i {
                Some(mine) => {
                    let hi = self.reg(Class::Word);
                    self.line(format!("ld.shared.u32 {hi}, [{mine}+{}];", step * 4));
                    Some(hi)
                }
                None => None,
            };
            let high = Partial {
                value: hv.reg,
                index: hi,
            };
            self.combine(fold.op, ty, acc, &high, constants)?;
            self.line(format!("st.shared.{suffix} [{mine_v}], {};", acc.value));
            if let (Some(mine), Some(index)) = (&mine_i, &acc.index) {
                self.line(format!("st.shared.u32 [{mine}], {index};"));
            }
            self.start_block(&done);
            self.line("bar.sync 0;");
            step /= 2;
        }
        if lanes > self.subgroup {
            // Warp 0 reads the last shared step back (`[tid + S]`), finishes
            // the steps below it in registers, and lane 0 broadcasts.
            let active = self.fresh(Ty::Bool);
            self.line(format!(
                "setp.lt.u32 {}, {}, {};",
                active.reg, tid.reg, self.subgroup
            ));
            let done = self.label();
            self.line(format!("@!{} bra {done};", active.reg));
            let hv = self.fresh(ty);
            self.line(format!(
                "ld.shared.{suffix} {}, [{mine_v}+{}];",
                hv.reg,
                self.subgroup * bytes
            ));
            let hi = match &mine_i {
                Some(mine) => {
                    let hi = self.reg(Class::Word);
                    self.line(format!(
                        "ld.shared.u32 {hi}, [{mine}+{}];",
                        self.subgroup * 4
                    ));
                    Some(hi)
                }
                None => None,
            };
            let high = Partial {
                value: hv.reg,
                index: hi,
            };
            self.combine(fold.op, ty, acc, &high, constants)?;
            self.shuffle_steps(fold.op, ty, acc, self.subgroup / 2, constants)?;
            let first = self.fresh(Ty::Bool);
            self.line(format!("setp.eq.u32 {}, {}, 0;", first.reg, tid.reg));
            self.line(format!("@!{} bra {done};", first.reg));
            self.line(format!(
                "st.shared.{suffix} [{}], {};",
                arrays.values, acc.value
            ));
            if let (Some(indices), Some(index)) = (&arrays.indices, &acc.index) {
                self.line(format!("st.shared.u32 [{indices}], {index};"));
            }
            self.start_block(&done);
            self.line("bar.sync 0;");
        }
        let result = match (arg, &arrays.indices) {
            (Some(result_ty), Some(indices)) => {
                let result = self.fresh(result_ty);
                self.line(format!("ld.shared.u32 {}, [{indices}];", result.reg));
                result
            }
            _ => {
                let result = self.fresh(ty);
                self.line(format!(
                    "ld.shared.{suffix} {}, [{}];",
                    result.reg, arrays.values
                ));
                result
            }
        };
        // A later fold reuses the arrays: every lane must have read first.
        self.line("bar.sync 0;");
        self.locals.insert(fold.result, Local::Value(result));
        Ok(())
    }

    /// A boolean `All` or `Any` fold over `Serial`, `Subgroup`, or `Workgroup`
    /// scope.
    ///
    /// Boolean conjunction and disjunction are associative, commutative, and
    /// exact, so both `Target` and `Defined` orders lower to hardware warp
    /// voting (`vote.sync.{all,any}.pred`) for subgroup folds and hardware CTA
    /// barrier reductions (`bar.red.{and,or}.pred`) for workgroup folds — using
    /// zero `.shared` memory and zero intermediate mask buffer.
    fn bool_fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if !matches!(
            fold.scope,
            FoldScope::Serial | FoldScope::Subgroup | FoldScope::Workgroup
        ) {
            return Err(not_yet(format!("a {} fold", fold.scope.name())));
        }
        if Ty::of_scalar(fold.ty)? != Ty::Bool {
            return Err(not_yet(format!("a {} fold of {}", fold.op.name(), fold.ty)));
        }
        let (lanes, idx) = match fold.scope {
            FoldScope::Serial => (1u32, self.u32_const(0)),
            FoldScope::Subgroup => {
                let lanes = self.subgroup;
                let tid = self.special("%tid.x");
                let lane = self.reg(Class::Word);
                self.line(format!("and.b32 {lane}, {}, {};", tid.reg, lanes - 1));
                (lanes, lane)
            }
            FoldScope::Workgroup => {
                let lanes = self.workgroup_lanes()?;
                let tid = self.special("%tid.x");
                // Copy `%tid.x` into a fresh register so the loop stride never
                // mutates the cached special register used after the fold.
                let idx = self.reg(Class::Word);
                self.line(format!("mov.u32 {idx}, {};", tid.reg));
                (lanes, idx)
            }
            FoldScope::Grid => return Err(not_yet("a grid fold")),
        };
        if fold.scope != FoldScope::Serial {
            if !lanes.is_power_of_two() || lanes < self.subgroup {
                return Err(not_yet(format!(
                    "a boolean fold on {lanes} lanes (needs a power of two at least the subgroup width {})",
                    self.subgroup
                )));
            }
            if let FoldOrder::Defined { partials, .. } = fold.order
                && lanes > partials
            {
                return Err(not_yet(format!(
                    "a fold of {partials} partials on {lanes} lanes (needs a power of two from the subgroup width {} to the partial count)",
                    self.subgroup
                )));
            }
        }

        let is_all = fold.op == FoldOp::All;
        let acc = self.constant(&radix_kir::ir::Constant::Bool(is_all))?;
        let count = self.size(&fold.domain.count)?;

        let head = self.label();
        let exit = self.label();
        let in_bounds = self.fresh(Ty::Bool);
        self.line(format!("setp.lt.u32 {}, {idx}, {count};", in_bounds.reg));
        self.line(format!("@!{} bra {exit};", in_bounds.reg));
        self.start_block(&head);
        let element = self.element(fold.domain.index, &idx, &fold.domain.elem)?;
        if element.ty != Ty::Bool {
            return Err(internal("a boolean fold element that is not a bool"));
        }
        let combine_op = if is_all { "and.pred" } else { "or.pred" };
        self.line(format!("{combine_op} {0}, {0}, {1};", acc.reg, element.reg));
        if is_all {
            self.line(format!("@!{} bra {exit};", acc.reg));
        } else {
            self.line(format!("@{} bra {exit};", acc.reg));
        }
        let rem = self.reg(Class::Word);
        self.line(format!("sub.u32 {rem}, {count}, {idx};"));
        let more = self.fresh(Ty::Bool);
        self.line(format!("setp.gt.u32 {}, {rem}, {lanes};", more.reg));
        self.line(format!("@!{} bra {exit};", more.reg));
        self.line(format!("add.u32 {idx}, {idx}, {lanes};"));
        self.line(format!("bra {head};"));
        self.start_block(&exit);

        let result = match fold.scope {
            FoldScope::Serial => acc,
            FoldScope::Subgroup => {
                let out = self.fresh(Ty::Bool);
                let vote_op = if is_all { "all" } else { "any" };
                self.line(format!(
                    "vote.sync.{vote_op}.pred {}, {}, 0xffffffff;",
                    out.reg, acc.reg
                ));
                out
            }
            FoldScope::Workgroup => {
                let out = self.fresh(Ty::Bool);
                let bar_op = if is_all { "and" } else { "or" };
                self.line(format!(
                    "bar.red.{bar_op}.pred {}, 0, {};",
                    out.reg, acc.reg
                ));
                out
            }
            FoldScope::Grid => return Err(not_yet("a grid fold")),
        };
        self.locals.insert(fold.result, Local::Value(result));
        Ok(())
    }
}
