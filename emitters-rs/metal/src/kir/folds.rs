//! Subgroup and workgroup folds for the MSL KIR printer.

use super::numbers::literal;
use super::*;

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

    /// `acc` combined with `value` (the higher partial or the next element),
    /// as statements: `acc_v`, `acc_i` take the winner. A float ordered fold
    /// takes the index too (the element coordinates; `acc` wins a complete
    /// tie); an integer fold's index is only carried by an arg fold, where a
    /// tie goes to the lower index. `ty` is the type of the values: `f32`, or
    /// a 64-bit integer, whose sum and product are the ring arithmetic of the
    /// unsigned word (a signed overflow is undefined in MSL) and whose
    /// extrema are plain comparisons.
    pub(super) fn combine(
        &mut self,
        op: FoldOp,
        ty: Ty,
        acc: (&str, &str),
        value: (&str, &str),
    ) -> Result<(), PrintError> {
        if ty != Ty::F32 {
            let (a, v) = (acc.0, value.0);
            let (ai, vi) = (acc.1, value.1);
            let ring = |expr: String| {
                if ty == Ty::I64 {
                    format!("(long)({expr})")
                } else {
                    expr
                }
            };
            let line = match op {
                FoldOp::Sum => format!("{a} = {};", ring(format!("(ulong){a} + (ulong){v}"))),
                FoldOp::Product => format!("{a} = {};", ring(format!("(ulong){a} * (ulong){v}"))),
                FoldOp::Max => format!("{a} = {v} > {a} ? {v} : {a};"),
                FoldOp::Min => format!("{a} = {v} < {a} ? {v} : {a};"),
                // A tie goes to the lower domain index, whichever side of
                // the combine holds it: an arg reduction's result is the
                // extremum's first index. An unseen index is `u32::MAX`, so a
                // seen element that equals the identity still takes the index.
                FoldOp::ArgMax => format!(
                    "if ({v} > {a} || ({v} == {a} && {vi} < {ai})) {{ {a} = {v}; {ai} = {vi}; }}"
                ),
                FoldOp::ArgMin => format!(
                    "if ({v} < {a} || ({v} == {a} && {vi} < {ai})) {{ {a} = {v}; {ai} = {vi}; }}"
                ),
                _ => return Err(not_yet(format!("combining a `{op:?}` fold of integers"))),
            };
            self.line(&line);
            return Ok(());
        }
        match op {
            FoldOp::Sum => self.line(&format!("{0} = {0} + {1};", acc.0, value.0)),
            FoldOp::Product => self.line(&format!("{0} = {0} * {1};", acc.0, value.0)),
            // A bounded program may use the hardware extremum with a NaN
            // identity: a number still beats NaN and all-NaN yields NaN, but
            // signed-zero ties and NaN payloads may differ.
            FoldOp::Max | FoldOp::Min if self.determinism == Determinism::Bounded => {
                let name = if op == FoldOp::Max { "fmax" } else { "fmin" };
                self.line(&format!("{0} = {name}({0}, {1});", acc.0, value.0));
            }
            FoldOp::Max | FoldOp::Min | FoldOp::ArgMax | FoldOp::ArgMin => {
                let helper = if matches!(op, FoldOp::Max | FoldOp::ArgMax) {
                    "kir_outranks_max"
                } else {
                    "kir_outranks_min"
                };
                self.line(&format!(
                    "if ({helper}({}, {}, {}, {})) {{ {} = {}; {} = {}; }}",
                    acc.0, acc.1, value.0, value.1, acc.0, value.0, acc.1, value.1
                ));
            }
            _ => return Err(not_yet(format!("combining a `{op:?}` fold"))),
        }
        Ok(())
    }

    /// A workgroup fold in its defined order.
    ///
    /// Element `i` goes to partial `i mod P`; each partial folds ascending
    /// from the identity (or unseen); a halving tree combines the partials.
    /// With `G` lanes (a power of two, `32 <= G <= P`), lane `l` holds
    /// partials `l + j * G` for `j < P / G` in registers and folds them in
    /// ascending element order. Tree steps of at least `G` run in registers,
    /// steps from `G / 2` down to 64 through threadgroup memory, step 32 as
    /// the first SIMD group reads it back, and steps 16 to 1 with
    /// `simd_shuffle_down`. Every lane then reads the result. The bits are
    /// the defined order's whatever `G` is: the order is the node's.
    pub(super) fn fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if matches!(fold.op, FoldOp::All | FoldOp::Any) {
            return self.bool_fold(fold);
        }
        if !matches!(fold.scope, FoldScope::Workgroup | FoldScope::Subgroup) {
            return Err(not_yet(format!("a {} fold", fold.scope.name())));
        }
        if fold.order == FoldOrder::Target {
            return self.hardware_fold(fold);
        }
        let subgroup = fold.scope == FoldScope::Subgroup;
        // A grid stage marks the lower stage of a grid fold: this fold is the
        // workgroup's own share, printed like any defined fold.
        let FoldOrder::Defined { partials, .. } = fold.order else {
            return Err(not_yet("a fold whose order is not a defined order"));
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
        // An arg fold's elements are its source's, and its result is the
        // winning element's domain index; every other fold's result is a
        // float or a 64-bit integer, the type its elements are folded in.
        let arg = matches!(fold.op, FoldOp::ArgMax | FoldOp::ArgMin);
        let result_ty = Ty::of_scalar(fold.ty)?;
        if arg {
            if !matches!(result_ty, Ty::I32 | Ty::U32) {
                return Err(not_yet(format!("an arg fold of {}", fold.ty)));
            }
        } else if !matches!(result_ty, Ty::F32 | Ty::I64 | Ty::U64) {
            return Err(not_yet(format!("a fold of {}", fold.ty)));
        }
        // The element reads its domain index, whose type a fold binds as a
        // `u32`; type it before the element expression is evaluated.
        self.var_types.insert(fold.domain.index, Ty::U32);
        let value_ty = if arg {
            // An arg fold keeps the source's values beside the index: `f32`
            // as it is, and an integer source as the 64-bit type the recipe
            // widened it to.
            let elem_ty = self.fold_elem_ty(fold)?;
            if !matches!(elem_ty, Ty::F32 | Ty::I64 | Ty::U64) {
                return Err(not_yet(format!(
                    "an arg fold of {} elements",
                    elem_ty.name()
                )));
            }
            elem_ty
        } else {
            result_ty
        };
        let integer = value_ty != Ty::F32;
        let value_c = value_ty.msl();
        // A subgroup fold runs on one SIMD group, whatever the workgroup; a
        // workgroup fold on the whole literal workgroup.
        let simd = self.simd;
        let (lanes, lane) = if subgroup {
            (simd, "kir_sl")
        } else {
            (self.workgroup_lanes()?, "kir_tid.x")
        };
        if partials == 1 && !subgroup && lanes >= simd && lanes.is_power_of_two() {
            let id = self.folds;
            self.folds += 1;
            let count = self.size(&fold.domain.count)?;
            let identity = match fold.op {
                FoldOp::Sum if value_ty == Ty::F32 => "0.0f",
                FoldOp::Product if value_ty == Ty::F32 => "1.0f",
                _ => {
                    return Err(not_yet(
                        "a serial workgroup fold other than float sum or product",
                    ));
                }
            };
            let element = format!("v{}", fold.domain.index.0);
            let result = format!("v{}", fold.result.0);
            let array = fold_values_array(value_ty);
            if self.fold_arrays.0.insert(array.clone()) {
                self.kernel_scope
                    .push(format!("threadgroup float {array}[{lanes}];"));
            }
            self.line("if (kir_tid.x == 0u) {");
            self.depth += 1;
            self.line(&format!("float f{id}_v0 = {identity};"));
            self.line(&format!(
                "for (uint {element} = 0u; {element} < {count}; {element}++) {{"
            ));
            self.depth += 1;
            let (text, ty) = self.expr(&fold.domain.elem)?;
            if ty != value_ty {
                return Err(internal("a fold element of a different type than the fold"));
            }
            self.line(&format!("const float f{id}_e = {text};"));
            self.combine(
                fold.op,
                value_ty,
                (&format!("f{id}_v0"), ""),
                (&format!("f{id}_e"), ""),
            )?;
            self.depth -= 1;
            self.line("}");
            self.line(&format!("{array}[0] = f{id}_v0;"));
            self.depth -= 1;
            self.line("}");
            self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.line(&format!("const float {result} = {array}[0];"));
            self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.var_types.insert(fold.result, result_ty);
            return Ok(());
        }
        if !simd.is_power_of_two() || !lanes.is_power_of_two() || lanes < simd || lanes > partials {
            return Err(not_yet(format!(
                "a fold of {partials} partials on {lanes} lanes (needs a power of two from the SIMD width {simd} to the partial count)"
            )));
        }
        let per_lane = partials / lanes;
        // A bounded non-arg float extremum uses the hardware's `fmax`/`fmin`
        // with a NaN identity; a deterministic one keeps the ordered law.
        let native = !integer
            && self.determinism == Determinism::Bounded
            && matches!(fold.op, FoldOp::Max | FoldOp::Min);
        // An arg fold carries the winning element's index beside its value;
        // a deterministic float maximum or minimum carries the coordinates
        // for the ordered combine law. An integer extremum is totally ordered,
        // so it needs no index unless it is an arg fold.
        let carries_index =
            arg || (!integer && matches!(fold.op, FoldOp::Max | FoldOp::Min) && !native);
        let float_ordered = !integer && fold.op.is_ordered() && !native;
        if float_ordered {
            self.helpers.insert(Helper::OrderedClass);
            self.helpers
                .insert(if matches!(fold.op, FoldOp::Max | FoldOp::ArgMax) {
                    Helper::OutranksMax
                } else {
                    Helper::OutranksMin
                });
        }
        let id = self.folds;
        self.folds += 1;
        let count = self.size(&fold.domain.count)?;
        let identity = if integer {
            let (low, high) = value_ty
                .bounds()
                .ok_or_else(|| internal("an integer fold of a type with no bounds"))?;
            literal(
                match fold.op {
                    FoldOp::Sum => 0,
                    FoldOp::Product => 1,
                    FoldOp::Max | FoldOp::ArgMax => low,
                    _ => high,
                },
                value_ty,
            )
        } else {
            match fold.op {
                FoldOp::Product => "1.0f",
                FoldOp::Max | FoldOp::Min if native => "as_type<float>(0x7fc00000u)",
                _ => "0.0f",
            }
            .to_owned()
        };
        let value = |j: u32| format!("f{id}_v{j}");
        let index = |j: u32| format!("f{id}_i{j}");
        for j in 0..per_lane {
            self.line(&format!("{value_c} {} = {identity};", value(j)));
            if carries_index {
                self.line(&format!("uint {} = {UNSEEN};", index(j)));
            }
        }
        // Element loop: partial `l + j * G` takes elements `base + l + j * G`.
        let element = format!("v{}", fold.domain.index.0);
        let base = format!("f{id}_base");
        self.line(&format!(
            "for (uint {base} = 0u; {base} < {count}; {base} += {partials}u) {{"
        ));
        self.depth += 1;
        for j in 0..per_lane {
            let offset = j * lanes;
            self.line("{");
            self.depth += 1;
            self.line(&format!(
                "const uint {element} = {base} + {lane} + {offset}u;"
            ));
            self.line(&format!("if ({element} < {count}) {{"));
            self.depth += 1;
            let (text, ty) = self.expr(&fold.domain.elem)?;
            if ty != value_ty {
                return Err(internal("a fold element of a different type than the fold"));
            }
            self.line(&format!("const {value_c} f{id}_e = {text};"));
            let e = format!("f{id}_e");
            self.combine(fold.op, value_ty, (&value(j), &index(j)), (&e, &element))?;
            self.depth -= 1;
            self.line("}");
            self.depth -= 1;
            self.line("}");
        }
        self.depth -= 1;
        self.line("}");
        // Register tree steps: P / 2 down to G.
        let mut step = per_lane / 2;
        while step >= 1 {
            for j in 0..step {
                let (low_v, low_i, high_v, high_i) =
                    (value(j), index(j), value(j + step), index(j + step));
                self.combine(fold.op, value_ty, (&low_v, &low_i), (&high_v, &high_i))?;
            }
            step /= 2;
        }
        let (v0, i0) = (value(0), index(0));
        let result = format!("v{}", fold.result.0);
        // The result: the winning value, or for an arg fold its index.
        let (carried, carried_ty) = if arg {
            (
                i0.clone(),
                if result_ty == Ty::I32 { "int" } else { "uint" },
            )
        } else {
            (v0.clone(), value_c)
        };
        if lanes == simd {
            self.shuffle_steps(fold.op, value_ty, &v0, &i0, carries_index)?;
            // The carried result is an index for an arg fold, whatever the
            // element type is.
            let moved_ty = if arg { Ty::U32 } else { value_ty };
            let broadcast = Self::simd_move(moved_ty, "simd_broadcast_first", &carried, "");
            self.line(&format!("const {carried_ty} {result} = {broadcast};"));
        } else {
            let values_array = fold_values_array(value_ty);
            if self.fold_arrays.0.insert(values_array.clone()) {
                self.kernel_scope
                    .push(format!("threadgroup {value_c} {values_array}[{lanes}];"));
            }
            if carries_index && !self.fold_arrays.1 {
                self.kernel_scope
                    .push(format!("threadgroup uint {FOLD_INDICES}[{lanes}];"));
                self.fold_arrays.1 = true;
            }
            let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
            self.line(&format!("{values_array}[kir_tid.x] = {v0};"));
            if carries_index {
                self.line(&format!("{FOLD_INDICES}[kir_tid.x] = {i0};"));
            }
            self.line(barrier);
            let mut step = lanes / 2;
            while step >= 2 * simd {
                self.line(&format!("if (kir_tid.x < {step}u) {{"));
                self.depth += 1;
                self.line(&format!(
                    "{value_c} f{id}_hv = {values_array}[kir_tid.x + {step}u];"
                ));
                self.line(&format!("{value_c} f{id}_lv = {values_array}[kir_tid.x];"));
                if carries_index {
                    self.line(&format!(
                        "uint f{id}_hi = {FOLD_INDICES}[kir_tid.x + {step}u];"
                    ));
                    self.line(&format!("uint f{id}_li = {FOLD_INDICES}[kir_tid.x];"));
                }
                let (lv, li, hv, hi) = (
                    format!("f{id}_lv"),
                    format!("f{id}_li"),
                    format!("f{id}_hv"),
                    format!("f{id}_hi"),
                );
                self.combine(fold.op, value_ty, (&lv, &li), (&hv, &hi))?;
                self.line(&format!("{values_array}[kir_tid.x] = {lv};"));
                if carries_index {
                    self.line(&format!("{FOLD_INDICES}[kir_tid.x] = {li};"));
                }
                self.depth -= 1;
                self.line("}");
                self.line(barrier);
                step /= 2;
            }
            self.line(&format!("if (kir_tid.x < {simd}u) {{"));
            self.depth += 1;
            let (sv, si) = (format!("f{id}_sv"), format!("f{id}_si"));
            self.line(&format!("{value_c} {sv} = {values_array}[kir_tid.x];"));
            if carries_index {
                self.line(&format!("uint {si} = {FOLD_INDICES}[kir_tid.x];"));
            }
            // Step S as the first SIMD group reads the upper half back.
            self.line(&format!(
                "{value_c} f{id}_uv = {values_array}[kir_tid.x + {simd}u];"
            ));
            if carries_index {
                self.line(&format!(
                    "uint f{id}_ui = {FOLD_INDICES}[kir_tid.x + {simd}u];"
                ));
            }
            let (uv, ui) = (format!("f{id}_uv"), format!("f{id}_ui"));
            self.combine(fold.op, value_ty, (&sv, &si), (&uv, &ui))?;
            self.shuffle_steps(fold.op, value_ty, &sv, &si, carries_index)?;
            if arg {
                self.line(&format!(
                    "if (kir_tid.x == 0u) {{ {FOLD_INDICES}[0] = {si}; }}"
                ));
            } else {
                self.line(&format!(
                    "if (kir_tid.x == 0u) {{ {values_array}[0] = {sv}; }}"
                ));
            }
            self.depth -= 1;
            self.line("}");
            self.line(barrier);
            if arg {
                self.line(&format!("const {carried_ty} {result} = {FOLD_INDICES}[0];"));
            } else {
                self.line(&format!("const {value_c} {result} = {values_array}[0];"));
            }
            // A later fold reuses the arrays: every lane must have read first.
            self.line(barrier);
        }
        self.var_types.insert(fold.result, result_ty);
        Ok(())
    }

    /// A boolean `All` or `Any` fold over `Serial`, `Subgroup`, or `Workgroup`
    /// scope.
    ///
    /// Boolean conjunction and disjunction are associative, commutative, and
    /// exact, so both `Target` and `Defined` orders lower to hardware SIMD-group
    /// voting (`simd_all`/`simd_any`) with zero intermediate mask buffer and
    /// per-lane early exit before reconverging at the collective reduction.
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
        let simd = self.simd;
        let (lanes, lane) = match fold.scope {
            FoldScope::Serial => (1u32, None),
            FoldScope::Subgroup => (simd, Some("kir_sl")),
            FoldScope::Workgroup => (self.workgroup_lanes()?, Some("kir_tid.x")),
            FoldScope::Grid => return Err(not_yet("a grid fold")),
        };
        if fold.scope != FoldScope::Serial {
            if !simd.is_power_of_two() || !lanes.is_power_of_two() || lanes < simd {
                return Err(not_yet(format!(
                    "a boolean fold on {lanes} lanes (needs a power of two at least the SIMD width {simd})"
                )));
            }
            if let FoldOrder::Defined { partials, .. } = fold.order
                && lanes > partials
            {
                return Err(not_yet(format!(
                    "a fold of {partials} partials on {lanes} lanes (needs a power of two from the SIMD width {simd} to the partial count)"
                )));
            }
            if fold.scope == FoldScope::Workgroup && lanes / simd > simd {
                return Err(not_yet(format!(
                    "a boolean workgroup fold with {} SIMD groups (at most {simd})",
                    lanes / simd
                )));
            }
        }
        let is_all = fold.op == FoldOp::All;
        let identity = if is_all { "true" } else { "false" };
        let combine_op = if is_all { "&&" } else { "||" };
        let simd_op = if is_all { "simd_all" } else { "simd_any" };

        let id = self.folds;
        self.folds += 1;
        let count_expr = self.size(&fold.domain.count)?;
        let count = format!("f{id}_n");
        let acc = format!("f{id}_v0");
        let idx = format!("f{id}_i");
        let element = format!("v{}", fold.domain.index.0);
        self.var_types.insert(fold.domain.index, Ty::U32);

        self.line(&format!("const uint {count} = {count_expr};"));
        self.line(&format!("bool {acc} = {identity};"));
        let start = lane.unwrap_or("0u");
        self.line(&format!("for (uint {idx} = {start}; {idx} < {count}; ) {{"));
        self.depth += 1;
        self.line(&format!("const uint {element} = {idx};"));
        let (text, ty) = self.expr(&fold.domain.elem)?;
        if ty != Ty::Bool {
            return Err(internal("a boolean fold element that is not a bool"));
        }
        self.line(&format!("const bool f{id}_e = {text};"));
        self.line(&format!("{acc} = {acc} {combine_op} f{id}_e;"));
        if is_all {
            self.line(&format!("if (!{acc}) {{ break; }}"));
        } else {
            self.line(&format!("if ({acc}) {{ break; }}"));
        }
        self.line(&format!("if ({count} - {idx} <= {lanes}u) {{ break; }}"));
        self.line(&format!("{idx} += {lanes}u;"));
        self.depth -= 1;
        self.line("}");

        let result = format!("v{}", fold.result.0);
        match fold.scope {
            FoldScope::Serial => {
                self.line(&format!("const bool {result} = {acc};"));
            }
            FoldScope::Subgroup => {
                self.line(&format!("const bool {result} = {simd_op}({acc});"));
            }
            FoldScope::Workgroup => {
                let sg = format!("f{id}_sg");
                self.line(&format!("const bool {sg} = {simd_op}({acc});"));
                if lanes == simd {
                    self.line(&format!("const bool {result} = {sg};"));
                } else {
                    let groups = lanes / simd;
                    let values_array = fold_values_array(Ty::Bool);
                    if self.fold_arrays.0.insert(values_array.clone()) {
                        self.kernel_scope
                            .push(format!("threadgroup bool {values_array}[{groups}];"));
                    }
                    let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
                    self.line(&format!(
                        "if (kir_sl == 0u) {{ {values_array}[kir_tid.x / {simd}u] = {sg}; }}"
                    ));
                    self.line(barrier);
                    self.line(&format!("if (kir_tid.x < {simd}u) {{"));
                    self.depth += 1;
                    self.line(&format!(
                        "const bool f{id}_part = (kir_tid.x < {groups}u) ? {values_array}[kir_tid.x] : {identity};"
                    ));
                    self.line(&format!("const bool f{id}_wg = {simd_op}(f{id}_part);"));
                    self.line(&format!(
                        "if (kir_tid.x == 0u) {{ {values_array}[0] = f{id}_wg; }}"
                    ));
                    self.depth -= 1;
                    self.line("}");
                    self.line(barrier);
                    self.line(&format!("const bool {result} = {values_array}[0];"));
                    // A later fold reuses the array: every lane must have read first.
                    self.line(barrier);
                }
            }
            FoldScope::Grid => return Err(not_yet("a grid fold")),
        }
        self.var_types.insert(fold.result, Ty::Bool);
        Ok(())
    }

    /// The type of a fold's elements, from its domain expression.
    ///
    /// An arg fold's value type is the source element's, and its registers are
    /// declared before the element loop, so the type is read from the
    /// expression first. `fold` has typed the domain index already; `expr`
    /// only emits lines and helpers, so the probe's lines are dropped and the
    /// element expression is evaluated again for real.
    fn fold_elem_ty(&mut self, fold: &Fold) -> Result<Ty, PrintError> {
        let saved = self.body.len();
        let depth = self.depth;
        let probed = self.expr(&fold.domain.elem);
        self.body.truncate(saved);
        self.depth = depth;
        probed.map(|(_, ty)| ty)
    }

    /// `function(value, delta)` over a SIMD group, for a value of `ty`: a
    /// 32-bit value moves as it is, a 64-bit integer as its two 32-bit halves
    /// (the SIMD-group functions move words). `delta` is the shuffle's argument
    /// text, empty for a broadcast.
    fn simd_move(ty: Ty, function: &str, value: &str, delta: &str) -> String {
        let args = |word: &str| {
            if delta.is_empty() {
                format!("{function}({word})")
            } else {
                format!("{function}({word}, {delta})")
            }
        };
        if matches!(ty, Ty::I64 | Ty::U64) {
            let high = args(&format!("(uint)((ulong){value} >> 32)"));
            let low = args(&format!("(uint)((ulong){value})"));
            format!("({})(((ulong){high} << 32) | (ulong){low})", ty.msl())
        } else {
            args(value)
        }
    }

    /// Tree steps `S / 2` to 1 across one SIMD group with
    /// `simd_shuffle_down`.
    pub(super) fn shuffle_steps(
        &mut self,
        op: FoldOp,
        ty: Ty,
        value: &str,
        index: &str,
        ordered: bool,
    ) -> Result<(), PrintError> {
        let mut step = self.simd / 2;
        while step >= 1 {
            let (hv, hi) = (format!("{value}_s{step}"), format!("{index}_s{step}"));
            let moved = Self::simd_move(ty, "simd_shuffle_down", value, &format!("{step}u"));
            self.line(&format!("{} {hv} = {moved};", ty.msl()));
            if ordered {
                self.line(&format!("uint {hi} = simd_shuffle_down({index}, {step}u);"));
            }
            self.combine(op, ty, (value, index), (&hv, &hi))?;
            step /= 2;
        }
        Ok(())
    }
}

/// The threadgroup array a workgroup fold of `ty` values combines its lanes
/// through.
fn fold_values_array(ty: Ty) -> String {
    match ty {
        Ty::F32 => FOLD_VALUES.to_owned(),
        other => format!("{FOLD_VALUES}_{}", other.name()),
    }
}
