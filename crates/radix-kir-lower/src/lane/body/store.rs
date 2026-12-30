//! Assignments, place/buffer/slot stores, and static integer range policies.
//!
//! Width and store policies apply once where a value lands in a typed local
//! slot or tensor cell: plain integers fault when out of range, saturating
//! words clamp, modular words reduce, and trapping policy floats fault on
//! non-finite values.

use super::ops::{convert, convert_with, int_const, narrow_unsigned, uint_const};
use super::{Body, Buffer, RangeCheck, Slot, Val};
use crate::LowerError;
use crate::lane::types::{
    Carrier, Cell, carrier, impossible, modular_width, narrow_policy_scalar, not_yet,
    plain_int_range, policy_float, policy_float_scalar, ranged_int_spec, resolve, vector_shape,
};
use radix_kir::build::expr;
use radix_kir::ir::{
    ArithOp, Constant, MathFn, RangeStorePolicy, Rounding, StorePolicy, StorePolicyKind, UnaryOp,
};
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, FAULT_FATAL_ARITHMETIC, Place, ScalarType, Stmt};
use radix_mir::{
    MirOperand, MirPlace, MirPlaceBase, MirProjection, MirType, MirValue, MirValueKind,
};
use radix_types::{FloatPolicy, IntPolicy, NumericWidth, Type, TypeTable};

/// How a value of integer type `ty` lands in a narrower or differently signed
/// carrier: a modular word reduces, a saturating word clamps, anything else
/// must fit.
pub(in crate::lane) fn policy_of(types: &TypeTable, ty: MirType) -> StorePolicy {
    match types.get(resolve(types, ty)) {
        Type::ModularWord(_) => StorePolicy::Wrapping,
        Type::SaturatingWord(_) => StorePolicy::Saturating,
        Type::RangedInt { policy, lo, hi, .. } => StorePolicy::Ranged {
            policy: match policy {
                IntPolicy::Trapping => RangeStorePolicy::Trapping,
                IntPolicy::Wrapping => RangeStorePolicy::Wrapping,
                IntPolicy::Saturating => RangeStorePolicy::Saturating,
            },
            lo: *lo,
            hi: *hi,
        },
        Type::WitnessRangedInt { policy, .. } => match policy {
            IntPolicy::Trapping => StorePolicy::Trapping,
            IntPolicy::Wrapping => StorePolicy::Wrapping,
            IntPolicy::Saturating => StorePolicy::Saturating,
        },
        _ => StorePolicy::Plain,
    }
}

/// The carrier-landing policy of a cell's store policy.
pub(super) fn landing(policy: StorePolicy) -> StorePolicy {
    match policy.kind() {
        StorePolicyKind::Wrapping | StorePolicyKind::Saturating => policy.base(),
        StorePolicyKind::Plain | StorePolicyKind::Trapping => StorePolicy::Plain,
    }
}

/// `value` lies outside `low..=high`, as a flag; `None` when the value's
/// carrier cannot leave the range. Both sides are written whenever the
/// carrier can spell them, including a side the carrier alone proves
/// impossible: the two-sided `y < low || y > high` faulting guard is the
/// shape `Facts` recognizes (`range_checked`) and narrows `y` through, so
/// pruning an impossible side would drop the range fact the check carries.
/// A bound outside the carrier's own range has no spelling and stays pruned.
pub(super) fn out_of_range(value: &Val, low: i128, high: i128) -> Option<Expr> {
    let (carrier_low, carrier_high) = match value.carrier {
        Carrier::Int => (i128::from(i64::MIN), i128::from(i64::MAX)),
        Carrier::UInt => (0, i128::from(u64::MAX)),
        _ => return None,
    };
    let constant = |value_of: i128| {
        Expr::Const(Constant::Int {
            ty: value.carrier.scalar(),
            value: value_of,
        })
    };
    if high < carrier_low || low > carrier_high {
        return Some(Expr::Const(Constant::Bool(true)));
    }
    if low <= carrier_low && high >= carrier_high {
        return None;
    }
    let spelled = |bound: i128| match value.carrier {
        Carrier::Int => i64::try_from(bound).is_ok(),
        Carrier::UInt => u64::try_from(bound).is_ok(),
        _ => false,
    };
    let below = spelled(low).then(|| expr::lt(value.expr.clone(), constant(low)));
    let above = spelled(high).then(|| expr::gt(value.expr.clone(), constant(high)));
    match (below, above) {
        (Some(below), Some(above)) => Some(expr::or(below, above)),
        (Some(one), None) | (None, Some(one)) => Some(one),
        (None, None) => None,
    }
}

fn i64_bound_const(value: i128) -> Result<Expr, LowerError> {
    i64::try_from(value)
        .map(int_const)
        .map_err(|_| not_yet("a ranged integer bound outside i64"))
}

fn u64_bound_const(value: i128) -> Result<Expr, LowerError> {
    u64::try_from(value)
        .map(uint_const)
        .map_err(|_| not_yet("a ranged integer bound outside u64"))
}

fn clamp_expr(value: Expr, lo: Expr, hi: Expr) -> Expr {
    expr::select(
        expr::lt(value.clone(), lo.clone()),
        lo,
        expr::select(expr::gt(value.clone(), hi.clone()), hi, value),
    )
}

fn wrap_signed_offset(
    value: Expr,
    lo: i128,
    span_u: Expr,
    span_m1_u: Expr,
) -> Result<Expr, LowerError> {
    if lo > i128::from(i64::MAX) {
        let lo_m1 = u64_bound_const(lo - 1)?;
        let dist = Expr::arith(
            ArithOp::WrapSub,
            lo_m1,
            convert_with(value, ScalarType::U64, StorePolicy::Wrapping),
        );
        return Ok(Expr::arith(
            ArithOp::WrapSub,
            span_m1_u,
            expr::rem(dist, span_u),
        ));
    }
    if lo == i128::from(i64::MIN) {
        let dist = convert_with(
            Expr::arith(ArithOp::WrapSub, value, i64_bound_const(lo)?),
            ScalarType::U64,
            StorePolicy::Wrapping,
        );
        return Ok(expr::rem(dist, span_u));
    }
    let lo_i = i64_bound_const(lo)?;
    let lo_m1_i = i64_bound_const(lo - 1)?;
    let pos_dist = convert_with(
        Expr::arith(ArithOp::WrapSub, value.clone(), lo_i.clone()),
        ScalarType::U64,
        StorePolicy::Wrapping,
    );
    let neg_dist = convert_with(
        Expr::arith(ArithOp::WrapSub, lo_m1_i, value.clone()),
        ScalarType::U64,
        StorePolicy::Wrapping,
    );
    let rem_pos = expr::rem(pos_dist, span_u.clone());
    let rem_neg = expr::rem(neg_dist, span_u);
    Ok(expr::select(
        expr::ge(value, lo_i),
        rem_pos,
        Expr::arith(ArithOp::WrapSub, span_m1_u, rem_neg),
    ))
}

fn wrap_unsigned_offset(
    value: Expr,
    lo: i128,
    span: u64,
    span_u: Expr,
    span_m1_u: Expr,
) -> Result<Expr, LowerError> {
    if lo == 0 {
        return Ok(expr::rem(value, span_u));
    }
    if lo < 0 {
        let v_mod = expr::rem(value, span_u.clone());
        let neg_lo_mod = uint_const(((-lo) as u128 % u128::from(span)) as u64);
        return Ok(expr::rem(
            Expr::arith(ArithOp::WrapAdd, v_mod, neg_lo_mod),
            span_u,
        ));
    }
    let lo_u = u64_bound_const(lo)?;
    let lo_m1_u = u64_bound_const(lo - 1)?;
    let pos_dist = Expr::arith(ArithOp::WrapSub, value.clone(), lo_u.clone());
    let neg_dist = Expr::arith(ArithOp::WrapSub, lo_m1_u, value.clone());
    let rem_pos = expr::rem(pos_dist, span_u.clone());
    let rem_neg = expr::rem(neg_dist, span_u);
    Ok(expr::select(
        expr::ge(value, lo_u),
        rem_pos,
        Expr::arith(ArithOp::WrapSub, span_m1_u, rem_neg),
    ))
}

/// Whether `value` copies something that already lies in its own type's
/// range: a local, a parameter or a cell, never a temporary (which holds
/// an exact intermediate) or a constant.
fn copies_a_fitting_value(value: &MirValue) -> bool {
    matches!(
        &value.kind,
        MirValueKind::Operand(MirOperand::Place(place))
            if matches!(place.base, MirPlaceBase::Local(_))
    )
}

impl Body<'_> {
    pub(super) fn assign(&mut self, place: &MirPlace, value: &MirValue) -> Result<(), LowerError> {
        if self.supplies_throw_text(place, value) {
            return Ok(());
        }
        if self.pair_member_type(value.ty).is_some() {
            return self.copy_pair(place, value);
        }
        if self.is_record(value.ty) {
            if self.assign_record_view(place, value)? {
                return Ok(());
            }
            if self.has_record_view(place) {
                return Err(not_yet(
                    "a record local holding both a tensor cell view and a local record",
                ));
            }
            return self.assign_record(place, value);
        }
        if let Some(shape) = vector_shape(self.types(), value.ty) {
            return self.assign_vector(place, value, shape);
        }
        if self.is_tensor(value.ty) {
            return self.assign_tensor(place, value);
        }
        if self.place_is_array(place)
            && (self.is_const_array_assign(value) || self.is_operand_array_assign(value))
        {
            return self.assign_const_array(place, value);
        }
        self.assign_scalar(place, value)
    }

    fn assign_scalar(&mut self, place: &MirPlace, value: &MirValue) -> Result<(), LowerError> {
        let destination_format = self
            .slot_of(place)
            .ok()
            .and_then(|(_, ty)| crate::lane::types::param_float_format(self.types(), ty));
        let source_format = match &value.kind {
            MirValueKind::Operand(MirOperand::Constant(_)) if destination_format.is_some() => {
                return Err(not_yet("literal assignment to a parameterized float"));
            }
            MirValueKind::Operand(MirOperand::Place(source)) if !source.projections.is_empty() => {
                crate::lane::types::param_float_format(self.types(), value.ty)
            }
            MirValueKind::Operand(operand) => {
                radix_mir::local_ty::operand_ty(self.function(), operand)
                    .and_then(|ty| crate::lane::types::param_float_format(self.types(), ty))
            }
            _ => crate::lane::types::param_float_format(self.types(), value.ty),
        };
        if source_format != destination_format
            && (source_format.is_some() || destination_format.is_some())
        {
            return Err(not_yet("implicit conversion of a parameterized float"));
        }
        self.prepare_storage_float_slot(place, value)?;
        let hint = carrier(self.types(), value.ty).ok();
        let lowered = self.value(value, hint)?;
        let lowered = if matches!(value.kind, MirValueKind::Operand(MirOperand::Constant(_))) {
            self.round_result(lowered, value.ty)?
        } else {
            lowered
        };
        let lowered = self.bind(lowered);
        let temp_result = matches!(place.base, MirPlaceBase::Temp(_))
            .then(|| match &lowered.expr {
                Expr::Var(var) => Some(*var),
                _ => None,
            })
            .flatten();
        self.scalars.values.insert(value.id, lowered.clone());
        let range_check = if copies_a_fitting_value(value) {
            RangeCheck::AlreadyInRange
        } else {
            RangeCheck::Required
        };
        self.store_place(place, lowered, range_check)?;
        if place.projections.is_empty()
            && let Ok((slot, _)) = self.slot_of(place)
        {
            self.record_const_assign(slot, value);
        }
        if let Some(result) = temp_result {
            let (slot, _) = self.slot_of(place)?;
            if let Some((slot_var, _)) = self.scalars.slots.get(&slot) {
                self.facts.temp_results.insert(*slot_var, result);
            }
        }
        Ok(())
    }

    /// Store `value` into `place`: a slot, or one cell of a tensor parameter.
    pub(super) fn store_place(
        &mut self,
        place: &MirPlace,
        value: Val,
        range_check: RangeCheck,
    ) -> Result<(), LowerError> {
        if self.is_lane_place(place) {
            return self.store_lane(place, value);
        }
        let slot = match place.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        if self.strided_views.contains_key(&slot) {
            return Err(not_yet("a store through a permute view"));
        }
        if let Some((buffer, projections)) = self.buffer_for_place(place) {
            return self.store_buffer_place(&buffer, projections, value);
        }
        if let Some(private) = self.private_tensor_of(place)? {
            return self.store_private_place(private, &place.projections, value);
        }
        if self.has_record_view(place) {
            return Err(impossible(
                "a store into a field of a read-only record tensor view",
            ));
        }
        if let Some(found) = self.record_place(place)? {
            return self.store_record_place(found, value);
        }
        self.store_scalar_slot(place, value, range_check)
    }

    fn store_buffer_place(
        &mut self,
        buffer: &Buffer,
        projections: &[MirProjection],
        value: Val,
    ) -> Result<(), LowerError> {
        if buffer.record.is_some() {
            return Err(impossible(
                "a store into a read-only record-element tensor parameter",
            ));
        }
        if buffer.packed.is_some() {
            // The fail-closed backstop of the semantic `kernel_legality`
            // gate: a bit-packed tensor parameter is read-only here, and a
            // store into it is never lowered.
            return Err(impossible(
                "a store into a bit-packed tensor<uK|iK> parameter",
            ));
        }
        let [projection] = projections else {
            return Err(not_yet("a tensor store through more than one projection"));
        };
        let index = self.index_of(buffer, projection)?;
        self.capture_proven_index_temp(projection, &index);
        let index = if projection.is_proven_index() {
            self.mark_proven(index)?
        } else {
            index
        };
        let index = self.slab_index(&buffer.name, index);
        let stored = self.cell_store_value(&buffer.cell, value)?;
        self.push_buffer_store(buffer, index, stored)
    }

    fn store_private_place(
        &mut self,
        private: super::tensor::PrivateTensor,
        projections: &[MirProjection],
        value: Val,
    ) -> Result<(), LowerError> {
        if private.init_readonly {
            return Err(not_yet("a store into a constant lookup table"));
        }
        let index = self.private_linear_index(&private, projections, true)?;
        let stored = self.cell_store_value(&private.cell, value)?;
        self.push(Stmt::Store {
            target: Place::Private {
                array: private.name,
                index: Box::new(index.expr),
            },
            value: stored,
            width: AccessWidth::W1,
            policy: private.cell.policy,
            align: radix_kir::AlignFact::Element,
        });
        Ok(())
    }

    fn store_scalar_slot(
        &mut self,
        place: &MirPlace,
        value: Val,
        range_check: RangeCheck,
    ) -> Result<(), LowerError> {
        if !place.projections.is_empty() {
            return Err(not_yet("a store through a place projection"));
        }
        if let MirPlaceBase::Temp(temp) = place.base
            && self.consts.is_array_temp(temp)
        {
            return Err(not_yet("an array aggregate construction"));
        }
        if self.is_private_tensor_place(place) {
            return Err(not_yet("a lane-local tensor used as a value"));
        }
        let (slot, ty) = self.slot_of(place)?;
        self.consts.scalars.remove(&slot);
        // A temporary is an intermediate that keeps its exact value. A sum or product of narrow
        // unsigned words is held on the unsigned carrier, so a product past `2^63 - 1` is not
        // lost to the signed one; the first value a temporary takes decides which it is.
        if matches!(slot, Slot::Temp(_))
            && !self.scalars.slots.contains_key(&slot)
            && value.carrier == Carrier::UInt
            && narrow_unsigned(self.types(), ty)
        {
            let var = self.declare_var(Carrier::UInt);
            self.scalars.slots.insert(slot, (var, Carrier::UInt));
        }
        let (var, slot_carrier) = self.slot(slot, ty)?;
        let stored = self.slot_value(
            value,
            slot_carrier,
            ty,
            matches!(slot, Slot::Local(_)),
            range_check,
        )?;
        self.push(Stmt::Assign { var, value: stored });
        Ok(())
    }

    pub(super) fn cell_store_value(&mut self, cell: &Cell, value: Val) -> Result<Expr, LowerError> {
        let value = if let Some((lo, hi)) = cell.range {
            let policy = match cell.policy.kind() {
                StorePolicyKind::Wrapping => IntPolicy::Wrapping,
                StorePolicyKind::Saturating => IntPolicy::Saturating,
                StorePolicyKind::Trapping | StorePolicyKind::Plain => IntPolicy::Trapping,
            };
            self.apply_ranged_int(value, cell.carrier, policy, lo, hi)?
        } else {
            value
        };
        if cell.range.is_some() {
            self.coerce_with(value, cell.carrier, StorePolicy::Plain)
        } else {
            self.coerce_with(value, cell.carrier, landing(cell.policy))
        }
    }

    /// Push the store of `stored` into cell `index` of `buffer`.
    ///
    /// Under a cooperative launch every buffer effect belongs to thread 0. A
    /// trapping store is split before the guard sees it: the range check is a
    /// fault every thread evaluates, so a barrier after it stays uniform, and
    /// only the Plain store that follows is guarded by thread 0. A trapping
    /// store whose range cannot be derived is refused rather than wrapped
    /// whole.
    pub(super) fn push_buffer_store(
        &mut self,
        buffer: &Buffer,
        index: Expr,
        stored: Expr,
    ) -> Result<(), LowerError> {
        // A recovered i32 floor is widened only for the lane carrier. A
        // word conversion, or a select of word arms, fits even a trapping
        // i32 cell, so omit its redundant check and round trip.
        let mut store_policy = buffer.cell.policy;
        let stored = match stored {
            Expr::Convert {
                value,
                to: ScalarType::I64,
                policy: StorePolicy::Plain,
                ..
            } if buffer.cell.scalar == ScalarType::I32
                && matches!(
                    buffer.cell.policy,
                    StorePolicy::Plain | StorePolicy::Trapping
                )
                && (matches!(
                    value.as_ref(),
                    Expr::Convert {
                        to: ScalarType::I32,
                        policy: StorePolicy::Plain,
                        ..
                    }
                ) || matches!(value.as_ref(), Expr::Select { then, otherwise, .. }
                        if matches!(then.as_ref(), Expr::Convert { to: ScalarType::I32, policy: StorePolicy::Saturating, .. })
                            && matches!(otherwise.as_ref(), Expr::Const(Constant::Int { ty: ScalarType::I32, .. })
                                | Expr::Convert { to: ScalarType::I32, policy: StorePolicy::Plain, .. }))) =>
            {
                store_policy = StorePolicy::Plain;
                *value
            }
            other => other,
        };
        let target = Place::Buffer {
            param: buffer.name.clone(),
            index: Box::new(index),
        };
        if self.bindings().launch.mode.is_cooperative() && store_policy == StorePolicy::Trapping {
            return self.push_cooperative_trapping_store(target, &buffer.cell, stored);
        }
        self.push(Stmt::Store {
            target,
            value: stored,
            width: AccessWidth::W1,
            policy: store_policy,
            align: radix_kir::AlignFact::Element,
        });
        Ok(())
    }

    fn push_cooperative_trapping_store(
        &mut self,
        target: Place,
        cell: &Cell,
        stored: Expr,
    ) -> Result<(), LowerError> {
        let value = self.bind(Val {
            expr: stored,
            carrier: cell.carrier,
        });
        if let Some((low, high)) = radix_kir::semantics::integer_range(cell.scalar) {
            if let Some(outside) = out_of_range(&value, low, high) {
                self.fault_with(outside, FAULT_FATAL_ARITHMETIC, None);
            }
        } else if cell.carrier.is_float()
            && matches!(cell.scalar, ScalarType::F32 | ScalarType::F64)
        {
            // A trapping float cell faults on a non-finite value, checked
            // here as every thread evaluates the fault (the Plain store
            // below is the one a guard keeps to thread 0). A half-format
            // cell traps at its own narrow threshold and stays refused
            // under a cooperative launch.
            let inf = Expr::Const(Constant::Float {
                ty: cell.scalar,
                value: f64::INFINITY,
            });
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(expr::lt(expr::math1(MathFn::Abs, value.expr.clone()), inf)),
            ));
            if let Expr::Var(var) = &value.expr {
                self.facts.finite_vars.insert(*var);
            }
        } else {
            return Err(not_yet(
                "a checked narrowing store in a lane body with a nested reduction",
            ));
        }
        self.push(Stmt::Store {
            target,
            value: convert(value.expr, cell.scalar),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        });
        Ok(())
    }

    /// The value a slot of type `ty` holds after `value` is stored into it. A
    /// real slot (`narrows`, a local) applies its type's policy here, at the
    /// store: a plain integer must fit or the lane faults, a saturating word
    /// clamps, a modular word reduces. A temporary is an intermediate and keeps
    /// its exact value.
    pub(super) fn slot_value(
        &mut self,
        value: Val,
        carrier: Carrier,
        ty: MirType,
        narrows: bool,
        range_check: RangeCheck,
    ) -> Result<Expr, LowerError> {
        let value = if narrows {
            self.fit_or_fault(value, ty, range_check)
        } else {
            value
        };
        self.slot_value_unchecked(value, carrier, ty, narrows)
    }

    /// [`Self::slot_value`]'s policy word reduction, which writes statements:
    /// the carrier and the clamp or reduction of a policy word. A trapping
    /// policy float checks here: its store faults on a non-finite value.
    pub(super) fn slot_value_unchecked(
        &mut self,
        mut value: Val,
        carrier: Carrier,
        ty: MirType,
        narrows: bool,
    ) -> Result<Expr, LowerError> {
        if crate::lane::types::param_float_format(self.types(), ty).is_some()
            && value.carrier != Carrier::UInt
        {
            return Err(not_yet("numeric assignment to a parameterized float"));
        }
        if narrows
            && let Some((FloatPolicy::Trapping, width)) = policy_float(self.types(), ty)
            && let Some(scalar) = policy_float_scalar(width)
        {
            // A trapping policy float stores only finite values: the store
            // faults on a NaN or an infinity, so what the slot holds after it
            // is finite. A saturating cell evaluates as the bare float and
            // gives no such fact. The check speaks of the value as it is
            // stored: the source carrier can differ from the slot's, and a
            // finite f64 that overflows to f32 turns infinite only after the
            // conversion, so the value is coerced to the destination carrier
            // before the check and the fact.
            let coerced = Val {
                expr: self.coerce_with(value, carrier, StorePolicy::Plain)?,
                carrier,
            };
            let bound = self.bind(coerced);
            let inf = Expr::Const(Constant::Float {
                ty: scalar,
                value: f64::INFINITY,
            });
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(expr::lt(expr::math1(MathFn::Abs, bound.expr.clone()), inf)),
            ));
            if let Expr::Var(var) = bound.expr {
                self.facts.finite_vars.insert(var);
            }
            value = bound;
        }
        if narrows
            && let Some((policy, _, lo, hi)) = ranged_int_spec(self.types(), ty)
            && matches!(policy, IntPolicy::Saturating | IntPolicy::Wrapping)
        {
            return Ok(self.apply_ranged_int(value, carrier, policy, lo, hi)?.expr);
        }
        let stored = self.coerce_with(value, carrier, policy_of(self.types(), ty))?;
        if !narrows {
            return Ok(stored);
        }
        if let Some(width) = modular_width(self.types(), ty) {
            return self.reduce_modular(stored, width);
        }
        if let Some(narrow) = narrow_policy_scalar(self.types(), ty) {
            // A saturating word of under 64 bits clamps to its range.
            return Ok(convert(
                convert_with(stored, narrow, StorePolicy::Saturating),
                carrier.scalar(),
            ));
        }
        Ok(stored)
    }

    /// Enforce a `RangedInt` store policy (`trapping`, `saturating`, or `wrapping`)
    /// against static inclusive bounds `lo..=hi` and land in `target_carrier`.
    pub(super) fn apply_ranged_int(
        &mut self,
        value: Val,
        target_carrier: Carrier,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
    ) -> Result<Val, LowerError> {
        if !value.carrier.is_int() {
            return Err(not_yet("a non-integer value stored into a ranged integer"));
        }
        match policy {
            IntPolicy::Trapping => {
                let value = self.bind(value);
                if let Some(outside) = out_of_range(&value, lo, hi) {
                    self.fault_if(outside);
                }
                Ok(Val {
                    expr: self.coerce_with(value, target_carrier, StorePolicy::Plain)?,
                    carrier: target_carrier,
                })
            }
            IntPolicy::Saturating => self.clamp_ranged(value, target_carrier, lo, hi),
            IntPolicy::Wrapping => self.wrap_ranged(value, target_carrier, lo, hi),
        }
    }

    /// Clamp `value` into `lo..=hi` and land in `target_carrier`.
    fn clamp_ranged(
        &mut self,
        value: Val,
        target_carrier: Carrier,
        lo: i128,
        hi: i128,
    ) -> Result<Val, LowerError> {
        let v = self.bind(value);
        let expr = match (v.carrier, target_carrier) {
            (Carrier::Int, Carrier::Int) => {
                clamp_expr(v.expr, i64_bound_const(lo)?, i64_bound_const(hi)?)
            }
            (Carrier::UInt, Carrier::UInt) => {
                clamp_expr(v.expr, u64_bound_const(lo)?, u64_bound_const(hi)?)
            }
            (Carrier::Int, Carrier::UInt) => self.clamp_int_to_uint(v.expr, lo, hi)?,
            (Carrier::UInt, Carrier::Int) => self.clamp_uint_to_int(v.expr, lo, hi)?,
            _ => return Err(not_yet("a non-integer carrier for ranged saturation")),
        };
        Ok(Val {
            expr,
            carrier: target_carrier,
        })
    }

    fn clamp_int_to_uint(&mut self, value: Expr, lo: i128, hi: i128) -> Result<Expr, LowerError> {
        if lo > i128::from(i64::MAX) {
            return u64_bound_const(lo);
        }
        let lo_i = i64_bound_const(lo)?;
        let clamped_lo = expr::select(expr::lt(value.clone(), lo_i.clone()), lo_i, value);
        let as_uint = self.bind(Val {
            expr: convert_with(clamped_lo, ScalarType::U64, StorePolicy::Plain),
            carrier: Carrier::UInt,
        });
        if hi < i128::from(u64::MAX) {
            let hi_u = u64_bound_const(hi)?;
            Ok(expr::select(
                expr::gt(as_uint.expr.clone(), hi_u.clone()),
                hi_u,
                as_uint.expr,
            ))
        } else {
            Ok(as_uint.expr)
        }
    }

    fn clamp_uint_to_int(&mut self, value: Expr, lo: i128, hi: i128) -> Result<Expr, LowerError> {
        if hi < 0 {
            return i64_bound_const(hi);
        }
        let hi_u = u64_bound_const(hi)?;
        let clamped_hi = expr::select(expr::gt(value.clone(), hi_u.clone()), hi_u, value);
        let as_int = self.bind(Val {
            expr: convert_with(clamped_hi, ScalarType::I64, StorePolicy::Plain),
            carrier: Carrier::Int,
        });
        if lo > 0 {
            let lo_i = i64_bound_const(lo)?;
            Ok(expr::select(
                expr::lt(as_int.expr.clone(), lo_i.clone()),
                lo_i,
                as_int.expr,
            ))
        } else {
            Ok(as_int.expr)
        }
    }

    /// Wrap `value` into `lo..=hi` (Euclidean remainder) and land in `target_carrier`.
    fn wrap_ranged(
        &mut self,
        value: Val,
        target_carrier: Carrier,
        lo: i128,
        hi: i128,
    ) -> Result<Val, LowerError> {
        let Some(span_i128) = hi.checked_sub(lo).and_then(|d| d.checked_add(1)) else {
            return Err(not_yet("a ranged wrapping span exceeding i128"));
        };
        if span_i128 == 1 {
            return Ok(Val {
                expr: match target_carrier {
                    Carrier::UInt => u64_bound_const(lo)?,
                    _ => i64_bound_const(lo)?,
                },
                carrier: target_carrier,
            });
        }
        let Ok(span) = u64::try_from(span_i128) else {
            // A full 2^64 span on a 64-bit carrier is an identity wrap.
            return Ok(Val {
                expr: self.coerce_with(value, target_carrier, StorePolicy::Wrapping)?,
                carrier: target_carrier,
            });
        };
        let v = self.bind(value);
        let span_u = uint_const(span);
        let span_m1_u = uint_const(span - 1);
        let offset_u64 = match v.carrier {
            Carrier::Int => wrap_signed_offset(v.expr, lo, span_u, span_m1_u)?,
            Carrier::UInt => wrap_unsigned_offset(v.expr, lo, span, span_u, span_m1_u)?,
            _ => return Err(not_yet("a non-integer carrier for ranged wrapping")),
        };
        let landed = match target_carrier {
            Carrier::UInt => Expr::arith(ArithOp::WrapAdd, u64_bound_const(lo)?, offset_u64),
            Carrier::Int => Expr::arith(
                ArithOp::WrapAdd,
                i64_bound_const(lo)?,
                convert_with(offset_u64, ScalarType::I64, StorePolicy::Wrapping),
            ),
            _ => return Err(not_yet("a non-integer target carrier for ranged wrapping")),
        };
        Ok(Val {
            expr: landed,
            carrier: target_carrier,
        })
    }

    /// A plain integer slot holds only its type's range: a value outside it
    /// leaves the lane through the fatal arithmetic fault. The value is bound
    /// once. Nothing is written when the value is already known to fit.
    pub(super) fn fit_or_fault(&mut self, value: Val, ty: MirType, range_check: RangeCheck) -> Val {
        if range_check == RangeCheck::AlreadyInRange || !value.carrier.is_int() {
            return value;
        }
        let Some((low, high)) = plain_int_range(self.types(), ty) else {
            return value;
        };
        let value = self.bind(value);
        if let Some(outside) = out_of_range(&value, low, high) {
            self.fault_if(outside);
        }
        value
    }

    /// A modular word reduces when it is stored into a slot.
    pub(super) fn reduce_modular(
        &mut self,
        value: Expr,
        width: NumericWidth,
    ) -> Result<Expr, LowerError> {
        let to = match width {
            NumericWidth::I8 => ScalarType::I8,
            NumericWidth::I16 => ScalarType::I16,
            NumericWidth::I32 => ScalarType::I32,
            NumericWidth::U8 => ScalarType::U8,
            NumericWidth::U16 => ScalarType::U16,
            NumericWidth::U32 => ScalarType::U32,
            // A 64-bit word is the carrier itself: nothing to reduce.
            NumericWidth::I64 | NumericWidth::U64 => return Ok(value),
            other => return Err(not_yet(format!("a modular word of width {other:?}"))),
        };
        Ok(Expr::Convert {
            value: Box::new(value),
            to,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        })
    }
}
