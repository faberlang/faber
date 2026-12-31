//! Intermediate-envelope checks, store proofs, `d64` constant overflow checks,
//! narrowing-guard recording, size-value seeding, and type-width recording for
//! [`BodyFacts`] in `kernel_requirements`.

use super::body::{BodyFacts, CoordinateEnvelope};
use super::range::{
    AbstractRange, D64_STORE_SCALE, D64Constant, DEVICE_INTEGER_MAX, DEVICE_INTEGER_MIN,
    WIDE_INTEGER_MAX, WIDE_INTEGER_MIN, constant, contains_shape, could_fit_between,
    decimal_constant, normalize_d64_constant, proven_fits, scale_d64_constant, symbolic_bounds,
};
use super::report::{
    KernelExtentCondition, KernelNarrowingGuard, KernelNumericPolicy, KernelRangeExpr,
    KernelRequirementFailure, KernelTrappingStore, KernelValueRange, KernelWidthRequirement,
};
use super::types::{
    integer_slot, integer_width_bits, is_d64_type, is_numeric_container, is_tensor_type,
    shape_dimensions, type_range,
};
use crate::{NumericWidth, Primitive, SymbolKind, Type, TypeId};
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirFunction, HirId, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_types::IndexExpr;

impl BodyFacts<'_> {
    /// Record a warning candidate only when the root conversion really
    /// installed a trapping store and the value fits its own exact carrier.
    pub(super) fn record_narrowing_guard(
        &mut self,
        span: Span,
        source_ty: Option<TypeId>,
        declared_ty: TypeId,
        value: &AbstractRange,
        trapping_before: usize,
    ) {
        let Some(source_ty) = source_ty else {
            return;
        };
        let Some((natural, source_range, source_wrapping, source_saturating)) =
            integer_slot(source_ty, self.env.types)
        else {
            return;
        };
        let Some((declared, _, declared_wrapping, declared_saturating)) =
            integer_slot(declared_ty, self.env.types)
        else {
            return;
        };
        if source_wrapping
            || source_saturating
            || declared_wrapping
            || declared_saturating
            || !integer_width_bits(natural)
                .zip(integer_width_bits(declared))
                .is_some_and(|(natural_bits, declared_bits)| natural_bits > declared_bits)
            || !self.output.trapping_stores[trapping_before..]
                .iter()
                .any(|store| store.span == span)
            || !value
                .0
                .as_ref()
                .is_some_and(|range| proven_fits(range, &source_range))
        {
            return;
        }
        self.output.narrowing_guards.push(KernelNarrowingGuard {
            span,
            declared,
            natural,
        });
    }

    /// The kernel parameter a path denotes, following `let` re-bindings of a
    /// parameter. `None` for any value the launch contract does not name.
    pub(super) fn parameter_of(&self, def_id: DefId) -> Option<DefId> {
        if self.params.parameter_types.contains_key(&def_id) {
            return Some(def_id);
        }
        self.params.parameter_aliases.get(&def_id).copied()
    }

    /// A divisor proven positive by the launch contract: a size-class value
    /// *derived* from one kernel integer parameter — a `let T hf ← span`
    /// binding, optionally converted (`span ↦ int`) or scaled by a positive
    /// constant (`2 * hf`) — whose declared type has a finite positive maximum.
    /// A bare parameter reference is not a size-class derivation, so it stays
    /// an unproven divisor. Returns the parameter and its assumed maximum.
    pub(super) fn positive_parameter_divisor(&self, expr: &HirExpression) -> Option<(DefId, i128)> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let parameter = self.params.parameter_aliases.get(def_id).copied()?;
                // Use the parameter's own type, never a widened expression type:
                // `span ↦ int` stays bounded by `span`'s declared width.
                let declared = self.params.parameter_types.get(&parameter).copied()?;
                let range = type_range(declared, self.env.types)?;
                let maximum = constant(&range.maximum).filter(|maximum| *maximum > 0)?;
                Some((parameter, maximum))
            }
            HirExpressionKind::Conversion { source, .. }
            | HirExpressionKind::Widen {
                operand: source, ..
            } => self.positive_parameter_divisor(source),
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                let scaled = |factor: &HirExpression, inner: &HirExpression| {
                    let factor =
                        crate::passes::const_int_value(factor).filter(|factor| *factor > 0)?;
                    let (parameter, maximum) = self.positive_parameter_divisor(inner)?;
                    Some((parameter, maximum.checked_mul(factor)?))
                };
                scaled(lhs, rhs).or_else(|| scaled(rhs, lhs))
            }
            _ => None,
        }
    }

    /// Check generated device arithmetic — addressing, lane coordinates —
    /// against the portable 32-bit envelope; value intermediates go through
    /// `check_value_intermediate` instead.
    pub(super) fn check_intermediate(&mut self, span: Span, range: AbstractRange) {
        self.check_intermediate_with_bounds(span, range, DEVICE_INTEGER_MIN, DEVICE_INTEGER_MAX);
    }

    /// An exact value intermediate: a result of integer arithmetic. It must
    /// lie in the host's 64-bit intermediate range on every target; one
    /// beyond the portable 32-bit envelope is also recorded, because it needs
    /// a 64-bit lane, and each target row judges that by name — a target with
    /// wide values computes a natively-typed one, every other case is refused
    /// there. Ranges that name launch extents or arrive with signed
    /// coordinates describe addressing, which stays on the 32-bit device
    /// envelope.
    pub(super) fn check_value_intermediate(
        &mut self,
        span: Span,
        range: AbstractRange,
        ty: Option<TypeId>,
        site: HirId,
    ) {
        let own = ty.and_then(|ty| type_range(ty, self.env.types));
        self.check_value_intermediate_in(
            span,
            range,
            (DEVICE_INTEGER_MIN, DEVICE_INTEGER_MAX),
            own.as_ref(),
            site,
        );
    }

    /// `check_value_intermediate` with the narrow-lane bounds outside
    /// of which a 32-bit lane would wrap.
    pub(super) fn check_value_intermediate_in(
        &mut self,
        span: Span,
        range: AbstractRange,
        (narrow_min, narrow_max): (i128, i128),
        own: Option<&KernelValueRange>,
        site: HirId,
    ) {
        let Some(bounds) = range.0.as_ref() else {
            self.check_intermediate(span, range);
            return;
        };
        let own_is_wide = own.is_some_and(|own| {
            matches!(
                (constant(&own.minimum), constant(&own.maximum)),
                (Some(low), Some(high)) if low < narrow_min || high > narrow_max
            )
        });
        if self.scope.coordinate_envelope == CoordinateEnvelope::SignedCoordinate
            || (contains_shape(bounds) && !own_is_wide)
        {
            self.check_intermediate(span, range);
            return;
        }
        let minimum = symbolic_bounds(&bounds.minimum);
        let maximum = symbolic_bounds(&bounds.maximum);
        // Provably beyond the 64-bit integer range on either end: an exact
        // intermediate no target computes.
        let out_of_range = constant(&bounds.minimum).is_some_and(|value| value < WIDE_INTEGER_MIN)
            || constant(&bounds.maximum).is_some_and(|value| value > WIDE_INTEGER_MAX)
            || minimum
                .minimum
                .is_some_and(|value| value > WIDE_INTEGER_MAX)
            || maximum
                .maximum
                .is_some_and(|value| value < WIDE_INTEGER_MIN);
        if out_of_range {
            if let Some(range) = range.0 {
                self.output
                    .failures
                    .push(KernelRequirementFailure::IntermediateOutOfRange { span, range });
            }
            return;
        }
        let fits = |low: i128, high: i128| {
            minimum.minimum.is_some_and(|value| value >= low)
                && maximum.maximum.is_some_and(|value| value <= high)
        };
        if !fits(WIDE_INTEGER_MIN, WIDE_INTEGER_MAX) {
            if contains_shape(bounds)
                && own_is_wide
                && let Some(range) = range.0
            {
                if !fits(narrow_min, narrow_max) {
                    self.output
                        .wide_intermediates
                        .push((span, site, range.clone(), true));
                }
                self.output.conditions.push(KernelExtentCondition {
                    span,
                    range,
                    minimum: WIDE_INTEGER_MIN,
                    maximum: WIDE_INTEGER_MAX,
                });
            } else {
                self.output
                    .failures
                    .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
            }
        } else if !fits(narrow_min, narrow_max)
            && let Some(range) = range.0
        {
            // "Native" when the expression's own type is already the 64-bit
            // lane that holds this range: a target with wide values computes
            // it directly, while every other case needs a widening no emitter
            // performs, so each target row refuses it by name.
            let native = own.is_some_and(|own| {
                matches!(
                    (constant(&own.minimum), constant(&own.maximum)),
                    (Some(low), Some(high)) if fits(low, high)
                )
            });
            self.output
                .wide_intermediates
                .push((span, site, range, native));
        }
    }

    /// Refuse a `d64` intermediate only when the constant evaluator proves
    /// carrier overflow. Dynamic operations and unsupported constant forms
    /// produce no refusal here; target width support is checked separately
    /// by `target_rows`.
    pub(super) fn check_d64_intermediate(&mut self, expr: &HirExpression) {
        if !matches!(self.constant_d64(expr), Some(D64Constant::Overflow)) {
            return;
        }
        self.output
            .failures
            .push(KernelRequirementFailure::IntermediateOutOfRange {
                span: expr.span,
                range: KernelValueRange {
                    minimum: KernelRangeExpr::Constant(-i128::MAX),
                    maximum: KernelRangeExpr::Constant(i128::MAX),
                },
            });
    }

    /// Evaluate only the constant subset needed to prove a `d64` carrier
    /// overflow. `None` means the expression depends on a run-time value (or
    /// uses an operation not folded here); it must be checked by the device.
    fn constant_d64(&self, expr: &HirExpression) -> Option<D64Constant> {
        if !is_d64_type(expr.ty, self.env.types) {
            return crate::passes::const_int_value(expr).map(|value| D64Constant::Value(value, 0));
        }
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
                Some(decimal_constant(i128::from(*value)))
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
                crate::passes::const_int_value(expr).map(decimal_constant)
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText { text, .. }) => {
                self.d64_float_text_constant(*text)
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
                Some(match self.constant_d64(operand)? {
                    D64Constant::Value(value, scale) => value
                        .checked_neg()
                        .map_or(D64Constant::Overflow, |v| D64Constant::Value(v, scale)),
                    D64Constant::Overflow => D64Constant::Overflow,
                })
            }
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul) =>
            {
                self.d64_binary_constant(*op, lhs, rhs)
            }
            HirExpressionKind::Conversion { source, .. } => {
                if is_d64_type(source.ty, self.env.types) {
                    self.constant_d64(source)
                } else {
                    crate::passes::const_int_value(source).map(decimal_constant)
                }
            }
            HirExpressionKind::Ascribe { source, .. } => self.constant_d64(source),
            _ => None,
        }
    }

    fn d64_float_text_constant(&self, text: Symbol) -> Option<D64Constant> {
        let (mantissa, exponent) =
            radix_types::numeric_width::decimal_text_to_scaled(self.env.interner.resolve(text))?;
        let shift = exponent.checked_add(i32::try_from(D64_STORE_SCALE).ok()?)?;
        let scaled = if shift >= 0 {
            mantissa.checked_mul(10i128.checked_pow(u32::try_from(shift).ok()?)?)?
        } else {
            let divisor = 10i128.checked_pow(shift.unsigned_abs())?;
            if mantissa % divisor != 0 {
                return None;
            }
            mantissa / divisor
        };
        Some(D64Constant::Value(scaled, D64_STORE_SCALE))
    }

    fn d64_binary_constant(
        &self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> Option<D64Constant> {
        let lhs = self.constant_d64(lhs)?;
        let rhs = self.constant_d64(rhs)?;
        let (D64Constant::Value(lhs, lhs_scale), D64Constant::Value(rhs, rhs_scale)) = (lhs, rhs)
        else {
            return Some(D64Constant::Overflow);
        };
        match op {
            HirBinOp::Add | HirBinOp::Sub => Some(d64_add_sub_constant(
                op == HirBinOp::Add,
                (lhs, lhs_scale),
                (rhs, rhs_scale),
            )),
            HirBinOp::Mul => {
                let Some(scale) = lhs_scale.checked_add(rhs_scale) else {
                    return Some(D64Constant::Overflow);
                };
                Some(lhs.checked_mul(rhs).map_or(D64Constant::Overflow, |value| {
                    normalize_d64_constant(value, scale)
                }))
            }
            _ => None,
        }
    }

    /// Check a range against the carrier bounds intersected with the device
    /// envelope. Outcomes, in order: an unknown range is an unprovable
    /// extent (generated arithmetic must be bounded); provably outside — or a
    /// fixed endpoint outside — is `IntermediateOutOfRange`; entirely inside
    /// is proven; symbolic and extent-shaped becomes a launch condition;
    /// anything else is `UnsupportedIntegerRange`.
    pub(super) fn check_intermediate_with_bounds(
        &mut self,
        span: Span,
        range: AbstractRange,
        carrier_min: i128,
        carrier_max: i128,
    ) {
        let Some(range) = range.0 else {
            self.output
                .failures
                .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
            return;
        };
        let minimum = symbolic_bounds(&range.minimum);
        let maximum = symbolic_bounds(&range.maximum);
        // The allowed window is the carrier intersected with the device
        // envelope: a wide carrier still cannot address beyond the envelope,
        // and a body seeded with signed lane coordinates caps the top at
        // `i32::MAX`.
        let allowed_min = carrier_min.max(DEVICE_INTEGER_MIN);
        let envelope_max = match self.scope.coordinate_envelope {
            CoordinateEnvelope::SignedCoordinate => 2_147_483_647,
            CoordinateEnvelope::Portable => DEVICE_INTEGER_MAX,
        };
        let allowed_max = carrier_max.min(envelope_max);
        let fixed_endpoint_out_of_range = constant(&range.minimum)
            .is_some_and(|minimum| minimum < allowed_min)
            || constant(&range.maximum).is_some_and(|maximum| maximum > allowed_max);
        let impossible = minimum.minimum.is_some_and(|minimum| minimum > allowed_max)
            || maximum.maximum.is_some_and(|maximum| maximum < allowed_min);
        if impossible || fixed_endpoint_out_of_range {
            self.output
                .failures
                .push(KernelRequirementFailure::IntermediateOutOfRange { span, range });
        } else if minimum
            .minimum
            .is_some_and(|minimum| minimum >= allowed_min)
            && maximum
                .maximum
                .is_some_and(|maximum| maximum <= allowed_max)
        {
            // Every possible symbolic value is contained in the device envelope.
        } else if contains_shape(&range) {
            self.output.conditions.push(KernelExtentCondition {
                span,
                range,
                minimum: allowed_min,
                maximum: allowed_max,
            });
        } else {
            self.output
                .failures
                .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
        }
    }

    /// Check one value landing in a typed slot, and return the range the slot
    /// holds afterwards.
    pub(super) fn check_store(
        &mut self,
        span: Span,
        slot: TypeId,
        value: AbstractRange,
    ) -> AbstractRange {
        self.check_store_status(span, slot, value).0
    }

    /// Store check with the safety fact used for mutable-local range recovery.
    /// A store no value of which can fit is a build error. Any other store not
    /// proven to fit is a guarded trapping store (option F): its result is
    /// bounded by the slot, because a value outside it never gets stored.
    pub(super) fn check_store_status(
        &mut self,
        span: Span,
        slot: TypeId,
        value: AbstractRange,
    ) -> (AbstractRange, bool) {
        if is_numeric_container(slot, self.env.types) {
            return (value, true);
        }
        let Some((width, slot_range, is_wrapping, is_saturating)) =
            integer_slot(slot, self.env.types)
        else {
            return (value, true);
        };
        if is_wrapping || is_saturating {
            return (AbstractRange(Some(slot_range)), true);
        }
        let Some(value_range) = value.0.as_ref() else {
            self.output
                .trapping_stores
                .push(KernelTrappingStore { span, width });
            return (AbstractRange(Some(slot_range)), true);
        };
        let (Some(slot_min), Some(slot_max)) =
            (constant(&slot_range.minimum), constant(&slot_range.maximum))
        else {
            // Integer slot ranges are constant by construction. Fail closed if
            // that invariant changes rather than claiming a checked range.
            return (AbstractRange::unknown(), false);
        };
        let minimum = symbolic_bounds(&value_range.minimum);
        let maximum = symbolic_bounds(&value_range.maximum);
        let fixed_endpoint_out_of_range = constant(&value_range.minimum)
            .is_some_and(|minimum| minimum < slot_min)
            || constant(&value_range.maximum).is_some_and(|maximum| maximum > slot_max);
        let impossible = minimum.minimum.is_some_and(|minimum| minimum > slot_max)
            || maximum.maximum.is_some_and(|maximum| maximum < slot_min);
        if impossible {
            self.output
                .failures
                .push(KernelRequirementFailure::StoreOutOfRange {
                    span,
                    range: value_range.clone(),
                });
            return (AbstractRange(Some(value_range.clone())), false);
        }
        if proven_fits(value_range, &slot_range) {
            // The full abstract interval fits the destination cell.
            return (AbstractRange(Some(value_range.clone())), true);
        }
        if contains_shape(value_range) && !fixed_endpoint_out_of_range {
            // Symbolic: keep the store only as a launch condition when some
            // extent values could still fit; a range no extent can fit is a
            // certain refusal.
            if !could_fit_between(minimum, maximum, slot_min, slot_max) {
                self.output
                    .failures
                    .push(KernelRequirementFailure::StoreOutOfRange {
                        span,
                        range: value_range.clone(),
                    });
                return (AbstractRange(Some(slot_range)), false);
            }
            self.output.conditions.push(KernelExtentCondition {
                span,
                range: value_range.clone(),
                minimum: slot_min,
                maximum: slot_max,
            });
            return (AbstractRange(Some(value_range.clone())), true);
        }
        self.output
            .trapping_stores
            .push(KernelTrappingStore { span, width });
        (AbstractRange(Some(slot_range)), true)
    }

    /// Size-name reads. A `size` parameter named in a kernel body reads as an
    /// `i32` (the lane-coordinate carrier), and the launch contract owns its
    /// value: it is the symbolic extent of the tensor axis the parameter
    /// names, so arithmetic on it is bounded by a launch-time extent condition
    /// rather than by the carrier's full range. A size parameter no tensor
    /// parameter's shape names has no axis to read and keeps the carrier range.
    pub(super) fn bind_size_values(&mut self, function: &HirFunction) {
        for type_param in &function.type_params {
            if type_param.kind != radix_syntax::GenericParamKind::Size {
                continue;
            }
            let axis = function
                .params
                .iter()
                .flat_map(|param| shape_dimensions(param.ty, self.env.types))
                .find(|axis| {
                    matches!(self.env.types.get_index(*axis), IndexExpr::Param(name) if *name == type_param.name)
                });
            let Some(axis) = axis else {
                continue;
            };
            let extent = KernelRangeExpr::Shape(axis);
            self.flow.ranges.insert(
                type_param.def_id,
                AbstractRange(Some(KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: extent,
                })),
            );
            self.coords.range_only_bindings.insert(type_param.def_id);
        }
    }

    /// A captured `size` binding that a captured tensor's shape names reads as
    /// that axis's symbolic extent, as a `size` type parameter does in a
    /// kernel (the launch contract owns its value).
    pub(super) fn bind_captured_size_values(&mut self, captured: &[(DefId, TypeId)]) {
        for (_, ty) in captured {
            for axis in shape_dimensions(*ty, self.env.types) {
                let IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
                    self.env.types.get_index(axis)
                else {
                    continue;
                };
                let extent = KernelRangeExpr::Shape(axis);
                self.flow.ranges.insert(
                    *binding,
                    AbstractRange(Some(KernelValueRange {
                        minimum: extent.clone(),
                        maximum: extent,
                    })),
                );
                // The binding is a launch-time extent, not an i64 cell.
                self.coords.range_only_bindings.insert(*binding);
            }
        }
    }

    /// Record the widths a type names, once per type and once per struct or
    /// enum definition (the seen sets guard recursive types).
    pub(super) fn record_type(&mut self, ty: TypeId, span: Span) {
        let mut seen_types = FxHashSet::default();
        let mut seen_defs = FxHashSet::default();
        self.record_type_inner(ty, span, &mut seen_types, &mut seen_defs);
    }

    /// Follow one type graph for `record_type`, retaining the originating
    /// span through containers, named fields, and applied type arguments.
    /// The seen sets are local to one recording request, not global caches;
    /// recursive named fields terminate without suppressing later source uses.
    /// A named definition absent from `TypeFacts` contributes no field widths.
    fn record_type_inner(
        &mut self,
        ty: TypeId,
        span: Span,
        seen_types: &mut FxHashSet<TypeId>,
        seen_defs: &mut FxHashSet<DefId>,
    ) {
        if !seen_types.insert(ty) {
            return;
        }
        if let Some(requirement) = direct_width_requirement(self.env.types.get(ty), span) {
            self.output.widths.push(requirement);
            return;
        }
        match self.env.types.get(ty) {
            Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _)
            | Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Option(element)
            | Type::Ref(_, element)
            | Type::Alias(_, element) => {
                self.record_type_inner(*element, span, seen_types, seen_defs);
            }
            Type::Struct(def) | Type::Enum(def) => {
                if seen_defs.insert(*def)
                    && let Some(members) = self.env.facts.fields.get(def)
                {
                    for member in members {
                        self.record_type_inner(*member, span, seen_types, seen_defs);
                    }
                }
            }
            Type::Applied(base, args) => {
                self.record_type_inner(*base, span, seen_types, seen_defs);
                for arg in args {
                    if let radix_types::AppliedArg::Type(member) = arg {
                        self.record_type_inner(*member, span, seen_types, seen_defs);
                    }
                }
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                for member in members {
                    self.record_type_inner(*member, span, seen_types, seen_defs);
                }
            }
            Type::Record(fields) => {
                for member in fields.values() {
                    self.record_type_inner(*member, span, seen_types, seen_defs);
                }
            }
            _ => {}
        }
    }

    /// An untyped float constant (or arithmetic over only such constants) has
    /// no width of its own: it joins the width of the float it meets, so it
    /// places no width requirement on the kernel. Only an expression still
    /// typed as the untyped `fractus` qualifies; an explicit conversion to a
    /// sized float carries that float's type and is recorded as usual.
    ///
    /// A list literal over untyped floats (`[x, 2.0, 3.0] ↦ vf32[3]`) is the
    /// same case one level up: its elements carry their own requirements and
    /// the conversion target carries the vector's width, so the literal's
    /// own array-of-`fractus` type adds none.
    pub(super) fn float_constant_only(&self, expr: &HirExpression, ty: TypeId) -> bool {
        match (&expr.kind, self.env.types.get(ty)) {
            (
                HirExpressionKind::Array(elements),
                Type::Array(element) | Type::BoundedArray { element, .. },
            ) => {
                matches!(
                    self.env.types.get(*element),
                    Type::Primitive(Primitive::Float)
                ) && elements
                    .iter()
                    .all(|element| matches!(element, HirArrayElement::Expr(_)))
            }
            (_, Type::Primitive(Primitive::Float)) => self.untyped_float_expression(expr),
            _ => false,
        }
    }

    /// Whether the expression is built only from float literals and
    /// arithmetic over them: it carries no width of its own and joins the
    /// float it meets.
    fn untyped_float_expression(&self, expr: &HirExpression) -> bool {
        let untyped = |operand: &HirExpression| {
            operand.ty.is_some_and(|ty| {
                matches!(self.env.types.get(ty), Type::Primitive(Primitive::Float))
            }) && self.untyped_float_expression(operand)
        };
        match &expr.kind {
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Infinity
                | radix_hir::HirLiteral::NaN
                | radix_hir::HirLiteral::Float(_)
                | radix_hir::HirLiteral::FloatText { .. },
            ) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => untyped(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => untyped(lhs) && untyped(rhs),
            _ => false,
        }
    }

    /// A rank-1 `argmax` / `argmin` or a non-scalar `count` without grouping.
    /// `evaluate_reduction` derives a source-extent bound for these results,
    /// so the nominal `int` result need not record a 64-bit value lane; a
    /// consuming store still has its own width and range checks.
    pub(super) fn range_proven_reduction(&self, expr: &HirExpression) -> bool {
        use radix_hir::HirReductionOp as Op;
        let HirExpressionKind::Reduction {
            op,
            source,
            group: None,
            ..
        } = &expr.kind
        else {
            return false;
        };
        let rank = source
            .ty
            .map_or(0, |ty| shape_dimensions(ty, self.env.types).len());
        match op {
            Op::ArgMax | Op::ArgMin => rank == 1,
            Op::Count => rank > 0,
            _ => false,
        }
    }

    /// A `count` scan over a non-scalar source: the tally is bounded by the
    /// source extent, so its `int` type is not a 64-bit device value (see
    /// `evaluate_scan`).
    fn range_proven_scan(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Scan { op, source, .. } = &expr.kind else {
            return false;
        };
        *op == radix_hir::HirReductionOp::Count
            && source
                .ty
                .is_some_and(|ty| !shape_dimensions(ty, self.env.types).is_empty())
    }

    /// Whether an expression denotes a launch extent, lane coordinate, or
    /// compile-time number rather than a device value cell, so storing it
    /// into a wide-enough slot adds no width requirement: range-only bindings
    /// and arithmetic over them, integer literals, coordinate projections,
    /// tensor shape metadata (`magnitudines`), range-proven reductions and
    /// scans, and imported constants folded from their file interface.
    pub(super) fn range_only_expression(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.coords.range_only_bindings.contains(def_id),
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Int(_) | radix_hir::HirLiteral::BigInt(_),
            ) => true,
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Conversion { source: inner, .. }
            | HirExpressionKind::Widen { operand: inner, .. }
            | HirExpressionKind::Ascribe { source: inner, .. } => self.range_only_expression(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.range_only_expression(lhs) && self.range_only_expression(rhs)
            }
            HirExpressionKind::Index(base, _) => matches!(
                base.kind,
                HirExpressionKind::Path(def_id) if self.coords.coordinate_ranges.contains_key(&def_id)
            ),
            HirExpressionKind::Array(elements) => elements.iter().all(|element| match element {
                HirArrayElement::Expr(expr) => self.range_only_expression(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
            }),
            // Shape metadata passed to a tensor recipe is not an i64 value
            // cell. The receiver's extents carry its launch requirements.
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                args.is_empty()
                    && radix_intrinsics::IntrinsicId::from_canonical_key(
                        self.env.interner.resolve(*method),
                    ) == Some(radix_intrinsics::IntrinsicId::Shape)
                    && receiver
                        .ty
                        .is_some_and(|ty| is_tensor_type(ty, self.env.types))
            }
            HirExpressionKind::Reduction { .. } => self.range_proven_reduction(expr),
            HirExpressionKind::Scan { .. } => self.range_proven_scan(expr),
            // An imported module constant folds to its interface value: it is a
            // compile-time number, not an i64 cell on the device.
            HirExpressionKind::Field(object, member) => match &object.kind {
                HirExpressionKind::Path(module) => self
                    .env
                    .resolver
                    .get_symbol(*module)
                    .filter(|namespace| namespace.kind == SymbolKind::Module)
                    .and_then(|namespace| {
                        self.env
                            .resolver
                            .namespace_file_const_value_canonical(namespace.name, *member)
                    })
                    .is_some(),
                _ => false,
            },
            _ => false,
        }
    }
}

fn d64_add_sub_constant(
    is_add: bool,
    (lhs, lhs_scale): (i128, u32),
    (rhs, rhs_scale): (i128, u32),
) -> D64Constant {
    let scale = lhs_scale.max(rhs_scale);
    let Some(lhs) = scale_d64_constant(lhs, lhs_scale, scale) else {
        return D64Constant::Overflow;
    };
    let Some(rhs) = scale_d64_constant(rhs, rhs_scale, scale) else {
        return D64Constant::Overflow;
    };
    let value = if is_add {
        lhs.checked_add(rhs)
    } else {
        lhs.checked_sub(rhs)
    };
    value.map_or(D64Constant::Overflow, |value| {
        normalize_d64_constant(value, scale)
    })
}

fn direct_width_requirement(ty: &Type, span: Span) -> Option<KernelWidthRequirement> {
    match ty {
        // Untyped source numeric cells still name their default carrier.
        // Float-only literal expressions are exempted by `evaluate`, not here;
        // recorded `f64` is a portable-target capability refusal.
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(KernelWidthRequirement {
            span,
            primitive: Primitive::Int,
            width: NumericWidth::I64,
            policy: KernelNumericPolicy::Exact,
        }),
        Type::Primitive(Primitive::Float) => Some(KernelWidthRequirement {
            span,
            primitive: Primitive::Float,
            width: NumericWidth::F64,
            policy: KernelNumericPolicy::Exact,
        }),
        Type::SizedNumeric(primitive, width) => Some(KernelWidthRequirement {
            span,
            primitive: *primitive,
            width: *width,
            policy: KernelNumericPolicy::Exact,
        }),
        Type::ModularWord(width) => Some(KernelWidthRequirement {
            span,
            primitive: Primitive::Int,
            width: *width,
            policy: KernelNumericPolicy::Wrapping,
        }),
        Type::SaturatingWord(width) => Some(KernelWidthRequirement {
            span,
            primitive: Primitive::Int,
            width: *width,
            policy: KernelNumericPolicy::Saturating,
        }),
        Type::RangedInt { policy, width, .. } | Type::WitnessRangedInt { policy, width, .. } => {
            Some(KernelWidthRequirement {
                span,
                primitive: Primitive::Int,
                width: *width,
                policy: match policy {
                    radix_types::IntPolicy::Trapping => KernelNumericPolicy::Exact,
                    radix_types::IntPolicy::Wrapping => KernelNumericPolicy::Wrapping,
                    // The unbounded `saturating<W>` word keeps its deferral; a
                    // declared range clamps at the store and its lowering
                    // exists on every lane target.
                    radix_types::IntPolicy::Saturating => KernelNumericPolicy::SaturatingRanged,
                },
            })
        }
        Type::PolicyFloat(_, width) => Some(KernelWidthRequirement {
            span,
            primitive: Primitive::Float,
            width: *width,
            policy: KernelNumericPolicy::PolicyFloat,
        }),
        _ => None,
    }
}
