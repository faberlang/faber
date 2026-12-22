//! Conversion and call failure-channel propagation for explicit `↥` rows.
//!
//! `convert.rs` and the specialized conversion modules call these checks after
//! row admission. This module owns text, stream, and registered-row failure
//! sinks plus the family predicates that decide whether a conversion can fail.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

impl TypeChecker<'_> {
    /// Publish the edge where a conversion's failure leaves the expression.
    fn record_conversion_throw_site(&mut self) {
        if let Some(id) = self.active_throw_expr {
            self.failable_calls.throw_sites.insert(id);
        }
    }

    /// Check built-in failure propagation for a bare conversion in a known
    /// failable family.
    ///
    /// Call only after row admission and without an inline default. The family
    /// predicate does not account for numeric narrowing, stream payload policy,
    /// or a registered row's declared payload; callers check those separately.
    /// A non-failable or unrecognized pair does nothing.
    ///
    /// # Errors
    ///
    /// For a recognized failable pair, delegates to `check_conversion_failure_channel`
    /// to infer a sink or report an absent/incompatible one. This returns no
    /// success token: diagnostics and inference changes stay on the checker.
    pub(crate) fn check_conversion_propagation_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        if self.instant_integer_conversion_can_fail(source_ty, target_resolved) {
            self.check_text_failure_channel(source_ty, target_resolved, span);
            return;
        }
        if !self.conversion_can_propagate_failure(source_ty, target_resolved) {
            return;
        }
        let target = self.value_carrier_type(target_resolved);
        if matches!(self.types.get(target), Type::Primitive(Primitive::Regex)) {
            self.check_text_failure_channel(source_ty, target_resolved, span);
        } else {
            self.check_conversion_failure_channel(source_ty, target_resolved, span);
        }
    }

    /// Admit the failure channel for a built-in conversion row. Stream
    /// materialization has its own admission path and does not use this seam.
    pub(crate) fn check_conversion_failure_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        self.check_builtin_sink(source_ty, target_resolved, span, true);
    }

    /// A failable `↦` with no `⊥` default and no enclosing handler
    /// (`fac`/`cape`, `capta`, or a function declaring `⇥ E`) is a compile
    /// error, the same rule failable calls meet. The `main {}` body is
    /// exempt: an unhandled failure there panics. A reduction binder
    /// conversion (`reducta … sit j ↦ u8`) is exempt the same way wherever it
    /// appears: its failure stops the run as the loop's own binder stop, so
    /// the reduction prelude marks itself while its locals are checked.
    /// Returns `true` when the conversion was rejected.
    pub(super) fn reject_unhandled_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.body.posture.in_main_frame() || self.trapping_reduction_prelude {
            return false;
        }
        let source = self.format_union_constituent_type(self.resolve_inferred_type(source_ty));
        let target = self.format_union_constituent_type(target_resolved);
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
            span,
            &[("source", source), ("target", target)],
        );
        true
    }

    /// Check or infer the active sink for a text-valued conversion failure.
    ///
    /// Call only for a bare, potentially failable row whose payload is text.
    /// Trap sinks accumulate a text member; an inference sink binds to text.
    /// Concrete sinks must be exactly `textus` or the `ignotum` escape after
    /// outer resolution, rather than merely broadly assignable from text.
    ///
    /// # Errors
    ///
    /// Without a sink, reports the handler requirement unless in the entry
    /// frame. An incompatible sink appends a structured channel diagnostic.
    /// Inference/trap unification can also diagnose; no rollback is performed.
    pub(crate) fn check_text_failure_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        self.check_builtin_sink(source_ty, target_resolved, span, false);
    }

    fn check_builtin_sink(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
        nominal: bool,
    ) {
        use crate::builtins::faults::{self, FaultFamilyKind};
        use radix_diagnostics::DiagnosticId;
        let Some(error_ty) = self.body.error_sink.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap { hole: var, .. } => self.trap_sink_type(var),
        }) else {
            self.reject_unhandled_conversion(source_ty, target_resolved, span);
            return;
        };
        self.record_conversion_throw_site();
        let channel = self.resolve_inferred_type(error_ty);
        if matches!(
            self.types.get(channel),
            Type::Primitive(Primitive::String | Primitive::Unknown)
        ) {
            return;
        }
        let mismatch = if nominal {
            DiagnosticId::ConversionFailureChannelFaultRequired
        } else {
            DiagnosticId::ConversionFailureChannelStringRequired
        };
        let trap = matches!(self.body.error_sink, Some(ErrorSink::Trap { .. }));
        if trap || self.is_infer(channel) || self.infer_union_var_of(channel).is_some() {
            let payload = if nominal {
                let Some(ty) = self.interner.and_then(|names| {
                    faults::family_type(
                        self.resolver,
                        self.types,
                        names,
                        FaultFamilyKind::Conversio,
                    )
                }) else {
                    self.invalid_conversion(mismatch, span);
                    return;
                };
                ty
            } else {
                self.text_type()
            };
            self.unify_assign_issue(
                payload,
                channel,
                span,
                if trap {
                    DiagnosticId::TrapMemberTypeMismatch
                } else {
                    DiagnosticId::ConversionFailureChannelTypeMismatch
                },
            );
        } else if !nominal
            || !faults::accepts_conversion(
                self.types,
                channel,
                self.interner.and_then(|names| {
                    faults::def_id(self.resolver, names, FaultFamilyKind::Conversio)
                }),
            )
        {
            self.invalid_conversion(mismatch, span);
        }
    }

    /// Check the failure payload of a bare stream materialization.
    ///
    /// `faber_served` selects text for a direct source served by a visible Faber
    /// handler. An explicit external payload uses its declared channel; otherwise the payload
    /// is `valor`: trap sinks accumulate that
    /// member, inference sinks bind to it, and concrete `valor`/`ignotum` sinks
    /// accept it directly. Another concrete sink needs a direct registered
    /// `valor`-to-sink function; its own declared failure channel must compose
    /// through the same sink before its ID is placed in `pending_conversion`.
    ///
    /// That ID is expression-scoped checker scratch, not a field on `Conversion`.
    /// The expression walker saves/restores the slot, while MIR's runtime
    /// conversion lowering selects a stream failure row from analyzed metadata.
    /// This helper does not create a persistent adaptation witness in HIR.
    ///
    /// # Errors
    ///
    /// Missing/incompatible adaptation or channel composition appends a
    /// diagnostic and leaves no new pending ID. An absent active sink is allowed
    /// without a diagnostic; downstream lowering owns unhandled failure.
    pub(super) fn check_sermo_failure_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        faber_served: bool,
        external_route: bool,
        external_error: Option<TypeId>,
        span: radix_lexer::Span,
    ) {
        let Some(error_ty) = self.body.error_sink.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap { hole: var, .. } => self.trap_sink_type(var),
        }) else {
            if external_route || (faber_served && external_error.is_some()) {
                self.reject_unhandled_conversion(source_ty, target_resolved, span);
            }
            return;
        };
        if faber_served {
            self.check_text_failure_channel(source_ty, target_resolved, span);
            return;
        }
        // An explicitly declared valor has the same adaptation behavior as the default.
        if let Some(channel) = external_error
            && !matches!(
                self.types
                    .get(self.peel_nominal_aliases(self.resolve_inferred_type(channel))),
                Type::Primitive(Primitive::Value)
            )
        {
            let sink = self.resolve_inferred_type(error_ty);
            if self.is_infer(sink)
                || self.infer_union_var_of(sink).is_some()
                || matches!(self.types.get(sink), Type::Primitive(Primitive::Unknown))
                || (!matches!(self.types.get(sink), Type::Primitive(Primitive::Value))
                    && self
                        .types
                        .is_assignable(self.resolve_inferred_type(channel), sink))
                || self.types.equals(self.resolve_inferred_type(channel), sink)
            {
                self.check_registered_row_channel(channel, span);
            } else {
                self.record_conversion_throw_site();
                self.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::FailableCallConversionAbsent,
                    span,
                    &[
                        ("source", self.format_union_constituent_type(channel)),
                        ("destination", self.format_union_constituent_type(sink)),
                    ],
                );
            }
            return;
        }
        self.record_conversion_throw_site();
        let value_ty = self.types.primitive(Primitive::Value);
        // A bare failable `↦` inside a `capta` accumulates its failure
        // payload into the trap hole, exactly as a failable call's error type
        // does (`reject_failable_call`).
        if matches!(self.body.error_sink, Some(ErrorSink::Trap { .. })) {
            self.unify_assign_issue(
                value_ty,
                error_ty,
                span,
                radix_diagnostics::DiagnosticId::TrapMemberTypeMismatch,
            );
            return;
        }
        // A collecting catch slot (`∪` hole behind `ErrorSink::Local`) accumulates
        // this payload like an open inference slot instead of refusing it.
        let error_ty = self.resolve_inferred_type(error_ty);
        if self.is_infer(error_ty) || self.infer_union_var_of(error_ty).is_some() {
            self.unify_assign_issue(
                value_ty,
                error_ty,
                span,
                radix_diagnostics::DiagnosticId::ConversionFailureChannelTypeMismatch,
            );
            return;
        }
        if matches!(
            self.types.get(error_ty),
            Type::Primitive(Primitive::Value | Primitive::Unknown)
        ) {
            return;
        }
        if let Some(row) = self.resolver.conversion_row_for(value_ty, error_ty)
            && let Some(fn_id) = row.fn_def_id
        {
            if let Some(channel) = self.callables.functions.get(&fn_id).and_then(|sig| sig.err)
                && !self.check_registered_row_channel(channel, span)
            {
                return;
            }
            self.expr_handoff.pending_conversion = Some(fn_id);
            return;
        }
        self.invalid_conversion(
            radix_diagnostics::DiagnosticId::ConversionFailureChannelValueRequired,
            span,
        );
    }

    /// Check a registered function's declared failure payload against the sink.
    ///
    /// `channel` is the row function's declared `⇥ E` type in this checker's
    /// arena, not its normal result type. Inference sinks are assignment-unified
    /// with `E`; concrete sinks accept it through `ignotum` or assignability.
    /// There is no search for another adaptation row. Trap sinks use their
    /// current sink type through the same path as other sinks.
    ///
    /// Returns `true` when no concrete mismatch was reported, including when
    /// there is no active sink or inference unification was attempted. Callers
    /// must enforce handler presence separately and still inspect diagnostics;
    /// this boolean is not proof that unification produced none.
    ///
    /// # Errors
    ///
    /// A concrete mismatch appends `failable_call_conversion_absent` with the
    /// declared `source` and sink `destination` types, then returns `false`.
    /// Inference unification can append a channel-type diagnostic but retains
    /// `true`, so all errors must be read from the checker.
    pub(crate) fn check_registered_row_channel(
        &mut self,
        channel: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let Some(error_ty) = self.body.error_sink.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap { hole: var, .. } => self.trap_sink_type(var),
        }) else {
            return true;
        };
        self.record_conversion_throw_site();
        // A collecting catch slot (`∪` hole behind `ErrorSink::Local`) accumulates
        // this payload like an open inference slot instead of refusing it.
        let error_ty = self.resolve_inferred_type(error_ty);
        if self.is_infer(error_ty) || self.infer_union_var_of(error_ty).is_some() {
            self.unify_assign_issue(
                channel,
                error_ty,
                span,
                radix_diagnostics::DiagnosticId::ConversionFailureChannelTypeMismatch,
            );
            return true;
        }
        if matches!(
            self.types.get(error_ty),
            Type::Primitive(Primitive::Unknown)
        ) {
            return true;
        }
        if self
            .types
            .is_assignable(self.resolve_inferred_type(channel), error_ty)
        {
            return true;
        }
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::FailableCallConversionAbsent,
            span,
            &[
                ("source", self.format_union_constituent_type(channel)),
                ("destination", self.format_union_constituent_type(error_ty)),
            ],
        );
        false
    }

    /// Classify numeric range failures left for a bare admitted conversion.
    ///
    /// Bounded trapping targets can fail on narrowing, signedness changes,
    /// rounded floats, or decimal values unless a literal/range proof suffices.
    /// `inf` targets only fail for non-finite floats; `inf`-to-decimal has its
    /// own carrier bound. Returns `false` when either type has no `NumericFact`,
    /// so this predicate is not a total proof of numeric infallibility. Policy
    /// targets are handled before this query, and hint admission is separate.
    /// A tensor pair has no `NumericFact` itself; `tensor_conversion_can_fail`
    /// applies this predicate to its element pair.
    pub(super) fn numeric_conversion_can_fail(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let target_ty = self.peel_alias_chain(target_resolved);
        let from = numeric_fact(self.types.get(source_ty)).or_else(|| {
            // A raw `bN` is a nonnegative magnitude of rank `N`; into bare `numerus`
            // it follows the exact `uN ↦ int` failure rule. Same-width `bN ↦ iN`
            // bitcasts are infallible reinterpretations and stay outside this path.
            if let Type::Bits(bits_width) = self.types.get(source_ty)
                && matches!(
                    self.types.get(self.numeric_expected_type(target_ty)),
                    Type::Primitive(Primitive::Int | Primitive::Signed)
                )
            {
                return Some(NumericFact {
                    family: NumericFactFamily::UnsignedInt {
                        rank: Some(u16::try_from(bits_width.bits()).unwrap_or(u16::MAX)),
                    },
                    width: None,
                });
            }
            self.is_float_param_type(source_ty).then_some(NumericFact {
                family: NumericFactFamily::Float { rank: None },
                width: None,
            })
        });
        let (Some(from), Some(to)) = (from, numeric_fact(self.types.get(target_ty))) else {
            return false;
        };
        // Into `inf`: an integer of any family converts exactly; a float
        // fails only at NaN and ±∞ (a finite constant is proven); a decimal
        // truncates into it.
        if to.family == NumericFactFamily::Unbounded {
            return match from.family {
                NumericFactFamily::Float { .. } => {
                    static_float_magnitude(source).is_none_or(|value| !value.is_finite())
                }
                _ => false,
            };
        }
        // Out of `inf` into `d64`: checked into the carrier range (integer
        // part at most 92,233,720,368), so failable unless a constant proves
        // it fits. Every other decimal target keeps the row below.
        if from.family == NumericFactFamily::Unbounded && to.family == NumericFactFamily::Decimal {
            // `d64` carries 2^63 units of 10^-8, so the integer part fits at
            // most floor(2^63 / 10^8) before the decimal point.
            const D64_INTEGER_PART_MAX: i128 = 92_233_720_368;
            return static_integer_magnitude(source)
                .is_none_or(|value| value.abs() > D64_INTEGER_PART_MAX);
        }
        // A trapping ranged target checks the range, not just the width: only
        // a literal inside it, or a ranged cell it contains, cannot fail.
        let ranged_target = match self.types.ranged_int_parts(target_ty) {
            Some((radix_types::IntPolicy::Trapping, width, lo, hi)) => Some((width, (lo, hi))),
            _ => None,
        };
        let Some(target_width) = ranged_target
            .map(|(width, _)| width)
            .or_else(|| self.trapping_integer_width(target_ty, &to))
        else {
            return false;
        };
        let target_range = ranged_target
            .map(|(_, range)| range)
            .or_else(|| integer_width_range(target_width));
        if ranged_target.is_some() && self.types.is_assignable(source_ty, target_ty) {
            return false;
        }
        match from.family {
            NumericFactFamily::Float { .. } => {
                let Some(value) = static_float_magnitude(source) else {
                    return true;
                };
                let mode = self.interner.and_then(|interner| {
                    params
                        .iter()
                        .find_map(|param| match interner.resolve(*param) {
                            "floor" => Some("floor"),
                            "ceil" => Some("ceil"),
                            "half_even" => Some("half_even"),
                            "trunc" => Some("trunc"),
                            _ => None,
                        })
                });
                !target_range.is_some_and(|range| float_rounding_fits(value, mode, range))
            }
            NumericFactFamily::Decimal => {
                // d64 integer parts fit i64 (rank 64).
                ranged_target.is_some()
                    || !matches!(to.family, NumericFactFamily::SignedInt { rank: Some(t) } if t >= 64)
            }
            // `inf` into a bounded trapping integer is the magnitude-checked
            // narrowing: failable unless a constant proves it fits.
            NumericFactFamily::Unbounded
            | NumericFactFamily::SignedInt { .. }
            | NumericFactFamily::UnsignedInt { .. }
            | NumericFactFamily::Modular { .. }
            | NumericFactFamily::ModularSigned { .. }
            | NumericFactFamily::SaturatingSigned { .. }
            | NumericFactFamily::SaturatingUnsigned { .. } => {
                if ranged_target.is_none() && from.family.integer_flows_into(to.family) {
                    return false;
                }
                let fits = static_integer_magnitude(source)
                    .zip(target_range)
                    .is_some_and(|(value, (lo, hi))| (lo..=hi).contains(&value));
                !fits
            }
        }
    }

    /// Whether a tensor-to-tensor `↦` can fail on its element conversion.
    ///
    /// A tensor source has no static magnitude, so the element pair alone
    /// decides: the pair delegates to `numeric_conversion_can_fail`, which
    /// applies the same width, signedness and range rules a scalar pair does.
    /// Any other pair, including a non-tensor one, is not failable here.
    pub(super) fn tensor_conversion_can_fail(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let target_ty = self.peel_alias_chain(target_resolved);
        match (self.types.get(source_ty), self.types.get(target_ty)) {
            (Type::Tensor(from_elem, _), Type::Tensor(to_elem, _)) => {
                self.numeric_conversion_can_fail(source, *from_elem, *to_elem, params)
            }
            _ => false,
        }
    }

    /// Carrier width of a trapping (non-policy, non-decimal) integer target.
    fn trapping_integer_width(
        &self,
        target_ty: TypeId,
        fact: &NumericFact,
    ) -> Option<NumericWidth> {
        match (self.types.get(target_ty), fact.family) {
            (
                Type::Primitive(Primitive::Int | Primitive::Signed),
                NumericFactFamily::SignedInt { .. },
            ) => Some(NumericWidth::I64),
            (
                Type::SizedNumeric(Primitive::Int, width),
                NumericFactFamily::SignedInt { .. } | NumericFactFamily::UnsignedInt { .. },
            ) => Some(*width),
            _ => None,
        }
    }

    /// Instant epoch reads use a signed 64-bit carrier; narrower, unsigned and
    /// explicitly ranged trapping destinations can reject that value.
    fn instant_integer_conversion_can_fail(&mut self, source: TypeId, target: TypeId) -> bool {
        let source = self.value_carrier_type(source);
        let target = self.value_carrier_type(target);
        if !self.is_instans_type(source) {
            return false;
        }
        match self.types.get(target) {
            Type::SizedNumeric(Primitive::Int, width) => width.integer_range().map_or_else(
                || width.is_unsigned_int(),
                |(low, high)| low > i128::from(i64::MIN) || high < i128::from(i64::MAX),
            ),
            Type::RangedInt {
                policy: radix_types::IntPolicy::Trapping,
                lo,
                hi,
                ..
            } => *lo > i128::from(i64::MIN) || *hi < i128::from(i64::MAX),
            Type::WitnessRangedInt {
                policy: radix_types::IntPolicy::Trapping,
                ..
            } => true,
            _ => false,
        }
    }

    /// Whether a bare (recovery-less) `↦` of this pair can fail at run time
    /// and therefore needs a failure channel: `ordo` and `valor` extractions,
    /// JSON genus rows, instans parses, text/ascii into numeric or regex,
    /// bytes into text or ascii, list into tensor or a length-ranged list,
    /// and bytes into a tensor. Infallible pairs never look for a channel.
    fn conversion_can_propagate_failure(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> bool {
        let source = self.value_carrier_type(source_ty);
        let target = self.value_carrier_type(target_resolved);
        if self.is_ordo_from_number(source, target) {
            return true;
        }
        if matches!(self.types.get(source), Type::Primitive(Primitive::Value))
            && !matches!(self.types.get(target), Type::Primitive(Primitive::Value))
        {
            return true;
        }
        if matches!(self.types.get(target), Type::Primitive(Primitive::Json)) {
            return matches!(
                self.types.get(source),
                Type::Primitive(Primitive::String | Primitive::Value) | Type::Struct(_)
            );
        }
        if matches!(self.types.get(source), Type::Primitive(Primitive::Json))
            && matches!(self.types.get(target), Type::Struct(_))
        {
            return true;
        }
        if self.is_instans_type(target) {
            return matches!(
                self.types.get(source),
                Type::Primitive(Primitive::String | Primitive::Value)
            );
        }
        match (
            self.primitive_conversion_family(source),
            self.primitive_conversion_family(target),
        ) {
            (
                PrimitiveConversionFamily::Text | PrimitiveConversionFamily::Ascii,
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Regex,
            )
            | (
                PrimitiveConversionFamily::Text | PrimitiveConversionFamily::Bytes,
                PrimitiveConversionFamily::Ascii,
            )
            | (PrimitiveConversionFamily::Bytes, PrimitiveConversionFamily::Text) => true,
            _ => matches!(
                (self.types.get(source), self.types.get(target)),
                (
                    Type::Array(_),
                    Type::Tensor(_, _) | Type::BoundedArray { .. }
                ) | (
                    // Into a length range any list can fail: the source
                    // length may fall outside `[min, max]`.
                    Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. },
                    Type::RangedArray { .. }
                ) | (
                    Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. },
                    Type::Tensor(_, _)
                )
            ),
        }
    }

    /// Whether the pair is a numeric→`bivalens` truthiness conversion that
    /// cannot fail — the one shape where a `⊥` default is meaningless and
    /// gets its own refusal.
    pub(super) fn is_infallible_numeric_truthiness_conversion(
        &self,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        let target = self.resolve_inferred_type(target_resolved);
        matches!(
            (
                self.primitive_conversion_family(source),
                self.primitive_conversion_family(target)
            ),
            (
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float,
                PrimitiveConversionFamily::Bivalens
            )
        )
    }

    /// Whether the type is an instant (`instans`, bare or sized) — the parse
    /// target for text and `valor` time strings.
    fn is_instans_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        )
    }
}
