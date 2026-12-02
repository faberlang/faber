//! Destination-policy enforcement for implicit typed stores in the interpreter.
//!
//! `runtime.rs` calls `eval_implicit_store` before ordinary conversion when MIR carries a HIR store
//! site. Tensor-producing operations also call `store_tensor_element` for newly computed elements.
//! These paths need the destination's semantic type and the matching type table/interner; the store
//! site supplies optional authored slot and inference-origin information for diagnostics.
//! Arithmetic and explicit conversion mechanics live in `exact_int`, `decimal`, `value` and
//! `conversio`. Plain-operand type queries here also expose prepared local/temp/value metadata to
//! mixed-carrier arithmetic; they do not infer semantic types from runtime values.
//!
//! Callers supply valid arena-local types, well-founded aliases and ordered bounded-integer range
//! metadata. Policy handling is not a complete conversion or shape check: an unhandled value
//! delegates to conversion, while a handled container applies policies to its existing live cells
//! without checking declared extents. Scalar decimal/policy lookup follows aliases; container
//! matching requires a direct tensor, sparse tensor, vector or matrix type.
//!
//! Bounded integer destinations trap, wrap or saturate at their width or inclusive declared range.
//! Decimal stores round half-even to scale eight; trapping float cells reject nonfinite values or
//! supported narrow-format overflow. `None` from policy evaluation means this path did not produce
//! a stored value, so the conversion caller must continue rather than treating it as failure.
//! Containers apply element policies recursively: tensors/vectors allocate mapped values, whereas
//! matrices update shared storage in place and can retain earlier changes if a later element fails.
//!
//! A store trap uses `RUNNER_CODE_INTERNAL` with the distinct `implicit_store_out_of_range` issue,
//! not the recoverable conversion-error channel. Errors carry value, type and store facts plus any
//! available slot/inference facts. This module constructs errors and values but does not render
//! diagnostics or perform direct host I/O; tensor reads can synchronize residency or invoke custom
//! edge-policy MIR, with the normal runner effects and failures.

use super::{Runner, RunnerError};
use crate::exact_int::{exact_carrier, int_value};
use crate::value::{
    Value, modular_word_result, policy_float_cell, saturating_word_result,
    trapping_float_store_fails,
};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::Span;
use radix_types::{FloatPolicy, IntPolicy, NumericWidth, Primitive, Type, TypeId};
use std::cell::RefCell;
use std::rc::Rc;

/// An integer slot's policy, width and, for a ranged cell, its inclusive range (`None`: the whole
/// width).
type IntegerSlot = (SlotPolicy, NumericWidth, Option<(i128, i128)>);

/// Stable issue identity for an out-of-range implicit store, distinct from arithmetic overflow.
/// Errors bearing it use the internal runner code rather than the conversion-recovery code, so
/// conversion fallback does not absorb a destination-policy trap. Structured arguments include
/// `value`, `type` and `store`, plus `slot` and `inferred_from` when supplied by the store site.
pub const RUNNER_ISSUE_IMPLICIT_STORE_TRAP: &str = "implicit_store_out_of_range";

/// The policy family of an integer slot.
#[derive(Clone, Copy)]
enum SlotPolicy {
    /// Refuse values outside the width or declared inclusive range.
    Trapping,
    /// Reduce into the destination width or the ring spanned by its declared range.
    Wrapping,
    /// Clamp to the destination width or declared range endpoints.
    Saturating,
}

/// The indexed container families whose elements carry a slot policy.
#[derive(Clone, Copy)]
enum ContainerCarrier {
    /// `tensor<E, ..>` and `sparsa<E, ..>`, both carried as `Value::Tensor`.
    Sequence,
    /// `vector<E, size N>` carried as `Value::Vector`.
    Vector,
    /// `matrix<E, [R, C]>` carried as `Value::Matrix`.
    Matrix,
}

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Attempt destination-policy handling before an ordinary authored conversion.
    ///
    /// Handles decimal and policy-float cells, direct tensor/vector/matrix types, then bounded
    /// integer cells (following aliases for scalar integer/decimal/policy-float lookup). `target`
    /// and all site symbols must belong to this runner's arenas; aliases must be well-founded and
    /// ranged bounds ordered and representable by the recorded width. `Some(Ok(value))` is the
    /// handled result; `Some(Err(error))` stops the store. `None` delegates to ordinary conversion,
    /// including nonmatching carriers and float stores needing no trap; it does not certify a
    /// valid value. The caller returns a handled result without running its usual conversion.
    ///
    /// Bounded integers arrive as `Int`/`UInt`; a `Magnus` must be canonical, outside both bounded
    /// carriers, since trapping stores reject it without a small-value check. Decimal `Int` values
    /// already carry the stored scale; this path does not distinguish them from ordinary integers
    /// by inspecting the source type. Container policy mapping is not a declared-shape check.
    ///
    /// # Errors
    ///
    /// Traps use the implicit-store issue and are not conversion recovery. Tensor reads/result
    /// construction can also fail. Matrix elements mutate in place as they pass, without rollback;
    /// mapped tensors and vectors are returned in new containers.
    ///
    /// # Panics
    ///
    /// Conflicting container borrows can panic. Invalid ranged metadata can panic in range
    /// arithmetic or `clamp`; this path relies on validated type metadata rather than repairing it.
    pub(crate) fn eval_implicit_store(
        &mut self,
        site: &HirStoreSite,
        target: TypeId,
        value: &Value,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        if let Some(width) = self.decimal_slot(target) {
            return self.eval_decimal_store(site, width, value, span);
        }
        if let Some((policy, width)) = policy_float_cell(self.types, target) {
            return self.eval_policy_float_store(site, policy, width, value, span);
        }
        // An implicit store into an indexed container applies the element type's policy to every
        // live element, so an out-of-range element traps here instead of surviving the authored
        // conversion (which passes a `Value::Tensor` through unchanged).
        let container = match self.types.get(target) {
            Type::Tensor(element, _) | Type::Sparse(element, _) => {
                Some((ContainerCarrier::Sequence, *element))
            }
            Type::Vector(element, _) => Some((ContainerCarrier::Vector, *element)),
            Type::Matrix(element, _) => Some((ContainerCarrier::Matrix, *element)),
            _ => None,
        };
        if let Some((carrier, element)) = container {
            // The recursion passes the real site, so a trapped element names the declaration,
            // assignment or argument that stored it.
            return match (carrier, value) {
                (ContainerCarrier::Sequence, Value::Tensor(cell)) => {
                    let values = match self.tensor_logical_values(cell, span) {
                        Ok(values) => values,
                        Err(error) => return Some(Err(error)),
                    };
                    // Float-to-integer tensor conversions (for example uncommitted whole-number
                    // rounding into a typed integer tensor) need runtime rounding/conversion
                    // rather than an integer-carrier store check.
                    if self.integer_slot(element).is_some()
                        && values.iter().any(|v| matches!(v, Value::Float(_)))
                    {
                        return None;
                    }
                    let shape = cell.borrow().shape.clone();
                    let mapped = values
                        .into_iter()
                        .map(|value| self.store_element(site, element, value, span))
                        .collect::<Result<Vec<_>, _>>();
                    Some(mapped.and_then(|mapped| {
                        crate::runtime::tensor_value_typed(
                            self.types,
                            mapped,
                            Some(element),
                            shape,
                            span,
                        )
                    }))
                }
                (ContainerCarrier::Vector, Value::Vector(cell)) => {
                    let lanes = cell.borrow().clone();
                    let mapped = lanes
                        .into_iter()
                        .map(|value| self.store_element(site, element, value, span))
                        .collect::<Result<Vec<_>, _>>();
                    Some(mapped.map(|mapped| Value::Vector(Rc::new(RefCell::new(mapped)))))
                }
                (ContainerCarrier::Matrix, Value::Matrix(cell)) => {
                    // Unlike tensor/vector mapping, this preserves the shared matrix handle. There
                    // is no staging buffer: a later trap does not undo preceding stores.
                    let mut matrix = cell.borrow_mut();
                    for value in &mut matrix.data {
                        match self.store_element(site, element, value.clone(), span) {
                            Ok(stored) => *value = stored,
                            Err(error) => return Some(Err(error)),
                        }
                    }
                    Some(Ok(Value::Matrix(Rc::clone(cell))))
                }
                _ => None,
            };
        }
        let (policy, width, ranged) = self.integer_slot(target)?;
        // A canonical `Magnus` value (from `inf` or wide/exact intermediate arithmetic):
        // check against the declared width (including wide widths up to 65535 bits),
        // or apply wrap/clamp policy.
        if let Value::Magnus(big) = value {
            if let Some((lo, hi)) = ranged {
                return Some(match policy {
                    SlotPolicy::Trapping => Err(self.ranged_store_trap(
                        site,
                        big.to_string(),
                        big.is_negative(),
                        width,
                        (lo, hi),
                        span,
                    )),
                    SlotPolicy::Wrapping => Ok(ranged_big_wrap(big, width, lo, hi)),
                    SlotPolicy::Saturating => Ok(ranged_big_clamp(big, width, lo, hi)),
                });
            }
            return Some(match policy {
                SlotPolicy::Trapping => {
                    if width.contains_magnus(big) {
                        Ok(crate::inf::from_magnus((**big).clone()))
                    } else {
                        Err(self.store_trap(site, big.to_string(), big.is_negative(), width, span))
                    }
                }
                SlotPolicy::Wrapping => Ok(crate::inf::wrap_to_width(big, width)),
                SlotPolicy::Saturating => Ok(crate::inf::clamp_to_width(big, width)),
            });
        }
        let exact = int_value(value)?;
        if ranged.is_none() && width.is_wide_int() {
            let big = handroll::Magnus::from_i128(exact);
            return Some(match policy {
                SlotPolicy::Trapping => {
                    if width.contains_magnus(&big) {
                        Ok(crate::inf::from_magnus(big))
                    } else {
                        Err(self.store_trap(site, exact.to_string(), exact < 0, width, span))
                    }
                }
                SlotPolicy::Wrapping => Ok(crate::inf::wrap_to_width(&big, width)),
                SlotPolicy::Saturating => Ok(crate::inf::clamp_to_width(&big, width)),
            });
        }
        // A ranged cell applies its policy to its own range; a plain cell to its width.
        // `integer_slot` never yields `inf` (no range), and wide unranged slots are handled above.
        let (lo, hi) = match ranged {
            Some(range) => range,
            None => width.integer_range()?,
        };
        Some(match policy {
            SlotPolicy::Trapping => {
                if (lo..=hi).contains(&exact) {
                    exact_carrier(exact, width).ok_or_else(|| {
                        self.store_trap(site, exact.to_string(), exact < 0, width, span)
                    })
                } else if ranged.is_some() {
                    Err(self.ranged_store_trap(
                        site,
                        exact.to_string(),
                        exact < 0,
                        width,
                        (lo, hi),
                        span,
                    ))
                } else {
                    Err(self.store_trap(site, exact.to_string(), exact < 0, width, span))
                }
            }
            SlotPolicy::Wrapping if ranged.is_some() => {
                Ok(ranged_carrier(ranged_wrap(exact, lo, hi), width))
            }
            SlotPolicy::Saturating if ranged.is_some() => {
                Ok(ranged_carrier(exact.clamp(lo, hi), width))
            }
            SlotPolicy::Wrapping => Ok(modular_word_result(exact, width)),
            SlotPolicy::Saturating => Ok(saturating_word_result(exact, width)),
        })
    }

    /// Apply a witness-ended integer policy using the inclusive bounds evaluated by MIR,
    /// intersected with finite width bounds. Empty intersections trap under every policy
    /// before wrapping or saturation can run.
    pub(crate) fn eval_witness_implicit_store(
        &self,
        site: &HirStoreSite,
        target: TypeId,
        value: &Value,
        low: &Value,
        high: &Value,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        let (policy, width, _, _) = self.types.witness_ranged_parts(target)?;
        let low = crate::exact_int::int_value(low)?;
        let high = crate::exact_int::int_value(high)?;
        let (low, high) = width.intersect_inclusive(low, high).unwrap_or((low, high));
        let (value_text, negative) = match value {
            Value::Int(value) => (value.to_string(), *value < 0),
            Value::UInt(value) => (value.to_string(), false),
            Value::Magnus(value) => (value.to_string(), value.is_negative()),
            _ => return None,
        };
        let policy = match policy {
            IntPolicy::Trapping => SlotPolicy::Trapping,
            IntPolicy::Wrapping => SlotPolicy::Wrapping,
            IntPolicy::Saturating => SlotPolicy::Saturating,
        };
        if low > high {
            return Some(Err(self.witness_store_trap(
                site, value_text, negative, policy, width, span,
            )));
        }
        if let Value::Magnus(big) = value {
            return Some(match policy {
                SlotPolicy::Trapping => {
                    match big.to_i128().filter(|exact| (low..=high).contains(exact)) {
                        Some(exact) => exact_carrier(exact, width).ok_or_else(|| {
                            self.witness_store_trap(
                                site,
                                value_text.clone(),
                                negative,
                                policy,
                                width,
                                span,
                            )
                        }),
                        None => Err(self
                            .witness_store_trap(site, value_text, negative, policy, width, span)),
                    }
                }
                SlotPolicy::Wrapping => Ok(ranged_big_wrap(big, width, low, high)),
                SlotPolicy::Saturating => Ok(ranged_big_clamp(big, width, low, high)),
            });
        }
        let exact = int_value(value)?;
        Some(match policy {
            SlotPolicy::Trapping => {
                if (low..=high).contains(&exact) {
                    exact_carrier(exact, width).ok_or_else(|| {
                        self.witness_store_trap(
                            site,
                            value_text.clone(),
                            negative,
                            policy,
                            width,
                            span,
                        )
                    })
                } else {
                    Err(self.witness_store_trap(site, value_text, negative, policy, width, span))
                }
            }
            SlotPolicy::Wrapping => Ok(ranged_carrier(ranged_wrap(exact, low, high), width)),
            SlotPolicy::Saturating => Ok(ranged_carrier(exact.clamp(low, high), width)),
        })
    }

    /// Check a float landing in a `trapping<W>` or `saturating<W>` cell.
    ///
    /// Only a `trapping` cell checks, and only here: NaN, infinity, or a value rounding to infinity
    /// at `f32`, `f16` or `bf16` traps with the store identity. Everything else, and every
    /// `saturating` store, returns `None` so ordinary conversion retains the cell's bare float
    /// behavior. Nothing clamps. The error formats the original f64 carrier, not a narrowed value.
    fn eval_policy_float_store(
        &self,
        site: &HirStoreSite,
        policy: FloatPolicy,
        width: NumericWidth,
        value: &Value,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        let Value::Float(float) = value else {
            return None;
        };
        if policy == FloatPolicy::Saturating {
            if let Some(format) = width.float_format() {
                if float.is_nan() {
                    let text =
                        crate::value::display_float_at_width(*float, Some(NumericWidth::F64));
                    let ty = format!("saturating<{}>", width.faber_spelling("float"));
                    return Some(Err(self.store_trap_in(
                        site,
                        text,
                        float.is_sign_negative(),
                        &ty,
                        width.is_unsigned_int(),
                        span,
                    )));
                }
                return Some(Ok(Value::Float(format.finite_saturating_round_f64(*float))));
            }
            return None;
        }
        if !trapping_float_store_fails(*float, width) {
            return None;
        }
        let text = crate::value::display_float_at_width(*float, Some(NumericWidth::F64));
        Some(Err(self.store_trap(
            site,
            text,
            float.is_sign_negative(),
            width,
            span,
        )))
    }

    /// Apply an element type's implicit-store policy using an unnamed collection-element site.
    /// Decimal and trapping-float checks apply as well as integer policies. Values not handled by
    /// a policy pass through. The caller remains responsible for ordinary conversion and declared
    /// float-width rounding.
    ///
    /// # Errors
    ///
    /// Returns a refused-store trap or propagates nested tensor read/construction errors.
    pub(crate) fn store_tensor_element(
        &mut self,
        element: TypeId,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let site = HirStoreSite {
            kind: HirStoreKind::Element,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        self.store_element(&site, element, value, span)
    }

    /// One element of a container store: apply the element slot policy at the given site, or keep
    /// the original value whenever no policy-specific result is produced. This is deliberately not
    /// a general conversion or shape check.
    fn store_element(
        &mut self,
        site: &HirStoreSite,
        element: TypeId,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        self.eval_implicit_store(site, element, &value, span)
            .unwrap_or(Ok(value))
    }

    /// Find a sized decimal destination after following aliases; `None` means no decimal policy.
    /// Alias chains must terminate: this lookup does not detect cycles or validate type IDs.
    fn decimal_slot(&self, target: TypeId) -> Option<NumericWidth> {
        let mut target = target;
        while let Type::Alias(_, inner) = self.types.get(target) {
            target = *inner;
        }
        match self.types.get(target) {
            Type::Primitive(Primitive::Decimal) => Some(NumericWidth::D64),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
            _ => None,
        }
    }

    /// A decimal value lands in a decimal slot (`d64` or `decimal[W, S]`): the exact value is
    /// rounded half-even to the slot's scale, and a value outside the slot's `W`-bit signed
    /// carrier range traps with the store identity. `Dec` supplies its own scale; `Int` is
    /// already scale eight. Other carriers return `None`, delegating to ordinary conversion.
    fn eval_decimal_store(
        &self,
        site: &HirStoreSite,
        width: NumericWidth,
        value: &Value,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        let (carrier, scale) = crate::decimal::parts(value)?;
        Some(
            match crate::decimal::store_carrier_for_width(carrier, scale, width) {
                Some(stored) => Ok(crate::decimal::stored_value(stored, width)),
                None => Err(self.store_trap(
                    site,
                    crate::decimal::format(carrier, scale),
                    carrier < 0,
                    width,
                    span,
                )),
            },
        )
    }

    /// Policy, width and, for a ranged cell, the inclusive range of an integer slot (`None` range:
    /// the whole width). Follows aliases; returns `None` for unbounded `inf` or noninteger types.
    /// The semantic type table must supply valid, nonempty ranged bounds.
    fn integer_slot(&self, target: TypeId) -> Option<IntegerSlot> {
        let mut target = target;
        while let Type::Alias(_, inner) = self.types.get(target) {
            target = *inner;
        }
        match self.types.get(target) {
            Type::Primitive(Primitive::Int) => {
                Some((SlotPolicy::Trapping, NumericWidth::I64, None))
            }
            // Unbounded `inf` has no width boundary to check at an implicit store.
            Type::SizedNumeric(Primitive::Int, width) if width.is_fixed_int() => {
                Some((SlotPolicy::Trapping, *width, None))
            }
            Type::ModularWord(width) => Some((SlotPolicy::Wrapping, *width, None)),
            Type::SaturatingWord(width) => Some((SlotPolicy::Saturating, *width, None)),
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => Some((
                match policy {
                    radix_types::IntPolicy::Trapping => SlotPolicy::Trapping,
                    radix_types::IntPolicy::Wrapping => SlotPolicy::Wrapping,
                    radix_types::IntPolicy::Saturating => SlotPolicy::Saturating,
                },
                *width,
                Some((*lo, *hi)),
            )),
            _ => None,
        }
    }

    /// A witness-ended store trap names the policy and witness-ended range, matching other runner
    /// backends that cannot render a concrete run-time endpoint in the type name.
    fn witness_store_trap(
        &self,
        site: &HirStoreSite,
        value: String,
        negative: bool,
        policy: SlotPolicy,
        width: NumericWidth,
        span: Span,
    ) -> RunnerError {
        let policy = match policy {
            SlotPolicy::Trapping => IntPolicy::Trapping,
            SlotPolicy::Wrapping => IntPolicy::Wrapping,
            SlotPolicy::Saturating => IntPolicy::Saturating,
        };
        let ty = format!("{}<{}, witness range>", policy.word(), width.faber_marker());
        self.store_trap_in(site, value, negative, &ty, width.is_unsigned_int(), span)
    }

    /// A value outside a trapping ranged cell: the store identity names the range, `trapping<i32,
    /// -2‥3>`, instead of the bare width.
    fn ranged_store_trap(
        &self,
        site: &HirStoreSite,
        value: String,
        negative: bool,
        width: NumericWidth,
        (lo, hi): (i128, i128),
        span: Span,
    ) -> RunnerError {
        let ty = format!("trapping<{}, {lo}‥{}>", width.faber_marker(), hi + 1);
        self.store_trap_in(site, value, negative, &ty, width.is_unsigned_int(), span)
    }

    /// Build the width-only diagnostic identity; ranged destinations supply their own type text.
    fn store_trap(
        &self,
        site: &HirStoreSite,
        value: String,
        negative: bool,
        width: NumericWidth,
        span: Span,
    ) -> RunnerError {
        self.store_trap_in(
            site,
            value,
            negative,
            &width.faber_marker(),
            width.is_unsigned_int(),
            span,
        )
    }

    /// Construct the internal-code store error with stable structured facts and explanatory prose.
    /// Missing slot names fall back to a store-kind phrase; missing inference text uses byte
    /// offsets. No diagnostic is emitted here, and unsigned-negative detail changes only the
    /// message.
    fn store_trap_in(
        &self,
        site: &HirStoreSite,
        value: String,
        negative: bool,
        ty: &str,
        unsigned: bool,
        span: Span,
    ) -> RunnerError {
        let slot = site.slot.map(|slot| self.interner.resolve(slot).to_owned());
        let position = match (site.kind, &slot) {
            (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
            (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
            (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
            (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
            (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
            (kind, _) => store_kind_phrase(kind).to_owned(),
        };
        let mut message = format!("{value} does not fit in `{ty}` ({position})");
        let mut args = vec![
            ("value".to_owned(), value),
            ("type".to_owned(), ty.to_owned()),
            ("store".to_owned(), store_kind_phrase(site.kind).to_owned()),
        ];
        if let Some(slot) = &slot {
            args.push(("slot".to_owned(), slot.clone()));
        }
        if let Some(from) = site.inferred_from {
            let name = slot.as_deref().unwrap_or("the slot");
            let origin = site.inferred_text.as_deref().map_or_else(
                || format!("the expression at bytes {}..{}", from.start, from.end),
                |text| format!("`{text}`"),
            );
            message = format!(
                "{message}; `{name}` was inferred as `{ty}` from {origin}, declare its type"
            );
            args.push((
                "inferred_from".to_owned(),
                format!("{}..{}", from.start, from.end),
            ));
        }
        if negative && unsigned {
            message.push_str(" (a negative value cannot be stored in an unsigned slot)");
        }
        RunnerError {
            message,
            issue: RUNNER_ISSUE_IMPLICIT_STORE_TRAP.to_owned(),
            span,
            code: crate::RUNNER_CODE_INTERNAL,
            args,
        }
    }
}

/// Nonlocalized store-position description shared by message text and the structured `store` fact.
fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Static semantic type of an operand with a typed slot (temp, plain place, value ID), with
    /// aliases/access markers peeled. Uses the current frame's prepared slot/value-type tables, not
    /// runtime carrier guessing. `None` covers constants, projected places, an absent frame or
    /// missing prepared metadata. Used for mixed-carrier arithmetic and comparison decisions where
    /// the runtime value alone cannot retain the semantic type.
    pub(crate) fn operand_plain_type(&self, operand: &radix_mir::MirOperand) -> Option<TypeId> {
        use radix_mir::{MirOperand, MirPlaceBase};
        let frame = self.frames.last()?;
        let slots = &frame.slots;
        let ty = match operand {
            MirOperand::Temp(id) => slots.temp_ty(*id),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Temp(id) => slots.temp_ty(id),
                MirPlaceBase::Local(id) => slots.local_ty(id),
            },
            MirOperand::Value(id) => self
                .prepared
                .value_types
                .get(&(frame.function, *id))
                .map(|ty| ty.semantic_id()),
            _ => None,
        }?;
        // Access markers are not numeric identity, and this helper also removes type aliases.
        Some(self.types.peel_access_marker(ty).1)
    }

    /// Whether an operand's known plain static type is unbounded `inf`. Returns `false` when
    /// `operand_plain_type` cannot establish a type; it does not inspect values.
    pub(crate) fn operand_is_inf(&self, operand: &radix_mir::MirOperand) -> bool {
        self.operand_plain_type(operand).is_some_and(|ty| {
            matches!(
                self.types.get(ty),
                Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
            )
        })
    }

    /// Static decimal width, or `None` when the plain operand type is unavailable or not decimal.
    /// Mixed-carrier comparisons need this to distinguish a stored scaled integer from an integer.
    pub(crate) fn operand_decimal_width(
        &self,
        operand: &radix_mir::MirOperand,
    ) -> Option<NumericWidth> {
        match self.types.get(self.operand_plain_type(operand)?) {
            Type::Primitive(Primitive::Decimal) => Some(NumericWidth::D64),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
            _ => None,
        }
    }
}

/// The representative of `exact` in `lo‥=hi`: the ring of `hi - lo + 1` values starting at `lo` (a
/// ranged wrapping store). Bounds are inclusive internally. Requires `lo <= hi`, a representable
/// positive span, and a representable `exact - lo`; malformed bounds or overflowing arithmetic can
/// panic.
pub(crate) fn ranged_wrap(exact: i128, lo: i128, hi: i128) -> i128 {
    lo + (exact - lo).rem_euclid(hi - lo + 1)
}

/// Surface a value already inside a ranged cell in the carrier of its width: `UInt` at `u64`, `Int`
/// at every other width. Callers must supply a value representable by that carrier; failed
/// conversion defensively returns zero rather than an error.
pub(crate) fn ranged_carrier(value: i128, width: NumericWidth) -> Value {
    if width == NumericWidth::U64 {
        Value::UInt(u64::try_from(value).unwrap_or(0))
    } else {
        Value::Int(i64::try_from(value).unwrap_or(0))
    }
}

/// Reduce an arbitrary-precision integer into the inclusive range, then choose its width carrier.
/// Requires valid bounded-integer range metadata, including a positive `hi - lo + 1` representable
/// in `i128`. Failed remainder/conversion falls back to offset zero (`lo`), so this helper must not
/// be used to validate malformed bounds; unchecked range arithmetic can panic with overflow checks.
pub(crate) fn ranged_big_wrap(
    big: &handroll::Magnus,
    width: NumericWidth,
    lo: i128,
    hi: i128,
) -> Value {
    let lo_m = handroll::Magnus::from_i128(lo);
    let span = handroll::Magnus::from_i128(hi - lo + 1);
    let offset = (big - &lo_m)
        .mod_floor(&span)
        .ok()
        .and_then(|offset| offset.to_i128())
        .unwrap_or(0);
    ranged_carrier(lo + offset, width)
}

/// Clamp an arbitrary-precision integer into the inclusive range and choose its width carrier.
/// Bounds must be ordered and fit the destination width; a value beyond `i128` selects the endpoint
/// by sign. Invalid bounds can panic through `clamp`; carrier conversion has the zero fallback
/// above.
pub(crate) fn ranged_big_clamp(
    big: &handroll::Magnus,
    width: NumericWidth,
    lo: i128,
    hi: i128,
) -> Value {
    let clamped = match big.to_i128() {
        Some(exact) => exact.clamp(lo, hi),
        None if big.is_negative() => lo,
        None => hi,
    };
    ranged_carrier(clamped, width)
}
