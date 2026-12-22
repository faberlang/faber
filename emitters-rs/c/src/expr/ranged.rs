//! Ranged integer stores for the C leaf (`policy<W, lo ‥ hi>`, inclusive ends).
//!
//! A ranged cell rides its width's C carrier under its policy's read form, so a
//! read is the plain width value: the range applied at the store keeps every
//! stored value inside it. The range applies once, when the exact source value
//! enters the cell, before the width's own (trapping, wrapping or saturating)
//! store; the checker keeps a static range inside the width, so that store
//! cannot fail afterwards. Only implicit store nodes name their slot's type, so
//! a ranged cell is admitted only where such a node lands in it.

use radix_codegen_shared::CodegenError;
use radix_hir::HirStoreSite;
use radix_types::{IntPolicy, NumericWidth, TypeId};

use super::{Emitter, Operand, Value};
use crate::error::not_yet;
use crate::helpers::Helper;

/// The cell name a ranged trap spells, as the Cranelift store does: the
/// width marker when the inclusive range is the whole width, otherwise
/// `trapping<W, lo‥hi>` in the source's half-open spelling (`hi` is inclusive).
fn trap_name(width: NumericWidth, lo: i128, hi: i128) -> String {
    if width.integer_range() == Some((lo, hi)) {
        width.faber_marker().into_owned()
    } else {
        format!("trapping<{}, {lo}‥{}>", width.faber_marker(), hi + 1)
    }
}

/// Fold a ranged store of a known constant: a trapping cell keeps an in-range
/// constant and refuses to fold any other, a wrapping cell reduces it modulo
/// the span and a saturating cell clamps it. `None` leaves the helper in place.
fn fold_ranged(policy: IntPolicy, constant: i128, lo: i128, hi: i128) -> Option<i128> {
    match policy {
        IntPolicy::Trapping if lo <= constant && constant <= hi => Some(constant),
        IntPolicy::Trapping => None,
        IntPolicy::Wrapping => Some(IntPolicy::wrap_range(constant, lo, hi)),
        IntPolicy::Saturating => Some(constant.clamp(lo, hi)),
    }
}

impl Emitter<'_> {
    /// Apply the inclusive range `lo ‥ hi` of the ranged cell `policy<W>` to an
    /// exact integer `value` on its way into that cell at `site`.
    ///
    /// The operand keeps its integer carrier and effects and gains no stored
    /// class: the width store that follows owns that. A trapping cell traps at
    /// runtime outside the range, naming the cell and the store; the other two
    /// policies are total. A known constant is folded where the policy is total
    /// or the constant is in range.
    ///
    /// # Errors
    ///
    /// Rejects a store label or cell name that cannot be emitted as a literal.
    ///
    /// # Panics
    ///
    /// Panics if a named store label contains a symbol outside the interner.
    pub(crate) fn ranged_store(
        &mut self,
        value: Operand,
        parts: Option<(IntPolicy, NumericWidth, i128, i128)>,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        let Some((policy, width, lo, hi)) = parts else {
            return Ok(value);
        };
        debug_assert!(
            width
                .integer_range()
                .is_some_and(|(wlo, whi)| wlo <= lo && hi <= whi)
        );
        self.support.need_ints();
        let low = crate::conversio::bound_text(lo);
        let high = crate::conversio::bound_text(hi);
        if value.value == Value::BigInt {
            return self.ranged_store_unbounded(value, policy, width, lo, hi, site);
        }
        let text = match policy {
            IntPolicy::Trapping => {
                if value.constant.is_some_and(|c| lo <= c && c <= hi) {
                    return Ok(value);
                }
                let cell = self.text_literal(&trap_name(width, lo, hi))?;
                let at = self.text_literal(&self.store_position(site))?;
                format!(
                    "faber_ranged_trapping({}, {low}, {high}, {cell}, {at})",
                    value.text
                )
            }
            IntPolicy::Wrapping => {
                format!("faber_ranged_wrapping({}, {low}, {high})", value.text)
            }
            IntPolicy::Saturating => {
                format!("faber_ranged_saturating({}, {low}, {high})", value.text)
            }
        };
        let folded = value.constant.and_then(|c| fold_ranged(policy, c, lo, hi));
        let mut ranged = Operand::new(text, value.value).with_effect(value.effect);
        ranged.constant = folded;
        Ok(ranged)
    }

    /// An `inf` source entering a ranged cell. A saturating cell clamps the
    /// unbounded value at the range ends exactly, before the width store. A
    /// trapping cell checks the magnus value against the range itself, so a
    /// value past the `i128` intermediate reports the cell and the store like
    /// any other out-of-range value, and narrows only once it fits. A wrapping
    /// cell reduces by its span, which no magnus helper applies, so it refuses
    /// rather than reduce by the width.
    ///
    /// # Errors
    ///
    /// Rejects an unbounded source into a ranged wrapping cell, and a store
    /// label or cell name that cannot be emitted as a literal.
    fn ranged_store_unbounded(
        &mut self,
        value: Operand,
        policy: IntPolicy,
        width: NumericWidth,
        lo: i128,
        hi: i128,
        site: &HirStoreSite,
    ) -> Result<Operand, CodegenError> {
        let low = crate::conversio::bound_text(lo);
        let high = crate::conversio::bound_text(hi);
        match policy {
            // The clamp returns the exact narrowed value, already inside the range.
            IntPolicy::Saturating => Ok(Operand::new(
                format!("faber_magnus_clamp({}, {low}, {high})", value.text),
                Value::Exact,
            )
            .with_effect(value.effect)),
            IntPolicy::Trapping => {
                self.support.need(Helper::BigInt);
                let cell = self.text_literal(&trap_name(width, lo, hi))?;
                let at = self.text_literal(&self.store_position(site))?;
                Ok(Operand::new(
                    format!(
                        "faber_magnus_store(faber_a, {}, {low}, {high}, {cell}, {at})",
                        value.text
                    ),
                    Value::Exact,
                )
                .with_effect(value.effect))
            }
            IntPolicy::Wrapping => Err(not_yet("unbounded integer into a ranged wrapping cell")),
        }
    }

    /// Whether the source of a store into `slot` must stay exact: a ranged
    /// wrapping cell reduces by its span, not by the width, so the modular
    /// source mode that lets a plain `wrapping<W>` store reduce early is wrong.
    pub(crate) fn keeps_exact_source(&self, slot: TypeId) -> bool {
        self.type_view().ranged_int_parts(slot).is_some()
    }
}
