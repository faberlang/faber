//! Stored interval (`intervallum<int>`) value construction, methods, clamps, and materialization.
//!
//! `expr.rs` dispatches analyzed `Intervallum` expressions, range method calls, and
//! `↦ intervallum` clamp conversions here; `conversio.rs` dispatches range-to-list and
//! range-to-tensor materializations. The carrier is the runtime's by-value `faber_range`
//! struct, so construction is a struct literal and every method is one helper call over
//! that struct. The helper semantics in `runtime/c/faber_exact.inc` mirror the runner's
//! `intervallum` contract: direction-aware bounds, stride-congruent membership, and
//! step-one inclusive spans from algebra.
//!
//! Bounds and strides are plain integers fitted to the signed 64-bit cells; unbounded
//! (`inf`) operands are refused rather than silently narrowed, and non-integer bounds are
//! rejected by class. Algebra results are `range ∪ none`, spelled by the shared optional
//! machinery. Materialization walks with `faber_range_advance_i64`, so its member sequence
//! is exactly the loop walk, and a nonpositive stored stride aborts there as in a range
//! loop. This module does not analyze source, resolve names, or repeat typechecking; the
//! caller abandons emission on any returned error.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, c_int64, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirExpression, HirRangeKind};
use radix_types::{IndexExpr, MirCollectionOp, TypeId};

impl Emitter<'_> {
    /// Emit a range literal as the by-value `faber_range` carrier.
    ///
    /// The bounds and a written step must lower to signed 64-bit integers; the step
    /// defaults to the analyzed type's literal step when the node omits one, then to
    /// one. Constants keep their folded facts; every other fact is erased because a
    /// struct literal has no single integer value.
    ///
    /// An implied zero-start head (`exclusive n` / `inclusive n`) stores its
    /// ascending member set: the carrier struct has no implied cell, so a negative
    /// end clamps to the empty window at zero and the inclusive flag folds away
    /// when that window holds nothing. The stored walk reads direction from
    /// `start <= end`, so the construction is where the origin survives.
    ///
    /// # Errors
    /// Rejects a missing analyzed type, bounds or a step outside the integer carrier,
    /// and recursive operand failures.
    pub(crate) fn intervallum_value(
        &mut self,
        start: &HirExpression,
        end: &HirExpression,
        step: Option<&HirExpression>,
        kind: HirRangeKind,
        implied_start: bool,
        expr_ty: Option<TypeId>,
    ) -> Result<Operand, CodegenError> {
        self.need_class(Ty::Range);
        let start = self.integer_part(start)?;
        let end = self.integer_part(end)?;
        let step = match step {
            Some(step) => self.integer_part(step)?,
            None => {
                let text = c_int64(self.type_step(expr_ty).unwrap_or(1));
                Operand::new(text, Value::Int)
            }
        };
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        let mut parts = [start, end, step];
        let effect = parts.iter().any(|part| part.effect);
        let prelude = self.sequence(&mut parts)?;
        // After sequencing, every part reads a constant or a held cell, so the
        // implied clamps may repeat the end's read form without evaluating it
        // twice.
        let (end_text, flag_text) = if implied_start {
            let end_read = &parts[1].text;
            let clamped = format!("(({}) < 0 ? (int64_t)0 : ({}))", end_read, end_read);
            let flag = if inclusive {
                format!("(({}) >= 0)", end_read)
            } else {
                "false".to_owned()
            };
            (clamped, flag)
        } else {
            (
                parts[1].text.clone(),
                if inclusive { "true" } else { "false" }.to_owned(),
            )
        };
        Ok(Operand::new(
            wrap(
                &prelude,
                &format!(
                    "(faber_range){{ {}, {}, {}, {} }}",
                    parts[0].text, end_text, parts[2].text, flag_text
                ),
            ),
            Value::Range,
        )
        .with_effect(effect))
    }

    /// Lower one range bound or stride to its signed 64-bit read form.
    ///
    /// Exact and unbounded intermediates go through the shared fit path; anything
    /// that is not a plain integer afterwards refuses rather than wrapping.
    ///
    /// # Errors
    /// Propagates operand and fit failures; rejects a non-integer read form.
    fn integer_part(&mut self, expr: &HirExpression) -> Result<Operand, CodegenError> {
        let value = self.expr(expr)?;
        let value = self.fit(value)?;
        if value.value != Value::Int {
            return Err(unsupported("range bound that is not an integer"));
        }
        Ok(value)
    }

    /// Read the analyzed range type's compile-time step as an integer.
    ///
    /// Symbolic steps have no constant here, so they return `None` and the caller
    /// spells the default; a written step expression always supplies its own value.
    fn type_step(&self, expr_ty: Option<TypeId>) -> Option<i64> {
        let ty = classify(self.type_view(), expr_ty?).ok()?;
        let Ty::Range = ty else {
            return None;
        };
        let radix_types::Type::Range(_, step) = self.types.get(expr_ty?) else {
            return None;
        };
        match self.types.get_index(*step) {
            IndexExpr::Literal(step) => Some(i64::try_from(*step).ok()?),
            _ => None,
        }
    }

    /// Emit a method call on a stored range value.
    ///
    /// Supported calls are `longitudo`, `continet`, `inter`, `union`, and the
    /// `coercere` value clamp, each spelled as one runtime helper over the carrier.
    /// Algebra returns `range ∪ none`; membership and counting return booleans and
    /// integers. The receiver and its single argument are sequenced when either can
    /// reorder observable effects.
    ///
    /// # Errors
    /// Rejects an unknown range method, a receiver or argument outside the stored
    /// carrier, and recursive operand failures.
    pub(crate) fn interval_method(
        &mut self,
        receiver_ty: TypeId,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, &name, args.len())
        else {
            return Err(not_yet("method call"));
        };
        let Some(op) = radix_intrinsics::mir_collection_op(entry) else {
            return Err(not_yet("range method outside the stored-carrier subset"));
        };
        let range = self.expr(receiver)?;
        let Value::Range = range.value else {
            return Err(unsupported("method call on a value that is not a range"));
        };
        match op {
            MirCollectionOp::IntervalLength => {
                self.need_class(Ty::Range);
                Ok(
                    Operand::new(format!("faber_range_length({})", range.text), Value::Int)
                        .with_effect(range.effect),
                )
            }
            MirCollectionOp::IntervalContains => {
                let Some(item) = args.first() else {
                    return Err(unsupported("range membership without an argument"));
                };
                let item = self.integer_part(&item.expr)?;
                let mut parts = [range, item];
                let prelude = self.sequence(&mut parts)?;
                self.support.need_bool();
                Ok(Operand::new(
                    wrap(
                        &prelude,
                        &format!("faber_range_contains({}, {})", parts[0].text, parts[1].text),
                    ),
                    Value::Truth,
                )
                .with_effect(parts[0].effect || parts[1].effect))
            }
            MirCollectionOp::IntervalClamp => {
                let Some(item) = args.first() else {
                    return Err(unsupported("range clamp without an argument"));
                };
                let item_is_range = item
                    .expr
                    .ty
                    .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Range)));
                if item_is_range {
                    let other = self.expr(&item.expr)?;
                    let Value::Range = other.value else {
                        return Err(unsupported("range clamp with a non-range argument"));
                    };
                    let mut parts = [range, other];
                    let prelude = self.sequence(&mut parts)?;
                    self.need_class(Ty::Range);
                    return Ok(Operand::new(
                        wrap(
                            &prelude,
                            &format!(
                                "faber_range_clamp_range({}, {})",
                                parts[0].text, parts[1].text
                            ),
                        ),
                        Value::Range,
                    )
                    .with_effect(parts[0].effect || parts[1].effect));
                }
                let item = self.integer_part(&item.expr)?;
                let mut parts = [range, item];
                let prelude = self.sequence(&mut parts)?;
                Ok(Operand::new(
                    wrap(
                        &prelude,
                        &format!("faber_range_clamp({}, {})", parts[0].text, parts[1].text),
                    ),
                    Value::Int,
                )
                .with_effect(parts[0].effect || parts[1].effect))
            }
            MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion => {
                let helper = match op {
                    MirCollectionOp::IntervalIntersect => "faber_range_inter",
                    _ => "faber_range_union",
                };
                let Some(other) = args.first() else {
                    return Err(unsupported("range algebra without an argument"));
                };
                let other = self.expr(&other.expr)?;
                let Value::Range = other.value else {
                    return Err(unsupported("range algebra with a non-range argument"));
                };
                let mut parts = [range, other];
                let prelude = self.sequence(&mut parts)?;
                self.need_class(Ty::Opt(Inner::Range));
                Ok(Operand::new(
                    wrap(
                        &prelude,
                        &format!("{}({}, {})", helper, parts[0].text, parts[1].text),
                    ),
                    Value::Opt(Inner::Range),
                )
                .with_effect(parts[0].effect || parts[1].effect))
            }
            MirCollectionOp::IsSubset
            | MirCollectionOp::IsSuperset
            | MirCollectionOp::IsStrictSubset
            | MirCollectionOp::IsStrictSuperset => {
                let helper = match op {
                    MirCollectionOp::IsSubset => "faber_range_subseteq",
                    MirCollectionOp::IsStrictSubset => "faber_range_subset",
                    MirCollectionOp::IsSuperset => "faber_range_supseteq",
                    MirCollectionOp::IsStrictSuperset => "faber_range_supset",
                    _ => return Err(unsupported("range inclusion with unexpected operation")),
                };
                let Some(other) = args.first() else {
                    return Err(unsupported("range inclusion without an argument"));
                };
                let other = self.expr(&other.expr)?;
                let Value::Range = other.value else {
                    return Err(unsupported("range inclusion with a non-range argument"));
                };
                let mut parts = [range, other];
                let prelude = self.sequence(&mut parts)?;
                self.support.need_bool();
                self.need_class(Ty::Range);
                Ok(Operand::new(
                    wrap(
                        &prelude,
                        &format!("{}({}, {})", helper, parts[0].text, parts[1].text),
                    ),
                    Value::Truth,
                )
                .with_effect(parts[0].effect || parts[1].effect))
            }
            _ => Err(not_yet("range method outside the stored-carrier subset")),
        }
    }

    /// Materialize a stored range into a growable integer list.
    ///
    /// The walk is the loop walk: `faber_range_advance_i64` from the held start,
    /// direction-aware, honoring the stored far-bound tag, and stopping when the
    /// runner's iterator would. A nonpositive stored stride aborts with the range
    /// loop's failure instead of walking without progress.
    ///
    /// # Errors
    /// Rejects a source outside the stored carrier and a target element that is not
    /// the plain integer family; operand and list-spelling errors propagate.
    pub(crate) fn range_materialize_list(
        &mut self,
        source: &HirExpression,
        elem: Elem,
    ) -> Result<Operand, CodegenError> {
        if elem != Elem::Int {
            return Err(not_yet("range materialization into this list family"));
        }
        let mut range = self.expr(source)?;
        let Value::Range = range.value else {
            return Err(unsupported("materialization source that is not a range"));
        };
        let declaration = self.bind(&mut range)?;
        let r = &range.text;
        self.support.need(Helper::RangeAdvanceI64);
        self.support.need(Helper::Trap);
        self.support.need(Helper::List(Elem::Int, ListOp::New));
        self.support.need(Helper::List(Elem::Int, ListOp::Push));
        self.need_class(Ty::List(Elem::Int));
        let suffix = self.elem_suffix(Elem::Int)?;
        let step_check = format!(
            "if (!({r}.step > 0)) {{ {abort}; }} ",
            abort = crate::trap::c_abort_lit(
                "range step must be positive",
                radix_runtime_contract::trap::TrapKind::ProgramLogic
            )
        );
        let prelude = format!(
            "{declaration}const bool up = {r}.start <= {r}.end; \
             bool done = up ? ({r}.inclusive ? {r}.start > {r}.end : {r}.start >= {r}.end) \
             : ({r}.inclusive ? {r}.start < {r}.end : {r}.start <= {r}.end); \
             {step_check}\
             faber_list_{suffix} *list = faber_list_{suffix}_new(faber_a, 0); "
        );
        let body = format!(
            "for (int64_t at = {r}.start; !done;) {{ \
             faber_list_{suffix}_push(faber_a, list, at); \
             int64_t next = faber_range_advance_i64(at, {r}.end, {r}.step, up, {r}.inclusive, &done); \
             if (next == at) {{ done = true; }} \
             at = next; }} \
             list"
        );
        Ok(Operand::new(wrap(&prelude, &body), Value::List(Elem::Int)).with_effect(range.effect))
    }

    /// Materialize a stored range into a 1-d integer tensor.
    ///
    /// The members walk as in `range_materialize_list`, and the tensor header takes
    /// the target's literal shape; the analysis owns the shape/member-count match.
    ///
    /// # Errors
    /// Rejects a target element outside the plain integer cell; list materialization
    /// and tensor-header failures propagate.
    pub(crate) fn range_materialize_tensor(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        elem: crate::ty::TensorElem,
    ) -> Result<Operand, CodegenError> {
        if elem != crate::ty::TensorElem::Int {
            return Err(not_yet("range materialization into this tensor family"));
        }
        let list = self.range_materialize_list(source, Elem::Int)?;
        self.tensor_from_list_operand(list, target, elem, None)
    }
}
