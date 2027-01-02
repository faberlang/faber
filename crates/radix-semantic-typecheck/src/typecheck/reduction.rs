//! Reduction expression typing, term-body restrictions, and tensor axis-call normalization.
//!
//! `expr.rs` dispatches lowered `Reduction` nodes here and probes axis-marked sum, mean, and
//! softmax calls before ordinary method checking. Source admission, grouping rank, identities,
//! optional selection results, and term types live here. Scans share the structural body-law
//! walk but own their shape and finite grouping-domain rules in `scan.rs`. General arithmetic,
//! call compatibility remain in their respective checks.
//!
//! Inputs are resolved HIR plus the same analysis's type arena, interner, resolver, function
//! roles, constant values, and lexical/range state. Lowering supplies a body and element binder
//! together, or neither. Coordinate and lane bindings use `i32` in a kernel and `numerus` on
//! the host; a grouped reduction needs an expected tensor bucket shape with known rank, while
//! extents may be runtime values. Axis sum/mean probes also need synthetic coordinate spellings
//! interned by `numeric_twin.rs`.
//!
//! Checking annotates child HIR, interns result types, seeds and releases scoped coordinate
//! ranges, and records coordinate extents in tensor edge policies. Axis expansion allocates
//! synthetic HIR/definition IDs, records provisional bucket types in `axis_reduction_results`,
//! and appends `axis_sugar` witnesses for later presentation re-emission. The receiver cache
//! prevents a probe's child check from being repeated by ordinary expression dispatch.
//!
//! Failures append structured diagnostics and recover with an error or provisional result
//! type; a non-error type alone does not prove admission. Temporary scopes and term return
//! state are restored, but diagnostics, HIR rewrites, and arena/side-table additions are not
//! rolled back. No files are read and no processes are launched. Later semantic passes,
//! including `thread_independence`, establish additional legality facts before analyzed HIR
//! can reach source emission or HIR-to-MIR lowering.

use super::expr::{ApudArity, apud_arity};
use super::store::StoreSite;
use super::tensor_index::PartialBind;
#[allow(clippy::wildcard_imports)]
use super::*;
use crate::passes::device_helpers::is_device_value_type;
use crate::passes::kernel_legality::{is_allowed_device_method, struct_def_from_type};
use radix_hir::{HirAxisMethod, HirAxisSugar, HirCallArg, HirReductionOp, HirStoreKind};
use radix_lexer::Span;

/// Synthetic coordinate spellings shared by axis expansion and the interning pre-pass.
///
/// A rank-N expansion uses the first N names in source-axis order. `numeric_twin.rs` must
/// intern the whole list before checking because the checker only borrows the interner;
/// missing any entry makes the expansion probe return `NotApplicable`. These spellings are
/// not user binding identities: each expansion allocates fresh definition IDs.
pub const AXIS_REDUCTION_COORDINATES: [&str; MAX_AXIS_REDUCTION_RANK] = [
    "__axis0", "__axis1", "__axis2", "__axis3", "__axis4", "__axis5", "__axis6", "__axis7",
];

/// Highest source rank the axis sugar expands: the length of
/// `AXIS_REDUCTION_COORDINATES`, which provides one binder name per axis.
const MAX_AXIS_REDUCTION_RANK: usize = 8;

/// Dispatch outcome of an axis-marked sum or mean probe.
///
/// The expression checker proceeds with the current node unless the probe returns `Refused`.
/// Even a non-expanding outcome can leave child annotations, diagnostics, or a receiver cache.
pub(super) enum AxisReduction {
    /// No expansion matched; retain ordinary checking of the call as written.
    /// The receiver may already have been checked and cached.
    NotApplicable,
    /// A recognized form failed an axis, rank, element, or extent check and appended an error.
    /// The caller returns its error type rather than checking the original call again.
    Refused,
    /// The node now contains a grouped sum, or a mean built around one.
    /// The replacement still needs ordinary expression checking; its bucket and authored-form
    /// witnesses have been recorded in checker side tables.
    Expanded,
}

/// Validated axis selection for one axis-marked reduction probe.
///
/// Every field is derived only after every axis and mean refusal has passed, so the caller never
/// holds a partly validated axis list. `axes` keeps argument order for extent multiplication and
/// presentation; `kept` is derived from it in source-axis order by the caller.
struct AxisPlan {
    /// Distinct in-range axes in argument order.
    axes: Vec<usize>,
    /// The same axes as `u32` for the presentation witnesses.
    axes_u32: Vec<u32>,
    /// Literal product of the removed extents for a static `mean`.
    divisor: Option<u64>,
    /// Whether a `mean` divides by a counted grouped element count instead.
    dynamic_mean: bool,
    /// Float element an integer `mean` converts to after the exact integer sum.
    mean_float_element: Option<TypeId>,
}

impl TypeChecker<'_> {
    /// Validate the axis arguments of one axis-marked reduction and derive its plan.
    ///
    /// `dims` are the source tensor's dimensions, so axes are numbered in the source shape, not
    /// the progressively reduced one. Every refusal appends its diagnostic and returns `None`;
    /// the caller then refuses without rewriting the receiver. Nothing here mutates the checker
    /// except diagnostics.
    fn validate_axis_reduction(
        &mut self,
        op: HirReductionOp,
        mean: bool,
        element: TypeId,
        dims: &[IndexId],
        args: &[HirCallArg],
        span: Span,
    ) -> Option<AxisPlan> {
        let rank = dims.len();
        // Axes are numbered in the source tensor, not the progressively reduced shape.
        // Retain argument order for extent multiplication and presentation; the kept-coordinate
        // list below is independently built in source-axis order.
        let mut axes: Vec<usize> = Vec::with_capacity(args.len());
        for arg in args.iter() {
            // A named compile-time integer binding (an immutable `const int`
            // local or a module constant) is a constant axis; a run-time
            // variable has no recorded value and stays refused.
            let Some(position) = super::integer_range::const_int_value_resolved(
                &arg.expr,
                &self.const_values.const_int_values,
            ) else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionNotConstant,
                    arg.span,
                );
                return None;
            };
            if !(0..rank as i128).contains(&position) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
                    arg.span,
                );
                return None;
            }
            let Ok(index) = usize::try_from(position) else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
                    arg.span,
                );
                return None;
            };
            if axes.contains(&index) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionRepeated,
                    arg.span,
                );
                return None;
            }
            axes.push(index);
        }
        // Removing every axis would leave a rank-zero result; the closed
        // family covers rank 2 to 8, not the scalar collapse.
        if axes.len() >= rank {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionRankUnsupported,
                span,
            );
            return None;
        }
        if matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) && axes.len() != 1 {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionRankUnsupported,
                span,
            );
            return None;
        }
        let Some(axes_u32) = axes
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .ok()
        else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionRankUnsupported,
                span,
            );
            return None;
        };
        let mut divisor = None;
        let mut dynamic_mean = false;
        // An integer-element `mean` converts after the exact integer sum; a
        // float element keeps its own type.
        let mut mean_float_element = None;
        if mean {
            if self.is_integer(element) {
                mean_float_element = Some(self.types.primitive(Primitive::Float));
            } else if !self.is_float(element) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionMeanRequiresFloat,
                    span,
                );
                return None;
            }
            if axes
                .iter()
                .all(|&axis| matches!(self.types.get_index(dims[axis]), IndexExpr::Literal(_)))
            {
                let product = axes.iter().try_fold(1_u64, |product, &axis| {
                    let IndexExpr::Literal(count) = self.types.get_index(dims[axis]) else {
                        return None;
                    };
                    product.checked_mul(*count)
                });
                let Some(product) = product else {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::AxisReductionExtentUnknown,
                        span,
                    );
                    return None;
                };
                divisor = Some(product);
            } else {
                // Runtime dimensions need not be materialized as scalar HIR values. A
                // grouped count over the same coordinates supplies each bucket's exact
                // element count, including when the receiver's shape comes from a caller.
                dynamic_mean = true;
            }
        }
        Some(AxisPlan {
            axes,
            axes_u32,
            divisor,
            dynamic_mean,
            mean_float_element,
        })
    }

    /// Normalize axis-marked tensor sum/mean calls before ordinary expression checking.
    ///
    /// Recognizes a method call with no type arguments or conversion and a nonempty list of
    /// unnamed, non-spread `Axis` arguments. Locale canonicalization selects `summa` or `media`.
    /// Only tensors with tuple-shaped rank two through eight qualify; each constant axis must
    /// be distinct and in the source rank, and at least one axis must remain. Missing interner
    /// or synthetic coordinate names, a different call, or a non-tensor returns `NotApplicable`.
    ///
    /// The grouped sum keys are the kept coordinates in source order, independent of axis
    /// argument order. Mean divides by the checked literal product of removed extents; integer
    /// sums convert to a `fractus` tensor before division, while floating elements keep their
    /// family. A kept single axis uses its dimension directly rather than a one-element tuple.
    ///
    /// Consumes the receiver into synthesized HIR, preserving the outer node ID and span.
    /// Records the provisional result's bucket shape for `check_reduction_expr` and one authored
    /// axis/method witness per argument for presentation. The receiver, if checked, is cached in
    /// `twin_probed_receiver` even when the call falls through to ordinary checking.
    ///
    /// # Diagnostics
    ///
    /// Recognized invalid ranks, nonconstant/out-of-range/repeated axes, unsupported mean element
    /// types, and unknown or overflowing mean extent products append errors and return `Refused`.
    /// Child checking can also diagnose. No changes to child typing or arenas are rolled back;
    /// `Expanded` describes a rewrite, not successful typing of the replacement.
    pub(super) fn desugar_axis_reduction(&mut self, expr: &mut HirExpression) -> AxisReduction {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) =
            &mut expr.kind
        else {
            return AxisReduction::NotApplicable;
        };
        if !type_args.is_empty()
            || conversion.is_some()
            || args.is_empty()
            || args.iter().any(|arg| {
                arg.marker != Some(radix_hir::HirArgMarker::Axis)
                    || arg.spread
                    || arg.name.is_some()
            })
        {
            return AxisReduction::NotApplicable;
        }
        let Some(interner) = self.interner else {
            return AxisReduction::NotApplicable;
        };
        let surface = interner.resolve(*name).to_owned();
        let canonical = self
            .config
            .locale_pack
            .and_then(|pack| {
                pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Tensor, &surface)
                    .or_else(|| {
                        pack.intrinsic_canonical(
                            radix_intrinsics::IntrinsicReceiver::List,
                            &surface,
                        )
                    })
            })
            .map_or(surface, str::to_owned);
        let (op, mean, axis_method) =
            match radix_intrinsics::IntrinsicId::from_canonical_key(canonical.as_str()) {
                Some(radix_intrinsics::IntrinsicId::Sum) => {
                    (HirReductionOp::Sum, false, HirAxisMethod::Sum)
                }
                Some(radix_intrinsics::IntrinsicId::Mean) => {
                    (HirReductionOp::Sum, true, HirAxisMethod::Mean)
                }
                Some(radix_intrinsics::IntrinsicId::Max) => {
                    (HirReductionOp::Max, false, HirAxisMethod::Max)
                }
                Some(radix_intrinsics::IntrinsicId::Min) => {
                    (HirReductionOp::Min, false, HirAxisMethod::Min)
                }
                Some(radix_intrinsics::IntrinsicId::Argmax) => {
                    (HirReductionOp::ArgMax, false, HirAxisMethod::ArgMax)
                }
                Some(radix_intrinsics::IntrinsicId::Argmin) => {
                    (HirReductionOp::ArgMin, false, HirAxisMethod::ArgMin)
                }
                _ => return AxisReduction::NotApplicable,
            };
        let Some(coordinate_names) = AXIS_REDUCTION_COORDINATES
            .iter()
            .map(|name| interner.lookup(name))
            .collect::<Option<Vec<_>>>()
        else {
            return AxisReduction::NotApplicable;
        };
        let span = expr.span;
        let receiver_ty = self.check_expr(receiver);
        // The receiver is checked exactly once, whether the probe declines or
        // the call is rewritten (see `twin_probed_receiver`).
        self.expr_handoff.twin_probed_receiver = Some((receiver.id, receiver_ty));
        let resolved = self.resolve_inferred_type(receiver_ty);
        let dispatch = self.types.peel_access_marker(resolved).1;
        let (element, shape) = match self.types.get(dispatch) {
            Type::Tensor(element, shape) => (*element, *shape),
            _ => return AxisReduction::NotApplicable,
        };
        let element = self.resolve_inferred_type(element);
        let dims = match self.types.get_index(shape) {
            IndexExpr::Tuple(dims) if (2..=MAX_AXIS_REDUCTION_RANK).contains(&dims.len()) => {
                dims.clone()
            }
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionRankUnsupported,
                    span,
                );
                return AxisReduction::Refused;
            }
        };
        let rank = dims.len();
        let Ok(rank_u32) = u32::try_from(rank) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionRankUnsupported,
                span,
            );
            return AxisReduction::Refused;
        };
        let Some(plan) = self.validate_axis_reduction(op, mean, element, &dims, args, span) else {
            return AxisReduction::Refused;
        };
        let AxisPlan {
            axes,
            axes_u32,
            divisor,
            dynamic_mean,
            mean_float_element,
        } = plan;
        let kept: Vec<usize> = (0..rank).filter(|index| !axes.contains(index)).collect();
        // A rank-one result keeps its ordered tuple spelling. A bare dimension is
        // also a whole-shape size parameter (`size Shape` in `tensor<T, Shape>`),
        // so dropping the tuple would make `tensor<f32, [C]>` and `tensor<f32, C>`
        // unrelated: a copy into a declared `[C]` destination would then fail the
        // strict shape unifier.
        let kept_dims = kept.iter().map(|&index| dims[index]).collect();
        let result_shape = self.types.intern_index(IndexExpr::Tuple(kept_dims));
        let result_element = mean_float_element.unwrap_or(element);
        let result_element = if matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) {
            let coordinate = if self.body.posture.is_nucleum_entry() {
                self.width_type(radix_types::NumericWidth::I32)
            } else {
                self.number_type()
            };
            self.types.option(coordinate)
        } else {
            result_element
        };
        let result = self.types.tensor_with_shape(result_element, result_shape);
        let coordinate_ids: Vec<DefId> = (0..rank_u32)
            .map(|offset| DefId(self.ids.next_synthetic_def + offset))
            .collect();
        self.ids.next_synthetic_def += rank_u32;
        let group = axis_group_expression(self, &kept, &coordinate_ids, span);
        let kind = std::mem::replace(&mut expr.kind, HirExpressionKind::Empty);
        let HirExpressionKind::MethodCall(receiver, ..) = kind else {
            return AxisReduction::NotApplicable;
        };
        let identity = match op {
            HirReductionOp::Max | HirReductionOp::Min => {
                let Some(identity) = axis_extremum_identity(self, element, op, span) else {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ReductionTermTypeNotScalar,
                        span,
                    );
                    return AxisReduction::Refused;
                };
                Some(Box::new(identity))
            }
            _ => None,
        };
        let (reduction_source, count_source, source_local) = if dynamic_mean {
            let local_id = DefId(self.ids.next_synthetic_def);
            self.ids.next_synthetic_def += 1;
            let main_source = self.synthesized(HirExpressionKind::Path(local_id), span);
            let count_source = self.synthesized(HirExpressionKind::Path(local_id), span);
            (
                main_source,
                Some(count_source),
                Some(radix_hir::HirLocal {
                    def_id: local_id,
                    name: coordinate_names[0],
                    ty: None,
                    init: Some(*receiver),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
            )
        } else {
            (*receiver, None, None)
        };
        let reduction = HirExpressionKind::Reduction {
            op,
            source: Box::new(reduction_source),
            lockstep: Vec::new(),
            coordinates: coordinate_ids
                .iter()
                .zip(&coordinate_names)
                .map(|(id, name)| (*id, *name))
                .collect(),
            walk_coordinates: Vec::new(),
            group: Some(Box::new(group)),
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        };
        // Record the authored axis and method against the expanded node id
        // (the `Reduction` for `sum`, the outer `Div` for `mean`) so
        // presentation emission prints `t.summa(axis n)` again. A rest-form
        // call records one entry per removed axis, in source order.
        for axis in axes_u32 {
            self.presentation.axis_sugar.push(HirAxisSugar {
                id: expr.id,
                axis,
                method: axis_method,
            });
        }
        expr.kind = if dynamic_mean {
            let integer_mean = self.is_integer(element);
            let division_element = if integer_mean {
                self.types.primitive(Primitive::Float)
            } else {
                element
            };
            let mut sum_reduction = reduction;
            if integer_mean {
                let binding_id = DefId(self.ids.next_synthetic_def);
                self.ids.next_synthetic_def += 1;
                let value = self.synthesized(HirExpressionKind::Path(binding_id), span);
                let converted = self.synthesized(
                    HirExpressionKind::Conversion {
                        source: Box::new(value),
                        target: radix_hir::HirConversionTarget::Type(division_element),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    span,
                );
                let body = radix_hir::HirBlock::simple(
                    vec![radix_hir::HirStatement {
                        id: self.fresh_hir_id(),
                        kind: radix_hir::HirStatementKind::Return(Some(converted)),
                        span,
                    }],
                    None,
                    span,
                );
                if let HirExpressionKind::Reduction {
                    binding,
                    body: term_body,
                    ..
                } = &mut sum_reduction
                {
                    *binding = Some((binding_id, coordinate_names[0]));
                    *term_body = Some(body);
                }
            }
            let sum = self.synthesized(sum_reduction, span);
            self.axis_reduction_results.insert(sum.id, result);
            self.axis_reduction_ranks.insert(sum.id, kept.len());
            let numerator = sum;
            // Sum one integer per source element in each grouped bucket rather than
            // materializing an axis extent: this works for formal tensor parameters whose
            // runtime dimensions have no scalar source-level binding.
            let Some(count_source) = count_source else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionExtentUnknown,
                    span,
                );
                return AxisReduction::Refused;
            };
            let count_group = axis_group_expression(self, &kept, &coordinate_ids, span);
            let binding_id = DefId(self.ids.next_synthetic_def);
            self.ids.next_synthetic_def += 1;
            let one_literal = self.synthesized(
                HirExpressionKind::Literal(radix_hir::HirLiteral::Float(1.0)),
                span,
            );
            let one = if division_element == self.types.primitive(Primitive::Float) {
                one_literal
            } else {
                self.synthesized(
                    HirExpressionKind::Conversion {
                        source: Box::new(one_literal),
                        target: radix_hir::HirConversionTarget::Type(division_element),
                        params: Vec::new(),
                        recovery: None,
                        route: None,
                        implicit: None,
                    },
                    span,
                )
            };
            let body = radix_hir::HirBlock::simple(
                vec![radix_hir::HirStatement {
                    id: self.fresh_hir_id(),
                    kind: radix_hir::HirStatementKind::Return(Some(one)),
                    span,
                }],
                None,
                span,
            );
            let count_reduction = self.synthesized(
                HirExpressionKind::Reduction {
                    op: HirReductionOp::Sum,
                    source: Box::new(count_source),
                    lockstep: Vec::new(),
                    coordinates: coordinate_ids
                        .iter()
                        .zip(&coordinate_names)
                        .map(|(id, name)| (*id, *name))
                        .collect(),
                    walk_coordinates: Vec::new(),
                    group: Some(Box::new(count_group)),
                    filum: None,
                    binding: Some((binding_id, coordinate_names[0])),
                    filter: None,
                    body: Some(body),
                    identity: None,
                    mutable: false,
                    prelude: Vec::new(),
                    raw_binding: None,
                },
                span,
            );
            let count_result = self.types.tensor_with_shape(division_element, result_shape);
            self.axis_reduction_results
                .insert(count_reduction.id, count_result);
            self.axis_reduction_ranks
                .insert(count_reduction.id, kept.len());
            let quotient = self.synthesized(
                HirExpressionKind::Binary(
                    radix_hir::HirBinOp::HadamardDiv,
                    Box::new(numerator),
                    Box::new(count_reduction),
                ),
                span,
            );
            let Some(local) = source_local else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::AxisReductionExtentUnknown,
                    span,
                );
                return AxisReduction::Refused;
            };
            let local_statement = radix_hir::HirStatement {
                id: self.fresh_hir_id(),
                kind: radix_hir::HirStatementKind::Local(local),
                span,
            };
            if result_element == division_element {
                HirExpressionKind::Block(radix_hir::HirBlock::simple(
                    vec![local_statement],
                    Some(Box::new(quotient)),
                    span,
                ))
            } else {
                let result_value = self.synthesized(
                    HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                        operator_span: span,
                        source: Box::new(quotient),
                        target_element: result_element,
                        params: Vec::new(),
                        recovery: None,
                        span,
                    }),
                    span,
                );
                HirExpressionKind::Block(radix_hir::HirBlock::simple(
                    vec![local_statement],
                    Some(Box::new(result_value)),
                    span,
                ))
            }
        } else {
            match divisor {
                None => {
                    self.axis_reduction_results.insert(expr.id, result);
                    self.axis_reduction_ranks.insert(expr.id, kept.len());
                    reduction
                }
                Some(count) => {
                    let sum = self.synthesized(reduction, span);
                    self.axis_reduction_results.insert(sum.id, result);
                    self.axis_reduction_ranks.insert(sum.id, kept.len());
                    // The summed integer tensor becomes `fractus` through the
                    // shape-preserving element conversion before division.
                    let numerator = match mean_float_element {
                        None => sum,
                        Some(float_element) => self.synthesized(
                            HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                                operator_span: span,
                                source: Box::new(sum),
                                target_element: float_element,
                                params: Vec::new(),
                                recovery: None,
                                span,
                            }),
                            span,
                        ),
                    };
                    let count = self.synthesized(
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Float(
                            radix_types::Magnus::from_u64(count).to_f64(),
                        )),
                        span,
                    );
                    HirExpressionKind::Binary(
                        radix_hir::HirBinOp::Div,
                        Box::new(numerator),
                        Box::new(count),
                    )
                }
            }
        };
        AxisReduction::Expanded
    }
}

/// Build the grouped keys for a tensor axis reduction, with fresh expression identities.
fn axis_group_expression(
    checker: &mut TypeChecker<'_>,
    kept: &[usize],
    coordinate_ids: &[DefId],
    span: Span,
) -> HirExpression {
    let key_paths: Vec<HirExpression> = kept
        .iter()
        .map(|&index| checker.synthesized(HirExpressionKind::Path(coordinate_ids[index]), span))
        .collect();
    match <[HirExpression; 1]>::try_from(key_paths) {
        Ok([only]) => only,
        Err(key_paths) => checker.synthesized(
            HirExpressionKind::Array(
                key_paths
                    .into_iter()
                    .map(radix_hir::HirArrayElement::Expr)
                    .collect(),
            ),
            span,
        ),
    }
}

/// Seed a grouped tensor extremum with the neutral value for its element family.
///
/// Every bucket may be empty even when the source has a nonzero axis extent, so
/// grouped max/min require a real identity rather than relying on the first value.
fn axis_extremum_identity(
    checker: &mut TypeChecker<'_>,
    element: TypeId,
    op: HirReductionOp,
    span: Span,
) -> Option<HirExpression> {
    if checker.is_float(element) {
        let infinity = checker.synthesized(
            HirExpressionKind::Literal(radix_hir::HirLiteral::Infinity),
            span,
        );
        return Some(if op == HirReductionOp::Max {
            checker.synthesized(
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(infinity)),
                span,
            )
        } else {
            infinity
        });
    }
    let width = radix_types::numeric_width::numerus_integer_width(checker.types, element)?;
    let (minimum, maximum) = width.integer_range()?;
    let value = if op == HirReductionOp::Max {
        minimum
    } else {
        maximum
    };
    let magnitude = u64::try_from(value.unsigned_abs()).ok()?;
    let literal = checker.synthesized(
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(magnitude)),
        span,
    );
    Some(if value < 0 {
        checker.synthesized(
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(literal)),
            span,
        )
    } else {
        literal
    })
}

/// Dispatch outcome of probing a softmax call with one explicit axis argument.
///
/// A checked receiver may remain cached on every outcome; only `Cleared` removes arguments.
pub(super) enum SoftmaxAxis {
    /// Not a supported explicit-axis softmax shape; retain ordinary call checking.
    /// This does not assert that the receiver was left unchecked.
    NotApplicable,
    /// The explicit axis failed a constant, range, or last-axis check and appended an error.
    /// The caller returns the error type without continuing ordinary call checking.
    Refused,
    /// The validated axis argument was removed; check the remaining bare call normally.
    Cleared,
}

impl TypeChecker<'_> {
    /// Validate and erase an explicit last-axis argument from a tensor softmax call.
    ///
    /// Recognizes exactly one unnamed, non-spread `Axis` argument, no type arguments/conversion,
    /// and the locale-canonical method `activatio_softmax`. The receiver must be a tensor with
    /// a tuple-shaped rank one through eight; other forms return `NotApplicable` unchanged apart
    /// from possible receiver checking and caching. This probe does not replace the call node.
    ///
    /// # Diagnostics
    ///
    /// A nonconstant, out-of-range, or non-last axis appends a named error and returns `Refused`.
    /// On `Cleared`, the argument vector is empty and ordinary checking validates the bare call.
    /// The checked receiver's cached type prevents duplicate child checking. No authored-axis
    /// presentation witness is recorded here, and unrelated call contracts are not established.
    pub(super) fn desugar_softmax_axis(&mut self, expr: &mut HirExpression) -> SoftmaxAxis {
        let HirExpressionKind::MethodCall(receiver, name, type_args, args, conversion) =
            &mut expr.kind
        else {
            return SoftmaxAxis::NotApplicable;
        };
        if !type_args.is_empty()
            || conversion.is_some()
            || args.len() != 1
            || args[0].marker != Some(radix_hir::HirArgMarker::Axis)
            || args[0].spread
            || args[0].name.is_some()
        {
            return SoftmaxAxis::NotApplicable;
        }
        let Some(interner) = self.interner else {
            return SoftmaxAxis::NotApplicable;
        };
        let surface = interner.resolve(*name).to_owned();
        let canonical = self
            .config
            .locale_pack
            .and_then(|pack| {
                pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Tensor, &surface)
            })
            .map_or(surface, str::to_owned);
        if radix_intrinsics::IntrinsicId::from_canonical_key(&canonical)
            != Some(radix_intrinsics::IntrinsicId::Softmax)
        {
            return SoftmaxAxis::NotApplicable;
        }
        let receiver_ty = self.check_expr(receiver);
        // The receiver is checked exactly once, whether the probe declines or
        // the marker is consumed (see `twin_probed_receiver`).
        self.expr_handoff.twin_probed_receiver = Some((receiver.id, receiver_ty));
        let resolved = self.resolve_inferred_type(receiver_ty);
        let dispatch = self.types.peel_access_marker(resolved).1;
        let shape = match self.types.get(dispatch) {
            Type::Tensor(_, shape) => *shape,
            _ => return SoftmaxAxis::NotApplicable,
        };
        let dims = match self.types.get_index(shape) {
            IndexExpr::Tuple(dims) if (1..=MAX_AXIS_REDUCTION_RANK).contains(&dims.len()) => {
                dims.clone()
            }
            _ => return SoftmaxAxis::NotApplicable,
        };
        let rank = dims.len();
        let Some(axis) = super::integer_range::const_int_value_resolved(
            &args[0].expr,
            &self.const_values.const_int_values,
        ) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionNotConstant,
                args[0].span,
            );
            return SoftmaxAxis::Refused;
        };
        if !(0..rank as i128).contains(&axis) {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
                args[0].span,
            );
            return SoftmaxAxis::Refused;
        }
        if axis != (rank - 1) as i128 {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SoftmaxAxisNotLast,
                args[0].span,
            );
            return SoftmaxAxis::Refused;
        }
        args.clear();
        SoftmaxAxis::Cleared
    }
}

/// Identify the sole source axis omitted from a coordinate-keyed group.
///
/// A grouped arg-extremum has one scalar coordinate only when each other source axis is keyed
/// directly and exactly once. Data keys and groups omitting several source axes cannot establish
/// which coordinate the result names.
pub fn grouped_arg_reduced_axis(
    group: &HirExpression,
    coordinates: &[(DefId, Symbol)],
) -> Option<usize> {
    let keys = radix_hir::reduction_group_keys(group);
    if coordinates.len() < 2 || keys.len() + 1 != coordinates.len() {
        return None;
    }
    let mut keyed = vec![false; coordinates.len()];
    for key in keys {
        let HirExpressionKind::Path(id) = &key.kind else {
            return None;
        };
        let axis = coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == id)?;
        if std::mem::replace(&mut keyed[axis], true) {
            return None;
        }
    }
    keyed.iter().position(|present| !present)
}

/// Type a reduction, returning an arena-local result or recovery type.
///
/// The source must resolve through access markers to a tensor or matrix. Coordinates use
/// source-axis order, and `apud_arity` checks their count when present. Lowering must supply
/// `binding` and `body` jointly; without the pair, the source element is the term. A supplied
/// body is checked with isolated return inference and then the shared structural body laws.
/// Coordinate interval facts are released and the local scope is popped before result typing.
///
/// `group: None` selects a scalar reduction. A present group needs coordinates and nonempty
/// plain-expression keys with integer types; these need not be compile-time constants.
/// `expected` is a contextual store type or an axis expansion's provisional type. Only its
/// tensor shape serves as the grouped bucket, and its rank must be known; extents may be runtime
/// values. Group-key count must match bucket rank. No expected type means no inferred bucket.
/// `filum: Some` binds a lane integer and requires both kernel placement and a body.
///
/// Boolean terms serve all/any/count/first; other operators need plain numeric scalars.
/// All/any return `bivalens`, count returns the coordinate integer, argmax/argmin return one
/// integer or a rank-sized coordinate tuple, and sum/product use `sum_result_type`.
/// First selects the source element, not its predicate term. Grouped results use the bucket
/// shape and the operator's computed element, not the expected bucket's element type.
///
/// `identity: Some` is checked outside the local scope against the result and is admitted
/// only for extrema. Without an identity, ungrouped first is always optional; ungrouped
/// extrema are optional when literal dimensions do not prove a nonempty source. A supplied
/// expectation on that path must be an option or union. Grouped positional operators are
/// refused, and grouped min/max need an explicit identity to initialize empty buckets.
///
/// # Diagnostics
///
/// Appends named admission and child errors. An invalid source returns the error type before
/// checking the remaining children; no bucket also returns it. Most other refusals continue
/// checking and return a provisional type, so callers must inspect diagnostics. HIR, inferred
/// types, coordinate-extent policies, and arena allocations are not rolled back on failure.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn check_reduction_expr(
    checker: &mut TypeChecker<'_>,
    expr_id: radix_hir::HirId,
    op: HirReductionOp,
    source: &mut HirExpression,
    lockstep: &mut [radix_hir::HirReductionLockstep],
    coordinates: &[(DefId, Symbol)],
    walk_coordinates: &mut Vec<(DefId, Symbol)>,
    group: Option<&mut Box<HirExpression>>,
    directive: Option<radix_hir::HirFilumDirective>,
    binding: Option<(DefId, Symbol)>,
    filter: Option<&mut HirExpression>,
    body: Option<&mut HirBlock>,
    identity: Option<&mut Box<HirExpression>>,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    expected: Option<TypeId>,
    expected_group_rank: Option<usize>,
    span: Span,
) -> TypeId {
    let thread = directive.is_some();
    if !lockstep.is_empty() && group.is_some() {
        checker.error_id(
            SemanticErrorKind::LoweringError,
            radix_diagnostics::DiagnosticId::ReductionLockstepUnsupported,
            span,
        );
        return checker.error_type;
    }
    let has_filter = filter.is_some();
    // Bare, selective-imported, and module-qualified space sources all denote their
    // domain here, exactly as in `for` iteration sources.
    let space_source = checker.space_method_source_type(source);
    let source_ty = if let Some(ty) = space_source {
        source.ty = Some(ty);
        ty
    } else if matches!(source.kind, HirExpressionKind::Range { .. }) {
        checker.check_expr_as_direct_walk_source(source)
    } else {
        checker.check_expr(source)
    };
    if matches!(source.kind, HirExpressionKind::Range { .. })
        && (checker.intervallum_bound_type(source_ty).is_some() || !lockstep.is_empty())
    {
        let bound = checker
            .intervallum_bound_type(source_ty)
            .unwrap_or_else(|| checker.number_type());
        let mut extra_bindings = Vec::with_capacity(lockstep.len());
        let mut extras_proven_nonempty = true;
        let mut first_shape = None;
        for extra in lockstep.iter_mut() {
            let ty = checker.check_expr_as_direct_walk_source(&mut extra.source);
            let element = if let Some(bound) = checker.intervallum_bound_type(ty) {
                extras_proven_nonempty &= range_proven_nonempty(&extra.source);
                checker.constant_range_loop_type(&extra.source, bound)
            } else {
                let ty = checker
                    .types
                    .peel_access_marker(checker.resolve_inferred_type(ty))
                    .1;
                match checker.types.get(ty) {
                    Type::Tensor(element, shape) | Type::Matrix(element, shape) => {
                        let (element, shape) = (*element, *shape);
                        // The joined range walk indexes tensor extras with a numerus ordinal.
                        let number = checker.number_type();
                        checker.types.array(number);
                        // Multidimensional mixed heads capture a flattened snapshot.
                        checker.types.array(element);
                        extras_proven_nonempty &=
                            super::lockstep::tensor_static_length(checker, shape)
                                .is_some_and(|length| length > 0);
                        if let Some(first) = first_shape {
                            if let Err(failure) =
                                super::lockstep_shape::prove_equal_shapes(checker, first, shape)
                            {
                                checker.error_id_with_args(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven,
                                    extra.source.span,
                                    &[("reason", failure.reason().to_owned())],
                                );
                            }
                        } else {
                            first_shape = Some(shape);
                        }
                        element
                    }
                    _ => {
                        extras_proven_nonempty = false;
                        checker.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable,
                            extra.source.span,
                        );
                        checker.number_type()
                    }
                }
            };
            extra_bindings.push((extra.binding, element, &extra.source));
        }
        if !extra_bindings.is_empty() {
            let sources: Vec<_> = std::iter::once(&*source)
                .chain(extra_bindings.iter().map(|(_, _, source)| *source))
                .collect();
            super::lockstep::check_range_lockstep_lengths(checker, &sources, span);
        }
        // A backend with a wide range product keeps the term and fold width
        // even when its ordinary exact carrier is machine-width.
        let preserve =
            op == HirReductionOp::Product && checker.config.target.preserves_range_product_width();
        let previous = checker.body.preserve_wide_integers;
        checker.body.preserve_wide_integers |= preserve;
        let result = check_range_reduction_expr(
            checker,
            op,
            source,
            bound,
            &extra_bindings,
            extras_proven_nonempty,
            coordinates,
            group,
            thread,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            expected,
            span,
        );
        checker.body.preserve_wide_integers = previous;
        return result;
    }
    let source_dispatch = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(source_ty))
        .1;
    let space_domain = match checker.types.get(source_dispatch) {
        Type::Space(def) => checker.types.space_domain(*def).cloned(),
        _ => None,
    };
    let mapping_space = match checker.types.get(source_dispatch) {
        Type::Space(def) if checker.types.space_mapping(*def).is_some() => Some(*def),
        _ => None,
    };
    let is_space = space_domain.is_some() || mapping_space.is_some();
    if is_space && !lockstep.is_empty() {
        for extra in lockstep.iter_mut() {
            checker.check_expr_as_direct_walk_source(&mut extra.source);
        }
        checker.error_id(
            SemanticErrorKind::LoweringError,
            radix_diagnostics::DiagnosticId::ReductionLockstepUnsupported,
            span,
        );
        return checker.error_type;
    }
    let owned_candidates: Vec<radix_hir::HirGroupKeyCandidate> = checker
        .presentation
        .group_key_candidates
        .iter()
        .copied()
        .filter(|c| c.expr == expr_id)
        .collect();
    let owned_labels: Vec<radix_hir::HirLabeledCoordinate> = {
        let mut labels: Vec<radix_hir::HirLabeledCoordinate> = checker
            .presentation
            .labeled_coordinates
            .iter()
            .copied()
            .filter(|w| w.expr == expr_id)
            .collect();
        labels.sort_by_key(|w| w.slot);
        labels
    };
    let is_field_source = matches!(checker.types.get(source_dispatch), Type::Field { .. });
    let is_named_array_source = !owned_candidates.is_empty()
        && matches!(
            checker.types.get(source_dispatch),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        );
    let (element, shape, dispatch) = if let Some(domain) = &space_domain {
        let element = checker
            .types
            .point(radix_types::SpaceRef::Named(domain.space_def_id));
        let shape = checker
            .types
            .intern_index(radix_types::IndexExpr::Tuple(domain.extents()));
        let dispatch = checker.types.intern(Type::Tensor(element, shape));
        (element, shape, dispatch)
    } else if let Some(space) = mapping_space {
        let element = checker.types.point(radix_types::SpaceRef::Named(space));
        checker
            .types
            .sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
        // This synthetic shape only supplies rank to the existing reduction checker;
        // traversal uses the exact mapping count and checks its host limit in MIR.
        let extent = checker
            .types
            .intern_index(radix_types::IndexExpr::Unspecified);
        let shape = checker
            .types
            .intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
        let dispatch = checker.types.intern(Type::Tensor(element, shape));
        (element, shape, dispatch)
    } else if let Type::Field {
        domain, element, ..
    } = checker.types.get(source_dispatch).clone()
        && (!owned_candidates.is_empty() || !owned_labels.is_empty())
    {
        let extent = checker
            .types
            .intern_index(radix_types::IndexExpr::Unspecified);
        let rank = match &domain {
            radix_types::SpaceRef::Named(def) => checker
                .types
                .space_domain(*def)
                .map_or(1, |spec| spec.axes.len().max(1)),
            _ => 1,
        };
        let shape = checker
            .types
            .intern_index(radix_types::IndexExpr::Tuple(vec![extent; rank]));
        let dispatch = checker.types.intern(Type::Tensor(element, shape));
        (element, shape, dispatch)
    } else if is_named_array_source {
        let element = match checker.types.get(source_dispatch) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => *elem,
            _ => checker.error_type,
        };
        let extent = checker
            .types
            .intern_index(radix_types::IndexExpr::Unspecified);
        let shape = checker
            .types
            .intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
        let dispatch = checker.types.intern(Type::Tensor(element, shape));
        (element, shape, dispatch)
    } else {
        match checker.types.get(source_dispatch) {
            Type::Tensor(element, shape) | Type::Matrix(element, shape) => {
                (*element, *shape, source_dispatch)
            }
            _ => {
                for extra in lockstep.iter_mut() {
                    checker.check_expr_as_direct_walk_source(&mut extra.source);
                }
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable,
                    span,
                );
                return checker.error_type;
            }
        }
    };
    let extra_bindings = super::reduction_lockstep::check_sources(checker, shape, lockstep);
    if lockstep
        .iter()
        .any(|extra| matches!(extra.source.kind, HirExpressionKind::Range { .. }))
    {
        checker.types.array(element);
        let sources: Vec<_> = std::iter::once(&*source)
            .chain(lockstep.iter().map(|extra| &extra.source))
            .collect();
        super::lockstep::check_range_lockstep_lengths(checker, &sources, span);
    }
    let element = checker.resolve_inferred_type(element);
    let dimensions = crate::i64s_from_literal_index(shape, checker.types);
    // Positional results need a rank even during recovery. If shape rank is unknown,
    // retain at least one coordinate; the separate arity check can still diagnose below.
    let rank = match super::expr::tensor_shape_rank(checker.types, shape) {
        Some(n) => {
            let Ok(rank) = usize::try_from(n) else {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable,
                    span,
                );
                return checker.error_type;
            };
            rank
        }
        None => coordinates.len().max(1),
    };
    if !lockstep.is_empty()
        && thread
        && (rank != 2 || directive != Some(radix_hir::HirFilumDirective::Lane))
    {
        checker.error_id(
            SemanticErrorKind::LoweringError,
            radix_diagnostics::DiagnosticId::ReductionLockstepUnsupported,
            span,
        );
        return checker.error_type;
    }
    if !lockstep.is_empty() && coordinates.is_empty() && walk_coordinates.is_empty() {
        let name = binding.map_or(Symbol(0), |(_, name)| name);
        for _ in 0..rank {
            walk_coordinates.push((DefId(checker.ids.next_synthetic_def), name));
            checker.ids.next_synthetic_def += 1;
        }
    }
    let mut suffix_bind = false;
    let arity = if (is_space || (is_field_source && !owned_candidates.is_empty()))
        && coordinates.is_empty()
    {
        ApudArity::Admitted
    } else if !lockstep.is_empty() && coordinates.is_empty() {
        ApudArity::Admitted
    } else if group.is_none()
        && directive == Some(radix_hir::HirFilumDirective::Lane)
        && checker.loop_facts.group_prefix_stack.last().is_some_and(
            |(group_source, rank, prefix)| {
                super::lockstep_independence::source_root(
                    source,
                    &checker.loop_facts.lockstep_path_aliases,
                    &checker.loop_facts.lockstep_alias_unknown,
                ) == Some(*group_source)
                    && usize::try_from(*rank).ok() == Some(coordinates.len() + *prefix)
            },
        )
    {
        // An ungrouped `thread lane` reduction nested in a strict-prefix
        // `thread group` body folds over the suffix `[G,R)` of the group's own
        // source storage; any other partial count, or a different tensor of the
        // same type, stays refused.
        suffix_bind = true;
        ApudArity::Admitted
    } else {
        apud_arity(
            checker.types,
            dispatch,
            !coordinates.is_empty(),
            coordinates.len(),
        )
    };
    match arity {
        ApudArity::Admitted => {}
        ApudArity::RequiresShaped => checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopApudRequiresShapedIterable,
            span,
        ),
        ApudArity::Mismatch { expected, actual } => checker.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", expected.to_string())
            .with_arg("actual", actual.to_string()),
        ),
    }
    if thread {
        if directive == Some(radix_hir::HirFilumDirective::Lane)
            && !checker.body.posture.is_nucleum_entry()
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionLaneRequiresKernelKernel,
                span,
            );
        }
        if body.is_none() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionLaneRequiresBody,
                span,
            );
        }
    }
    checker.push_scope();
    // Coordinates are `i32` inside a kernel (the device index width) and
    // `trapping<int, 0 ‥ E>` on the host over tensor/matrix axes with definite
    // extents (falling back to `numerus` otherwise); the list type is interned
    // here because lowering reads it from the read-only type table.
    let number = checker.number_type();
    let integer = if checker.body.posture.is_nucleum_entry() {
        checker.width_type(radix_types::NumericWidth::I32)
    } else {
        number
    };
    checker.types.array(integer);
    let coordinate_types = if checker.body.posture.is_nucleum_entry() {
        vec![integer; coordinates.len()]
    } else {
        super::tensor_index::host_coordinate_types(checker, dispatch, number, coordinates.len())
            .unwrap_or_else(|| vec![number; coordinates.len()])
    };
    for ((id, _), coord_ty) in coordinates.iter().zip(coordinate_types) {
        checker.types.array(coord_ty);
        checker.insert_binding(*id, coord_ty);
        checker.loop_facts.dimension_binders.insert(*id);
    }
    let partial = if suffix_bind {
        PartialBind::Suffix
    } else {
        PartialBind::Whole
    };
    checker.seed_coordinates_partial(dispatch, None, coordinates, partial);
    if checker.body.posture.is_nucleum_entry() {
        super::tensor_index::record_partial_coordinate_binder_extents(
            checker,
            dispatch,
            coordinates,
            partial,
        );
    }
    let expected_group = expected.and_then(|ty| {
        // Keys select buckets but cannot determine their extents. Only a tensor expectation
        // supplies that shape; its element is not used to override the operator's result.
        // A store into a `mut` tensor parameter expects the parameter's access-marked type.
        let ty = checker.resolve_inferred_type(ty);
        let (_, ty) = checker.types.peel_access_marker(ty);
        match checker.types.get(ty) {
            Type::Tensor(element, shape) => Some((*element, *shape)),
            _ => None,
        }
    });
    // Validate any labeled `at [axis: pos]` coordinates on this reduction and bind
    // their semantic axis locals in scope before checking `group`, `filter`, and `body`.
    let mut labeled_defs: Vec<DefId> = Vec::with_capacity(owned_labels.len());
    let mut label_names: Vec<(DefId, Symbol)> = Vec::with_capacity(owned_labels.len());
    if !owned_labels.is_empty() {
        if owned_labels.len() != coordinates.len() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::LabeledApudIncompleteOrMixed,
                source.span,
            );
            for w in &owned_labels {
                checker.insert_binding_with_scalar(w.label_local, checker.error_type, false, false);
                labeled_defs.push(w.label_local);
                label_names.push((w.label_local, w.label));
            }
        } else if !matches!(
            checker.types.get(source_dispatch),
            Type::Space(_)
                | Type::Field {
                    domain: radix_types::SpaceRef::Named(_),
                    ..
                }
        ) {
            if !matches!(checker.types.get(source_dispatch), Type::Error) {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::LabeledApudRequiresSpace,
                    source.span,
                );
            }
            for w in &owned_labels {
                checker.insert_binding_with_scalar(w.label_local, checker.error_type, false, false);
                labeled_defs.push(w.label_local);
                label_names.push((w.label_local, w.label));
            }
        } else {
            let Some(space_def) = (match checker.types.get(source_dispatch) {
                Type::Space(def)
                | Type::Field {
                    domain: radix_types::SpaceRef::Named(def),
                    ..
                } => Some(*def),
                _ => None,
            }) else {
                return checker.error_type;
            };
            let space_name = checker.space_def_display_name(space_def);
            let axis_names: Vec<Symbol> = checker
                .space_axis_summary(space_def)
                .map(|(_, axes)| axes.into_iter().map(|(name, _)| name).collect())
                .unwrap_or_default();
            let arity_matches = axis_names.len() == coordinates.len();
            for w in &owned_labels {
                let axis_spelling = checker
                    .interner
                    .map_or("", |i| i.resolve(w.label))
                    .to_owned();
                let label_ty = match checker.lookup_named_projection(source_dispatch, w.label) {
                    super::projection_lookup::ProjectionLookup::Absent => {
                        checker.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::SpacePointUnknownAxis,
                            source.span,
                            &[("spatium", space_name.clone()), ("axis", axis_spelling)],
                        );
                        checker.error_type
                    }
                    super::projection_lookup::ProjectionLookup::Ambiguous(_) => {
                        checker.error_id_with_args(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::LabeledApudAxisAmbiguous,
                            source.span,
                            &[("spatium", space_name.clone()), ("axis", axis_spelling)],
                        );
                        checker.error_type
                    }
                    super::projection_lookup::ProjectionLookup::Resolved(proj) => {
                        let Some(mapping) = proj.domain_mapping else {
                            checker.error_id(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::LabeledApudRequiresSpace,
                                source.span,
                            );
                            checker.insert_binding_with_scalar(
                                w.label_local,
                                checker.error_type,
                                false,
                                false,
                            );
                            labeled_defs.push(w.label_local);
                            continue;
                        };
                        if arity_matches && mapping.axis_order != w.slot {
                            let expected_name = axis_names
                                .get(w.slot as usize)
                                .and_then(|sym| checker.interner.map(|i| i.resolve(*sym)))
                                .unwrap_or("?")
                                .to_owned();
                            checker.error_id_with_args(
                                SemanticErrorKind::TypeMismatch,
                                radix_diagnostics::DiagnosticId::LabeledApudAxisOrderMismatch,
                                source.span,
                                &[
                                    ("expected", expected_name),
                                    ("actual", axis_spelling),
                                    ("index", w.slot.to_string()),
                                ],
                            );
                        }
                        proj.value_ty
                    }
                };
                checker.insert_binding_with_scalar(w.label_local, label_ty, false, false);
                labeled_defs.push(w.label_local);
                label_names.push((w.label_local, w.label));
            }
        }
    }
    // Resolve fresh `per [name]` named-group-key candidates via #4945 `lookup_named_projection`.
    let mut candidate_defs: Vec<DefId> = Vec::with_capacity(owned_candidates.len());
    let mut candidate_failed = false;
    let mut candidate_is_record_member = true;
    let mut bound_candidates: Vec<(DefId, Symbol, TypeId)> = Vec::new();
    if !owned_candidates.is_empty() {
        for cand in &owned_candidates {
            let key_spelling = checker
                .interner
                .map_or("", |i| i.resolve(cand.name))
                .to_owned();
            let (effective_source_ty, lookup) = if is_space || is_field_source {
                (
                    source_dispatch,
                    checker.lookup_named_projection(source_dispatch, cand.name),
                )
            } else {
                match checker.lookup_named_projection(source_dispatch, cand.name) {
                    super::projection_lookup::ProjectionLookup::Absent => {
                        (element, checker.lookup_named_projection(element, cand.name))
                    }
                    other => (source_dispatch, other),
                }
            };
            let cand_ty = match lookup {
                super::projection_lookup::ProjectionLookup::Resolved(proj) => {
                    if proj.domain_mapping.is_some() {
                        candidate_is_record_member = false;
                    }
                    checker.effective_projection_read_type(effective_source_ty, &proj)
                }
                super::projection_lookup::ProjectionLookup::Absent => {
                    candidate_failed = true;
                    candidate_is_record_member = false;
                    checker.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::GroupKeyUnknown,
                        group.as_deref().map_or(span, |g| g.span),
                        &[("key", key_spelling)],
                    );
                    checker.error_type
                }
                super::projection_lookup::ProjectionLookup::Ambiguous(_) => {
                    candidate_failed = true;
                    candidate_is_record_member = false;
                    checker.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::GroupKeyAmbiguous,
                        group.as_deref().map_or(span, |g| g.span),
                        &[("key", key_spelling)],
                    );
                    checker.error_type
                }
            };
            if !bound_candidates
                .iter()
                .any(|(def, _, _)| *def == cand.def_id)
            {
                checker.insert_binding_with_scalar(cand.def_id, cand_ty, false, false);
                bound_candidates.push((cand.def_id, cand.name, cand_ty));
                candidate_defs.push(cand.def_id);
            }
        }
    }
    let group_key_count = group
        .as_deref()
        .map_or(0, |g| radix_hir::reduction_group_keys(g).len());
    let group_span = group.as_deref().map_or(span, |g| g.span);
    let is_named_record_group_source = matches!(
        checker.types.get(source_dispatch),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Tensor(_, _)
            | Type::Matrix(_, _)
    );
    let group_uses_labeled_coord = group.as_deref().is_some_and(|g| {
        radix_hir::reduction_group_keys(g).iter().any(
            |key| matches!(key.kind, HirExpressionKind::Path(id) if labeled_defs.contains(&id)),
        )
    });
    let has_named_group = !owned_candidates.is_empty() || group_uses_labeled_coord;
    let grouped = group.is_some();
    let grouped_arg_axis = group
        .as_deref()
        .and_then(|group| grouped_arg_reduced_axis(group, coordinates));
    let device_space_named_group = checker.body.posture.is_device_function()
        && space_domain.is_some()
        && has_named_group
        && op == HirReductionOp::Sum
        && expected_group.is_some();
    let mut device_space_named_group_valid = false;
    let mut named_group_keys: Vec<(TypeId, Span, bool)> = Vec::new();
    let mut duplicate_named_key: Option<(String, Span)> = None;
    let mut named_group_keys_failed = false;
    if let Some(group) = group {
        if coordinates.is_empty() && !has_named_group {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupRequiresApud,
                span,
            );
        }
        let group_ty = checker.check_expr(group);
        let group_ty = checker.resolve_inferred_type(group_ty);
        let key_count = if has_named_group {
            let group_keys = radix_hir::reduction_group_keys(group);
            duplicate_named_key = find_duplicate_named_group_key(
                checker,
                &group_keys,
                &owned_candidates,
                &labeled_defs,
                &label_names,
                coordinates,
            );
            named_group_keys = group_keys
                .iter()
                .map(|key| {
                    let is_pos_coord = matches!(
                        key.kind,
                        HirExpressionKind::Path(def_id)
                            if coordinates.iter().any(|(coord_id, _)| *coord_id == def_id)
                    );
                    (key.ty.unwrap_or(checker.error_type), key.span, is_pos_coord)
                })
                .collect();
            Some(group_keys.len())
        } else {
            check_group_keys(checker, group, group_ty)
        };
        if !has_named_group
            && space_domain.is_some()
            && radix_hir::reduction_group_keys(group).iter().any(|key| {
                !matches!(key.kind, HirExpressionKind::Path(id) if coordinates.iter().any(|(coordinate, _)| *coordinate == id) || labeled_defs.contains(&id) || candidate_defs.contains(&id))
            })
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
                group.span,
            );
        }
        let expected_rank = expected_group_rank.or_else(|| {
            expected_group.and_then(|(_, shape)| match checker.types.get_index(shape) {
                radix_types::IndexExpr::Tuple(dims) => Some(dims.len()),
                radix_types::IndexExpr::Literal(_)
                | radix_types::IndexExpr::Runtime(_)
                | radix_types::IndexExpr::Affine { .. }
                | radix_types::IndexExpr::Divide { .. } => Some(1),
                _ => None,
            })
        });
        if !has_named_group || device_space_named_group {
            if expected_rank.is_none() {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionGroupExtentUnknown,
                    span,
                );
            } else if key_count.is_some_and(|keys| Some(keys) != expected_rank) {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionGroupRankMismatch,
                    span,
                );
            } else if device_space_named_group && let Some(domain) = &space_domain {
                if !candidate_failed && duplicate_named_key.is_none() {
                    let probe_ty = checker.types.primitive(Primitive::Unknown);
                    if validate_named_group_slot_keys(checker, &named_group_keys, probe_ty)
                        .is_none()
                    {
                        named_group_keys_failed = true;
                    } else if named_space_group_axes(
                        group,
                        domain,
                        coordinates,
                        &owned_labels,
                        &owned_candidates,
                    )
                    .is_some()
                    {
                        device_space_named_group_valid = true;
                    } else {
                        checker.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
                            group.span,
                        );
                    }
                }
            }
        }
        if op == HirReductionOp::First
            || (matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin)
                && !has_named_group
                && ((space_domain.is_some() && grouped_arg_axis.is_none())
                    || (checker.body.posture.is_device_function()
                        && space_domain.is_none()
                        && !(rank == 2
                            && grouped_arg_axis == Some(1)
                            && matches!(checker.types.get(source_dispatch), Type::Tensor(..))))
                    || (rank > 1 && grouped_arg_axis.is_none())))
        {
            // First has no grouped meaning. Grouped arg-extrema need one source axis to name;
            // multi-axis coordinates stay refused. Empty arg buckets are optional.
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
                span,
            );
        }
    }
    let body_missing = body.is_none();
    if op == HirReductionOp::First && body_missing {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ReductionFirstRequiresBody,
            span,
        );
    }
    let converted = prelude_binder_defs(prelude);
    let mut point_pattern_defs = Vec::new();
    let term_ty = if let (Some(binding), Some(body)) = (binding, body) {
        let pattern = prelude
            .first()
            .and_then(|first| {
                checker.presentation.destructures.iter().find(|entry| {
                    entry.stmt_ids.first() == Some(&first.id)
                        && entry.stmt_ids.len() == prelude.len()
                        && prelude
                            .iter()
                            .zip(&entry.stmt_ids)
                            .all(|(stmt, id)| stmt.id == *id)
                })
            })
            .cloned();
        if is_space && (prelude.is_empty() || pattern.is_some()) {
            checker.flow.space_point_binders.insert(binding.0);
        }
        if let Some(witness) = pattern {
            if let Some(domain) = &space_domain {
                point_pattern_defs.extend(prelude_binder_defs(prelude));
                if let radix_hir::HirDestructurePattern::Array { elements, rest } = &witness.pattern
                {
                    if elements.len() != domain.axes.len() || rest.is_some() {
                        checker.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::SpaceReductionBinderArity,
                            span,
                        );
                    }
                }
                checker.insert_binding(binding.0, element);
                for stmt in prelude.iter_mut() {
                    if let HirStatementKind::Local(local) = &mut stmt.kind
                        && let Some(init) = &mut local.init
                        && let HirExpressionKind::Index(object, index) = &init.kind
                        && matches!(object.kind, HirExpressionKind::Path(id) if id == binding.0)
                        && let HirExpressionKind::Literal(radix_hir::HirLiteral::Int(position)) =
                            index.kind
                        && let Some(axis) = domain.axes.get(position as usize)
                    {
                        init.kind = HirExpressionKind::Field(object.clone(), axis.name);
                    }
                    checker.check_stmt(stmt);
                }
            } else {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopBinderPatternUnsupported,
                    span,
                );
            }
        } else if prelude.is_empty() {
            checker.insert_binding(binding.0, element);
        } else {
            // Synthesized conversion metadata: bind each raw member first, check the
            // ordered locals, and take each authored binder's type from its own local
            // instead of the raw element. A prelude for lockstep members alone leaves
            // the primary binder at the raw element type.
            if raw_binding.is_none() {
                checker.insert_binding(binding.0, element);
            }
            let extra_seeds: Vec<(DefId, TypeId)> = extra_bindings
                .iter()
                .filter(|(id, _)| converted.contains(id))
                .map(|(id, ty)| (*id, *ty))
                .collect();
            check_reduction_prelude(
                checker,
                prelude,
                raw_binding,
                Some(binding),
                element,
                &extra_seeds,
                None,
                span,
            );
        }
        for (id, ty) in extra_bindings {
            if converted.contains(&id) {
                continue;
            }
            checker.insert_binding(id, ty);
        }
        if let Some(filter) = filter {
            checker.with_query_predicate_context(true, |tc| tc.check_condition(filter));
        }
        // A term's `redde` infers the fold value, not the enclosing function's return type.
        // Restore these channels before checking an identity in the outer scope.
        checker
            .control_stack
            .push(super::expr::ControlFrame::Boundary);
        let ((), inferred) = checker.with_inferred_return(|tc| {
            tc.check_block(body, None);
        });
        checker.control_stack.pop();
        let term = inferred.unwrap_or(checker.error_type);
        let mut term_extra_roots = point_pattern_defs.clone();
        term_extra_roots.extend(labeled_defs.iter().copied());
        term_extra_roots.extend(candidate_defs.iter().copied());
        check_term_body_laws(
            checker,
            coordinates,
            binding,
            body,
            false,
            &term_extra_roots,
            is_space,
        );
        checker.resolve_inferred_type(term)
    } else {
        // A shaped prelude without a term is malformed metadata: the ordered
        // locals exist to feed a filter and body that are not there.
        if !prelude.is_empty() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionPreludeRequiresTerm,
                span,
            );
        }
        element
    };
    if let Some(binding) = binding {
        checker.flow.space_point_binders.remove(&binding.0);
    }
    checker.release_range_binders(coordinates.iter().map(|(id, _)| *id));
    checker.pop_scope();
    if matches!(op, HirReductionOp::Param(_)) {
        return check_param_reduction_result(
            checker,
            grouped,
            expected_group,
            identity,
            expected,
            span,
        );
    }
    let allow_optional_numeric = has_named_group
        && !checker.body.posture.is_device_function()
        && matches!(
            op,
            HirReductionOp::Sum
                | HirReductionOp::Product
                | HirReductionOp::Min
                | HirReductionOp::Max
        );
    check_reduction_term_type(
        checker,
        op,
        term_ty,
        body_missing,
        is_space,
        allow_optional_numeric,
        span,
    );
    let result = if space_domain.is_some()
        && matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin)
    {
        if grouped {
            if checker.body.posture.is_nucleum_entry() {
                checker.width_type(radix_types::NumericWidth::I64)
            } else {
                checker.number_type()
            }
        } else {
            element
        }
    } else {
        reduction_result_type(
            checker,
            op,
            element,
            term_ty,
            rank,
            grouped,
            grouped_arg_axis,
            allow_optional_numeric,
        )
    };
    let extremum = matches!(
        op,
        HirReductionOp::Max | HirReductionOp::Min | HirReductionOp::ArgMax | HirReductionOp::ArgMin
    );
    let identity_absent = identity.is_none();
    let space_may_be_empty = extremum
        && !grouped
        && !has_filter
        && space_domain.as_ref().is_some_and(|domain| {
            domain.cardinality(checker.types).ok().is_none_or(|count| {
                count
                    .exact()
                    .is_none_or(|value| *value == radix_types::space_count::SpaceCount::ZERO)
            })
        });
    if let Some(identity) = identity {
        if !extremum {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionIdentityNotApplicable,
                identity.span,
            );
        }
        let identity_ty = checker.check_expr_with_expected(identity, Some(result));
        checker.unify_assign_issue(
            identity_ty,
            result,
            identity.span,
            radix_diagnostics::DiagnosticId::ReductionIdentityTypeMismatch,
        );
    } else if (op == HirReductionOp::First && !grouped)
        || (extremum
            && !grouped
            && (has_filter
                || space_may_be_empty
                || dimensions.is_none_or(|d| d.is_empty() || d.contains(&0))))
    {
        // First can reject every element even in a nonempty source. Extrema need an
        // optional result only when nonemptiness is not proven; an option/union expectation
        // preserves that possibility instead of silently unwrapping the selection.
        let nullable = checker.types.option(result);
        if let Some(expected) = expected {
            let expected = checker.resolve_inferred_type(expected);
            if !matches!(
                checker.types.get(expected),
                Type::Option(_) | Type::Union(_)
            ) {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
                    span,
                );
            }
        }
        return nullable;
    }
    if grouped {
        if has_named_group {
            // Named-key grouped reductions (#4946). Single-key (#4947, #4948)
            // and multi-key / mixed (#4949) space, field, and record/class
            // member grouping on host resolve to `map<K, V>` for one key and
            // `map<tuple<k1: K1, ...>, V>` for two or more keys under the
            // #4944/#5052 observed-key contract.
            if candidate_failed {
                return checker.error_type;
            }
            if let Some((label, dup_span)) = duplicate_named_key {
                checker.error_id_with_args(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::DuplicateTupleElementLabel,
                    dup_span,
                    &[("label", label)],
                );
                return checker.error_type;
            }
            if device_space_named_group {
                if let Some((_, shape)) = expected_group {
                    if !named_group_keys_failed && device_space_named_group_valid {
                        checker.types.array(result);
                        return checker.types.tensor_with_shape(result, shape);
                    }
                    return checker.error_type;
                }
            }
            if matches!(
                op,
                HirReductionOp::Sum
                    | HirReductionOp::Product
                    | HirReductionOp::Count
                    | HirReductionOp::Min
                    | HirReductionOp::Max
            ) && !named_group_keys.is_empty()
            {
                let Some((slot_tys, _, value_ty)) =
                    validate_named_group_slot_keys(checker, &named_group_keys, result)
                else {
                    return checker.error_type;
                };
                if !checker.body.posture.is_device_function() {
                    if space_domain.is_some() || is_field_source {
                        let map_key_ty = if slot_tys.len() == 1 {
                            slot_tys[0]
                        } else {
                            checker.types.tuple(slot_tys)
                        };
                        checker.types.option(value_ty);
                        return checker.types.map(map_key_ty, value_ty);
                    }
                    if !is_space
                        && !is_field_source
                        && is_named_record_group_source
                        && candidate_is_record_member
                        && !bound_candidates.is_empty()
                        && group_key_count == named_group_keys.len()
                    {
                        let mut member_keys = Vec::with_capacity(bound_candidates.len());
                        for &(key_def_id, field_name, raw_ty) in &bound_candidates {
                            let Ok(GroupedResultCarrier::ObservedKeyField {
                                key_ty,
                                key_width,
                                ..
                            }) = observed_grouped_result_cell(checker, result, raw_ty)
                            else {
                                checker.error_id(
                                    SemanticErrorKind::TypeMismatch,
                                    radix_diagnostics::DiagnosticId::ReductionGroupKeyNotInteger,
                                    group_span,
                                );
                                return checker.error_type;
                            };
                            member_keys.push(radix_types::NamedGroupKeySpec {
                                key_def_id,
                                field_name,
                                key_ty,
                                key_width,
                            });
                        }
                        let map_key_ty = if slot_tys.len() == 1 {
                            slot_tys[0]
                        } else {
                            checker.types.tuple(slot_tys.clone())
                        };
                        checker.types.named_group_reductions.insert(
                            expr_id.0,
                            radix_types::NamedGroupReductionPlan {
                                member_keys,
                                slot_key_tys: slot_tys,
                                map_key_ty,
                                value_ty,
                            },
                        );
                        let number = checker.number_type();
                        checker.types.array(number);
                        checker.types.option(number);
                        checker.types.option(element);
                        checker.types.option(value_ty);
                        return checker.types.map(map_key_ty, value_ty);
                    }
                }
            }
            // Count/extrema (#4976) and device (#4954/#4955) named-key grouped
            // reductions stay pending.
            return checker.types.primitive(Primitive::Unknown);
        }
        if let Some((_, shape)) = expected_group {
            // The grouped result is the bucket tensor: element types above,
            // shape from the expected bucket. The list type is interned for
            // the read-only table lowering reads. A max/min with no empty-bucket
            // fill has per-bucket optional cells: a bucket no element reached is
            // none (ruling 2026-11-16).
            let cell = grouped_result_cell(
                checker,
                result,
                extremum,
                identity_absent,
                expected_group,
                span,
            );
            checker.types.array(cell);
            return checker.types.tensor_with_shape(cell, shape);
        }
        // No provable bucket: the extent-unknown diagnostic above already
        // names the cause; the error type keeps a shape from being trusted.
        return checker.error_type;
    }
    result
}

/// Validate named-key grouped reduction slot types against the bounded non-null
/// integer subset (`observed_grouped_result_cell`), preserving positional `at`
/// coordinates (`is_pos_coord = true`) while rejecting float, Boolean, nullable,
/// or unbounded named axes (`E1008`) at each offending key's authored span.
fn validate_named_group_slot_keys(
    checker: &mut TypeChecker<'_>,
    keys: &[(TypeId, Span, bool)],
    result_ty: TypeId,
) -> Option<(Vec<TypeId>, Vec<radix_types::NumericWidth>, TypeId)> {
    let mut slot_tys = Vec::with_capacity(keys.len());
    let mut slot_widths = Vec::with_capacity(keys.len());
    let mut value_ty = result_ty;
    for &(raw_key_ty, key_span, is_pos_coord) in keys {
        // Loop-local `host_coordinate_types` narrows positional `at`
        // binders to `trapping<i64, 0 ‥ N>` for bounds elision;
        // expose plain `signed` in the public result map key type.
        let key_ty = if is_pos_coord {
            checker.number_type()
        } else {
            checker.resolve_inferred_type(raw_key_ty)
        };
        if key_ty == checker.error_type {
            return None;
        }
        match observed_grouped_result_cell(checker, result_ty, key_ty) {
            Ok(GroupedResultCarrier::ObservedKeyField {
                key_ty,
                key_width,
                value_ty: resolved_val,
                ..
            }) => {
                slot_tys.push(key_ty);
                slot_widths.push(key_width);
                value_ty = resolved_val;
            }
            Ok(GroupedResultCarrier::FixedBucketTensor { .. }) => return None,
            Err(_) => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionGroupKeyNotInteger,
                    key_span,
                );
                return None;
            }
        }
    }
    Some((slot_tys, slot_widths, value_ty))
}

/// Resolve a grouped space reduction's bare key paths to canonical axis indices.
/// Returns `None` if any key is not a bare coordinate, labeled axis, or resolved candidate,
/// or if any axis appears more than once.
fn named_space_group_axes(
    group: &HirExpression,
    domain: &radix_types::SpaceDomainSpec,
    coordinates: &[(DefId, Symbol)],
    labels: &[radix_hir::HirLabeledCoordinate],
    candidates: &[radix_hir::HirGroupKeyCandidate],
) -> Option<Vec<usize>> {
    let keys = radix_hir::reduction_group_keys(group);
    if keys.is_empty() {
        return None;
    }
    let mut axes = Vec::with_capacity(keys.len());
    for key in keys {
        let HirExpressionKind::Path(id) = key.kind else {
            return None;
        };
        let axis = coordinates
            .iter()
            .position(|(def_id, _)| *def_id == id)
            .or_else(|| {
                labels
                    .iter()
                    .find(|w| w.label_local == id)
                    .and_then(|w| domain.axes.iter().position(|axis| axis.name == w.label))
            })
            .or_else(|| {
                candidates
                    .iter()
                    .find(|c| c.def_id == id)
                    .and_then(|c| domain.axes.iter().position(|axis| axis.name == c.name))
            })?;
        if axes.contains(&axis) {
            return None;
        }
        axes.push(axis);
    }
    Some(axes)
}

/// Detect duplicate key names or bindings inside a named-key `per [...]` list (`#4949`).
///
/// Checks both repeated fresh member/axis candidates (same symbol) and repeated
/// `Path(DefId)` references (such as `at [year: i, qty: j] per [year, year]` or
/// mixed `per [year, i, i]`).
fn find_duplicate_named_group_key(
    checker: &TypeChecker<'_>,
    group_keys: &[&HirExpression],
    owned_candidates: &[radix_hir::HirGroupKeyCandidate],
    labeled_defs: &[DefId],
    label_names: &[(DefId, Symbol)],
    coordinates: &[(DefId, Symbol)],
) -> Option<(String, Span)> {
    let mut seen_names: Vec<Symbol> = Vec::with_capacity(group_keys.len());
    let mut seen_defs: Vec<DefId> = Vec::with_capacity(group_keys.len());
    for (slot, key) in group_keys.iter().enumerate() {
        let name = owned_candidates
            .iter()
            .find(|c| c.slot as usize == slot)
            .map(|c| c.name)
            .or_else(|| {
                let HirExpressionKind::Path(def_id) = key.kind else {
                    return None;
                };
                if labeled_defs.contains(&def_id) {
                    label_names
                        .iter()
                        .find(|(id, _)| *id == def_id)
                        .map(|(_, sym)| *sym)
                } else {
                    coordinates
                        .iter()
                        .find(|(id, _)| *id == def_id)
                        .map(|(_, sym)| *sym)
                }
            });
        if let Some(sym) = name {
            if seen_names.contains(&sym) {
                let spelling = checker.interner.map_or("", |i| i.resolve(sym)).to_owned();
                return Some((spelling, key.span));
            }
            seen_names.push(sym);
        }
        if let HirExpressionKind::Path(def_id) = key.kind {
            if seen_defs.contains(&def_id) {
                let spelling = name
                    .and_then(|sym| checker.interner.map(|i| i.resolve(sym)))
                    .unwrap_or("")
                    .to_owned();
                return Some((spelling, key.span));
            }
            seen_defs.push(def_id);
        }
    }
    None
}

/// Return the inner scalar type when `ty` is an `option<T>` over a numeric fold scalar.
fn optional_numeric_scalar_inner(
    types: &TypeTable,
    ty: TypeId,
    space_source: bool,
) -> Option<TypeId> {
    let Type::Option(inner) = types.get(ty) else {
        return None;
    };
    if is_numeric_scalar(types, *inner)
        || (space_source && matches!(types.get(*inner), Type::Primitive(Primitive::Unsigned)))
    {
        Some(*inner)
    } else {
        None
    }
}

/// Refuse a term whose type the operator cannot consume.
///
/// Boolean terms serve all/any/count/first; every other operator needs a plain numeric scalar
/// (or `option<T>` over one when `allow_optional_numeric` is enabled for host named grouping
/// under `#4961`/`#4976`). A missing `first` body is already refused by name, so its element is
/// not re-diagnosed as a non-predicate. Emits at most one diagnostic.
fn check_reduction_term_type(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    term_ty: TypeId,
    body_missing: bool,
    space_source: bool,
    allow_optional_numeric: bool,
    span: Span,
) {
    let bool_op = matches!(
        op,
        HirReductionOp::All | HirReductionOp::Any | HirReductionOp::Count | HirReductionOp::First
    );
    let boolean = checker.types.primitive(Primitive::Bool);
    if bool_op {
        if term_ty != boolean && !(op == HirReductionOp::First && body_missing) {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool,
                span,
            );
        }
    } else if !is_numeric_scalar(checker.types, term_ty)
        && !(space_source
            && matches!(
                checker.types.get(term_ty),
                Type::Primitive(Primitive::Unsigned)
            ))
        && !(allow_optional_numeric
            && optional_numeric_scalar_inner(checker.types, term_ty, space_source).is_some())
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ReductionTermTypeNotScalar,
            span,
        );
    }
}

/// Ungrouped result type for one reduction operator, before nullability and bucket shaping.
///
/// All/any return `bivalens`; argmax/argmin name a position (one coordinate per axis over a
/// rank-N source, a single integer over a flat one); count returns the coordinate integer;
/// sum/product use `sum_result_type`; first selects the source element, not its predicate
/// term. For host named-group numerical reductions over `option<T>` (`#4961`/`#4976`), wraps
/// the inner result type in `option<...>`. Pure apart from interning the result type.
#[allow(clippy::too_many_arguments)]
fn reduction_result_type(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    element: TypeId,
    term_ty: TypeId,
    rank: usize,
    grouped: bool,
    grouped_arg_axis: Option<usize>,
    allow_optional_numeric: bool,
) -> TypeId {
    let boolean = checker.types.primitive(Primitive::Bool);
    let integer = if checker.body.posture.is_nucleum_entry() {
        checker.width_type(radix_types::NumericWidth::I32)
    } else {
        checker.number_type()
    };
    if allow_optional_numeric && let Type::Option(inner) = checker.types.get(term_ty).clone() {
        return match op {
            HirReductionOp::Sum | HirReductionOp::Product => {
                let sum_inner = checker.sum_result_type(inner);
                checker.types.option(sum_inner)
            }
            HirReductionOp::Min | HirReductionOp::Max => checker.types.option(inner),
            _ => term_ty,
        };
    }
    match op {
        HirReductionOp::All | HirReductionOp::Any => boolean,
        HirReductionOp::ArgMax | HirReductionOp::ArgMin
            if rank > 1 && (!grouped || grouped_arg_axis.is_none()) =>
        {
            checker.types.tuple(vec![integer; rank])
        }
        HirReductionOp::Count | HirReductionOp::ArgMax | HirReductionOp::ArgMin => integer,
        HirReductionOp::Sum | HirReductionOp::Product => checker.sum_result_type(term_ty),
        HirReductionOp::First => element,
        _ => term_ty,
    }
}

/// Element type of one grouped bucket: optional cells when a max/min bucket may stay empty.
///
/// A bucket no element reached has no extremum, so its cells are `none`; a destination whose
/// cells cannot be none needs `coalesce each` (ruling 2026-11-16). Every other grouped result
/// keeps its element unchanged. Pure apart from diagnostics and type interning.
fn grouped_result_cell(
    checker: &mut TypeChecker<'_>,
    result: TypeId,
    extremum: bool,
    identity_absent: bool,
    expected_group: Option<(TypeId, IndexId)>,
    span: Span,
) -> TypeId {
    if !extremum || !identity_absent {
        return result;
    }
    if let Some((expected_cell, _)) = expected_group {
        let expected_cell = checker.resolve_inferred_type(expected_cell);
        if !matches!(
            checker.types.get(expected_cell),
            Type::Option(_) | Type::Union(_) | Type::Infer(_)
        ) && expected_cell != checker.error_type
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupCellsMayBeEmpty,
                span,
            );
        }
    }
    checker.types.option(result)
}

/// Logical carrier selected for a grouped reduction result (`#4944`, `#5052`).
///
/// Keeps explicit legacy fixed-bucket tensor semantics strictly separate from the
/// inferred bounded observed-key field carrier used by `#4947` and `#4948`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedResultCarrier {
    /// Existing explicit fixed-bucket tensor result (`at [i] per [bucket[i]]`).
    FixedBucketTensor {
        /// Bucket cell type returned by [`grouped_result_cell`].
        cell_ty: TypeId,
        /// Expected bucket tensor shape.
        shape: IndexId,
    },
    /// Bounded observed-key field over the image `g(S)` of admitted non-null integer keys.
    ///
    /// Presence is tracked independently of `value_ty` content, so an observed group
    /// totaling zero remains distinct from an absent group.
    ObservedKeyField {
        /// Resolved semantic key type (for example `i32`, `i64`, `u64`).
        key_ty: TypeId,
        /// Validated fixed integer width fitting in `i128`.
        key_width: radix_types::NumericWidth,
        /// Cell payload type stored per observed key.
        value_ty: TypeId,
        /// Always `true`: validity is tracked separately from accumulator value.
        presence_tracked: bool,
    },
}

/// Validate a grouping key type for the bounded observed-key field carrier (`#5052`).
///
/// Resolves inference variables in `checker` before delegating to
/// [`radix_types::classify_observed_group_key_type`].
///
/// # Errors
/// Returns [`radix_types::ObservedGroupKeyError`] for nullable, union, unbounded,
/// oversized, or non-integer key types.
pub fn classify_observed_group_key(
    checker: &TypeChecker<'_>,
    key_ty: TypeId,
) -> Result<radix_types::NumericWidth, radix_types::ObservedGroupKeyError> {
    let resolved = checker.resolve_inferred_type(key_ty);
    radix_types::classify_observed_group_key_type(checker.types, resolved)
}

/// Build the semantic result carrier descriptor for an inferred observed-key grouped
/// reduction (`#4944`, `#5052`) without altering legacy [`grouped_result_cell`].
///
/// # Errors
/// Returns [`radix_types::ObservedGroupKeyError`] if `key_ty` is outside the supported
/// bounded non-null integer subset.
pub fn observed_grouped_result_cell(
    checker: &TypeChecker<'_>,
    value_ty: TypeId,
    key_ty: TypeId,
) -> Result<GroupedResultCarrier, radix_types::ObservedGroupKeyError> {
    let resolved_key = checker.resolve_inferred_type(key_ty);
    let key_width = radix_types::classify_observed_group_key_type(checker.types, resolved_key)?;
    let resolved_value = checker.resolve_inferred_type(value_ty);
    Ok(GroupedResultCarrier::ObservedKeyField {
        key_ty: resolved_key,
        key_width,
        value_ty: resolved_value,
        presence_tracked: true,
    })
}

/// Check an authored reduction prelude in the caller's current scope.
///
/// The prelude is synthesized conversion metadata that source lowering never
/// produces. `raw_binding` enters scope first over `raw_element` — the raw
/// source element's type, seeded with the range source's interval facts when
/// `seed_range_source` is given — then each statement is checked in order as an
/// initialized local. Checking an initializer before introducing its definition
/// refuses self and forward references independently of cached definitions.
/// The final local must define `authored`; its inferred type feeds the filter
/// and body and is returned. Malformed metadata recovers
/// with the error type after emitting one diagnostic per defect.
#[doc(hidden)]
pub fn check_reduction_prelude(
    checker: &mut TypeChecker<'_>,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    authored: Option<(DefId, Symbol)>,
    raw_element: TypeId,
    extra_seeds: &[(DefId, TypeId)],
    seed_range_source: Option<&HirExpression>,
    span: Span,
) -> Option<TypeId> {
    let refuse =
        |checker: &mut TypeChecker<'_>, issue: radix_diagnostics::DiagnosticId, at: Span| {
            checker.error_id(SemanticErrorKind::TypeMismatch, issue, at);
        };
    if prelude.is_empty() || (raw_binding.is_none() && extra_seeds.is_empty()) {
        // A prelude with nothing to convert from is malformed: the primary binder
        // needs its raw member, and a lockstep-only prelude needs a converted binder.
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresRawBinder,
            span,
        );
        return None;
    }
    if let Some((raw_id, raw_name)) = raw_binding {
        if Some(raw_id) == authored.map(|(id, _)| id) {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionPreludeRawBinderAliasesAuthored,
                span,
            );
            return None;
        }
        checker.insert_binding_with_scalar(raw_id, raw_element, false, false);
        if let Some(source) = seed_range_source {
            checker.seed_range_loop_binder(raw_id, raw_name, source);
        }
    }
    // Each converted lockstep binder names its hidden raw member as the operand of its
    // local's conversion; bind that raw at the member's type before checking the local.
    for (authored_id, element) in extra_seeds {
        let Some(raw_id) = prelude_conversion_raw(prelude, *authored_id) else {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionPreludeRequiresRawBinder,
                span,
            );
            continue;
        };
        if raw_id == *authored_id || authored.is_some_and(|(id, _)| raw_id == id) {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionPreludeRawBinderAliasesAuthored,
                span,
            );
            continue;
        }
        checker.insert_binding_with_scalar(raw_id, *element, false, false);
    }
    struct ForbiddenRefs<'a> {
        defs: &'a [DefId],
        spans: Vec<Span>,
    }
    impl radix_hir::visit::HirVisitor for ForbiddenRefs<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = &expr.kind
                && self.defs.contains(id)
            {
                self.spans.push(expr.span);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let defs: Vec<Option<DefId>> = prelude
        .iter()
        .map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local.def_id),
            _ => None,
        })
        .collect();
    let mut well_formed = true;
    // The prelude's conversions are binder stops: a bare failable `↦` here
    // routes its failure to the run's trap instead of requiring a handler,
    // matching the `itera` head conversion's stop-at-runtime behavior.
    let enclosing_trapping_prelude =
        std::mem::replace(&mut checker.trapping_reduction_prelude, true);
    for (index, stmt) in prelude.iter_mut().enumerate() {
        match &mut stmt.kind {
            HirStatementKind::Local(local) if local.init.is_some() => {
                let forbidden: Vec<DefId> = defs[index..].iter().flatten().copied().collect();
                let mut refs = ForbiddenRefs {
                    defs: &forbidden,
                    spans: Vec::new(),
                };
                if let Some(init) = &local.init {
                    radix_hir::visit::HirVisitor::visit_expr(&mut refs, init);
                }
                for at in refs.spans {
                    well_formed = false;
                    checker.errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::UnknownIdentifier,
                        SemanticErrorKind::VariableUndefined,
                        at,
                    ));
                }
                checker.check_stmt(stmt);
            }
            _ => {
                well_formed = false;
                refuse(
                    checker,
                    radix_diagnostics::DiagnosticId::ReductionPreludeRequiresInitializedLocal,
                    stmt.span,
                );
            }
        }
    }
    checker.trapping_reduction_prelude = enclosing_trapping_prelude;
    // Every authored binder the prelude converts takes the type of its own local. The
    // primary binder's local is the one that defines it; a prelude for lockstep members
    // alone leaves the primary binder to the caller, which binds it at the raw element.
    let local_ty = |def_id: DefId| {
        prelude.iter().find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.def_id == def_id => local.ty,
            _ => None,
        })
    };
    let mut authored_ty = None;
    if let Some((authored_id, _)) = authored
        && raw_binding.is_some()
    {
        match local_ty(authored_id) {
            Some(ty) if well_formed => authored_ty = Some(ty),
            _ => {
                refuse(
                    checker,
                    radix_diagnostics::DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder,
                    span,
                );
                return None;
            }
        }
    }
    for (authored_id, _) in extra_seeds {
        if local_ty(*authored_id).is_none() {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionPreludeRequiresAuthoredFinalBinder,
                span,
            );
            return None;
        }
    }
    authored_ty.map(|ty| checker.resolve_inferred_type(ty))
}

/// Definition ids the ordered prelude locals define, in binder order.
fn prelude_binder_defs(prelude: &[HirStatement]) -> Vec<DefId> {
    prelude
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => Some(local.def_id),
            _ => None,
        })
        .collect()
}

/// The hidden raw member a converted binder's prelude local converts from.
fn prelude_conversion_raw(prelude: &[HirStatement], authored: DefId) -> Option<DefId> {
    prelude.iter().find_map(|stmt| match &stmt.kind {
        HirStatementKind::Local(local) if local.def_id == authored => {
            let HirExpressionKind::Conversion { source, .. } = &local.init.as_ref()?.kind else {
                return None;
            };
            let HirExpressionKind::Path(raw) = &source.kind else {
                return None;
            };
            Some(*raw)
        }
        _ => None,
    })
}

/// Bound every prefix of a statically counted product without widening the
/// arithmetic inside its term. Only inferred wide arithmetic participates:
/// bounded machine-word products keep their existing checked accumulator.
fn wide_product_accumulator(
    checker: &mut TypeChecker<'_>,
    source: &HirExpression,
    body: &HirBlock,
    term: TypeId,
) -> Option<TypeId> {
    use super::flow_range_produce::{hi_const, lo_const};
    use radix_types::numeric_range::ExactRange;
    use radix_types::numeric_width::MAX_STATIC_BIT_WIDTH;

    let Type::SizedNumeric(Primitive::Int, width) = *checker.types.get(term) else {
        return None;
    };
    if !width.is_wide_int() || !checker.exact_host_intervals() {
        return None;
    }
    let [statement] = body.statements.as_slice() else {
        return None;
    };
    let HirStatementKind::Return(Some(value)) = &statement.kind else {
        return None;
    };
    let HirExpressionKind::Binary(op, lhs, rhs) = &value.kind else {
        return None;
    };
    let count = super::lockstep::range_length_wide(source, checker.types)?;
    if count <= handroll::Magnus::one() {
        return None;
    }
    // The binder's scoped interval can be much tighter than its carrier.
    // Large literal factors can themselves exceed the flow analysis envelope.
    let operand = |expr: &HirExpression| {
        let range = checker.range_of_expr(expr);
        match (lo_const(&range), hi_const(&range)) {
            (Some(lo), Some(hi)) if lo <= hi => Some(ExactRange::from_int_range((lo, hi))),
            _ => checker.value_range(expr, None),
        }
    };
    let factor = TypeChecker::binary_value_range(*op, &operand(lhs)?, &operand(rhs)?)?;
    let max = factor.abs().hi.max(handroll::Magnus::one());
    let hi = max
        .potentia_within(&count, u64::from(MAX_STATIC_BIT_WIDTH))
        .ok()?;
    let lo = if width.is_signed_int() {
        -&hi
    } else {
        handroll::Magnus::zero()
    };
    let required = ExactRange { lo, hi }.smallest_width();
    (required.int_bit_width()? > width.int_bit_width()?).then(|| checker.width_type(required))
}

/// Type a reduction whose source is a written range: `reduce via sum from a ‥ b let k { … }`.
///
/// The binder walks the range as a `for range` binder does, with the same type and the same
/// interval facts, so a body indexing a tensor by `k` is proved by the range's bounds.
/// Numeric ranges can be folded directly when no term body is written; bodyless `count`
/// counts walked elements only for implied-zero ranges. Explicit-range bodyless `count`,
/// and bodyless `all` and `any`, are refused by
/// `reducta_range_source_requires_body`. A written body binds each range value, and an
/// `all`, `any`, `count` or `first` term must be boolean. A `first` body is the predicate
/// over the range value: the result is the first matching member, always optional.
///
/// A range has no coordinates, no buckets and no lanes, so `at`, `per` and `thread` are
/// refused by name. Positional arg-extrema are refused. Extrema are optional unless an
/// identity is written or the range's constant bounds prove it nonempty.
#[allow(clippy::too_many_arguments)]
fn check_range_reduction_expr(
    checker: &mut TypeChecker<'_>,
    op: HirReductionOp,
    source: &HirExpression,
    bound: TypeId,
    extra_bindings: &[((DefId, Symbol), TypeId, &HirExpression)],
    extras_proven_nonempty: bool,
    coordinates: &[(DefId, Symbol)],
    group: Option<&mut Box<HirExpression>>,
    thread: bool,
    binding: Option<(DefId, Symbol)>,
    filter: Option<&mut HirExpression>,
    body: Option<&mut HirBlock>,
    identity: Option<&mut Box<HirExpression>>,
    prelude: &mut [HirStatement],
    raw_binding: Option<(DefId, Symbol)>,
    expected: Option<TypeId>,
    span: Span,
) -> TypeId {
    let has_filter = filter.is_some();
    let refuse = |checker: &mut TypeChecker<'_>, issue: radix_diagnostics::DiagnosticId| {
        checker.error_id(SemanticErrorKind::TypeMismatch, issue, span);
    };
    if !coordinates.is_empty() {
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionRangeSourceApud,
        );
    }
    if let Some(group) = group {
        checker.check_expr(group);
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionRangeSourceGrouped,
        );
    }
    if thread {
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionRangeSourceLane,
        );
    }
    if matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) {
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionRangeSourcePositional,
        );
    }
    if !prelude.is_empty() && (binding.is_none() || body.is_none()) {
        // A prelude without a term is malformed metadata, as on the shaped path.
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionPreludeRequiresTerm,
        );
        return checker.error_type;
    }
    let boolean = checker.types.primitive(Primitive::Bool);
    let bodyless_value = binding.is_none() && body.is_none();
    let mut product_accumulator = None;
    let term_ty = match (binding, body) {
        (None, None)
            if matches!(
                op,
                HirReductionOp::Sum
                    | HirReductionOp::Product
                    | HirReductionOp::Max
                    | HirReductionOp::Min
                    | HirReductionOp::First
                    | HirReductionOp::Param(_)
            ) || (op == HirReductionOp::Count
                && matches!(
                    &source.kind,
                    HirExpressionKind::Range {
                        implied_start: true,
                        ..
                    }
                )) =>
        {
            checker.constant_range_loop_type(source, bound)
        }
        (Some(binding), Some(body)) => {
            let element = checker.constant_range_loop_type(source, bound);
            let converted = prelude_binder_defs(prelude);
            checker.push_scope();
            if prelude.is_empty() || raw_binding.is_none() {
                checker.insert_binding_with_scalar(binding.0, element, false, false);
            }
            if !prelude.is_empty() {
                // The ordered prelude binds each raw range member first; its
                // interval facts stay on the raw binder, never on the
                // converted authored binder.
                let extra_seeds: Vec<(DefId, TypeId)> = extra_bindings
                    .iter()
                    .filter(|((id, _), _, _)| converted.contains(id))
                    .map(|((id, _), ty, _)| (*id, *ty))
                    .collect();
                check_reduction_prelude(
                    checker,
                    prelude,
                    raw_binding,
                    Some(binding),
                    element,
                    &extra_seeds,
                    Some(source),
                    span,
                );
            }
            for ((id, name), ty, range) in extra_bindings {
                if converted.contains(id) {
                    continue;
                }
                checker.insert_binding_with_scalar(*id, *ty, false, false);
                checker.seed_range_loop_binder(*id, *name, range);
            }
            if converted.is_empty() {
                checker.seed_range_loop_binder(binding.0, binding.1, source);
            }
            if let Some(filter) = filter {
                checker.with_query_predicate_context(true, |tc| tc.check_condition(filter));
            }
            // A term's `redde` infers the fold value, not the enclosing function's return type.
            checker
                .control_stack
                .push(super::expr::ControlFrame::Boundary);
            let ((), inferred) = checker.with_inferred_return(|tc| {
                tc.check_block(body, None);
            });
            checker.control_stack.pop();
            let term = inferred.unwrap_or(checker.error_type);
            check_reducta_body_laws(checker, &[], binding, body);
            let mut term_ty = checker.resolve_inferred_type(term);
            // Checked text targets normally erase inferred wide widths. Preserve the
            // actual range of a TS product term until its fold has been emitted.
            if op == HirReductionOp::Product && checker.config.target.preserves_product_term_range()
            {
                use radix_hir::visit::HirVisitorMut;
                struct WideReturns<'a, 'b> {
                    checker: &'a mut TypeChecker<'b>,
                    width: Option<radix_types::NumericWidth>,
                }
                impl HirVisitorMut for WideReturns<'_, '_> {
                    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
                        if let HirStatementKind::Return(Some(value)) = &mut stmt.kind
                            && matches!(
                                value.kind,
                                HirExpressionKind::Binary(HirBinOp::Mul | HirBinOp::Shl, _, _)
                            )
                            && value.ty.is_some_and(|ty| {
                                matches!(
                                    self.checker.types.get(ty),
                                    Type::Primitive(Primitive::Int | Primitive::Signed)
                                        | Type::SizedNumeric(Primitive::Int, _)
                                )
                            })
                            && let Some(range) = self.checker.value_range(value, None)
                        {
                            let width = range.smallest_width();
                            if width.is_wide_int() {
                                value.ty = Some(self.checker.types.inferred_int(width));
                                if self
                                    .width
                                    .is_none_or(|old| width.int_bit_width() > old.int_bit_width())
                                {
                                    self.width = Some(width);
                                }
                            }
                        }
                        radix_hir::visit::walk_stmt_mut(self, stmt);
                    }
                    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                        if !matches!(
                            expr.kind,
                            HirExpressionKind::Closure(..)
                                | HirExpressionKind::Reduction { .. }
                                | HirExpressionKind::CarriedReduction { .. }
                        ) {
                            radix_hir::visit::walk_expr_mut(self, expr);
                        }
                    }
                }
                let mut returns = WideReturns {
                    checker,
                    width: None,
                };
                returns.visit_block_mut(body);
                if let Some(width) = returns.width {
                    term_ty = returns.checker.types.inferred_int(width);
                }
            }
            if op == HirReductionOp::Product {
                product_accumulator = wide_product_accumulator(checker, source, body, term_ty);
            }
            let released = match raw_binding {
                Some((raw_id, _)) if !prelude.is_empty() => raw_id,
                _ => binding.0,
            };
            checker.release_range_binders(
                std::iter::once(released).chain(extra_bindings.iter().map(|((id, _), _, _)| *id)),
            );
            checker.pop_scope();
            term_ty
        }
        _ => {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionRangeSourceRequiresBody,
            );
            return checker.error_type;
        }
    };
    if matches!(op, HirReductionOp::Param(_)) {
        return check_param_reduction_result(checker, false, None, identity, expected, span);
    }
    if matches!(
        op,
        HirReductionOp::All | HirReductionOp::Any | HirReductionOp::Count | HirReductionOp::First
    ) {
        let bodyless_fold =
            bodyless_value && matches!(op, HirReductionOp::Count | HirReductionOp::First);
        if !bodyless_fold && term_ty != boolean {
            refuse(
                checker,
                radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool,
            );
        }
    } else if !is_numeric_scalar(checker.types, term_ty) {
        refuse(
            checker,
            radix_diagnostics::DiagnosticId::ReductionTermTypeNotScalar,
        );
    }
    let result = match op {
        HirReductionOp::All | HirReductionOp::Any => boolean,
        // A count is a coordinate-width integer, as for a tensor source.
        HirReductionOp::Count if checker.body.posture.is_nucleum_entry() => {
            checker.width_type(radix_types::NumericWidth::I32)
        }
        HirReductionOp::Count => checker.number_type(),
        HirReductionOp::Product
            if checker.config.target.preserves_product_term_range()
                && matches!(checker.types.get(term_ty), Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int()) =>
        {
            term_ty
        }
        HirReductionOp::Sum | HirReductionOp::Product => {
            product_accumulator.unwrap_or_else(|| checker.sum_result_type(term_ty))
        }
        // First selects an integer range member, not its boolean predicate term.
        HirReductionOp::First => bound,
        _ => term_ty,
    };
    let extremum = matches!(op, HirReductionOp::Max | HirReductionOp::Min);
    if let Some(identity) = identity {
        if !extremum {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionIdentityNotApplicable,
                identity.span,
            );
        }
        let identity_ty = checker.check_expr_with_expected(identity, Some(result));
        checker.unify_assign_issue(
            identity_ty,
            result,
            identity.span,
            radix_diagnostics::DiagnosticId::ReductionIdentityTypeMismatch,
        );
    } else if op == HirReductionOp::First
        || (extremum && (has_filter || !range_proven_nonempty(source) || !extras_proven_nonempty))
    {
        let nullable = checker.types.option(result);
        if let Some(expected) = expected {
            let expected = checker.resolve_inferred_type(expected);
            if !matches!(
                checker.types.get(expected),
                Type::Option(_) | Type::Union(_)
            ) {
                refuse(
                    checker,
                    radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
                );
            }
        }
        return nullable;
    }
    result
}

/// Resolve a written expected type, excluding missing expectations and open inference holes.
///
/// Access markers are peeled so a `mut` slot or `ref` destination still supplies its
/// underlying value type. An `error_type` expectation is returned as `Some(error_type)`
/// so callers avoid stacking a duplicate missing-expectation diagnostic.
pub(super) fn concrete_expected_type(
    checker: &TypeChecker<'_>,
    expected: Option<TypeId>,
) -> Option<TypeId> {
    let ty = expected?;
    let resolved = checker.resolve_inferred_type(ty);
    let (_, peeled) = checker.types.peel_access_marker(resolved);
    let peeled = checker.resolve_inferred_type(peeled);
    (!checker.is_infer(peeled) && checker.infer_union_var_of(peeled).is_none()).then_some(peeled)
}

/// Type the result and optional identity of a reduction whose operator is a symbolic
/// `<via V>` policy parameter.
///
/// Op-specific term, nullability, and extremum-identity laws are deferred until
/// specialization binds `V` to a concrete operator. The template therefore requires a
/// written expected result type and returns that type directly (for grouped reductions,
/// using the expected bucket tensor's element and shape).
fn check_param_reduction_result(
    checker: &mut TypeChecker<'_>,
    grouped: bool,
    expected_group: Option<(TypeId, IndexId)>,
    identity: Option<&mut Box<HirExpression>>,
    expected: Option<TypeId>,
    span: Span,
) -> TypeId {
    let concrete = concrete_expected_type(checker, expected);
    if grouped {
        let Some((expected_cell, shape)) = expected_group else {
            if let Some(identity) = identity {
                checker.check_expr(identity);
            }
            if concrete.is_none() {
                checker.error_id(
                    SemanticErrorKind::LoweringError,
                    radix_diagnostics::DiagnosticId::ReductionParamRequiresExpectedType,
                    span,
                );
            }
            return checker.error_type;
        };
        let cell = checker.resolve_inferred_type(expected_cell);
        if checker.is_infer(cell) || checker.infer_union_var_of(cell).is_some() {
            if let Some(identity) = identity {
                checker.check_expr(identity);
            }
            checker.error_id(
                SemanticErrorKind::LoweringError,
                radix_diagnostics::DiagnosticId::ReductionParamRequiresExpectedType,
                span,
            );
            return checker.error_type;
        }
        if let Some(identity) = identity {
            let identity_ty = checker.check_expr_with_expected(identity, Some(cell));
            checker.unify_assign_issue(
                identity_ty,
                cell,
                identity.span,
                radix_diagnostics::DiagnosticId::ReductionIdentityTypeMismatch,
            );
        }
        checker.types.array(cell);
        return checker.types.tensor_with_shape(cell, shape);
    }
    let Some(expected_ty) = concrete else {
        if let Some(identity) = identity {
            checker.check_expr(identity);
        }
        checker.error_id(
            SemanticErrorKind::LoweringError,
            radix_diagnostics::DiagnosticId::ReductionParamRequiresExpectedType,
            span,
        );
        return checker.error_type;
    };
    if let Some(identity) = identity {
        let identity_ty = checker.check_expr_with_expected(identity, Some(expected_ty));
        checker.unify_assign_issue(
            identity_ty,
            expected_ty,
            identity.span,
            radix_diagnostics::DiagnosticId::ReductionIdentityTypeMismatch,
        );
    }
    expected_ty
}

/// Whether a written range's constant bounds prove it yields at least one value.
pub fn range_proven_nonempty(source: &HirExpression) -> bool {
    let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind,
        ..
    } = &source.kind
    else {
        return false;
    };
    let (Some(a), Some(b)) = (
        super::integer_range::const_int_value(start),
        super::integer_range::const_int_value(end),
    ) else {
        return false;
    };
    match kind {
        radix_hir::HirRangeKind::Exclusive => a < b,
        radix_hir::HirRangeKind::Inclusive => a <= b,
    }
}

/// Validate the syntax and integer types of an already-checked reduction group.
///
/// Accepts a nonempty array of plain expressions or one non-collection expression (`pro k`).
/// Spreads, holes, empty arrays, and collection-valued non-array spellings diagnose and return
/// `None`. Returns the source-ordered key count even after diagnosing a noninteger key;
/// `Some` proves the list shape, not that every key typed successfully. Missing key types
/// use the error type and therefore fail the integer test. Finite domains are not proved here.
fn check_group_keys(
    checker: &mut TypeChecker<'_>,
    group: &HirExpression,
    group_ty: TypeId,
) -> Option<usize> {
    if let HirExpressionKind::Array(elements) = &group.kind {
        let plain = elements
            .iter()
            .all(|element| matches!(element, radix_hir::HirArrayElement::Expr(_)));
        if !plain || elements.is_empty() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupKeysNotLiteral,
                group.span,
            );
            return None;
        }
    } else if matches!(
        checker.types.get(group_ty),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Tuple(_)
            | Type::Tensor(..)
            | Type::Matrix(..)
    ) {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ReductionGroupKeysNotLiteral,
            group.span,
        );
        return None;
    }
    let keys = radix_hir::reduction_group_keys(group);
    for key in &keys {
        let key_ty = checker.resolve_inferred_type(key.ty.unwrap_or(checker.error_type));
        if crate::numeric_width::numerus_integer_width(checker.types, key_ty).is_none() {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionGroupKeyNotInteger,
                key.span,
            );
        }
    }
    Some(keys.len())
}

/// Recognize plain `numerus`/`fractus` primitives and their sized variants for fold terms.
///
/// `ty` must already be resolved in `types`; this predicate does not peel aliases, access
/// markers, or policies and emits no diagnostic. Containers and other numeric families do
/// not qualify. Shared with scan typing, rather than a general numeric-convertibility test.
pub fn is_numeric_scalar(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::Rational
    )
}

/// Structural effect and return-count state for one already-typechecked term body.
///
/// Ownership here means eligibility for local writes, not language-level ownership analysis.
/// The set grows across lexical blocks because definition IDs are unique within the analysis.
/// This walk counts syntax, including nested branches; it does not prove a return on every path.
struct ReductionBodyState {
    machine: TermBodyMachine<DefId>,
    space_term: bool,
}

/// Pure term-body frame. Loop children inherit all visibility and accumulated returns;
/// on exit their accumulated facts survive, but loop depth returns to the parent depth.
/// Roots are write-eligible definitions, not ownership in the language sense: the initial
/// coordinates and binder and each visited local are adopted, including before its initializer.
/// Match and loop binders are not adopted merely by appearing in those constructs.
#[derive(Clone, Debug)]
pub(super) struct TermBodyMachine<H: Eq + std::hash::Hash> {
    roots: FxHashSet<H>,
    returns: TermReturnProgress,
    map_term: bool,
    loop_depth: usize,
}

impl<H: Copy + Eq + std::hash::Hash> TermBodyMachine<H> {
    pub(super) fn new(roots: impl IntoIterator<Item = H>, map_term: bool) -> Self {
        Self {
            roots: roots.into_iter().collect(),
            returns: TermReturnProgress::START,
            map_term,
            loop_depth: 0,
        }
    }

    pub(super) fn enter_loop(&self) -> Self {
        Self {
            roots: self.roots.clone(),
            returns: self.returns,
            map_term: self.map_term,
            loop_depth: self.loop_depth + 1,
        }
    }

    pub(super) fn finish_loop(&self, child: Self) -> Self {
        debug_assert_eq!(child.loop_depth, self.loop_depth + 1);
        debug_assert_eq!(child.map_term, self.map_term);
        Self {
            roots: child.roots,
            returns: child.returns,
            map_term: self.map_term,
            loop_depth: self.loop_depth,
        }
    }

    pub(super) fn adopt(&self, root: H) -> Self {
        let mut roots = self.roots.clone();
        roots.insert(root);
        Self {
            roots,
            returns: self.returns,
            map_term: self.map_term,
            loop_depth: self.loop_depth,
        }
    }
    pub(super) fn admits_write(&self, root: H) -> bool {
        self.roots.contains(&root)
    }
    pub(super) fn observe_return(&self, valued: bool) -> Self {
        Self {
            roots: self.roots.clone(),
            returns: self.returns.observe(valued),
            map_term: self.map_term,
            loop_depth: self.loop_depth,
        }
    }
    pub(super) fn permits_break(&self) -> bool {
        self.map_term && self.loop_depth > 0
    }
    pub(super) fn permits_continue(&self) -> bool {
        self.loop_depth > 0
    }
    pub(super) fn visits_nested_heads(&self) -> bool {
        self.map_term
    }
    pub(super) fn returns(&self) -> TermReturnProgress {
        self.returns
    }
}

struct TermReductionHead<'a> {
    source: &'a HirExpression,
    lockstep: &'a [radix_hir::HirReductionLockstep],
    group: Option<&'a HirExpression>,
    filter: Option<&'a HirExpression>,
    identity: Option<&'a HirExpression>,
    prelude: &'a [HirStatement],
}

/// Progress of the term-body single-return law across one already-typechecked body.
///
/// The law needs exactly one ordinary `redde`, and that one must carry a value. Two free
/// counters can disagree in states the law has no name for, so the visited returns collapse
/// into this one value: each transition consumes the old progress and returns the new one, and
/// reaching `Repeated` is permanent. `Repeated { valued }` records whether any repeated return
/// carried a value, which keeps the value-carrying fact from being lost when a later bare
/// `redde filum` is visited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TermReturnProgress {
    /// No ordinary `redde` visited yet.
    None,
    /// Exactly one ordinary `redde` visited, and it carried a value.
    SingleValued,
    /// Exactly one ordinary `redde` visited, and it carried no value.
    SingleBare,
    /// More than one ordinary `redde` visited; `valued` is true when any carried a value.
    Repeated { valued: bool },
}

impl TermReturnProgress {
    /// Progress before any statement of the body is visited.
    pub(super) const START: Self = Self::None;

    /// Record one visited ordinary `redde`; `valued` is false for `redde filum`.
    ///
    /// Pure: the old progress is consumed and no field is assigned in place.
    pub(super) fn observe(self, valued: bool) -> Self {
        match (self, valued) {
            (Self::None, true) => Self::SingleValued,
            (Self::None, false) => Self::SingleBare,
            (Self::SingleValued, _) => Self::Repeated { valued: true },
            (Self::SingleBare, valued) => Self::Repeated { valued },
            (Self::Repeated { valued: true }, _) => Self::Repeated { valued: true },
            (Self::Repeated { valued: false }, valued) => Self::Repeated { valued },
        }
    }

    /// Whether the body has satisfied the exactly-one-valued-`redde` law.
    pub(super) fn satisfies_single_valued_return(self) -> bool {
        match self {
            Self::None | Self::SingleBare | Self::Repeated { .. } => false,
            Self::SingleValued => true,
        }
    }
}

/// Structural exit checks for a source-shaped carried walk. Kept separate from
/// term-body effects: a carried body can have zero or several valued returns.
/// Nested carried reductions own their exits; closures own their returns but
/// cannot stop the surrounding reduction.
/// Closure nesting has two observable states: a closure is never the carried body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CarriedScope {
    Body,
    Closure,
}

impl CarriedScope {
    pub(super) fn enter_closure(self) -> Self {
        match self {
            Self::Body | Self::Closure => Self::Closure,
        }
    }
    pub(super) fn is_body(self) -> bool {
        match self {
            Self::Body => true,
            Self::Closure => false,
        }
    }
}

struct CarriedBodyState<'a, 'b> {
    checker: &'a mut TypeChecker<'b>,
    scope: CarriedScope,
}

#[doc(hidden)]
pub fn check_carried_body_laws(checker: &mut TypeChecker<'_>, walk: &HirExpression) {
    use radix_hir::visit::HirVisitor;
    CarriedBodyState {
        checker,
        scope: CarriedScope::Body,
    }
    .visit_expr(walk);
}

impl radix_hir::visit::HirVisitor for CarriedBodyState<'_, '_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        let issue = match &stmt.kind {
            HirStatementKind::Break(None) if self.scope.is_body() => {
                Some(radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak)
            }
            HirStatementKind::Return(None) if self.scope.is_body() => {
                Some(radix_diagnostics::DiagnosticId::ReductionCarryBareReturn)
            }
            HirStatementKind::UnsupportedReduceStop if !self.scope.is_body() => {
                Some(radix_diagnostics::DiagnosticId::ReductionStopInClosure)
            }
            _ => None,
        };
        if let Some(issue) = issue {
            self.checker
                .error_id(SemanticErrorKind::TypeMismatch, issue, stmt.span);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::CarriedReduction { init, .. }
            | HirExpressionKind::CarriedReduce { init, .. } => {
                self.visit_expr(init);
                return;
            }
            HirExpressionKind::Closure(..) => {
                let mut child = CarriedBodyState {
                    checker: self.checker,
                    scope: self.scope.enter_closure(),
                };
                radix_hir::visit::walk_expr(&mut child, expr);
                return;
            }
            HirExpressionKind::LegacySuspend(_) | HirExpressionKind::Yield(_)
                if self.scope.is_body() =>
            {
                self.checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsYield,
                    expr.span,
                );
            }
            HirExpressionKind::Trap(_) | HirExpressionKind::CallDefault { .. }
                if self.scope.is_body() =>
            {
                self.checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
                    expr.span,
                );
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        if self.scope.is_body() {
            self.checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
                cape.span,
            );
        }
        radix_hir::visit::walk_cape(self, cape);
    }
}

/// Type and validate a source-shaped carried reduction.
#[doc(hidden)]
pub fn check_carried_reduction_expr(
    checker: &mut TypeChecker<'_>,
    init: &mut HirExpression,
    carry: (DefId, Symbol),
    walk: &mut HirExpression,
    span: Span,
) -> TypeId {
    let state = checker.check_expr(init);
    check_carried_body_laws(checker, walk);
    checker.push_scope();
    checker.insert_binding_with_scalar(carry.0, state, false, false);
    checker
        .loop_facts
        .carried_reduce_stack
        .push((state, vec![walk.id]));
    checker
        .control_stack
        .push(super::expr::ControlFrame::Boundary);
    let (_, term) = checker.with_inferred_return(|checker| checker.check_expr(walk));
    checker.control_stack.pop();
    checker.loop_facts.carried_reduce_stack.pop();
    checker.pop_scope();
    if let Some(term) = term {
        checker.unify_carrier_assign(
            term,
            state,
            span,
            radix_diagnostics::DiagnosticId::ReductionCarryTermTypeMismatch,
        );
    }
    state
}

/// Typecheck a carried-state reduction `reduce <head> with <init> as <carry> { ... }`.
///
/// The carried state type comes from a concrete expected destination type when
/// one is supplied, otherwise from the initializer. The carry binding is
/// installed as immutable while checking the lowered loop nest so `return v`
/// (`ReduceNext`) checks against the state type and `throw`/failable calls
/// inherit the enclosing error channel exactly as in an ordinary `for` body.
pub(super) fn check_carried_reduce_expr(
    checker: &mut TypeChecker<'_>,
    init: &mut HirExpression,
    carry: (DefId, Symbol),
    state_ty: &mut Option<TypeId>,
    nest: (&mut HirExpression, usize),
    expected: Option<TypeId>,
    _span: Span,
) -> TypeId {
    let (nest, levels) = nest;
    let dest = expected.filter(|ty| !checker.is_infer(checker.resolve_inferred_type(*ty)));
    let state = if let Some(dest_ty) = dest {
        let init_ty =
            checker.check_store_expr(init, dest_ty, StoreSite::new(HirStoreKind::Declaration));
        checker.unify_carrier_assign(
            init_ty,
            dest_ty,
            init.span,
            radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
        );
        dest_ty
    } else {
        checker.check_expr(init)
    };
    *state_ty = Some(state);

    checker.push_scope();
    checker.insert_binding_with_scalar(carry.0, state, false, false);
    checker.loop_facts.carried_reduce_stack.push((
        state,
        super::expr::collect_comma_head_clause_ids(nest, levels),
    ));
    checker
        .control_stack
        .push(super::expr::ControlFrame::Boundary);
    checker.check_expr(nest);
    checker.control_stack.pop();
    checker.loop_facts.carried_reduce_stack.pop();
    checker.pop_scope();
    state
}

/// Typecheck `ReduceNext(value)` against the innermost active carried state type.
pub(super) fn check_reduce_next(
    checker: &mut TypeChecker<'_>,
    value: &mut HirExpression,
    span: Span,
) {
    if let Some((expected, _)) = checker.loop_facts.carried_reduce_stack.last() {
        let expected = *expected;
        let value_ty =
            checker.check_store_expr(value, expected, StoreSite::new(HirStoreKind::Return));
        checker.unify_carrier_assign(
            value_ty,
            expected,
            span,
            radix_diagnostics::DiagnosticId::ReductionCarryNextType,
        );
    } else {
        checker.check_expr(value);
    }
}

/// Check structural term-body laws shared by reductions and scans.
///
/// Call only after ordinary body checking has annotated expressions and resolved call roles;
/// `coordinates` and `binding` identify the initial local-write roots.
/// The HIR is borrowed read-only. Diagnostics are appended for incompatible effects/callees,
/// forbidden exits, and anything other than one visited ordinary `redde` carrying a value.
/// A tail expression or `redde filum` cannot satisfy that count.
///
/// This is a syntactic walk, not control-flow or termination proof: returns in branches and
/// closure bodies are counted when visited; nested reductions, carried folds, scans, and sorts are
/// refused without descent. It does not re-type the body or roll back the checker's preceding
/// mutations.
pub(super) fn check_reducta_body_laws(
    checker: &mut TypeChecker<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: (DefId, Symbol),
    body: &HirBlock,
) {
    check_term_body_laws(checker, coordinates, binding, body, false, &[], false);
}

/// Apply the shared term return and control laws to a pure field map.
#[doc(hidden)]
pub fn check_map_body_laws(
    checker: &mut TypeChecker<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: (DefId, Symbol),
    body: &HirBlock,
) {
    check_term_body_laws(checker, coordinates, binding, body, true, &[], false);
}

fn check_term_body_laws(
    checker: &mut TypeChecker<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: (DefId, Symbol),
    body: &HirBlock,
    map_term: bool,
    extra_roots: &[DefId],
    space_term: bool,
) {
    let mut state = ReductionBodyState {
        machine: TermBodyMachine::new(
            coordinates
                .iter()
                .map(|(def_id, _)| *def_id)
                .chain(std::iter::once(binding.0))
                .chain(extra_roots.iter().copied()),
            map_term,
        ),
        space_term,
    };
    state.walk_block(checker, body);
    if !state.machine.returns().satisfies_single_valued_return() {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ReductionBodyRequiresSingleReturn,
            body.span,
        );
    }
}

/// The last carried head owns its leaf; zero follows the existing single-head rule.
pub(super) fn next_carried_head(levels: usize) -> Option<usize> {
    if levels > 1 { Some(levels - 1) } else { None }
}

impl ReductionBodyState {
    // A carried reduction owns its leaf body and its exits. Its heads remain
    // in the enclosing term, so inspect every source and guard, including
    // nested comma-head clauses, without counting the carried body's returns.
    fn walk_carried_head(
        &mut self,
        checker: &mut TypeChecker<'_>,
        expr: &HirExpression,
        levels: usize,
    ) {
        let body = match &expr.kind {
            HirExpressionKind::For {
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                self.walk_expr(checker, iter);
                if let Some(guard) = guard {
                    self.walk_expr(checker, &guard.cond);
                }
                if let Some(filter) = filter {
                    self.walk_expr(checker, filter);
                }
                body
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.walk_expr(checker, source);
                }
                if let Some(guard) = guard {
                    self.walk_expr(checker, &guard.cond);
                }
                if let Some(filter) = filter {
                    self.walk_expr(checker, filter);
                }
                body
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    self.walk_expr(checker, range);
                }
                body
            }
            HirExpressionKind::ForFields {
                source,
                authored_body,
                ..
            } => {
                self.walk_expr(checker, source);
                authored_body
            }
            _ => {
                self.walk_expr(checker, expr);
                return;
            }
        };
        if let Some(next_level) = next_carried_head(levels) {
            for stmt in &body.statements {
                if let HirStatementKind::Expr(inner) = &stmt.kind {
                    self.walk_carried_head(checker, inner, next_level);
                } else {
                    self.walk_stmt(checker, stmt);
                }
            }
            if let Some(inner) = &body.expr {
                self.walk_carried_head(checker, inner, next_level);
            }
        }
    }

    fn walk_loop_block(&mut self, checker: &mut TypeChecker<'_>, block: &HirBlock) {
        let mut child = Self {
            machine: self.machine.enter_loop(),
            space_term: self.space_term,
        };
        child.walk_block(checker, block);
        self.machine = self.machine.finish_loop(child.machine);
    }

    /// Walk a block's statements and trailing expression.
    fn walk_block(&mut self, checker: &mut TypeChecker<'_>, block: &HirBlock) {
        for stmt in &block.statements {
            self.walk_stmt(checker, stmt);
        }
        if let Some(expr) = &block.expr {
            self.walk_expr(checker, expr);
        }
    }

    /// Walk one statement, counting `redde`s, adopting new locals into the
    /// owned set, and reporting the statement forms a term body forbids.
    fn walk_stmt(&mut self, checker: &mut TypeChecker<'_>, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                self.machine = self.machine.adopt(local.def_id);
                if let Some(init) = &local.init {
                    self.walk_expr(checker, init);
                }
            }
            HirStatementKind::Return(value) => {
                self.machine = self.machine.observe_return(value.is_some());
                if let Some(value) = value {
                    self.walk_expr(checker, value);
                }
            }
            HirStatementKind::ReturnThread(value) => {
                // A lane exit is not the term's value-return statement. Inspect its payload
                // for effects without letting it satisfy the single ordinary `redde` law.
                if let Some(value) = value {
                    self.walk_expr(checker, value);
                }
            }
            HirStatementKind::ReduceNext(value) => self.walk_expr(checker, value),
            HirStatementKind::ReduceStop | HirStatementKind::UnsupportedReduceStop => {}
            HirStatementKind::Expr(expr) => self.walk_expr(checker, expr),
            HirStatementKind::Break(_) if self.machine.permits_break() => {}
            HirStatementKind::Break(None) => checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak,
                stmt.span,
            ),
            HirStatementKind::Break(Some(_)) => {}
            HirStatementKind::Continue(None) if !self.machine.permits_continue() => checker
                .error_id_with_args(
                    SemanticErrorKind::ContinueOutsideLoop,
                    radix_diagnostics::DiagnosticId::ContinueOutsideLoop,
                    stmt.span,
                    &[
                        ("keyword", "perge".to_owned()),
                        ("context", "loop".to_owned()),
                    ],
                ),
            HirStatementKind::Continue(_) | HirStatementKind::Pass => {}
            HirStatementKind::IncDec(inc_dec) => self.walk_place(checker, &inc_dec.target),
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.walk_expr(checker, &clause.cond);
                    self.walk_block(checker, &clause.body);
                }
            }
        }
    }

    /// Classify effects and callees in the fragment-compatible subset without re-typing HIR.
    ///
    /// Pure leaves do nothing. Rejected constructs generally retain child traversal to collect
    /// independent diagnostics. Nested reductions own their bodies; maps inspect their
    /// heads while ordinary reduction terms refuse nesting. Scans and sorts are refused.
    fn walk_expr(&mut self, checker: &mut TypeChecker<'_>, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Embed(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::Error => {}
            HirExpressionKind::Widen { operand, .. } | HirExpressionKind::Unary(_, operand) => {
                self.walk_expr(checker, operand);
            }
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.walk_expr(checker, lhs);
                self.walk_expr(checker, rhs);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.walk_call(checker, callee, args, expr.span);
            }
            // `target ⇇ value` writes existing tensor storage, an effect a term
            // body does not admit; keep the same rejection as `∇`.
            HirExpressionKind::CopyInto { target, value } => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, target);
                self.walk_expr(checker, value);
            }
            // `sink ⇇ item` writes through the sink, an effect a term body does
            // not admit; keep the same rejection as `⇇`.
            HirExpressionKind::SinkInto { sink, item } => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, sink);
                self.walk_expr(checker, item);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, call);
                for selector in selected_arguments {
                    self.walk_expr(checker, selector);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.walk_method_call(checker, receiver, *method, args, expr.span);
            }
            HirExpressionKind::Field(object, _) => self.walk_expr(checker, object),
            HirExpressionKind::Index(object, index) => self.walk_index(checker, object, index),
            HirExpressionKind::OptionalChain(object, _) | HirExpressionKind::NonNull(object, _) => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, object);
            }
            HirExpressionKind::Marked { expr: inner, .. } | HirExpressionKind::Comptime(inner) => {
                self.walk_expr(checker, inner);
            }
            HirExpressionKind::Block(block) => self.walk_block(checker, block),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.walk_if(
                    checker,
                    cond,
                    then_block,
                    then_catch.as_deref(),
                    else_block.as_ref(),
                );
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for scrutinee in scrutinees {
                    self.walk_expr(checker, scrutinee);
                }
                for arm in arms {
                    self.walk_expr(checker, &arm.body);
                }
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                for arm in arms {
                    self.walk_expr(checker, &arm.body);
                }
            }
            HirExpressionKind::PolicyTest { .. } => {}
            HirExpressionKind::For {
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                self.walk_loop_head(
                    checker,
                    std::slice::from_ref(iter.as_ref()),
                    guard.as_ref(),
                    filter.as_deref(),
                    body,
                );
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                self.walk_loop_head(checker, sources, guard.as_ref(), filter.as_deref(), body);
            }
            HirExpressionKind::ForFields {
                source,
                authored_body,
                steps,
                ..
            } => {
                self.walk_expr(checker, source);
                self.walk_loop_block(checker, authored_body);
                for step in steps {
                    self.walk_loop_block(checker, &step.body);
                }
            }
            // A nested field map owns per-field term bodies: its `redde`
            // statements are that map's field values, so an enclosing term body
            // refuses the nested map itself instead of counting its returns.
            HirExpressionKind::MapFields {
                source, additional, ..
            } => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, source);
                for (source, _, _) in additional {
                    self.walk_expr(checker, source);
                }
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    self.walk_expr(checker, range);
                }
                self.walk_loop_block(checker, body);
            }
            // A nested reduction owns its returns and stops; its own checker
            // enforces its term laws, while map purity visits its whole tree.
            // Reduction terms still refuse nesting, as do scans and sorts.
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                filter,
                identity,
                prelude,
                ..
            } if self.machine.visits_nested_heads() => {
                self.walk_reduction_head(
                    checker,
                    TermReductionHead {
                        source,
                        lockstep,
                        group: group.as_deref(),
                        filter: filter.as_deref(),
                        identity: identity.as_deref(),
                        prelude,
                    },
                );
            }
            HirExpressionKind::CarriedReduction { init, walk, .. }
                if self.machine.visits_nested_heads() =>
            {
                self.walk_expr(checker, init);
                self.walk_carried_head(checker, walk, 1);
            }
            HirExpressionKind::CarriedReduce {
                init, nest, levels, ..
            } if self.machine.visits_nested_heads() => {
                self.walk_expr(checker, init);
                self.walk_carried_head(checker, nest, *levels);
            }
            HirExpressionKind::Reduction { .. }
            | HirExpressionKind::CarriedReduction { .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { .. }
            | HirExpressionKind::SortKeys { .. }
            | HirExpressionKind::PointConstruct { .. } => {
                effect(checker, expr.span, "unapproved_effect");
            }
            HirExpressionKind::ShapedCompare(compare) => {
                self.walk_expr(checker, compare.operands.left());
                self.walk_expr(checker, compare.operands.right());
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                self.walk_expr(checker, start);
                self.walk_expr(checker, end);
                if let Some(step) = step {
                    self.walk_expr(checker, step);
                }
            }
            HirExpressionKind::Assign(target, value) => {
                self.walk_place(checker, target);
                self.walk_expr(checker, value);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            }
            | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                target,
                source,
                recovery,
                ..
            }) => {
                if recovery.is_some() {
                    effect(checker, expr.span, "alternate_exit");
                }
                self.walk_place(checker, target);
                self.walk_expr(checker, source);
                if let Some(recovery) = recovery {
                    self.walk_expr(checker, recovery);
                }
            }
            HirExpressionKind::Array(elements) => {
                if !self.machine.map_term {
                    effect(checker, expr.span, "host_allocation");
                }
                for element in elements {
                    match element {
                        HirArrayElement::Expr(inner) | HirArrayElement::Spread(inner) => {
                            self.walk_expr(checker, inner);
                        }
                        HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, value) in fields {
                    self.walk_expr(checker, value);
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for element in elements {
                    self.walk_expr(checker, element);
                }
            }
            HirExpressionKind::FormatCall(_, elements) => {
                effect(checker, expr.span, "host_io");
                for element in elements {
                    self.walk_expr(checker, element);
                }
            }
            HirExpressionKind::ReadLine => effect(checker, expr.span, "host_io"),
            // `¶` builds text, like `scriptum`.
            HirExpressionKind::Format { value, .. } => {
                effect(checker, expr.span, "host_io");
                self.walk_expr(checker, value);
            }
            HirExpressionKind::Assert(cond, message) => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, cond);
                if let Some(message) = message {
                    self.walk_expr(checker, message);
                }
            }
            HirExpressionKind::Panic(message) => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, message);
            }
            HirExpressionKind::Throw(value) => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsThrow,
                    expr.span,
                );
                self.walk_expr(checker, value);
            }
            HirExpressionKind::Handled { body, catch } => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
                    expr.span,
                );
                self.walk_block(checker, body);
                self.walk_cape(checker, catch);
            }
            // A trap inside a term body is an alternate-exit dataflow the
            // fold cannot host — same rejection class as cape.
            HirExpressionKind::Trap(body) => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
                    expr.span,
                );
                self.walk_block(checker, body);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
                    expr.span,
                );
                self.walk_block(checker, body);
                self.walk_expr(checker, default);
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                effect(checker, expr.span, "dynamic_function");
                for param in params {
                    if let Some(default) = &param.default {
                        self.walk_expr(checker, default);
                    }
                }
                self.walk_expr(checker, body);
            }
            HirExpressionKind::LegacySuspend(value) | HirExpressionKind::Yield(value) => {
                checker.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ReductionBodyForbidsYield,
                    expr.span,
                );
                self.walk_expr(checker, value);
            }
            HirExpressionKind::ReturnAwait(value) | HirExpressionKind::Await(value) => {
                effect(checker, expr.span, "async_posture");
                self.walk_expr(checker, value);
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                self.walk_expr(checker, source);
                if let Some(entries) = entries {
                    for field in entries {
                        self.walk_object_field(checker, field);
                    }
                }
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            }
            | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                source,
                recovery,
                ..
            }) => {
                if recovery.is_some() {
                    effect(checker, expr.span, "alternate_exit");
                }
                self.walk_expr(checker, source);
                if let Some(recovery) = recovery {
                    self.walk_expr(checker, recovery);
                }
            }
            HirExpressionKind::Route { opener, .. } => {
                effect(checker, expr.span, "host_runtime");
                if let Some(opener) = opener {
                    self.walk_expr(checker, opener);
                }
            }
            HirExpressionKind::Ref(_, operand) | HirExpressionKind::Deref(operand) => {
                effect(checker, expr.span, "address_taking");
                self.walk_expr(checker, operand);
            }
            HirExpressionKind::TypeCheck { expr: inner, .. } => {
                effect(checker, expr.span, "unapproved_effect");
                self.walk_expr(checker, inner);
            }
            HirExpressionKind::SpaceSpecialize { .. } => {}
        }
    }

    /// Branch conditions, handlers, and both bodies contribute in source order.
    fn walk_if(
        &mut self,
        checker: &mut TypeChecker<'_>,
        cond: &HirExpression,
        then_block: &HirBlock,
        catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
    ) {
        self.walk_expr(checker, cond);
        if let Some(catch) = catch {
            self.walk_cape(checker, catch);
        }
        self.walk_block(checker, then_block);
        if let Some(block) = else_block {
            self.walk_block(checker, block);
        }
    }

    /// Loop heads stay in the parent frame; only the body enters loop scope.
    fn walk_loop_head(
        &mut self,
        checker: &mut TypeChecker<'_>,
        sources: &[HirExpression],
        guard: Option<&radix_hir::HirLoopGuard>,
        filter: Option<&HirExpression>,
        body: &HirBlock,
    ) {
        for source in sources {
            self.walk_expr(checker, source);
        }
        if let Some(guard) = guard {
            self.walk_expr(checker, &guard.cond);
        }
        if let Some(filter) = filter {
            self.walk_expr(checker, filter);
        }
        self.walk_loop_block(checker, body);
    }

    /// Nested map reductions visit heads, but their body owns its returns.
    fn walk_reduction_head(&mut self, checker: &mut TypeChecker<'_>, head: TermReductionHead<'_>) {
        for stmt in head.prelude {
            self.walk_stmt(checker, stmt);
        }
        self.walk_expr(checker, head.source);
        for extra in head.lockstep {
            self.walk_expr(checker, &extra.source);
        }
        for expr in [head.group, head.filter, head.identity]
            .into_iter()
            .flatten()
        {
            self.walk_expr(checker, expr);
        }
    }

    /// Visit a shaped read without treating its coordinate tuple as an allocation.
    fn walk_index(
        &mut self,
        checker: &mut TypeChecker<'_>,
        object: &HirExpression,
        index: &HirExpression,
    ) {
        self.walk_expr(checker, object);
        // `x[[t, k]]` writes its coordinates as an array literal, but a tensor read
        // allocates nothing: walk the coordinates as the plain values they are.
        match (&index.kind, is_shaped_read(checker, object)) {
            (HirExpressionKind::Array(elements), true) => {
                for element in elements {
                    match element {
                        HirArrayElement::Expr(inner) => self.walk_expr(checker, inner),
                        HirArrayElement::Spread(inner) => {
                            if !self.machine.map_term {
                                effect(checker, inner.span, "host_allocation");
                            }
                            self.walk_expr(checker, inner);
                        }
                        HirArrayElement::Infer(_) => {}
                    }
                }
            }
            _ => self.walk_expr(checker, index),
        }
    }

    /// Assignment-target walk: a path here is a write, so a binding the body
    /// does not own is captured-state mutation; fields and indexes continue
    /// down the place chain, and anything else is an ordinary expression
    /// (checked for its effects by `walk_expr`).
    fn walk_place(&mut self, checker: &mut TypeChecker<'_>, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if !self.machine.admits_write(*def_id) {
                    effect(checker, expr.span, "captured_mut_host");
                }
            }
            HirExpressionKind::Field(object, _) => self.walk_place(checker, object),
            HirExpressionKind::Index(object, index) => {
                self.walk_place(checker, object);
                self.walk_expr(checker, index);
            }
            _ => self.walk_expr(checker, expr),
        }
    }

    /// Walk a `cape` clause: always refused inside a term body, but its
    /// block is still walked so effects inside it are not missed.
    fn walk_cape(&mut self, checker: &mut TypeChecker<'_>, cape: &HirCatch) {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ReductionBodyForbidsCatch,
            cape.span,
        );
        self.walk_block(checker, &cape.body);
    }

    /// Walk one `verte` object entry: computed keys and spreads are
    /// expressions, plain keys are not.
    fn walk_object_field(&mut self, checker: &mut TypeChecker<'_>, field: &HirObjectField) {
        match &field.key {
            HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
            HirObjectKey::Computed(expr) | HirObjectKey::Spread(expr) => {
                self.walk_expr(checker, expr);
            }
        }
        if let Some(value) = &field.value {
            self.walk_expr(checker, value);
        }
    }

    /// Walk a call: a static path callee is classified by role, anything
    /// else is a dynamic function call (an effect), then the arguments are
    /// walked for their own effects.
    fn walk_call(
        &mut self,
        checker: &mut TypeChecker<'_>,
        callee: &HirExpression,
        args: &[HirCallArg],
        span: Span,
    ) {
        let mapping_point = self.space_term
            && !checker.body.posture.is_device_function()
            && !checker.body.posture.is_nucleum_entry()
            && callee.ty.is_some_and(|ty| {
                let ty = checker
                    .types
                    .peel_access_marker(checker.resolve_inferred_type(ty))
                    .1;
                let Type::Point(space) = checker.types.get(ty) else {
                    return false;
                };
                let mut types = checker.types.clone();
                matches!(
                    radix_types::space_mapping::mapping_operands(space, &mut types),
                    Ok(Some(_))
                )
            });
        if mapping_point {
            self.walk_expr(checker, callee);
            for arg in args {
                self.walk_expr(checker, &arg.expr);
            }
            return;
        }
        match &callee.kind {
            HirExpressionKind::Path(def_id) if !self.machine.map_term => {
                Self::classify_callee(checker, *def_id, callee.ty, span)
            }
            HirExpressionKind::Path(_) => {}
            other => {
                if !self.machine.map_term && !matches!(other, HirExpressionKind::Error) {
                    effect(checker, span, "dynamic_function");
                }
                self.walk_expr(checker, callee);
            }
        }
        for arg in args {
            if matches!(
                arg.marker,
                Some(radix_hir::HirArgMarker::Mut | radix_hir::HirArgMarker::Own)
            ) {
                self.walk_place(checker, &arg.expr);
            } else {
                self.walk_expr(checker, &arg.expr);
            }
        }
    }

    /// Walk a method call: inlinable kernel methods, approved device
    /// intrinsics, and scalar float classification predicates are admitted;
    /// other kernels and host callables are context errors. The receiver and
    /// arguments are then walked for effects.
    fn walk_method_call(
        &mut self,
        checker: &mut TypeChecker<'_>,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        span: Span,
    ) {
        if self.machine.map_term {
            // Purity analysis classifies host callables for maps; the device
            // reduction whitelist does not apply to a host field map.
        } else if self.space_term && args.is_empty()
            && receiver.ty.is_some_and(|ty| {
                let ty = checker.types.peel_access_marker(checker.resolve_inferred_type(ty)).1;
                matches!(checker.types.get(ty), Type::Point(space)
                    if checker.types.space_ref_base_domain(space).is_some_and(|domain| domain.method(method).is_some()))
            })
        {
            // Space methods have already passed the expression-only, no-effects checker.
        } else if is_kernel_method(checker, receiver, method) {
            // A kernel the thread pass inlines into its caller is a term
            // function here; other kernels diagnose as entry callees.
            if !is_inlinable_method(checker, receiver, method) {
                context(checker, span, "entry_callee");
            }
        } else if !(is_allowed_device_method(checker.interner.map_or("", |i| i.resolve(method)))
            && is_device_value_type(receiver.ty.unwrap_or(checker.error_type), checker.types))
            && !is_float_classification_method(checker, receiver, method, args.len())
            && !is_direct_numeric_power_method(checker, receiver, method, args.len())
        {
            let namespace = match &receiver.kind {
                HirExpressionKind::Path(def) => checker
                    .resolver
                    .get_symbol(*def)
                    .filter(|symbol| symbol.kind == crate::SymbolKind::Module)
                    .map(|symbol| symbol.name),
                _ => None,
            };
            if let Some(namespace) = namespace {
                if checker
                    .resolver
                    .namespace_file_device_contract_canonical(namespace, method)
                    .is_some()
                {
                    context(checker, span, "entry_callee");
                } else if !checker
                    .resolver
                    .namespace_export_callable_discipline(namespace, method)
                    .is_some_and(|(_, pure, static_)| pure && static_)
                {
                    context(checker, span, "host_callable");
                }
            } else {
                let key = receiver
                    .ty
                    .and_then(|ty| struct_def_from_type(ty, checker.types))
                    .filter(|class| {
                        checker
                            .callables
                            .method_defs
                            .get(&(*class, method))
                            .is_some_and(|def| checker.callables.local_body_methods.contains(def))
                    })
                    .map(|class| {
                        crate::passes::callable_discipline::CallableKey::Method(class, method)
                    });
                let sig = receiver
                    .ty
                    .and_then(|ty| checker.lookup_method_signature(ty, method));
                Self::classify_host(checker, key, sig.as_ref(), span);
            }
        }
        self.walk_expr(checker, receiver);
        for arg in args {
            if matches!(
                arg.marker,
                Some(radix_hir::HirArgMarker::Mut | radix_hir::HirArgMarker::Own)
            ) {
                self.walk_place(checker, &arg.expr);
            } else {
                self.walk_expr(checker, &arg.expr);
            }
        }
    }

    /// Classify a resolved path using the collected device builtin, kernel, and inlining tables.
    ///
    /// Device builtins and kernels in `inlinable_kernels` pass here. Other kernels diagnose
    /// `entry_callee`; host calls require settled pure and static discipline.
    fn classify_callee(
        checker: &mut TypeChecker<'_>,
        def_id: DefId,
        callee_ty: Option<crate::TypeId>,
        span: Span,
    ) {
        if checker.resolver.gpu_builtin(def_id).is_some() {
            return;
        }
        if let Some((namespace, member)) = checker.resolver.selective_function_import(def_id) {
            if checker
                .resolver
                .namespace_file_device_contract_canonical(namespace, member)
                .is_some()
            {
                context(checker, span, "entry_callee");
            } else if !checker
                .resolver
                .namespace_export_callable_discipline(namespace, member)
                .is_some_and(|(_, pure, static_)| pure && static_)
            {
                context(checker, span, "host_callable");
            }
            return;
        }
        if checker.callables.kernel_defs.contains(&def_id) {
            // A kernel the thread pass inlines into its caller (public or
            // private) is a term function here; its body is proved
            // write-free after typecheck (`thread_independence`).
            if !checker.callables.inlinable_kernels.contains(&def_id) {
                context(checker, span, "entry_callee");
            }
        } else {
            let key = checker
                .callables
                .local_body_functions
                .contains(&def_id)
                .then_some(crate::passes::callable_discipline::CallableKey::Function(
                    def_id,
                ));
            let sig = checker
                .callables
                .functions
                .get(&def_id)
                .cloned()
                .or_else(|| {
                    callee_ty
                        .or_else(|| {
                            checker
                                .resolver
                                .get_symbol(def_id)
                                .and_then(|symbol| symbol.ty)
                        })
                        .and_then(|ty| match checker.types.get(ty) {
                            crate::Type::Func(sig) => Some(sig.clone()),
                            _ => None,
                        })
                });
            Self::classify_host(checker, key, sig.as_ref(), span);
        }
    }

    fn classify_host(
        checker: &mut TypeChecker<'_>,
        key: Option<crate::passes::callable_discipline::CallableKey>,
        sig: Option<&crate::FuncSig>,
        span: Span,
    ) {
        if let Some(key) = key {
            checker.callables.callable_coercions.push(
                crate::passes::callable_discipline::CallableCoercionObligation {
                    key,
                    require_pure: true,
                    require_static: true,
                    span,
                    issue: radix_diagnostics::DiagnosticId::ReductionBodyContext,
                },
            );
        } else if !sig.is_some_and(|sig| sig.is_pure && sig.is_static) {
            context(checker, span, "host_callable");
        }
    }
}

/// Append a `TypeMismatch` with issue `reducta_body_effect` and its machine-readable reason.
/// Used for both reduction and scan bodies; it neither stops the walk nor changes HIR.
fn effect(checker: &mut TypeChecker<'_>, span: Span, reason: &'static str) {
    checker.errors.push(
        SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ReductionBodyEffect,
            SemanticErrorKind::TypeMismatch,
            span,
        )
        .with_arg("reason", reason),
    );
}

/// Append a `TypeMismatch` with issue `reducta_body_context` and its call-context reason.
/// Used for both reduction and scan bodies; rejected callees do not prevent argument traversal.
fn context(checker: &mut TypeChecker<'_>, span: Span, reason: &'static str) {
    checker.errors.push(
        SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ReductionBodyContext,
            SemanticErrorKind::TypeMismatch,
            span,
        )
        .with_arg("reason", reason),
    );
}

/// Test whether the statically identified method belongs to a kernel definition.
///
/// Requires an annotated nominal receiver and a `(class, method)` set entry; missing
/// metadata returns false. The caller then tests the approved device-intrinsic subset
/// before reporting a host call; `false` alone is not rejection. This lookup does not
/// perform method typechecking.
fn is_kernel_method(checker: &TypeChecker<'_>, receiver: &HirExpression, method: Symbol) -> bool {
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Some(struct_def) = struct_def_from_type(receiver_ty, checker.types) else {
        return false;
    };
    checker
        .callables
        .kernel_methods
        .contains(&(struct_def, method))
}

/// Test whether the statically identified method belongs to `inlinable_kernels`.
///
/// Requires an annotated nominal receiver and a `(class, method)` definition-table entry;
/// missing metadata returns false. Does not establish body independence itself: the later
/// `thread_independence` pass owns that proof.
fn is_inlinable_method(
    checker: &TypeChecker<'_>,
    receiver: &HirExpression,
    method: Symbol,
) -> bool {
    receiver
        .ty
        .and_then(|ty| struct_def_from_type(ty, checker.types))
        .and_then(|class| checker.callables.method_defs.get(&(class, method)))
        .is_some_and(|def| checker.callables.inlinable_kernels.contains(def))
}

/// Test whether the call is a float classification predicate (`.finite()`, `.infinite()`,
/// `.nan()`) on a float receiver.
///
/// The registry row decides admission: only a `FloatClassification` row lowers to a lane-body
/// comparison, so the term body computes the predicate without a call. Receiver identity comes
/// from the annotated HIR type, and the lookup peels access markers and aliases to reach the
/// float row; a missing annotation declines instead of admitting by name.
fn is_float_classification_method(
    checker: &TypeChecker<'_>,
    receiver: &HirExpression,
    method: Symbol,
    arg_count: usize,
) -> bool {
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Some(interner) = checker.interner else {
        return false;
    };
    radix_intrinsics::lookup_method_for_type_id(
        receiver_ty,
        checker.types,
        interner.resolve(method),
        arg_count,
    )
    .is_some_and(|entry| {
        matches!(
            entry.mir_kind,
            radix_intrinsics::IntrinsicMirKind::FloatClassification(_)
        )
    })
}

/// Test whether the call is a direct numeric superscript power (`x²`, `x³`, `x⁻¹`, etc.)
/// resolved through `GLYPH_POWER_MARKER` on a numeric device scalar receiver.
///
/// Method-named `.power(n)` / `.potentia(n)` calls, non-scalar receivers (such as finite
/// space mappings or strings), and host-only `Rational` receivers remain rejected here.
fn is_direct_numeric_power_method(
    checker: &TypeChecker<'_>,
    receiver: &HirExpression,
    method: Symbol,
    arg_count: usize,
) -> bool {
    if arg_count != 1 {
        return false;
    }
    let Some(interner) = checker.interner else {
        return false;
    };
    if interner.resolve(method) != radix_semantic_core::passes::shared::GLYPH_POWER_MARKER {
        return false;
    }
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let mut payload_ty = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(receiver_ty))
        .1;
    while let Type::Alias(_, inner) = checker.types.get(payload_ty) {
        payload_ty = *inner;
    }
    if matches!(checker.types.get(payload_ty), Type::Rational)
        || !is_numeric_scalar(checker.types, payload_ty)
    {
        return false;
    }
    radix_intrinsics::lookup_method_for_type_id(payload_ty, checker.types, "power", arg_count)
        .is_some_and(|entry| {
            entry.receiver == radix_intrinsics::IntrinsicReceiver::Numeric
                && radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                    == Some(radix_intrinsics::IntrinsicId::Power)
        })
}

/// Whether `object` is a tensor or matrix, so `object[[…]]` is an element read whose
/// coordinate list is plain values rather than an allocated array.
fn is_shaped_read(checker: &TypeChecker<'_>, object: &HirExpression) -> bool {
    let Some(ty) = object.ty else {
        return false;
    };
    let ty = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(ty))
        .1;
    matches!(checker.types.get(ty), Type::Tensor(..) | Type::Matrix(..))
}
