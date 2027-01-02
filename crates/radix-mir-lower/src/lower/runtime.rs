//! Analyzed HIR calls, runtime intrinsics, and their supporting MIR control flow.
//!
//! Owns calls, shaped arithmetic, diagnostics, formatting, conversions, conversations, and checked
//! helpers. Expression dispatch lives in `expr.rs`, aggregates in `aggregate.rs`, registered rows
//! in `conversio_route.rs`, and list loops in `collection_higher_order.rs`.
//!
//! This file keeps the method-call and call dispatchers and their lookup facts; children in
//! `runtime/` extend `FunctionBuilder` by concern: `shape`, `call`, `collection_methods`,
//! `linalg`, `numeric`, `sermo`, `scribe`, `conversio`, and `tensor_conversio`.
//!
//! Entry requires analyzed HIR with matching type/symbol arenas and context facts for signatures,
//! imports, methods, tensor policies, and shape obligations. Operands must be available at the
//! current frontier; receiver offsets map source parameters to ABI operands. Emission extends
//! function-local storage/CFG and cached synthetic functions. Custom tensor policies enqueue
//! fixups in the shared mutex-protected pending table. Conversion defaults evaluate in the caller
//! and cross helper boundaries as parameters, never as references to caller-local storage.
//!
//! Calls yield temps or unit for canonical `vacuum`; failable calls construct `TryCall` edges.
//! Generic `ShapeSize` terms await finalization in `lower.rs` and `monomorphize.rs`.
//! `lower_analyzed_unit` validates completed MIR before publication; emission here is not proof.
//!
//! Missing facts and unsupported forms append `MirError`; partial state is not rolled back or
//! published on error. `None` can also mean divergence or a probe's no-match result. Arena IDs
//! and acyclic type/index graphs are trusted. Emitted I/O, diagnostics, and panics are data only:
//! lowering neither reads files nor launches processes nor executes runtime effects.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirCallArg;
use radix_mir::lane_op::stored_lane;
use radix_semantic_core::IndexExpr;
use radix_semantic_core::lista_tensor_conversio::{
    ListaToTensorShape, analyze_rectangular_lista_literal, flat_literal_adopts_tensor_element, lista_numerus_type,
    padded_literal_facts, resolve_bounded_lista_padded_shape, resolve_lista_to_tensor_shape,
    validate_lista_to_tensor_source,
};

mod call;
mod collection_methods;
mod conversion;
mod linalg;
mod numeric;
mod scribe;
mod shape;

/// Resolved sort direction for a list `ordina` / `ordinata` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ListSortDirection {
    Ascending,
    Descending,
    /// Unspecialized enclosing `via Dir` parameter inside a generic template.
    Forwarded(Symbol),
}

/// Resolved layout policy for a tensor `.rope<size D[, via Layout]>` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorRopeLayout {
    Interleaved,
    Half,
    /// Unspecialized enclosing `via Layout` parameter inside a generic template.
    Forwarded(Symbol),
}

/// Resolved mask policy for a tensor `.softmax[<via Mask>]` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorSoftmaxMask {
    Full,
    Causal,
    /// Unspecialized enclosing `via Mask` parameter inside a generic template.
    Forwarded(Symbol),
}
mod tensor_conversion;
mod text_methods;

/// Resolve a canonical rope layout policy word (`interleaved` or `half`).
pub(super) fn rope_layout_op(layout: &str) -> Option<MirCollectionOp> {
    match radix_lexer::KeywordId::from_canonical_key(layout) {
        Some(radix_lexer::KeywordId::Interleaved) => Some(MirCollectionOp::TensorRope),
        Some(radix_lexer::KeywordId::Half) => Some(MirCollectionOp::TensorRopeHalf),
        _ => None,
    }
}

/// Resolve a canonical softmax mask policy word (`full` or `causal`).
pub(super) fn softmax_mask_op(mask: &str, base: MirCollectionOp) -> Option<MirCollectionOp> {
    match radix_lexer::KeywordId::from_canonical_key(mask) {
        Some(radix_lexer::KeywordId::Full) => Some(base),
        Some(radix_lexer::KeywordId::Causal) => Some(MirCollectionOp::TensorCausalMaskedSoftmax),
        _ => None,
    }
}

pub(super) fn attention_error(span: Span, issue: &str) -> MirError {
    MirError { message: issue.to_owned(), issue: issue.to_owned(), span, definition_span: None }
}

/// What hoisting a method-call receiver ahead of its callback produced.
enum ReceiverHoist {
    /// The receiver can be evaluated where it is written: the callback is inline, or the receiver
    /// has no effect.
    InPlace,
    /// The receiver was lowered into a fresh local, whose path stands in for it. The caller removes
    /// the binding when the call is lowered.
    Hoisted { receiver: HirExpression, def: DefId },
}

/// Whether a shape relation belongs to the return expression identified by `expression`.
///
/// The number is the analyzed `HirId.0`, not a MIR value ID. Both relation indices must belong
/// to `types`. A relation is retained if either side mentions this expression, or neither side
/// mentions any expression source. A relation mentioning only other expressions is excluded.
/// Affine bases, division numerators, and tuples are searched recursively; the boundary tag is
/// not checked here. This is a relevance filter, not a proof that either extent is available.
///
/// # Panics
/// Panics on an out-of-range index in `types`; cyclic index graphs are not supported.
pub fn shape_relation_applies_to_return(types: &TypeTable, relation: &ShapeRelation, expression: u32) -> bool {
    /// Search only expression-backed runtime extents, including those nested in index arithmetic.
    fn mentions_expression(types: &TypeTable, index: IndexId, expression: u32) -> bool {
        match types.get_index(index) {
            IndexExpr::Runtime(
                RuntimeExtentId::ScalarExpression { expression: source }
                | RuntimeExtentId::ExpressionAxis { expression: source, .. }
                | RuntimeExtentId::ExpressionFieldAxis { expression: source, .. },
            ) => *source == expression,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                mentions_expression(types, *base, expression)
            }
            IndexExpr::Divide { numerator, .. } => mentions_expression(types, *numerator, expression),
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| mentions_expression(types, *dimension, expression)),
            _ => false,
        }
    }

    /// Distinguish universally applicable relations from ones tied to another return expression.
    fn has_expression_source(types: &TypeTable, index: IndexId) -> bool {
        match types.get_index(index) {
            IndexExpr::Runtime(
                RuntimeExtentId::ScalarExpression { .. }
                | RuntimeExtentId::ExpressionAxis { .. }
                | RuntimeExtentId::ExpressionFieldAxis { .. },
            ) => true,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => has_expression_source(types, *base),
            IndexExpr::Divide { numerator, .. } => has_expression_source(types, *numerator),
            IndexExpr::Tuple(dimensions) => dimensions
                .iter()
                .any(|dimension| has_expression_source(types, *dimension)),
            _ => false,
        }
    }

    mentions_expression(types, relation.left, expression)
        || mentions_expression(types, relation.right, expression)
        || (!has_expression_source(types, relation.left) && !has_expression_source(types, relation.right))
}

/// Per-builder cache identity for a synthetic helper's body and signature.
///
/// Types and symbols use the lowering arenas; context and device role are fixed within the cache.
/// Equal keys reuse a function ID, including the first site's span, rather than cloning a helper.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum SyntheticHelperKey {
    /// Strict positional or keyed lookup guarded before reading.
    CheckedAt {
        /// True for map/ledger membership; false for a numeric bounds check.
        keyed: bool,
        /// Receiver, then index/key type in ABI order.
        params: [MirType; 2],
        /// Strict element type returned on success.
        return_ty: MirType,
        /// Alternate-exit payload type, currently text.
        error_ty: MirType,
    },
    /// Tensor/matrix access guarded by rank and per-axis checks.
    CheckedTensor {
        /// `TensorGet` or `TensorSet`.
        op: MirCollectionOp,
        /// Receiver, coordinate list, then value type for stores only.
        params: Vec<MirType>,
        /// Read result, or vacuum for a store.
        return_ty: MirType,
        /// Invalid-index error type.
        error_ty: MirType,
    },
    /// Runtime conversion isolated behind a function error channel.
    Conversion {
        flavor: MirConversionFlavor,
        /// ABI types: source, optional runtime shape, then flattened declared defaults; not empty.
        params: Vec<MirType>,
        /// Semantic conversion target, distinct from a nullable result carrier.
        target: TypeId,
        /// Interned conversion modifiers in authored order; empty means none.
        conversion_params: Vec<Symbol>,
        /// Ordered struct IDs and field name/type pairs; empty means no declared defaults.
        /// Values are call arguments, not part of cache identity.
        struct_defaults: Vec<(DefId, Vec<(Symbol, MirType)>)>,
        /// Analyzed success carrier, which may be nullable rather than identical to `target`.
        return_ty: MirType,
        /// Helper's failure payload type.
        error_ty: MirType,
    },
    /// Fixed-capacity append whose intrinsic failure crosses an error channel.
    BoundedAppend {
        /// Access-peeled receiver type; the parameter is a mutable borrow.
        receiver_ty: MirType,
        /// Owned appended value's type.
        item_ty: MirType,
        /// Vacuum success result.
        return_ty: MirType,
        /// Capacity-failure payload type.
        error_ty: MirType,
    },
    /// Append/removal that checks a live-length limit before mutation.
    RangedList {
        /// `Append`, `RemoveFirst`, or `RemoveLast`.
        op: MirCollectionOp,
        /// Access-peeled list type, borrowed mutably.
        receiver_ty: MirType,
        /// Appended item type; `None` for removals with no item parameter.
        item_ty: Option<MirType>,
        /// Maximum for append, minimum for removal, measured in elements.
        limit: u64,
        /// Vacuum for append; the analyzed removal carrier otherwise.
        return_ty: MirType,
        /// Length-violation payload type.
        error_ty: MirType,
    },
    /// Unpadded flat-list tensor construction with a recoverable count check.
    TensorFromFlat {
        /// Flat element-list parameter type.
        flat_ty: MirType,
        /// Integer-list shape parameter type.
        shape_ty: MirType,
        /// Constructed tensor type.
        return_ty: MirType,
        /// Count-mismatch payload type.
        error_ty: MirType,
    },
    /// Tensor axis-zero window checked before the bare view operation.
    CheckedTensorSlice {
        /// Receiver, start, end, and optional positive step in method-call ABI order.
        params: Vec<MirType>,
        /// Tensor view returned on success.
        return_ty: MirType,
        /// Formatted requested-bounds/axis-length payload.
        error_ty: MirType,
    },
    /// Checked scalar arithmetic method (`divisa`, `modulata`, `potentia`, `sinistrata`, `dextrata`,
    /// and their in-place twins) returning failure on the error channel.
    ScalarArith {
        /// Scalar arithmetic operation.
        op: numeric::ScalarArithOp,
        /// Access-peeled receiver type.
        receiver_ty: MirType,
        /// Argument type (divisor, exponent, or shift count).
        arg_ty: MirType,
        /// Operation result type.
        return_ty: MirType,
        /// Error payload type (`textus`).
        error_ty: MirType,
    },
    /// Infallible host floating-point `power` helper keyed by carrier type.
    FloatPow { ty: MirType },
    /// Byte view whose bounds check runs inside the runtime view call.
    ByteView {
        /// Receiver, then offset type in ABI order.
        params: [MirType; 2],
        /// Read-only sized view returned on success.
        return_ty: MirType,
        /// Alternate-exit payload type.
        error_ty: MirType,
    },
    /// Slice/prefix whose bounds are checked before a trimming runtime op.
    CheckedTrim {
        /// `Slice` or `Take`.
        op: MirCollectionOp,
        /// Receiver and bounds: three types for slice, two for prefix.
        params: Vec<MirType>,
        /// Trimmed collection result type.
        return_ty: MirType,
        /// Formatted bounds-failure payload type.
        error_ty: MirType,
    },
}

/// Already evaluated operands and the selected handler for a runtime conversion helper.
struct HandledConversio<'a> {
    flavor: MirConversionFlavor,
    /// Source operand, lowered before any helper call.
    source: MirOperand,
    /// Byte-to-tensor shape and its type; `None` omits the second operand/parameter.
    shape: Option<(MirOperand, MirType)>,
    /// Operand type after access peeling or literal materialization.
    source_ty: MirType,
    /// Whether the source is a direct `ad` route served by a handler this module
    /// can see: the checker then routes a `sermo` materialization's failure
    /// through the text channel (`check_sermo_failure_channel`'s `faber_served`)
    /// instead of `valor`.
    faber_served: bool,
    /// Target in the builder's semantic arena.
    target: TypeId,
    /// Interned conversion modifiers; empty means none.
    params: &'a [Symbol],
    /// Analyzed success carrier for the call destination.
    return_ty: MirType,
    /// Caller-evaluated field defaults; empty means none. Remapped to helper parameters on emission.
    struct_defaults: Vec<MirStructFieldDefaults>,
    /// Selected handler's error type, destination, and continuation; used without trap selection.
    handler: HandlerContext,
    /// Source conversion span used for generated MIR.
    span: Span,
}

impl FunctionBuilder<'_> {
    /// Lower postfix imaginary rotation (`x ⅈ`, `__faber_glyph_imaginary`).
    ///
    /// Float receiver `b : T` constructs `complex<T>` `[0.0, b]`; complex receiver
    /// `z : complex<T>` materializes `z` once and constructs `[-z.im, z.re]`.
    /// Unsupported or unresolved types return `None` without emitting partial MIR.
    fn lower_imaginary_postfix(&mut self, receiver: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let receiver_ty = self.types.peel_access_marker(receiver.ty?).1;
        let result_ty = self.types.peel_access_marker(expr.ty?).1;
        let component = self.types.complex_component(result_ty)?;
        if !matches!(radix_types::validate_complex_component(self.types, component), Ok(Some(_))) {
            return None;
        }
        let complex_receiver = self.types.complex_component(receiver_ty);
        let input_component = complex_receiver.unwrap_or(receiver_ty);
        if !self.types.equals(input_component, component) {
            return None;
        }
        let operand = self.lower_expr_value(receiver)?;
        let component_ty = MirType::semantic(component);
        let (real, imag) = if complex_receiver.is_some() {
            let place = self.materialize_operand_place(operand, MirType::semantic(receiver_ty), receiver.span);
            let mut real_place = place.clone();
            real_place
                .projections
                .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Real));
            let mut imag_place = place;
            imag_place
                .projections
                .push(MirProjection::ComplexPart(radix_mir::MirComplexPart::Imag));
            let negated = self.assign_temp(
                MirValueKind::Unary { op: MirUnOp::Neg, operand: MirOperand::Place(imag_place) },
                component_ty,
                expr.span,
            );
            (negated, MirOperand::Place(real_place))
        } else {
            let zero = self.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                component_ty,
                expr.span,
            );
            (zero, operand)
        };
        Some(self.construct_temp(
            MirAggregateKind::Complex,
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(real), MirAggregateItem::Operand(imag)]),
            MirType::semantic(result_ty),
            expr.span,
        ))
    }

    /// Lower argument expressions in order, preserving contextual scalar constant types.
    ///
    /// Caller selects positions; names/spread/access flags are ignored. Empty input yields an empty
    /// vector; failed/divergent children return `None`, retaining earlier emission.
    pub(super) fn lower_hir_call_args(&mut self, args: &[HirCallArg]) -> Option<Vec<MirOperand>> {
        self.begin_witness_call_frame();
        let mut lowered = Vec::with_capacity(args.len());
        for (ordinal, arg) in args.iter().enumerate() {
            self.set_witness_call_argument(u32::try_from(ordinal).unwrap_or(u32::MAX));
            let Some(value) = self.lower_marked_call_arg(arg) else {
                self.end_witness_call_frame();
                return None;
            };
            lowered.push(value);
        }
        self.end_witness_call_frame();
        Some(lowered)
    }

    /// Resolve a method call and write back nullable receiver assertions only for registry mutations.
    ///
    /// Requires analyzed receiver/result types and canonical symbols. The inner dispatcher selects
    /// definition, bound, union, provider, callable-field, or intrinsic routes. `conversion` is the
    /// optional error row for definition/value calls. Other assertions are discarded; `None` means
    /// no value, and unsupported methods diagnose.
    /// Whether `ty` is an OCP exponent-only binary float (`M == 0`, bare, aliased,
    /// policy-wrapped, or ranged), which encodes only finite powers of two and NaN
    /// and has no infinity bit pattern.
    fn is_exponent_only_float(&self, ty: TypeId) -> bool {
        let width = match self.normalized_type(ty) {
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. } => *width,
            _ => return false,
        };
        width
            .float_format()
            .is_some_and(radix_types::FloatFormat::is_exponent_only)
    }

    /// Lower `x.finite()`, `x.infinite()`, or `x.nan()` on a float scalar with
    /// single evaluation of the receiver across host and device/kernel paths.
    fn lower_float_classification(
        &mut self,
        predicate: radix_types::FloatClassification,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        span: Span,
    ) -> Option<MirOperand> {
        let value = self.lower_expr_value(receiver)?;
        let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
        let payload_ty = self.method_receiver_payload_id(receiver_ty);
        // EDGE: OCP exponent-only formats (`M == 0`, e.g. `float[0, 8, 0]` / `UE8M0`
        // and signed `float[1, E, 0]`) have no infinity encoding: materializing
        // `f64::INFINITY` at `payload_ty` rounds to NaN (or clamps on `saturating`),
        // turning every `abs(x) < inf` check false. Every bit pattern is either
        // finite (`x == x`) or NaN (`x != x`), and never infinite.
        let exponent_only = self.is_exponent_only_float(payload_ty);
        match predicate {
            radix_types::FloatClassification::Nan => {
                Some(self.binary_temp(MirBinOp::NotEq, value.clone(), value, bool_ty, span))
            }
            radix_types::FloatClassification::Finite if exponent_only => {
                Some(self.binary_temp(MirBinOp::Eq, value.clone(), value, bool_ty, span))
            }
            radix_types::FloatClassification::Infinite if exponent_only => {
                Some(MirOperand::Constant(MirConstant::Bool(false)))
            }
            radix_types::FloatClassification::Finite | radix_types::FloatClassification::Infinite => {
                let receiver_mir_ty = MirType::semantic(payload_ty);
                let abs_val = self.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::Absolute),
                    vec![value],
                    receiver_mir_ty,
                    span,
                );
                let raw_inf = MirOperand::Constant(MirConstant::Float(f64::INFINITY));
                let inf = match self.sized_fractus_literal_ty(Some(payload_ty)) {
                    Some(ty) => self.assign_temp(MirValueKind::Operand(raw_inf), ty, span),
                    None => raw_inf,
                };
                let op = if matches!(predicate, radix_types::FloatClassification::Finite) {
                    MirBinOp::Lt
                } else {
                    MirBinOp::GtEq
                };
                Some(self.binary_temp(op, abs_val, inf, bool_ty, span))
            }
        }
    }

    pub(super) fn lower_space_count_constant(
        &mut self,
        count: &radix_types::space_count::SpaceCount,
        ty: MirType,
        span: Span,
    ) -> MirOperand {
        if let Some(value) = count.to_u128().and_then(|n| i64::try_from(n).ok()) {
            return MirOperand::Constant(MirConstant::Int(value));
        }
        let value = MirOperand::Constant(super::inf_literal_constant(&count.to_string()));
        self.assign_temp(MirValueKind::Operand(value), ty, span)
    }

    pub(super) fn lower_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if receiver
            .ty
            .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
            && let Some(arg) = args.first()
            && arg
                .expr
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::Space(_)))
            && let Some(interner) = self.context.interner
        {
            let relation = match interner.resolve(method) {
                "subset" | "__faber_glyph_inclusion:subset" => Some(radix_types::space::SpaceRelation::Subset),
                "subseteq" | "__faber_glyph_inclusion:subseteq" => Some(radix_types::space::SpaceRelation::SubsetEq),
                "supset" | "__faber_glyph_inclusion:supset" => Some(radix_types::space::SpaceRelation::Superset),
                "supseteq" | "__faber_glyph_inclusion:supseteq" => Some(radix_types::space::SpaceRelation::SupersetEq),
                _ => None,
            };
            if let Some(relation) = relation {
                return self.lower_space_relation(receiver, &arg.expr, relation, expr);
            }
        }
        if let Some(ty) = receiver.ty
            && let Type::Space(def_id) = self
                .normalized_type(self.method_receiver_payload_id(ty))
                .clone()
        {
            let name = self.resolve_method_name(method)?.to_owned();
            if let Some(binder_spec) = self.types.space_binder(def_id) {
                match binder_spec.op {
                    radix_syntax::SpaceBinderOp::Product => {
                        if name == "ordinalis" {
                            let [arg] = args else {
                                self.errors
                                    .push(MirError::validation(expr.span, "section point ordinal arity mismatch"));
                                return None;
                            };
                            return self.lower_mapping_inverse(&arg.expr, expr);
                        }
                        if name == "longitudo" {
                            let layout =
                                self.section_layout_checked(&radix_types::SpaceRef::Named(def_id), expr.span)?;
                            let Some(count) = layout.total_count else {
                                self.errors.push(MirError::not_yet(
                                    expr.span,
                                    "section count is unavailable for numeric materialization",
                                ));
                                return None;
                            };
                            let ty = self.expr_ty(expr)?;
                            return Some(self.lower_space_count_constant(&count, ty, expr.span));
                        }
                    }
                    radix_syntax::SpaceBinderOp::Sum => match name.as_str() {
                        "longitudo" => return self.lower_dependent_sum_length(def_id, expr),
                        "ordinalis" => {
                            let [arg] = args else {
                                self.errors
                                    .push(MirError::validation(expr.span, "dependent sum ordinal arity mismatch"));
                                return None;
                            };
                            return self.lower_dependent_sum_ordinal(
                                &radix_types::SpaceRef::Named(def_id),
                                &arg.expr,
                                expr,
                            );
                        }
                        _ => {}
                    },
                }
                self.errors
                    .push(MirError::not_yet(expr.span, "dependent binder space introspection"));
                return None;
            }
            if self.types.space_mapping(def_id).is_some() || self.types.space_relation(def_id).is_some() {
                if name == "ordinalis" {
                    let [arg] = args else {
                        self.errors
                            .push(MirError::validation(expr.span, "mapping point ordinal arity mismatch"));
                        return None;
                    };
                    return self.lower_mapping_inverse(&arg.expr, expr);
                }
                if !matches!(name.as_str(), "capacitas" | "longitudo") {
                    self.errors
                        .push(MirError::not_yet(expr.span, "unsupported mapping-space operation"));
                    return None;
                }
                // Generic specialization can append index terms; keep this lowering's
                // immutable type table intact while resolving the count.
                let mut scratch = self.types.clone();
                let count = match radix_types::space_mapping::numeric_count(
                    &radix_types::SpaceRef::Named(def_id),
                    &mut scratch,
                ) {
                    Ok(count) => count,
                    Err(_) => {
                        self.errors.push(MirError::not_yet(
                            expr.span,
                            "mapping-space count is unavailable for numeric materialization",
                        ));
                        return None;
                    }
                };
                let ty = self.expr_ty(expr)?;
                return Some(self.lower_space_count_constant(&count, ty, expr.span));
            }
            if self.is_dependent_space_expr(receiver) {
                return self.lower_dependent_space_method(receiver, method, expr);
            }
            let Some(spec) = self.types.space_domain(def_id).cloned() else {
                self.errors
                    .push(MirError::not_yet(expr.span, "space introspection requires a concrete domain"));
                return None;
            };
            let ty = self.expr_ty(expr)?;
            return match name.as_str() {
                "rank" => Some(MirOperand::Constant(MirConstant::Int(i64::try_from(spec.axes.len()).ok()?))),
                "capacitas" => {
                    self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                    let count = spec.capacity(self.types).ok().flatten();
                    match count {
                        Some(count) => Some(self.lower_space_count_constant(&count, ty, expr.span)),
                        None if radix_types::space::SpaceWideExtentLayout::has_mapping_axis(&spec, self.types) => {
                            let mut scratch = self.types.clone();
                            match radix_types::space_mapping::numeric_count(
                                &radix_types::SpaceRef::Named(def_id),
                                &mut scratch,
                            ) {
                                Ok(count) => Some(self.lower_space_count_constant(&count, ty, expr.span)),
                                Err(_) => {
                                    self.errors.push(MirError::not_yet(
                                        expr.span,
                                        "space capacity requires a concrete domain",
                                    ));
                                    None
                                }
                            }
                        }
                        None => {
                            self.errors
                                .push(MirError::not_yet(expr.span, "space capacity requires a concrete domain"));
                            None
                        }
                    }
                }
                "shape" => {
                    self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                    let Some(extents) = spec.concrete_shape(self.types).ok().flatten() else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space shape requires a concrete domain"));
                        return None;
                    };
                    let fields = extents
                        .iter()
                        .map(|extent| {
                            i64::try_from(*extent)
                                .ok()
                                .map(|n| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n))))
                        })
                        .collect::<Option<Vec<_>>>();
                    let Some(fields) = fields else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space extent exceeds host index range"));
                        return None;
                    };
                    Some(self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(fields),
                        ty,
                        expr.span,
                    ))
                }
                "longitudo" => {
                    let Ok(count) = spec.cardinality(self.types) else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space cardinality could not be computed"));
                        return None;
                    };
                    match count.exact() {
                        Some(count) => {
                            self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                            Some(self.lower_space_count_constant(count, ty, expr.span))
                        }
                        None => {
                            if radix_types::space::SpaceWideExtentLayout::has_mapping_axis(&spec, self.types) {
                                let mut scratch = self.types.clone();
                                if let Ok(count) = radix_types::space_mapping::numeric_count(
                                    &radix_types::SpaceRef::Named(def_id),
                                    &mut scratch,
                                ) {
                                    self.emit_space_axis_uniqueness_checks(&spec.axes, expr.span)?;
                                    return Some(self.lower_space_count_constant(&count, ty, expr.span));
                                }
                            }
                            let descriptor = match super::space::SpaceLoweringDescriptor::from_spec(&spec, self.types) {
                                Ok(descriptor) => descriptor,
                                Err(_) => {
                                    self.errors.push(MirError::not_yet(
                                        expr.span,
                                        "deferred space cardinality exceeds host traversal limits",
                                    ));
                                    return None;
                                }
                            };
                            self.lower_space_cardinality(&descriptor, expr)
                        }
                    }
                }
                "ordinalis" | "indices" => {
                    let [arg] = args else {
                        self.errors
                            .push(MirError::validation(expr.span, "space point query arity mismatch"));
                        return None;
                    };
                    self.lower_space_point_query_dispatch(&spec, &arg.expr, expr, name == "indices")
                }
                _ => {
                    self.errors
                        .push(MirError::not_yet(expr.span, "unsupported space method"));
                    None
                }
            };
        }
        if let Some(ty) = receiver.ty
            && let Type::Point(space_ref) = self
                .normalized_type(self.method_receiver_payload_id(ty))
                .clone()
        {
            if let Some(name) = self.resolve_method_name(method).map(str::to_owned) {
                if radix_types::space_mapping::is_direct_relation_ref(&space_ref, self.types) {
                    match name.as_str() {
                        "ordinalis" if args.is_empty() => {
                            return self.lower_mapping_inverse(receiver, expr);
                        }
                        "paria" if args.is_empty() => {
                            return self.lower_relation_pairs(receiver, expr);
                        }
                        "fibra_sinistra" if args.len() == 1 => {
                            return self.lower_relation_fiber(receiver, &args[0].expr, &space_ref, false, expr);
                        }
                        "fibra_dextra" if args.len() == 1 => {
                            return self.lower_relation_fiber(receiver, &args[0].expr, &space_ref, true, expr);
                        }
                        "conversa" if args.is_empty() => {
                            return self.lower_relation_converse(receiver, &space_ref, expr);
                        }
                        "unio" | "intersectio" | "differentia" if args.len() == 1 => {
                            return self.lower_relation_pointwise(
                                receiver,
                                &args[0].expr,
                                &space_ref,
                                name.as_str(),
                                expr,
                            );
                        }
                        "compone" => {
                            return self.lower_relation_composition(receiver, args, expr);
                        }
                        _ => {}
                    }
                }
                if name == "fibra_dextra"
                    && args.len() == 1
                    && radix_types::space_mapping::is_mapping_ref(&space_ref, self.types)
                {
                    return self.lower_mapping_right_fiber(receiver, &args[0].expr, &space_ref, expr);
                }
                if matches!(name.as_str(), "power" | radix_semantic_core::passes::shared::GLYPH_POWER_MARKER)
                    && args.len() == 1
                    && radix_types::space_mapping::is_mapping_ref(&space_ref, self.types)
                {
                    return self.lower_mapping_power(receiver, &args[0].expr, &space_ref, expr);
                }
                if args.is_empty() && matches!(name.as_str(), "ordinalis" | "indices" | "paria") {
                    if self.types.is_dependent_sum_ref(&space_ref) {
                        if name == "ordinalis" {
                            return self.lower_dependent_sum_ordinal(&space_ref, receiver, expr);
                        }
                        self.errors
                            .push(MirError::not_yet(expr.span, "dependent sum point query"));
                        return None;
                    }
                    if radix_types::space_mapping::is_mapping_ref(&space_ref, self.types)
                        || radix_types::space_mapping::is_direct_relation_ref(&space_ref, self.types)
                        || radix_types::space_mapping::is_product_binder_ref(&space_ref, self.types)
                    {
                        if name == "ordinalis" {
                            return self.lower_mapping_inverse(receiver, expr);
                        }
                        self.errors
                            .push(MirError::not_yet(expr.span, "unsupported mapping-space operation"));
                        return None;
                    }
                    if name == "paria" {
                        self.errors
                            .push(MirError::not_yet(expr.span, "relation pairs require a direct relation point"));
                        return None;
                    }
                    let Ok(Some(domain)) = self.types.resolve_space_ref_domain_readonly(&space_ref) else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "space point query requires a concrete domain"));
                        return None;
                    };
                    return self.lower_space_point_query_dispatch(&domain, receiver, expr, name == "indices");
                }
            }
            if let Ok(Some(domain)) = self.types.resolve_space_ref_domain_readonly(&space_ref)
                && let Some(axis) = domain.axis(method)
                && let Type::Point(axis_space) = self.normalized_type(axis.ty).clone()
                && radix_types::space_mapping::mapping_operands(&axis_space, &mut self.types.clone())
                    .ok()
                    .flatten()
                    .is_some()
            {
                if self.is_device_lowering() {
                    self.errors
                        .push(MirError::not_yet(expr.span, "device mapping application"));
                    return None;
                }
                let mut field = if matches!(receiver.kind, HirExpressionKind::Index(..)) {
                    let recv_ty = MirType::semantic(self.method_receiver_payload_id(ty));
                    let recv = self.lower_expr_value(receiver)?;
                    self.assign_temp_place(MirValueKind::Operand(recv), recv_ty, receiver.span)
                } else {
                    self.lower_projectable_place(receiver)?
                };
                field.projections.push(MirProjection::Field(axis.name));
                return self.lower_mapping_application_operand(
                    MirOperand::Place(field),
                    MirType::semantic(axis.ty),
                    args,
                    expr,
                );
            }
            if let Ok(Some(domain)) = self.types.resolve_space_ref_domain_readonly(&space_ref)
                && let Some(spec) = domain.method(method)
            {
                let frozen = Arc::clone(&self.context.frozen);
                let Some(body) = frozen.space_method(spec.def_id) else {
                    self.errors
                        .push(MirError::not_yet(expr.span, "point method body"));
                    return None;
                };
                let params = frozen.space_method_params(spec.def_id);
                let mut size_values = Vec::new();
                for (name, index) in &spec.size_bindings {
                    let Some(param) = params.iter().find(|param| param.name == *name) else {
                        self.errors
                            .push(MirError::validation(expr.span, "point method size parameter"));
                        return None;
                    };
                    let value = match radix_types::evaluate_index_dimension(*index, self.types) {
                        Ok(Some(value)) => MirOperand::Constant(MirConstant::UInt(value)),
                        Ok(None) if !index_contains_runtime_extent(self.types, *index, &mut FxHashSet::default()) => {
                            MirOperand::Constant(MirConstant::ShapeSize { shape: *index, axis: None })
                        }
                        _ => continue,
                    };
                    size_values.push((param.def_id, value));
                }
                let cache = self.space_projection_caches.get(&expr.id).copied();
                let cache_join = if let Some(cache) = cache {
                    let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
                    let hit = self.binary_temp(
                        MirBinOp::Lt,
                        MirOperand::Place(MirPlace::local(cache.index)),
                        MirOperand::Place(MirPlace::local(cache.end)),
                        boolean,
                        expr.span,
                    );
                    let hit_block = self.fresh_block(expr.span);
                    let miss_block = self.fresh_block(expr.span);
                    let join_block = self.fresh_block(expr.span);
                    self.terminate_current(
                        MirTerminatorKind::Branch { condition: hit, then_block: hit_block, else_block: miss_block },
                        expr.span,
                    );
                    self.switch_to(hit_block);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), expr.span);
                    self.switch_to(miss_block);
                    Some((cache, join_block))
                } else {
                    None
                };
                let lane_point = match receiver.kind {
                    HirExpressionKind::Path(binding)
                        if domain.axes.iter().all(|axis| {
                            self.device
                                .lane_point_fields
                                .contains_key(&(binding, axis.name))
                        }) =>
                    {
                        Some(binding)
                    }
                    _ => None,
                };
                let place = if lane_point.is_none() {
                    let recv = self.lower_expr_value(receiver)?;
                    let recv_ty = MirType::semantic(ty);
                    Some(self.assign_temp_place(MirValueKind::Operand(recv), recv_ty, receiver.span))
                } else {
                    None
                };
                let mut saved = Vec::new();
                for (def, value) in size_values {
                    let size_ty = MirType::semantic(self.types.primitive(Primitive::Unsigned));
                    let local = self.alloc_point_coord_local(size_ty, value, expr.span);
                    saved.push((
                        def,
                        self.bindings
                            .insert(def, LocalBinding { local, ty: size_ty }),
                    ));
                }
                for axis in &domain.axes {
                    if !spec.axis_deps.contains(&axis.def_id) {
                        continue;
                    }
                    let field = if let Some(binding) = lane_point {
                        MirPlace::local(*self.device.lane_point_fields.get(&(binding, axis.name))?)
                    } else {
                        let mut field = place.clone()?;
                        field.projections.push(MirProjection::Field(axis.name));
                        field
                    };
                    let axis_ty = MirType::semantic(axis.ty);
                    let local = self.alloc_point_coord_local(axis_ty, MirOperand::Place(field), expr.span);
                    saved.push((
                        axis.def_id,
                        self.bindings
                            .insert(axis.def_id, LocalBinding { local, ty: axis_ty }),
                    ));
                }
                let result = if lane_point.is_some()
                    && matches!(self.normalized_type(spec.return_ty), Type::Primitive(Primitive::Unsigned))
                {
                    self.lower_proven_point_size_method(&body.body, &domain)
                        .or_else(|| self.lower_expr_value(&body.body))
                } else {
                    self.lower_expr_value(&body.body)
                };
                for (def, previous) in saved {
                    if let Some(binding) = previous {
                        self.bindings.insert(def, binding);
                    } else {
                        self.bindings.remove(&def);
                    }
                }
                if let Some((cache, join_block)) = cache_join {
                    let value = result?;
                    self.assign(MirPlace::local(cache.value), value, cache.value_ty, expr.span);
                    // WHY: row-major capacity is a multiple of stride and fits i64, so this
                    // exclusive group end cannot overflow. Compute it only after the method
                    // succeeds; the loop index grows monotonically across admitted members.
                    let integer = MirType::semantic(self.types.primitive(Primitive::Int));
                    let remainder = self.binary_temp(
                        MirBinOp::Mod,
                        MirOperand::Place(MirPlace::local(cache.index)),
                        MirOperand::Constant(MirConstant::Int(cache.stride)),
                        integer,
                        expr.span,
                    );
                    let remaining = self.binary_temp(
                        MirBinOp::Sub,
                        MirOperand::Constant(MirConstant::Int(cache.stride)),
                        remainder,
                        integer,
                        expr.span,
                    );
                    let end = self.binary_temp(
                        MirBinOp::Add,
                        MirOperand::Place(MirPlace::local(cache.index)),
                        remaining,
                        integer,
                        expr.span,
                    );
                    self.assign(MirPlace::local(cache.end), end, integer, expr.span);
                    self.terminate_current(MirTerminatorKind::Goto(join_block), expr.span);
                    self.switch_to(join_block);
                    return Some(MirOperand::Place(MirPlace::local(cache.value)));
                }
                return result;
            }
        }
        if self.resolve_method_name(method) == Some(radix_intrinsics::IntrinsicId::Routed.canonical_key())
            && receiver
                .ty
                .is_some_and(|ty| matches!(self.types.get(self.method_receiver_payload_id(ty)), Type::Tensor(..)))
        {
            let [ids, gates, x] = args else {
                self.errors
                    .push(MirError::validation(expr.span, "routed contraction arity mismatch"));
                return None;
            };
            let peel = |ty: TypeId| self.types.peel_access_marker(ty).1;
            let contract = radix_semantic_core::routed_contraction::validate_routed_contraction(
                self.types,
                peel(receiver.ty?),
                peel(ids.expr.ty?),
                peel(gates.expr.ty?),
                peel(x.expr.ty?),
                peel(expr.ty?),
            );
            let Ok(contract) = contract else {
                self.errors
                    .push(MirError::validation(expr.span, "invalid routed contraction contract"));
                return None;
            };
            let mut values = Vec::with_capacity(4);
            for (operand, ty) in [receiver, &ids.expr, &gates.expr, &x.expr]
                .into_iter()
                .zip(contract.argument_types())
            {
                let value = self.lower_expr_value(operand)?;
                let actual = self.operand_storage_ty(&value)?.semantic_id();
                if actual == ty {
                    values.push(value);
                } else if self
                    .types
                    .equals(self.types.peel_access_marker(actual).1, ty)
                {
                    values.push(self.assign_temp(MirValueKind::Operand(value), MirType::semantic(ty), expr.span));
                } else {
                    self.errors
                        .push(MirError::validation(expr.span, "routed contraction operand carrier mismatch"));
                    return None;
                }
            }
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::RoutedContraction(Box::new(contract)),
                values,
                ty,
                expr.span,
            ));
        }
        let mark = self.aux.asserted_receivers.len();
        let result = self.lower_method_call_on_receiver(receiver, method, generic_args, args, conversion, expr);
        if self.method_writes_receiver(receiver, method, args.len()) {
            self.store_back_asserted_receivers(mark, expr.span);
        } else {
            self.aux.asserted_receivers.truncate(mark);
        }
        result
    }

    /// Use the source module's canonical name when an imported Norma namespace is aliased.
    ///
    /// Namespace imports such as `import from "norma:sink" snk` bind `snk` locally, but
    /// provider method identities belong to the source module (`sink`), not the local binding.
    /// Other provider paths retain their explicitly imported item name.
    fn imported_method_provider_item(&self, provider: &ProviderImport) -> Symbol {
        let Some(interner) = self.context.interner else {
            return provider.item;
        };
        let Some(path) = provider.module.last().map(|path| interner.resolve(*path)) else {
            return provider.item;
        };
        let Some(module_name) = path.strip_prefix("norma:").filter(|name| !name.is_empty()) else {
            return provider.item;
        };
        let Some(source_name) = module_name.rsplit(':').next() else {
            return provider.item;
        };
        if interner.resolve(provider.item) == source_name {
            provider.item
        } else {
            interner.lookup(source_name).unwrap_or(provider.item)
        }
    }

    /// Use the intrinsic registry's mutation flag to decide whether asserted receivers need
    /// write-back.
    ///
    /// Missing receiver type, interner, or matching row is treated as non-mutating.
    fn method_writes_receiver(&self, receiver: &HirExpression, method: Symbol, arg_count: usize) -> bool {
        let (Some(ty), Some(name)) = (receiver.ty, self.resolve_method_name(method)) else {
            return false;
        };
        let payload = self.types.get(self.method_receiver_payload_id(ty));
        self.lookup_method_for_payload(payload, name, arg_count)
            .is_some_and(radix_intrinsics::is_mutating_receiver)
    }

    /// Evaluate a computed receiver into a fresh local ahead of a non-inline callback.
    ///
    /// Yields [`ReceiverHoist::InPlace`] when the order cannot differ: the callback is an inline
    /// closure, or the receiver has no effect. Otherwise the receiver is lowered now and a path to
    /// the new local stands in for it; the caller removes that binding when the call is lowered.
    fn hoist_receiver_before_callback(
        &mut self,
        receiver: &HirExpression,
        callback: &HirExpression,
    ) -> Option<ReceiverHoist> {
        if matches!(callback.kind, HirExpressionKind::Closure(..)) || receiver.is_effect_free_operand() {
            return Some(ReceiverHoist::InPlace);
        }
        let ty = self.expr_ty(receiver)?;
        let value = self.lower_expr_value(receiver)?;
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: None, ty, mutable: false, span: receiver.span });
        self.assign(MirPlace::local(local), value, ty, receiver.span);
        let def = DefId(0x3FFF_0000 + local.0);
        self.bindings.insert(def, LocalBinding { local, ty });
        let mut bound = receiver.clone();
        bound.kind = HirExpressionKind::Path(def);
        Some(ReceiverHoist::Hoisted { receiver: bound, def })
    }

    /// Try semantic method targets before spelling-based intrinsics and collection fallback.
    ///
    /// Receiver-first definition/provider calls use parameter offset one for shape checks;
    /// namespace provider calls use zero. Specialized vector/matrix, conversation, and higher-order
    /// routes must run before generic collection dispatch, which cannot encode their CFG or lane
    /// work.
    fn lower_method_call_on_receiver(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if args.is_empty() && self.resolve_method_name(method) == Some("__faber_glyph_imaginary") {
            return self.lower_imaginary_postfix(receiver, expr);
        }
        {
            let name = self.resolve_method_name(method).unwrap_or("");
            let is_tensor_receiver = receiver
                .ty
                .is_some_and(|ty| matches!(self.types.get(self.method_receiver_payload_id(ty)), Type::Tensor(..)));
            if is_tensor_receiver && args.is_empty() && self.is_permute_method(receiver, name) {
                return self.lower_tensor_permute(receiver, None, expr);
            }
            if is_tensor_receiver && name == "transpose" && args.len() == 2 {
                return self.lower_tensor_permute(receiver, Some(args), expr);
            }
            // Mirror semantic `check_tensor_namespace_method_call`: only the tensor
            // namespace receiver owns axis-join concat. A user method with the same
            // spelling must fall through to genus/bound/provider dispatch.
            if name == radix_intrinsics::IntrinsicId::Concat.canonical_key()
                && args.len() == 2
                && self.is_tensor_namespace_receiver(receiver)
            {
                return self.lower_tensor_join_axis(args, expr);
            }
        }
        if let Some(target) = self.genus_method_target(receiver, method) {
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_method_call_args(target.def_id, receiver, args, expr.span)?);
            // A zero-argument method has no ordinary operand from which to infer
            // its explicit generic arguments; preserve those for specialization.
            let explicit = if args.is_empty() {
                generic_args
                    .iter()
                    .copied()
                    .map(MirType::semantic)
                    .collect()
            } else {
                Vec::new()
            };
            return self.lower_definition_call(target.def_id, explicit, lowered_args, conversion, 1, expr);
        }
        if let Some(result) = self.lower_union_method_call(receiver, method, args, conversion, expr) {
            return result.ok();
        }
        if let Some(target) = self.bound_method_target(receiver, method) {
            // The receiver type is a witness: monomorphization retargets this contract method.
            let receiver_ty = MirType::semantic(receiver.ty?);
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_hir_call_args(args)?);
            return self.lower_definition_call(target, vec![receiver_ty], lowered_args, conversion, 1, expr);
        }

        let imported_method_target = receiver.ty.and_then(|receiver_ty| {
            let def_id = self.method_receiver_struct_def(receiver_ty)?;
            self.context
                .frozen
                .imports
                .imported_method_providers
                .get(&(def_id, method))
                .cloned()
        });
        if let Some(target) = imported_method_target {
            let mut lowered_args = Vec::with_capacity(args.len() + 1);
            lowered_args.push(self.lower_expr_value(receiver)?);
            lowered_args.extend(self.lower_hir_call_args(args)?);
            self.emit_call_shape_check(expr.id, &mut lowered_args, 1, expr.span)?;
            let ty = self.expr_ty(expr)?;
            let provider_item = self.imported_method_provider_item(&target.provider);
            let mut module = target.provider.module;
            module.push(provider_item);
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: target.provider.kind, module, name: target.canonical_name }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if let HirExpressionKind::Path(def_id) = receiver.kind
            && let Some(import) = self
                .context
                .frozen
                .imports
                .provider_imports
                .get(&def_id)
                .cloned()
        {
            // A resolved source-module export is a definition call, not a host provider ABI call.
            if let Some(verb_def) = import
                .file_interface_functions
                .as_ref()
                .and_then(|functions| functions.get(&method))
            {
                let lowered_args = self.lower_hir_call_args(args)?;
                return self.lower_definition_call(*verb_def, Vec::new(), lowered_args, conversion, 0, expr);
            }
            let mut lowered_args = self.lower_hir_call_args(args)?;
            self.emit_call_shape_check(expr.id, &mut lowered_args, 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            let mut module = import.module;
            module.push(import.item);
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: import.kind, module, name: method }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        // Callable fields are values, not methods. Only local struct-field metadata enables this;
        // absent imported field metadata must not be guessed into a method target.
        if let Some(receiver_ty) = receiver.ty
            && let Some(def_id) = self.method_receiver_struct_def(receiver_ty)
            && let Some(field_ty) = self
                .context
                .body_tables
                .struct_field_types
                .get(&def_id)
                .and_then(|fields| fields.get(&method))
                .copied()
        {
            let field_signature = match self.normalized_type(field_ty.semantic_id()) {
                Type::Func(signature) => Some(signature.clone()),
                _ => None,
            };
            if let Some(signature) = field_signature {
                let callee = self.lower_field(receiver, method, expr)?;
                let mut lowered_args = self.lower_positional_call_args(args)?;
                self.coerce_call_args_for_callable_ty(Some(field_ty.semantic_id()), args, &mut lowered_args, expr.span);
                self.emit_call_shape_check(expr.id, &mut lowered_args, 0, expr.span)?;
                let ty = self.expr_ty(expr)?;
                if let Some(err) = signature.err {
                    return self.lower_failable_call(
                        MirCallee::Value(callee),
                        lowered_args,
                        ty,
                        MirType::semantic(err),
                        conversion,
                        expr.span,
                    );
                }
                return self.call_value_operand(callee, lowered_args, ty, expr.span);
            }
        }

        let method_name = self.resolve_method_name(method)?.to_owned();
        if let Some(receiver_ty) = receiver.ty {
            let payload = self.normalized_type(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) =
                radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, &method_name, args.len())
                && let radix_intrinsics::IntrinsicMirKind::CharClassification(predicate) = entry.mir_kind
            {
                let lowered_receiver = self.lower_expr_value(receiver)?;
                let bool_ty = MirType::semantic(self.types.primitive(Primitive::Bool));
                return Some(self.runtime_call_value(
                    MirIntrinsic::CharClassification(predicate),
                    vec![lowered_receiver],
                    bool_ty,
                    expr.span,
                ));
            }
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && let radix_intrinsics::IntrinsicMirKind::FloatClassification(predicate) = entry.mir_kind
            {
                return self.lower_float_classification(predicate, receiver, receiver_ty, expr.span);
            }
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && let radix_intrinsics::IntrinsicMirKind::WordBit(op) = entry.mir_kind
            {
                let mut lowered_args = Vec::with_capacity(1 + args.len());
                lowered_args.push(self.lower_expr_value(receiver)?);
                for arg in args {
                    lowered_args.push(self.lower_expr_value(&arg.expr)?);
                }
                let ret_ty = MirType::semantic(expr.ty.unwrap_or(receiver_ty));
                return Some(self.runtime_call_value(MirIntrinsic::WordBit(op), lowered_args, ret_ty, expr.span));
            }
        }
        if let Some(receiver_ty) = receiver.ty {
            let payload = self.normalized_type(self.method_receiver_payload_id(receiver_ty));
            if radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                .is_some_and(|entry| matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TensorEdgePolicy))
            {
                return self.lower_tensor_limes(receiver, args, expr);
            }
        }
        if method_name == "rope" {
            return self.lower_tensor_rope(receiver, method, &method_name, generic_args, args, expr);
        }
        if let Some(lowered) = self.lower_sermo_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let [arg] = args
            && let Some(lowered) = self.lower_register_extremum(receiver, &method_name, &arg.expr, expr)
        {
            return lowered.ok();
        }
        if let [arg] = args
            && self.is_tensor_operand(receiver)
            && matches!(method_name.as_str(), "eq" | "neq")
        {
            let lift = if method_name == "eq" {
                MirLiftOp::Eq
            } else {
                MirLiftOp::NotEq
            };
            return self.lower_tensor_lift(lift, &[receiver, &arg.expr], expr);
        }
        if method_name == "lerp"
            && args.len() == 2
            && let Some(receiver_ty) = receiver.ty
        {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len()) {
                match entry.receiver {
                    radix_intrinsics::IntrinsicReceiver::Float | radix_intrinsics::IntrinsicReceiver::Tensor => {
                        return self.lower_lerp(receiver, &args[0].expr, &args[1].expr, expr);
                    }
                    radix_intrinsics::IntrinsicReceiver::Vector | radix_intrinsics::IntrinsicReceiver::Matrix => {
                        return self.lower_register_lerp(receiver, &args[0].expr, &args[1].expr, expr);
                    }
                    _ => {}
                }
            }
        }

        if let Some(lowered) = self.lower_vector_method(receiver, &method_name, args, expr) {
            return lowered.ok();
        }
        if let Some(lowered) = self.lower_matrix_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let Some(lowered) = self.lower_numeric_operator_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        // Scalar text methods use the same display carriers as diagnostic arguments.
        if (method_name == "to_text" || method_name == "ad_textum") && args.is_empty() {
            let rec_ty = self.expr_ty(receiver)?;
            let value = self.lower_expr_value(receiver)?;
            let text_ty = self.expr_ty(expr)?;
            return Some(self.render_scribe_value_text(value, rec_ty, text_ty, expr.span));
        }
        if let Some(lowered) = self.lower_atomic_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let Some(lowered) = self.lower_complex_method(receiver, &method_name, args, expr) {
            return Some(lowered);
        }
        if let Some(lowered) = self.lower_lista_ordina(receiver, &method_name, generic_args, args, expr) {
            return lowered.ok();
        }
        if method_name == "sigmoid" && args.is_empty() {
            return self.lower_sigmoid(receiver, expr);
        }
        // `.detach()` is stop-gradient: forward it is the receiver's own value, and
        // only reverse-mode differentiation (the AIR lane) gives it a meaning of its own.
        if method_name == "detach" && args.is_empty() {
            return self.lower_detach(receiver);
        }
        if method_name == "gelu"
            && args.is_empty()
            && let Some(receiver_ty) = receiver.ty
        {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
                && matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Float)
            {
                return self.lower_scalar_gelu(receiver, expr);
            }
        }
        if method_name == "silu"
            && args.is_empty()
            && let Some(receiver_ty) = receiver.ty
        {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            if let Some(entry) = radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len()) {
                match entry.receiver {
                    radix_intrinsics::IntrinsicReceiver::Float => return self.lower_scalar_silu(receiver, expr),
                    radix_intrinsics::IntrinsicReceiver::Tensor => return self.lower_tensor_silu(receiver, expr),
                    _ => {}
                }
            }
        }

        // The receiver family lookup is pure and independent of the lowering below, so it is
        // resolved once for the specialized dispatch rows rather than once per row.
        let receiver_entry = receiver.ty.and_then(|receiver_ty| {
            let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
            radix_intrinsics::lookup_method_for_type(payload, &method_name, args.len())
        });

        if let Some(entry) = receiver_entry
            && matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::ListExtend)
        {
            return self.lower_extende(receiver, &args[0], expr);
        }

        if let Some(entry) = receiver_entry
            && radix_intrinsics::mir_is_higher_order_lista(entry)
        {
            let closure = &args[0].expr;
            // A callback that is not written inline is built by evaluating an expression, and
            // source order runs the receiver before that expression.
            let hoisted = self.hoist_receiver_before_callback(receiver, closure)?;
            let receiver = match &hoisted {
                ReceiverHoist::InPlace => receiver,
                ReceiverHoist::Hoisted { receiver, .. } => receiver,
            };
            let result = match entry.mir_kind {
                radix_intrinsics::IntrinsicMirKind::HigherOrderAll => self.lower_omnia(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderAny => self.lower_quilibet(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderFind => self.lower_reperta(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderPosition => self.lower_positio(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderFilter => self.lower_filtrata(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderMap => self.lower_mappata(receiver, closure, expr),
                radix_intrinsics::IntrinsicMirKind::HigherOrderReduce => {
                    self.lower_reducta(receiver, closure, &args[1], expr)
                }
                radix_intrinsics::IntrinsicMirKind::HigherOrderScan => {
                    self.lower_cumulata(receiver, closure, &args[1], expr)
                }
                radix_intrinsics::IntrinsicMirKind::HigherOrderSortBy => {
                    self.lower_sort_by_key(receiver, generic_args, closure, expr)
                }
                _ => None,
            };
            if let ReceiverHoist::Hoisted { def, .. } = hoisted {
                self.bindings.remove(&def);
            }
            return result;
        }

        if let Some(entry) = receiver_entry
            && entry
                .params
                .contains(&radix_intrinsics::IntrinsicParamKind::StringOrReplacer)
            && matches!(args[1].expr.kind, HirExpressionKind::Closure(..))
        {
            return self.lower_regex_replace_closure(receiver, &args[0].expr, &args[1].expr, expr);
        }

        if let Some(entry) = receiver_entry
            && matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TensorSliceView)
        {
            if self.is_device_lowering() || self.device.role == Some(MirDeviceRole::Kernel) {
                self.refuse_tensor_window(expr.span, false);
                return None;
            }
            let receiver = self.lower_expr_value(receiver)?;
            let start = self.lower_expr_value(&args[0].expr)?;
            let extent = self.lower_rope_dim("slice", generic_args, expr.span)?;
            let ty = self.expr_ty(expr)?;
            let int = MirType::semantic(self.types.primitive(Primitive::Int));
            let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
            let axis =
                self.assign_temp(MirValueKind::TensorExtent { tensor: receiver.clone(), axis: 0 }, int, expr.span);
            let zero = MirOperand::Constant(MirConstant::Int(0));
            let nonnegative = self.binary_temp(MirBinOp::GtEq, start.clone(), zero.clone(), boolean, expr.span);
            let within = self.binary_temp(MirBinOp::LtEq, start.clone(), axis.clone(), boolean, expr.span);
            let valid_start = self.binary_temp(MirBinOp::And, nonnegative, within, boolean, expr.span);
            let check_size = self.fresh_block(expr.span);
            let fail = self.fresh_block(expr.span);
            let success = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: valid_start, then_block: check_size, else_block: fail },
                expr.span,
            );
            self.switch_to(check_size);
            let room = self.binary_temp(MirBinOp::Sub, axis, start.clone(), int, expr.span);
            let fits = self.binary_temp(MirBinOp::LtEq, extent.clone(), room, boolean, expr.span);
            let size_nonnegative = self.binary_temp(MirBinOp::GtEq, extent.clone(), zero, boolean, expr.span);
            let valid = self.binary_temp(MirBinOp::And, fits, size_nonnegative, boolean, expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: valid, then_block: success, else_block: fail },
                expr.span,
            );
            self.switch_to(fail);
            let message = MirOperand::Constant(MirConstant::String(self.context.diagnostics.accipe_invalid_index));
            let never = MirType::semantic(self.types.primitive(Primitive::Never));
            self.append_stmt(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args: vec![message], return_ty: never },
                },
                span: expr.span,
            });
            self.terminate_current(MirTerminatorKind::Unreachable, expr.span);
            self.switch_to(success);
            let end = self.binary_temp(MirBinOp::Add, start.clone(), extent, int, expr.span);
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
                vec![receiver, start, end],
                ty,
                expr.span,
            ));
        }

        if let Some(entry) = receiver_entry
            && matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::TextBytesView)
        {
            let ty = self.expr_ty(expr)?;
            let receiver = self.lower_expr_value(receiver)?;
            return Some(self.runtime_call_value(MirIntrinsic::TextBytesView, vec![receiver], ty, expr.span));
        }

        if let Some(entry) = receiver_entry
            && matches!(entry.mir_kind, radix_intrinsics::IntrinsicMirKind::ByteSliceView)
        {
            return self.lower_byte_view_method(receiver, args, expr);
        }

        if let Some(entry) = receiver_entry
            && matches!(
                entry.mir_kind,
                radix_intrinsics::IntrinsicMirKind::ListInsert | radix_intrinsics::IntrinsicMirKind::ListSwap
            )
        {
            return self.lower_list_mutation(
                receiver,
                args,
                expr,
                entry.mir_kind == radix_intrinsics::IntrinsicMirKind::ListInsert,
                conversion,
            );
        }

        if let Some(entry) = receiver_entry
            && radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                == Some(radix_intrinsics::IntrinsicId::Bisect)
        {
            return self.lower_biseca(receiver, generic_args, &args[0].expr, expr);
        }

        if let Some(entry) = receiver_entry
            && entry.mir_kind == radix_intrinsics::IntrinsicMirKind::Collection(MirCollectionOp::TensorTopk)
        {
            return self.lower_tensor_topk(receiver, generic_args, args, expr, method_name == "argsort");
        }

        if method_name == "argsort"
            && args.is_empty()
            && receiver_entry.is_some_and(|entry| entry.receiver == radix_intrinsics::IntrinsicReceiver::List)
        {
            let descending = self.resolve_list_direction_bool(generic_args, expr.id, expr.span, false)?;
            let ty = self.expr_ty(expr)?;
            let receiver = self.lower_expr_value(receiver)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Argsort),
                vec![receiver, MirOperand::Constant(MirConstant::Bool(descending))],
                ty,
                expr.span,
            ));
        }
        if method_name == "topk"
            && args.len() == 1
            && receiver_entry.is_some_and(|entry| entry.receiver == radix_intrinsics::IntrinsicReceiver::List)
        {
            let descending = self.resolve_list_direction_bool(generic_args, expr.id, expr.span, true)?;
            let ty = self.expr_ty(expr)?;
            let receiver = self.lower_expr_value(receiver)?;
            let count = self.lower_expr_value(&args[0].expr)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TopK),
                vec![receiver, count, MirOperand::Constant(MirConstant::Bool(descending))],
                ty,
                expr.span,
            ));
        }

        if method_name == "sincos"
            && args.is_empty()
            && receiver_entry.is_some_and(|entry| {
                radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                    == Some(radix_intrinsics::IntrinsicId::SinCos)
            })
        {
            let ty = self.expr_ty(expr)?;
            let receiver = self.lower_expr_value(receiver)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::SinCos),
                vec![receiver],
                ty,
                expr.span,
            ));
        }

        // Plain device kernels can emit the explicit indexed contract without
        // opting into AIR/reverse AD. Host forward scatter still uses the AIR bridge.
        if self.device.role.is_some() && receiver_entry.is_some_and(|entry| entry.faber_name == "scatter") {
            return self.lower_device_scatter(receiver, generic_args, args, expr);
        }

        let Some(mut op) = self.collection_method_op(receiver, method, args, expr.id, expr.span) else {
            self.errors
                .push(MirError::not_yet(expr.span, "method call before runtime/provider MIR lowering"));
            return None;
        };

        if op == MirCollectionOp::TensorBatchedAttention {
            return self.lower_source_attention(receiver, generic_args, args, expr);
        }

        let mut deferred_tensor_policy = None;
        if op == MirCollectionOp::TensorSoftmax {
            match self.resolve_softmax_mask_policy(generic_args, expr.id, expr.span)? {
                TensorSoftmaxMask::Full => {}
                TensorSoftmaxMask::Causal => op = MirCollectionOp::TensorCausalMaskedSoftmax,
                TensorSoftmaxMask::Forwarded(policy_param) => {
                    deferred_tensor_policy = Some((super::MirTensorPolicyOp::SoftmaxMask, policy_param));
                }
            }
        }

        // The zero-argument generic reshape gets its shape from the result type, not value args.
        if op == MirCollectionOp::TensorReshape && args.is_empty() {
            return self.lower_tensor_formata(receiver, expr);
        }

        let mut lowered_receiver = self.lower_expr_value(receiver)?;
        if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
            lowered_receiver = self.adapt_lane_coordinate_operand(lowered_receiver, receiver);
        }
        let expr_ty = self.expr_ty(expr)?;
        if op == MirCollectionOp::Sort {
            match self.resolve_list_direction(generic_args, expr.id, expr.span, false)? {
                ListSortDirection::Descending => {
                    let reversed = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Reverse),
                        vec![lowered_receiver],
                        expr_ty,
                        expr.span,
                    );
                    let sorted = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Sort),
                        vec![reversed],
                        expr_ty,
                        expr.span,
                    );
                    return Some(self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Reverse),
                        vec![sorted],
                        expr_ty,
                        expr.span,
                    ));
                }
                ListSortDirection::Forwarded(policy_param) => {
                    let sorted = self.runtime_call_value(
                        MirIntrinsic::Collection(MirCollectionOp::Sort),
                        vec![lowered_receiver],
                        expr_ty,
                        expr.span,
                    );
                    self.record_deferred_sort_direction(&sorted, policy_param, expr.id, expr.span)?;
                    return Some(sorted);
                }
                ListSortDirection::Ascending => {}
            }
        }
        if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
            lowered_receiver = self.lift_extremum_operand_to_call_width(lowered_receiver, receiver, expr_ty);
        }
        // A saturating cell reads as an exact integer: these four numeric methods run in the
        // carrier the checker selected, and the destination store applies saturation.
        let saturating_receiver = matches!(
            op,
            MirCollectionOp::Absolute | MirCollectionOp::Signum | MirCollectionOp::Minimum | MirCollectionOp::Maximum
        ) && receiver.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.method_receiver_payload_id(ty)),
                Type::SaturatingWord(_)
            )
        });
        if saturating_receiver {
            lowered_receiver = self.settle_saturating_word_operand(lowered_receiver, receiver, expr_ty, expr.span);
        }
        if matches!(
            op,
            MirCollectionOp::ScalarMath(_)
                | MirCollectionOp::Absolute
                | MirCollectionOp::Signum
                | MirCollectionOp::Ldexp
                | MirCollectionOp::Fma
        ) {
            lowered_receiver = self.settle_unsized_float_receiver(receiver, lowered_receiver, expr_ty, expr.span)?;
        }
        let is_ascii_receiver = receiver.ty.is_some_and(|ty| {
            matches!(
                self.normalized_type(self.method_receiver_payload_id(ty)),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
        });
        // The registry admits bounded cords, but these text intrinsic rows require unbounded
        // text (`textus`, or `ascii` for `Index` on bounded ASCII to preserve `ascii[1]`).
        let mut widened_text_receiver: Option<MirType> = None;
        if is_text_receiver_op(op)
            && let Some(source_ty) = self.expr_ty(receiver)
            && let source_kind = self.normalized_type(source_ty.semantic_id())
            && matches!(source_kind, Type::BoundedString { .. } | Type::BoundedAscii { .. })
        {
            let target_prim = if op == MirCollectionOp::Index && matches!(source_kind, Type::BoundedAscii { .. }) {
                Primitive::Ascii
            } else {
                Primitive::String
            };
            let widened_ty = MirType::semantic(self.types.primitive(target_prim));
            lowered_receiver = self.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty: widened_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![lowered_receiver],
                widened_ty,
                expr.span,
            );
            widened_text_receiver = Some(widened_ty);
        }
        if matches!(op, MirCollectionOp::TensorGet | MirCollectionOp::TensorSet)
            && let Some(lowered) = self.lower_kernel_checked_tensor_access(
                op,
                &lowered_receiver,
                receiver,
                &method_name,
                args,
                expr_ty,
                expr.span,
            )
        {
            return lowered.ok();
        }
        let shape_arg = tensor_shape_hole_argument(op, args);
        let mut lowered_flat = None;
        let lowered_shape = if shape_arg.is_some() {
            let flat = if op == MirCollectionOp::TensorFromFlat {
                let flat = self.lower_expr_value(&args[0].expr)?;
                lowered_flat = Some(flat.clone());
                flat
            } else {
                lowered_receiver.clone()
            };
            let expression_value = (receiver.id.0, lowered_receiver.clone());
            // Witnessed generic axes must stay symbolic for finalization on this list-source path.
            Some(self.lower_lista_to_tensor_shape_with_expression(
                flat,
                expr_ty.semantic_id(),
                Some(&expression_value),
                expr.span,
                false,
            )?)
        } else {
            None
        };
        // `gather(axis n, ids)` spells the axis first, but the indexed-gather
        // intrinsic takes `[source, ids, axis]`: the checker-proven axis literal
        // rides as the trailing constant, the layout the AIR bridge emits and
        // `validate_tensor_indexed` reads.
        let indexed_gather_axis = if op == MirCollectionOp::TensorIndexedGather {
            match args.first().map(|arg| &arg.expr.kind) {
                Some(HirExpressionKind::Literal(HirLiteral::Int(axis))) => i64::try_from(*axis).ok(),
                _ => None,
            }
        } else {
            None
        };
        if op == MirCollectionOp::TensorIndexedGather && indexed_gather_axis.is_none() {
            self.errors.push(MirError::validation(
                expr.span,
                "gather axis must be a nonnegative signed constant",
            ));
            return None;
        }
        let is_suffix_slice = op == MirCollectionOp::Slice
            && method_name == "sectio"
            && args.len() == 2
            && self.device.role.is_none()
            && self.context.shapes.suffix_slices.contains(&expr.id)
            && self.is_text_receiver(receiver);
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(lowered_receiver);
        for (index, arg) in args.iter().enumerate() {
            if is_suffix_slice && index == 1 {
                continue;
            }
            if indexed_gather_axis.is_some() && index == 0 {
                continue;
            }
            if Some(index) == shape_arg
                && let Some(shape) = &lowered_shape
            {
                lowered_args.push(shape.clone());
                continue;
            }
            if index == 0
                && let Some(flat) = &lowered_flat
            {
                lowered_args.push(flat.clone());
                continue;
            }
            let mut lowered_arg = self.lower_collection_call_arg(op, index, arg)?;
            if op == MirCollectionOp::Contains && index == 0 && self.is_text_receiver(receiver) {
                lowered_arg = self.widen_text_argument(lowered_arg, &arg.expr)?;
            }
            if matches!(op, MirCollectionOp::Minimum | MirCollectionOp::Maximum) {
                lowered_arg = self.adapt_lane_coordinate_operand(lowered_arg, &arg.expr);
                lowered_arg = self.lift_extremum_operand_to_call_width(lowered_arg, &arg.expr, expr_ty);
                lowered_arg = self.settle_extremum_saturating_arg(lowered_arg, &arg.expr, expr_ty, expr.span);
            }
            lowered_args.push(lowered_arg);
        }
        if op == MirCollectionOp::Find && args.len() == 1 {
            lowered_args.push(MirOperand::Constant(MirConstant::Int(0)));
        }
        if let Some(axis) = indexed_gather_axis {
            lowered_args.push(MirOperand::Constant(MirConstant::Int(axis)));
        }
        // Intrinsic contracts stay strict even if contextual typing made the HIR result nullable.
        // Restore the optional carrier only after the checked read has produced its element.
        let call_ty = match op {
            MirCollectionOp::Length => MirType::semantic(self.types.primitive(Primitive::Int)),
            MirCollectionOp::Index | MirCollectionOp::TensorGet => (op == MirCollectionOp::TensorGet
                || radix_intrinsics::IntrinsicId::from_canonical_key(&method_name)
                    != Some(radix_intrinsics::IntrinsicId::Get))
            .then(|| self.checked_read_result_type(op, receiver.ty, expr_ty))
            .flatten()
            .or_else(|| self.index_read_result_type(receiver.ty, expr_ty))
            .unwrap_or(expr_ty),
            // The bound form binds the fresh tensor into an optional slot; the call itself
            // still yields the tensor.
            MirCollectionOp::TensorFill => self
                .types
                .nullable_inner(expr_ty.semantic_id())
                .map_or(expr_ty, MirType::semantic),
            _ => expr_ty,
        };
        if op == MirCollectionOp::Length && is_ascii_receiver && self.device.role.is_none() {
            op = MirCollectionOp::TextByteLen;
        }
        if op == MirCollectionOp::TensorSlice && self.is_checked_tensor_method(receiver, &method_name, args) {
            let mut param_tys = vec![self.checked_tensor_receiver_ty(receiver)?];
            for arg in args {
                param_tys.push(self.expr_ty(&arg.expr)?);
            }
            return self.lower_checked_tensor_slice(lowered_args, &param_tys, call_ty, expr.span);
        }
        if op == MirCollectionOp::TensorSet && self.is_checked_tensor_method(receiver, &method_name, args) {
            let (Some(index_ty), Some(value_ty), Some(receiver_ty)) = (
                self.expr_ty(&args[0].expr),
                self.expr_ty(&args[1].expr),
                self.checked_tensor_receiver_ty(receiver),
            ) else {
                return None;
            };
            return self.lower_checked_tensor_access(
                op,
                lowered_args,
                &[receiver_ty, index_ty, value_ty],
                call_ty,
                expr.span,
            );
        }
        if op == MirCollectionOp::TensorGet && self.is_checked_tensor_method(receiver, &method_name, args) {
            let (Some(index_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
            else {
                return None;
            };
            return self.lower_checked_tensor_access(op, lowered_args, &[receiver_ty, index_ty], expr_ty, expr.span);
        }
        if op == MirCollectionOp::Index
            && method_name == "apud"
            && args.len() == 1
            && self.device.role.is_none()
            && !self.context.shapes.proven_ats.contains(&expr.id)
        {
            let receiver_ty = widened_text_receiver.or_else(|| self.checked_tensor_receiver_ty(receiver));
            let (Some(index_ty), Some(receiver_ty)) = (self.expr_ty(&args[0].expr), receiver_ty) else {
                return None;
            };
            let keyed = matches!(self.types.get(receiver_ty.semantic_id()), Type::Map(..) | Type::Ledger(..));
            let textus = MirType::semantic(self.types.primitive(Primitive::String));
            // The bare read has no recoverable edge; guard it in a failable helper first. An
            // enclosing function channel that is the built-in family naming this failure
            // (`MapFault.MissingKey` for a keyed read, else `IndexFault`) receives the exact
            // payload-free variant instead of the text.
            let family_failure = if keyed { "MissingKey" } else { "NegativeIndex" };
            let channel = if self.scopes.handlers.is_empty() && self.scopes.traps.is_empty() {
                self.signature
                    .error_ty
                    .filter(|channel| self.fault_variant_def(*channel, family_failure).is_some())
                    .unwrap_or(textus)
            } else {
                textus
            };
            let helper = self.push_checked_at_helper(keyed, [receiver_ty, index_ty], expr_ty, channel, expr.span);
            return self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                expr_ty,
                channel,
                None,
                expr.span,
            );
        }
        if op == MirCollectionOp::Slice
            && method_name == "sectio"
            && args.len() == 2
            && self.device.role.is_none()
            && (self.is_lista_receiver(receiver)
                || self.is_byte_list_receiver(receiver)
                || self.is_text_receiver(receiver))
        {
            let is_proven = self.context.shapes.proven_slices.contains(&expr.id);
            if is_proven {
                if is_suffix_slice {
                    op = MirCollectionOp::SliceFrom;
                } else if is_ascii_receiver {
                    op = MirCollectionOp::TextSliceBytes;
                }
            } else {
                let receiver_ty = widened_text_receiver.or_else(|| self.checked_tensor_receiver_ty(receiver));
                if let (Some(start_ty), Some(receiver_ty)) = (self.expr_ty(&args[0].expr), receiver_ty) {
                    let helper_op = if is_ascii_receiver {
                        MirCollectionOp::TextSliceBytes
                    } else if is_suffix_slice {
                        MirCollectionOp::SliceFrom
                    } else {
                        op
                    };
                    let param_tys = if is_suffix_slice {
                        vec![receiver_ty, start_ty]
                    } else {
                        let Some(end_ty) = self.expr_ty(&args[1].expr) else {
                            return None;
                        };
                        vec![receiver_ty, start_ty, end_ty]
                    };
                    let textus = MirType::semantic(self.types.primitive(Primitive::String));
                    // An enclosing `IndexFault` function channel receives the exact
                    // payload-free window variant; a local handler keeps the text.
                    let window_variant = match self.types.get(receiver_ty.semantic_id()) {
                        // Bare and bounded `string`/`ascii` are text carriers,
                        // so they raise the text variant like `textus`.
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                        | Type::BoundedString { .. }
                        | Type::BoundedAscii { .. } => "TextWindowOutOfBounds",
                        _ => "ListWindowOutOfBounds",
                    };
                    let channel = if self.scopes.handlers.is_empty() && self.scopes.traps.is_empty() {
                        self.signature
                            .error_ty
                            .filter(|channel| self.fault_variant_def(*channel, window_variant).is_some())
                            .unwrap_or(textus)
                    } else {
                        textus
                    };
                    let slice_return_ty = if is_ascii_receiver
                        && matches!(self.normalized_type(expr_ty.semantic_id()), Type::Primitive(Primitive::String))
                    {
                        MirType::semantic(self.types.primitive(Primitive::Ascii))
                    } else {
                        expr_ty
                    };
                    let helper =
                        self.push_checked_trim_helper(helper_op, &param_tys, slice_return_ty, channel, expr.span);
                    let result = self.lower_failable_call(
                        MirCallee::Function(helper),
                        lowered_args,
                        slice_return_ty,
                        channel,
                        None,
                        expr.span,
                    )?;
                    return Some(if slice_return_ty == expr_ty {
                        result
                    } else {
                        self.assign_temp(MirValueKind::Operand(result), expr_ty, expr.span)
                    });
                }
            }
        }
        if matches!(
            op,
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst
        ) && matches!(
            (op, method_name.as_str()),
            (MirCollectionOp::Take, "prima")
                | (MirCollectionOp::TakeLast, "ultima")
                | (MirCollectionOp::DropFirst, "omissa")
        ) && args.len() == 1
            && self.device.role.is_none()
            && (self.is_lista_receiver(receiver) || self.is_byte_list_receiver(receiver))
            && let (Some(count_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::String));
            let helper = self.push_checked_trim_helper(op, &[receiver_ty, count_ty], expr_ty, textus, expr.span);
            return self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                expr_ty,
                textus,
                None,
                expr.span,
            );
        }
        if matches!(
            op,
            MirCollectionOp::Append | MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast
        ) && let Some(limit) = self.ranged_list_limit(receiver, op)
            && let Some(receiver_ty) = self.checked_tensor_receiver_ty(receiver)
        {
            // Check before mutation, so a captured length failure leaves the list unchanged.
            let item_ty = if op == MirCollectionOp::Append {
                Some(self.expr_ty(&args[0].expr)?)
            } else {
                None
            };
            let textus = MirType::semantic(self.types.primitive(Primitive::String));
            let helper = self.push_ranged_list_helper(op, receiver_ty, item_ty, limit, call_ty, textus, expr.span);
            return self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                call_ty,
                textus,
                None,
                expr.span,
            );
        }
        if matches!(op, MirCollectionOp::Append | MirCollectionOp::HeapPush)
            && (self.is_bounded_append_recoverable(receiver)
                || op == MirCollectionOp::HeapPush
                    && receiver.ty.is_some_and(|ty| {
                        matches!(
                            self.types.get(self.method_receiver_payload_id(ty)),
                            Type::Heap { capacity: Some(_), .. }
                        )
                    }))
            && let (Some(item_ty), Some(receiver_ty)) =
                (self.expr_ty(&args[0].expr), self.checked_tensor_receiver_ty(receiver))
        {
            let textus = MirType::semantic(self.types.primitive(Primitive::String));
            let helper = self.push_bounded_append_helper(receiver_ty, item_ty, call_ty, textus, expr.span);
            return self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                call_ty,
                textus,
                None,
                expr.span,
            );
        }
        let rounding_hint_index = match op {
            MirCollectionOp::Floor => Some(0),
            MirCollectionOp::Ceiling => Some(1),
            MirCollectionOp::Round => Some(2),
            MirCollectionOp::Truncate => Some(3),
            _ => None,
        };
        if let Some(hint_index) = rounding_hint_index
            && !method_name.starts_with("__faber_glyph_round:")
            && self.device.role.is_none()
            && let Some(receiver_ty) = self.expr_ty(receiver)
            && matches!(
                self.normalized_type(receiver_ty.semantic_id()),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            )
        {
            let hint_sym = self.context.diagnostics.rounding_hints[hint_index];
            let textus = MirType::semantic(self.types.primitive(Primitive::String));
            let (helper, _) = self.push_conversio_helper(
                MirConversionFlavor::Runtime,
                &[receiver_ty],
                call_ty.semantic_id(),
                &[hint_sym],
                call_ty,
                textus,
                &[],
                expr.span,
            )?;
            return self.lower_failable_call(
                MirCallee::Function(helper),
                lowered_args,
                call_ty,
                textus,
                None,
                expr.span,
            );
        }
        if op == MirCollectionOp::IntervalClamp
            && args.len() == 1
            && let Some(arg_ty) = args[0].expr.ty
            && !matches!(self.normalized_type(arg_ty), Type::Range(..))
        {
            // `MirCollectionOp::IntervalClamp` takes `(value_or_range, target_range)`.
            // For `range.clamp(scalar)` the receiver is the clamping range, so place the
            // scalar first and the range second.
            lowered_args.swap(0, 1);
        }
        let call_ty = if matches!(
            op,
            MirCollectionOp::Slice | MirCollectionOp::SliceFrom | MirCollectionOp::TextSliceBytes
        ) && is_ascii_receiver
            && matches!(self.normalized_type(call_ty.semantic_id()), Type::Primitive(Primitive::String))
        {
            MirType::semantic(self.types.primitive(Primitive::Ascii))
        } else {
            call_ty
        };
        let value = if op == MirCollectionOp::Index
            && radix_intrinsics::IntrinsicId::from_canonical_key(&method_name)
                == Some(radix_intrinsics::IntrinsicId::Get)
            && lowered_args.len() == 2
            && self.device.role.is_none()
            && self.types.nullable_inner(call_ty.semantic_id()).is_some()
            && receiver.ty.is_some_and(|ty| {
                matches!(
                    self.normalized_type(self.method_receiver_payload_id(ty)),
                    Type::Map(_, value_ty) | Type::Ledger(_, value_ty)
                        if self.map_get_value_needs_presence_guard(*value_ty)
                )
            }) {
            // `map[k]` and `map.get(k)` share `MirCollectionOp::Index` and the same collapsed
            // `T ∪ none` result type on maps with nullable values (and on generic maps whose value
            // type may instantiate to a nullable type); guard `.get(k)` with `Contains` so absent
            // keys yield `null` while present `null` values stay unboxed once.
            let map_op = lowered_args[0].clone();
            let key_op = lowered_args[1].clone();
            let boolean = MirType::semantic(self.types.primitive(Primitive::Bool));
            let present = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Contains),
                vec![map_op.clone(), key_op.clone()],
                boolean,
                expr.span,
            );
            let result = self.push_temp(call_ty, expr.span);
            let result_place = MirPlace::temp(result);
            let found_bb = self.fresh_block(expr.span);
            let absent_bb = self.fresh_block(expr.span);
            let join_bb = self.fresh_block(expr.span);
            self.terminate_current(
                MirTerminatorKind::Branch { condition: present, then_block: found_bb, else_block: absent_bb },
                expr.span,
            );
            self.switch_to(found_bb);
            let found = self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::Index),
                vec![map_op, key_op],
                call_ty,
                expr.span,
            );
            self.assign(result_place.clone(), found, call_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(join_bb), expr.span);
            self.switch_to(absent_bb);
            let none = self.assign_temp(MirValueKind::Option(MirOptionOp::None), call_ty, expr.span);
            self.assign(result_place, none, call_ty, expr.span);
            self.terminate_current(MirTerminatorKind::Goto(join_bb), expr.span);
            self.switch_to(join_bb);
            MirOperand::Temp(result)
        } else {
            self.runtime_call_value(MirIntrinsic::Collection(op), lowered_args, call_ty, expr.span)
        };
        if let Some((policy_op, policy_param)) = deferred_tensor_policy {
            self.record_deferred_tensor_policy(&value, policy_op, policy_param, expr.id, expr.span)?;
        }
        if call_ty != expr_ty && self.types.nullable_inner(expr_ty.semantic_id()) == Some(call_ty.semantic_id()) {
            return Some(self.assign_temp(MirValueKind::Option(MirOptionOp::Some(value)), expr_ty, expr.span));
        }
        if call_ty != expr_ty
            && self
                .types
                .is_assignable(call_ty.semantic_id(), expr_ty.semantic_id())
        {
            return Some(self.assign_temp(MirValueKind::Operand(value), expr_ty, expr.span));
        }
        Some(value)
    }

    /// Make an operand addressable for aggregate projections, preserving existing projections.
    ///
    /// Places pass through and temps become temp places; constants/value IDs are assigned to a new
    /// `ty`-typed temp. Unlike `vector_operand_place`, projected places need not be flattened.
    /// Requires a matching operand type and an open block when a copy is necessary.
    pub(super) fn value_base_place(&mut self, operand: MirOperand, ty: MirType, span: Span) -> MirPlace {
        match operand {
            MirOperand::Place(place) => place,
            MirOperand::Temp(id) => MirPlace::temp(id),
            MirOperand::Value(_) | MirOperand::Constant(_) => {
                let temp = self.push_temp(ty, span);
                self.assign(MirPlace::temp(temp), operand, ty, span);
                MirPlace::temp(temp)
            }
        }
    }

    /// Lower analyzed definition, provider, constructor, or callable-value calls.
    ///
    /// Callable values reject explicit type arguments. Known functions support defaults/spreads;
    /// generators construct cursors, async calls use success payloads, and linked signatures supply
    /// missing generator/error facts. `conversion` is an optional analyzed error row. Most routes
    /// check shapes before calling. Returns temp/unit, or `None` for diagnosed missing/unsupported
    /// facts or failed/divergent children.
    pub(super) fn lower_call(
        &mut self,
        callee: &HirExpression,
        type_args: &[TypeId],
        args: &[HirCallArg],
        conversion: Option<DefId>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        if let Some(callee_ty) = callee.ty
            && let Type::Point(space) = self.normalized_type(callee_ty).clone()
        {
            if self.types.is_binder_ref(&space) {
                if radix_types::space_mapping::is_product_binder_ref(&space, self.types) {
                    return self.lower_section_application(callee, args, expr);
                }
                self.errors
                    .push(MirError::not_yet(expr.span, "dependent section application"));
                return None;
            }
            if radix_types::space_mapping::is_direct_relation_ref(&space, self.types) {
                return self.lower_relation_application(callee, args, expr);
            }
            if self.types.is_relation_ref(&space) {
                self.errors
                    .push(MirError::not_yet(expr.span, "relation application"));
                return None;
            }
            if radix_types::space_mapping::mapping_operands(&space, &mut self.types.clone())
                .ok()
                .flatten()
                .is_some()
            {
                return self.lower_mapping_application(callee, args, expr);
            }
        }
        if let HirExpressionKind::Path(def) = callee.kind {
            let frozen = Arc::clone(&self.context.frozen);
            if let Some(method) = frozen.space_method(def) {
                return self.lower_expr_value(&method.body);
            }
        }
        if let HirExpressionKind::OptionalChain(object, HirOptionalChainKind::Member(method)) = &callee.kind
            && let Some(object_ty) = object.ty
            && let Type::Option(inner) = *self.types.get(self.method_receiver_payload_id(object_ty))
            && let Some(def) = self.method_receiver_struct_def(inner)
            && let Some(target) = self
                .context
                .frozen
                .dispatch
                .method_targets
                .get(&(def, *method))
                .copied()
        {
            return self.lower_option_chain_method_call(object, *method, target, args, conversion, expr);
        }

        let value_callee = match &callee.kind {
            HirExpressionKind::Path(def_id)
                if self.bindings.contains_key(def_id) || self.closures.captured_bindings.contains_key(def_id) =>
            {
                Some(self.lower_path(*def_id, callee)?)
            }
            HirExpressionKind::Path(_) => None,
            _ => Some(self.lower_expr_value(callee)?),
        };
        if let Some(callee_operand) = value_callee {
            if !type_args.is_empty() {
                self.errors
                    .push(MirError::not_yet(expr.span, "call-site type arguments on callable values"));
                return None;
            }
            let async_error_ty = self.callable_async_error_ty(callee);
            if self.awaited_operand != Some(expr.id) && async_error_ty.is_some() {
                self.errors
                    .push(MirError::not_yet(expr.span, "async value carrier"));
                return None;
            }
            let mut lowered_args = self.lower_positional_call_args(args)?;
            self.coerce_call_args_for_callable_ty(callee.ty, args, &mut lowered_args, expr.span);
            self.emit_call_shape_check(expr.id, &mut lowered_args, 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            if let Some(error_ty) = self.callable_error_ty(callee) {
                return self.lower_failable_call(
                    self.closure_callee_for_operand(&callee_operand)
                        .map_or_else(|| MirCallee::Value(callee_operand.clone()), MirCallee::Closure),
                    lowered_args,
                    ty,
                    error_ty,
                    conversion,
                    expr.span,
                );
            }
            return self.call_value_operand(callee_operand, lowered_args, ty, expr.span);
        }

        let HirExpressionKind::Path(def_id) = &callee.kind else {
            self.errors.push(MirError::not_yet(
                expr.span,
                "call through a callee that is not a path or value callee",
            ));
            return None;
        };

        if let Some(builtin) = self
            .context
            .frozen
            .imports
            .gpu_builtins
            .get(def_id)
            .copied()
        {
            if !args.is_empty() {
                self.errors
                    .push(MirError::unsupported(expr.span, "GPU builtin call with arguments"));
                return None;
            }
            self.emit_call_shape_check(expr.id, &mut [], 0, expr.span)?;
            let ty = self.expr_ty(expr)?;
            return Some(self.runtime_call_value(MirIntrinsic::GpuBuiltin(builtin), Vec::new(), ty, expr.span));
        }

        if self.awaited_operand != Some(expr.id)
            && self.definition_call_is_async(*def_id, expr)
            && self
                .context
                .frozen
                .callables
                .function_errors
                .contains_key(def_id)
            && expr
                .ty
                .is_some_and(|ty| matches!(self.normalized_type(ty), Type::PromiseFailable(_, _)))
        {
            if !type_args.is_empty() || conversion.is_some() {
                self.errors
                    .push(MirError::not_yet(expr.span, "async value carrier"));
                return None;
            }
            return self.lower_failable_carrier(*def_id, args, expr);
        }
        let mut lowered_args = self.lower_direct_call_args(*def_id, args, expr.span)?;
        let ty = self.expr_ty(expr)?;
        let callee_async = self
            .context
            .frozen
            .callables
            .function_async
            .get(def_id)
            .copied()
            .unwrap_or(false)
            || self.callable_is_async(callee);
        let ty = if callee_async { self.async_payload_ty(ty) } else { ty };

        if let Some(import) = self
            .context
            .frozen
            .imports
            .provider_imports
            .get(def_id)
            .cloned()
        {
            self.emit_call_shape_check(expr.id, &mut lowered_args, 0, expr.span)?;
            return Some(self.runtime_call_value(
                MirIntrinsic::Provider(MirProvider { kind: import.kind, module: import.module, name: import.item }),
                lowered_args,
                ty,
                expr.span,
            ));
        }

        if self
            .context
            .frozen
            .enums
            .variant_parents
            .contains_key(def_id)
        {
            self.emit_call_shape_check(expr.id, &mut lowered_args, 0, expr.span)?;
            let fields = self.variant_payload(*def_id, lowered_args, expr.span);
            let ty = self.variant_value_ty(expr)?;
            return Some(self.construct_temp(MirAggregateKind::EnumVariant(*def_id), fields, ty, expr.span));
        }

        let explicit_type_args = type_args.iter().copied().map(MirType::semantic).collect();

        self.lower_definition_call(*def_id, explicit_type_args, lowered_args, conversion, 0, expr)
    }

    /// Whether a `map` or `ledger` value type is already optional or may become optional during
    /// generic specialization, requiring a `Contains` guard around `.get(k)` so absent keys yield
    /// `null` while present `null` values stay unboxed once.
    fn map_get_value_needs_presence_guard(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.map_get_value_needs_presence_guard_seen(ty, &mut seen)
    }

    fn map_get_value_needs_presence_guard_seen(&self, mut ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
        while seen.insert(ty) {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Option(_) | Type::Param(_) | Type::Primitive(Primitive::None) => return true,
                Type::Union(members) => {
                    return members
                        .iter()
                        .any(|&member| self.map_get_value_needs_presence_guard_seen(member, seen));
                }
                _ => return false,
            }
        }
        false
    }

    /// Select a nonnullable read carrier for a literal-bound collection or literal-shaped tensor.
    ///
    /// Requires a nullable `expr_ty` and a known receiver; returns `None` for other
    /// types/operations. The strict carrier distinguishes trapping reads from optional lookup
    /// behavior; the method caller may wrap the successful value back into the source expression's
    /// nullable type.
    pub(super) fn checked_read_result_type(
        &self,
        op: MirCollectionOp,
        receiver_ty: Option<TypeId>,
        expr_ty: MirType,
    ) -> Option<MirType> {
        let receiver_ty = receiver_ty?;
        let result = self.types.nullable_inner(expr_ty.semantic_id())?;
        let checked = match op {
            MirCollectionOp::Index => {
                if let Type::BoundedArray { element, .. } = self.normalized_type(receiver_ty)
                    && self.types.equals(expr_ty.semantic_id(), *element)
                {
                    return None;
                }
                self.declared_literal_bound(receiver_ty)
            }
            MirCollectionOp::TensorGet => {
                if let Type::Tensor(element, _) = self.normalized_type(receiver_ty)
                    && self.types.equals(expr_ty.semantic_id(), *element)
                {
                    return None;
                }
                self.declared_literal_tensor_shape(receiver_ty)
            }
            _ => false,
        };
        checked.then_some(MirType::semantic(result))
    }

    /// Replace an optional index result's nested inference hole with an already interned element
    /// option.
    ///
    /// No type-table mutation occurs. Unresolved elements or missing option carriers return `None`,
    /// leaving the original result type for later validation rather than guessing an element.
    fn index_read_result_type(&self, receiver_ty: Option<TypeId>, expr_ty: MirType) -> Option<MirType> {
        let receiver_ty = receiver_ty?;
        let Type::Option(inner) = self.types.get(expr_ty.semantic_id()) else {
            return None;
        };
        if !matches!(self.types.get(*inner), Type::Infer(_) | Type::InferUnion(_)) {
            return None;
        }
        let element = self.collection_element_ty(receiver_ty)?;
        if matches!(self.types.get(element.semantic_id()), Type::Infer(_) | Type::InferUnion(_)) {
            return None;
        }
        let option = self
            .types
            .find_equal(&Type::Option(element.semantic_id()))?;
        Some(MirType::semantic(option))
    }

    /// Recognize bounded list/text/ASCII/byte carriers whose capacity index is directly literal.
    fn declared_literal_bound(&self, ty: TypeId) -> bool {
        let ty = self.normalized_type(ty);
        let capacity = match ty {
            Type::BoundedArray { capacity, .. }
            | Type::BoundedString { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedBytes { capacity } => *capacity,
            _ => return false,
        };
        matches!(self.types.get_index(capacity), radix_types::IndexExpr::Literal(_))
    }

    /// Require a tensor shape to be a literal scalar or a tuple of direct literal axes.
    fn declared_literal_tensor_shape(&self, ty: TypeId) -> bool {
        let Type::Tensor(_, shape) = self.normalized_type(ty) else {
            return false;
        };
        match self.types.get_index(*shape) {
            radix_types::IndexExpr::Literal(_) => true,
            radix_types::IndexExpr::Tuple(dims) => dims
                .iter()
                .all(|dim| matches!(self.types.get_index(*dim), radix_types::IndexExpr::Literal(_))),
            radix_types::IndexExpr::Param(_)
            | radix_types::IndexExpr::Runtime(_)
            | radix_types::IndexExpr::LengthRange { .. }
            | radix_types::IndexExpr::Affine { .. }
            | radix_types::IndexExpr::Scale { .. }
            | radix_types::IndexExpr::Divide { .. }
            | radix_types::IndexExpr::Add { .. }
            | radix_types::IndexExpr::Subtract { .. }
            | radix_types::IndexExpr::Infer(_)
            | radix_types::IndexExpr::Unspecified => false,
        }
    }

    /// Resolve collection fallback by analyzed payload type, canonical name, and arity.
    ///
    /// The vacua `crea` constructor is special-cased; ledgers reuse map rows. Missing receiver
    /// types diagnose; missing interner/registry/op mappings return `None` for the caller to
    /// reject.
    /// Lower `list<b8>.slice<size N>(off)` through a failable view helper.
    ///
    /// The helper calls the bare `ByteView` operation, whose runtime carrier performs the one
    /// overflow-safe bounds check and returns null on failure; the backend turns that null into
    /// the helper's alternate exit. The static size stays in the result type.
    fn lower_byte_view_method(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = self.expr_ty(receiver)?;
        let offset_ty = self.expr_ty(&args.first()?.expr)?;
        let result_ty = self.expr_ty(expr)?;
        let lowered_receiver = self.lower_expr_value(receiver)?;
        let lowered_offset = self.lower_expr_value(&args[0].expr)?;
        let textus = MirType::semantic(self.types.primitive(Primitive::String));
        let helper = self.push_byte_view_helper(&[receiver_ty, offset_ty], result_ty, textus, expr.span);
        self.lower_failable_call(
            MirCallee::Function(helper),
            vec![lowered_receiver, lowered_offset],
            result_ty,
            textus,
            None,
            expr.span,
        )
    }

    /// Emit a static axis permutation: the target-type permutation resolves the
    /// correspondence from the receiver/result types (identity by scoped size
    /// first, then distinct static extents); `transpose(axis i, axis j)`
    /// builds the swap map directly. A rank-2 swap reuses the transpose
    /// recipe, which also admits symbolic shapes; other maps emit
    /// `TensorPermute`, whose validator admits static shapes.

    fn is_permute_method(&self, receiver: &HirExpression, name: &str) -> bool {
        let Some(ty) = receiver.ty else { return false };
        let payload = self.types.get(self.method_receiver_payload_id(ty));
        self.lookup_method_for_payload(payload, name, 0)
            .is_some_and(|entry| entry.faber_name == radix_intrinsics::IntrinsicId::Permute.canonical_key())
    }

    /// Whether `receiver` is the imported tensor namespace (alias-safe via package path).
    ///
    /// Semantic analysis admits axis-join concat only when `is_tensor_namespace` holds
    /// for the Path binding. Lowering mirrors that gate with the frozen provider import:
    /// the binding's package path is `norma:tensor`. Only when no path is recorded
    /// does it fall back to the recorded item spelling `tensor`.
    fn is_tensor_namespace_receiver(&self, receiver: &HirExpression) -> bool {
        let HirExpressionKind::Path(def_id) = receiver.kind else {
            return false;
        };
        let Some(import) = self.context.frozen.imports.provider_imports.get(&def_id) else {
            return false;
        };
        if !import.namespace {
            return false;
        }
        let Some(interner) = self.context.interner else {
            return false;
        };
        if let Some(path) = import.module.last() {
            return matches!(interner.resolve(*path), "norma:tensor" | "faber:tensor");
        }
        interner.resolve(import.item) == "tensor"
    }

    fn lower_tensor_permute(
        &mut self,
        receiver: &HirExpression,
        transpose_args: Option<&[HirCallArg]>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let receiver_ty = self.method_receiver_payload_id(receiver.ty?);
        let expr_ty = self.expr_ty(expr)?;
        let map = match transpose_args {
            Some(args) => {
                let literal = |arg: &HirCallArg| -> Option<usize> {
                    match &arg.expr.kind {
                        HirExpressionKind::Literal(HirLiteral::Int(v)) => usize::try_from(*v).ok(),
                        _ => None,
                    }
                };
                let (first, second) = (literal(&args[0])?, literal(&args[1])?);
                let rank = match self.types.get(receiver_ty) {
                    Type::Tensor(_, shape) => match self.types.get_index(*shape) {
                        IndexExpr::Tuple(dims) => dims.len(),
                        _ => 1,
                    },
                    _ => return None,
                };
                match radix_semantic_core::axis_correspondence::AxisPermutation::transpose(rank, first, second) {
                    Ok(map) => map,
                    Err(error) => {
                        self.errors
                            .push(super::axis_correspondence::axis_correspondence_error(error, expr.span));
                        return None;
                    }
                }
            }
            None => {
                // The checker's pre-specialization map is the same payload AIR lowering
                // reads; the scoped resolution remains for a call that published none.
                let checked = self
                    .types
                    .tensor_permutations
                    .get(&receiver.id.0)
                    .cloned()
                    .and_then(|map| {
                        radix_semantic_core::axis_correspondence::AxisPermutation::new(
                            map.into_iter().map(usize::from).collect(),
                        )
                        .ok()
                    });
                let sizes = self.signature.size_params.clone();
                let scoped = || {
                    super::axis_correspondence::resolve_scoped_tensor_axis_correspondence(
                        receiver_ty,
                        expr_ty.semantic_id(),
                        self.types,
                        &sizes,
                        &sizes,
                    )
                };
                match checked.map(Ok).unwrap_or_else(scoped) {
                    Ok(map) => map,
                    Err(error) => {
                        self.errors
                            .push(super::axis_correspondence::axis_correspondence_error(error, expr.span));
                        return None;
                    }
                }
            }
        };
        let receiver_value = self.lower_expr_value(receiver)?;
        if map.as_slice() == [1, 0] {
            return Some(self.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                vec![receiver_value],
                expr_ty,
                expr.span,
            ));
        }
        let payload = radix_mir::MirTensorPermute::from_usizes(map.as_slice()).ok()?;
        Some(self.runtime_call_value(MirIntrinsic::TensorPermute(payload), vec![receiver_value], expr_ty, expr.span))
    }

    /// Emit the namespace join form as the allocating axis
    /// concatenation; extent agreement off-axis is a runtime check in the
    /// interpreter/device executors, and the slice-axis companion serves VJP.
    fn lower_tensor_join_axis(&mut self, args: &[HirCallArg], expr: &HirExpression) -> Option<MirOperand> {
        let axis = match &args[0].expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(v)) => i64::try_from(*v).ok()?,
            _ => {
                self.errors
                    .push(MirError::validation(expr.span, "axis must be a nonnegative signed constant"));
                return None;
            }
        };
        let HirExpressionKind::Array(elements) = &args[1].expr.kind else {
            self.errors
                .push(MirError::validation(args[1].span, "peers must be a tensor list literal"));
            return None;
        };
        let mut operands = vec![MirOperand::Constant(MirConstant::Int(axis))];
        for element in elements {
            let radix_hir::HirArrayElement::Expr(peer) = element else {
                self.errors
                    .push(MirError::validation(args[1].span, "peers must be tensor expressions"));
                return None;
            };
            operands.push(self.lower_expr_value(peer)?);
        }
        let expr_ty = self.expr_ty(expr)?;
        Some(self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorConcat),
            operands,
            expr_ty,
            expr.span,
        ))
    }

    fn collection_method_op(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        _call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<MirCollectionOp> {
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(MirError::missing_type(span, "collection method receiver"));
            return None;
        };
        let method_name = self.resolve_method_name(method)?;
        let method_name = method_name
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(method_name);
        if matches!(receiver.kind, HirExpressionKind::Empty) && method_name == "crea" && args.len() == 2 {
            return Some(MirCollectionOp::TensorCreate);
        }
        let payload = self.types.get(self.method_receiver_payload_id(receiver_ty));
        let entry = match payload {
            Type::Ledger(key, value) => {
                radix_intrinsics::lookup_method_for_type(&Type::Map(*key, *value), method_name, args.len())?
            }
            Type::Primitive(Primitive::Decimal)
                if matches!(method_name, "floor" | "ceiling" | "round" | "truncate") =>
            {
                self.lookup_method_for_payload(&Type::Primitive(Primitive::Float), method_name, args.len())?
            }
            Type::SizedNumeric(Primitive::Int, width)
                if width.is_decimal() && matches!(method_name, "floor" | "ceiling" | "round" | "truncate") =>
            {
                self.lookup_method_for_payload(&Type::Primitive(Primitive::Float), method_name, args.len())?
            }
            other => self.lookup_method_for_payload(other, method_name, args.len())?,
        };
        let op = radix_intrinsics::mir_collection_op(entry)?;
        if matches!(
            op,
            MirCollectionOp::TensorCruxEntropia | MirCollectionOp::TensorCruxEntropiaInteger
        ) {
            return radix_intrinsics::cross_entropy_mir_op(self.types, args.first()?.expr.ty?, args.len());
        }
        Some(op)
    }

    fn lower_source_attention(
        &mut self,
        receiver: &HirExpression,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let deferred = match self.resolve_softmax_mask_policy(generic_args, expr.id, expr.span)? {
            TensorSoftmaxMask::Full => {
                self.errors
                    .push(attention_error(expr.span, "attention_policy_full_unsupported"));
                return None;
            }
            TensorSoftmaxMask::Causal => None,
            TensorSoftmaxMask::Forwarded(param) => Some(param),
        };
        let (k, v, scale, cursors) = match args {
            [k, v, scale] => (k, v, scale, None),
            [k, v, scale, valid, pos] => (k, v, scale, Some((valid, pos))),
            _ => {
                self.errors
                    .push(attention_error(expr.span, "attention_shape_unsupported"));
                return None;
            }
        };
        let operand_types = [receiver.ty?, k.expr.ty?, v.expr.ty?].map(|ty| self.method_receiver_payload_id(ty));
        let axes = match radix_types::attention::attention_axes_for_cache(self.types, operand_types, cursors.is_some())
        {
            Ok(axes) => axes,
            Err(issue) => {
                self.errors.push(attention_error(expr.span, issue));
                return None;
            }
        };
        let q = self.lower_expr_value(receiver)?;
        let k = self.lower_expr_value(&k.expr)?;
        let v = self.lower_expr_value(&v.expr)?;
        let scale = self.lower_expr_value(&scale.expr)?;
        let mut operands = vec![q, k, v, scale];
        if let Some((valid, pos)) = cursors {
            operands.push(self.lower_expr_value(&valid.expr)?);
            operands.push(self.lower_expr_value(&pos.expr)?);
        }
        operands.push(MirOperand::Constant(MirConstant::Int(5)));
        operands.extend(
            axes.into_iter()
                .map(|n| MirOperand::Constant(MirConstant::Int(n))),
        );
        let ty = self.expr_ty(expr)?;
        let local = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id: local, name: None, ty, mutable: true, span: expr.span });
        self.runtime_call_to_place(
            Some(MirPlace::local(local)),
            MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention),
            operands,
            ty,
            expr.span,
        );
        let result = MirOperand::Place(MirPlace::local(local));
        if let Some(param) = deferred {
            self.record_deferred_tensor_policy(
                &result,
                super::MirTensorPolicyOp::AttentionMask,
                param,
                expr.id,
                expr.span,
            )?;
        }
        Some(result)
    }

    /// A checked scatter call spells the axis first; MIR carries it after the
    /// destination, IDs and updates, followed by the concrete policy.
    fn lower_device_scatter(
        &mut self,
        receiver: &HirExpression,
        generic_args: &[TypeId],
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let [axis, ids, updates] = args else {
            return None;
        };
        let axis = match &axis.expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(axis)) => i64::try_from(*axis).ok(),
            _ => None,
        };
        let Some(axis) = axis else {
            self.errors.push(MirError::validation(
                expr.span,
                "scatter axis must be a nonnegative signed constant",
            ));
            return None;
        };
        let word = match generic_args {
            [] => Some("overwrite"),
            [arg] => self.context.interner.and_then(|interner| {
                let Type::Param(symbol) = self.types.get(*arg) else {
                    return None;
                };
                radix_types::parse_explicit_policy(interner.resolve(*symbol))
            }),
            _ => None,
        };
        let (policy, forwarded) = match word {
            Some("overwrite") if generic_args.is_empty() => (0, None),
            Some(word) => match scatter_policy_code(word) {
                Some(code) => (code, None),
                None => {
                    let Some(symbol) = self
                        .context
                        .interner
                        .and_then(|interner| interner.lookup(word))
                    else {
                        self.errors
                            .push(MirError::not_yet(expr.span, "device scatter requires a resolved policy"));
                        return None;
                    };
                    // The semantic checker has already verified this is a policy
                    // parameter whose domain is a subset of scatter's policies.
                    (0, Some(symbol))
                }
            },
            None => {
                self.errors
                    .push(MirError::not_yet(expr.span, "device scatter requires a resolved policy"));
                return None;
            }
        };
        let ty = self.expr_ty(expr)?;
        let dst = self.lower_expr_value(receiver)?;
        let ids = self.lower_expr_value(&ids.expr)?;
        let updates = self.lower_expr_value(&updates.expr)?;
        let result = self.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
            vec![
                dst,
                ids,
                updates,
                MirOperand::Constant(MirConstant::Int(axis)),
                MirOperand::Constant(MirConstant::Int(policy)),
            ],
            ty,
            expr.span,
        );
        if let Some(param) = forwarded {
            self.record_deferred_tensor_policy(&result, super::MirTensorPolicyOp::Scatter, param, expr.id, expr.span)?;
        }
        Some(result)
    }

    /// Resolve the layout policy for `.rope<size D[, via Layout]>`, allowing a
    /// forwarded enclosing `via Layout` parameter inside a generic template to
    /// defer collection-op dispatch until monomorphization or package instantiation.
    pub(super) fn resolve_rope_layout_policy(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<TensorRopeLayout> {
        if let Some(interner) = self.context.interner {
            for &ty in generic_args {
                if let Type::Param(symbol) = self.types.get(ty)
                    && let Some(word) = radix_types::parse_explicit_policy(interner.resolve(*symbol))
                {
                    match rope_layout_op(word) {
                        Some(MirCollectionOp::TensorRope) => return Some(TensorRopeLayout::Interleaved),
                        Some(MirCollectionOp::TensorRopeHalf) => return Some(TensorRopeLayout::Half),
                        _ => {}
                    }
                }
            }
        }
        match self.resolved_catalog_policy_word(call_id, "layout", "interleaved") {
            Ok(word) => match rope_layout_op(&word) {
                Some(MirCollectionOp::TensorRope) => Some(TensorRopeLayout::Interleaved),
                Some(MirCollectionOp::TensorRopeHalf) => Some(TensorRopeLayout::Half),
                _ => {
                    self.errors
                        .push(MirError::not_yet(span, format!("unknown rope layout policy `{word}`")));
                    None
                }
            },
            Err(Some(param_symbol)) => Some(TensorRopeLayout::Forwarded(param_symbol)),
            Err(None) => {
                let parameter = self.unresolved_catalog_policy_operand(None);
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded rope layout policy `{parameter}` is not specialized yet"),
                ));
                None
            }
        }
    }

    /// Resolve the mask policy for `.softmax[<via Mask>]`, allowing a forwarded
    /// enclosing `via Mask` parameter inside a generic template to defer
    /// collection-op dispatch until monomorphization or package instantiation.
    pub(super) fn resolve_softmax_mask_policy(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<TensorSoftmaxMask> {
        if let Some(interner) = self.context.interner {
            for &ty in generic_args {
                if let Type::Param(symbol) = self.types.get(ty)
                    && let Some(word) = radix_types::parse_explicit_policy(interner.resolve(*symbol))
                {
                    match softmax_mask_op(word, MirCollectionOp::TensorSoftmax) {
                        Some(MirCollectionOp::TensorSoftmax) => return Some(TensorSoftmaxMask::Full),
                        Some(MirCollectionOp::TensorCausalMaskedSoftmax) => return Some(TensorSoftmaxMask::Causal),
                        _ => {}
                    }
                }
            }
        }
        match self.resolved_catalog_policy_word(call_id, "mask", "full") {
            Ok(word) => match softmax_mask_op(&word, MirCollectionOp::TensorSoftmax) {
                Some(MirCollectionOp::TensorSoftmax) => Some(TensorSoftmaxMask::Full),
                Some(MirCollectionOp::TensorCausalMaskedSoftmax) => Some(TensorSoftmaxMask::Causal),
                _ => {
                    self.errors
                        .push(MirError::not_yet(span, format!("unknown softmax mask policy `{word}`")));
                    None
                }
            },
            Err(Some(param_symbol)) => Some(TensorSoftmaxMask::Forwarded(param_symbol)),
            Err(None) => {
                let parameter = self.unresolved_catalog_policy_operand(None);
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded softmax mask policy `{parameter}` is not specialized yet"),
                ));
                None
            }
        }
    }

    /// Record a placeholder `.rope` or `.softmax` call whose collection op depends on
    /// an enclosing `<via>` policy parameter.
    pub(super) fn record_deferred_tensor_policy(
        &mut self,
        value: &MirOperand,
        op: super::MirTensorPolicyOp,
        policy_param: Symbol,
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<()> {
        let destination = match value {
            MirOperand::Temp(id) => super::MirTensorPolicyDestination::Temp(*id),
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(id) => super::MirTensorPolicyDestination::Local(id),
                MirPlaceBase::Temp(id) => super::MirTensorPolicyDestination::Temp(id),
            },
            _ => {
                self.errors
                    .push(MirError::validation(span, "deferred tensor policy call has no destination"));
                return None;
            }
        };
        let policy_map = self
            .types
            .forwarded_builtin_policy_words
            .get(&call_id.0)
            .cloned()
            .unwrap_or_default();
        if let Ok(mut queue) = self.context.tensor_edges.pending_tensor_policies.lock() {
            queue.push(super::PendingTensorPolicy {
                function: self.signature.parent_function_id,
                destination,
                policy_param,
                policy_map,
                op,
                span,
            });
            Some(())
        } else {
            self.errors.push(MirError::validation(
                span,
                "deferred tensor policy queue was poisoned during lowering",
            ));
            None
        }
    }

    /// Read the concrete policy word bound to one catalog generic at this call.
    ///
    /// The semantic generic binder records defaulted and explicit witnesses by
    /// parameter name for the call expression `call_id`. A forwarded enclosing
    /// `<via V>` parameter is not a concrete word yet; `Err(Some(symbol))` returns
    /// it so the caller can refuse the specialization by name instead of guessing.
    /// An unsolved `via _` hole returns `Err(None)` and is refused the same way.
    fn resolved_catalog_policy_word(
        &self,
        call_id: radix_hir::HirId,
        parameter: &str,
        fallback: &str,
    ) -> Result<String, Option<Symbol>> {
        let Some(interner) = self.context.interner else {
            return Ok(fallback.to_owned());
        };
        if let Some(policy) = self
            .call_resolved_generic_row(None, call_id)
            .and_then(|row| row.policy_argument(interner, parameter))
        {
            return match policy {
                radix_types::GenericPolicyArg::Policy(symbol) => Ok(interner.resolve(symbol).to_owned()),
                radix_types::GenericPolicyArg::Param(symbol) => Err(Some(symbol)),
                radix_types::GenericPolicyArg::Infer(_) => Err(None),
            };
        }
        Ok(fallback.to_owned())
    }

    /// Resolve the direction policy for a list `ordina` / `ordinata` sort, `argsort`,
    /// or `topk` call expression `call_id`, allowing a forwarded enclosing `via Dir`
    /// parameter inside a generic template to defer direction expansion until
    /// monomorphization or package instantiation. The default is the row's: sort and
    /// argsort ascending, topk descending.
    pub(super) fn resolve_list_direction(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
        descending_default: bool,
    ) -> Option<ListSortDirection> {
        if let Some(interner) = self.context.interner {
            for &ty in generic_args {
                if let Type::Param(symbol) = self.types.get(ty)
                    && let Some(word) = radix_types::parse_explicit_policy(interner.resolve(*symbol))
                    && let Some(descending) = sort_direction_descending(word)
                {
                    return Some(if descending {
                        ListSortDirection::Descending
                    } else {
                        ListSortDirection::Ascending
                    });
                }
            }
        }
        let default = if descending_default {
            radix_lexer::KeywordId::Descendens.canonical_key()
        } else {
            radix_lexer::KeywordId::Ascendens.canonical_key()
        };
        match self.resolved_catalog_policy_word(call_id, "direction", default) {
            Ok(word) => match sort_direction_descending(&word) {
                Some(false) => Some(ListSortDirection::Ascending),
                Some(true) => Some(ListSortDirection::Descending),
                None => {
                    self.errors
                        .push(MirError::not_yet(span, format!("unknown list direction policy `{word}`")));
                    None
                }
            },
            Err(Some(param_symbol)) => Some(ListSortDirection::Forwarded(param_symbol)),
            Err(None) => {
                let parameter = self.unresolved_catalog_policy_operand(None);
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded list direction policy `{parameter}` is not specialized yet"),
                ));
                None
            }
        }
    }

    /// Resolve whether list `biseca` selects the upper bound.
    ///
    /// The default is the lower bound; `via superior` selects the upper bound.
    /// A forwarded enclosing policy parameter defers until specialization, as the
    /// sort direction does.
    pub(super) fn resolve_list_bisect_upper(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<bool> {
        if let Some(interner) = self.context.interner {
            for &ty in generic_args {
                if let Type::Param(symbol) = self.types.get(ty)
                    && let Some(word) = radix_types::parse_explicit_policy(interner.resolve(*symbol))
                    && let Some(upper) = bisect_bound_upper(word)
                {
                    return Some(upper);
                }
            }
        }
        let default_lower = radix_lexer::KeywordId::Inferior.canonical_key();
        match self.resolved_catalog_policy_word(call_id, "direction", default_lower) {
            Ok(word) => match bisect_bound_upper(&word) {
                Some(upper) => Some(upper),
                None => {
                    self.errors.push(MirError::not_yet(
                        span,
                        format!("unknown list bisect direction policy `{word}`"),
                    ));
                    None
                }
            },
            Err(Some(param_symbol)) => {
                let parameter = self.unresolved_catalog_policy_operand(Some(param_symbol));
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded list bisect direction policy `{parameter}` is not specialized yet"),
                ));
                None
            }
            Err(None) => {
                let parameter = self.unresolved_catalog_policy_operand(None);
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded list bisect direction policy `{parameter}` is not specialized yet"),
                ));
                None
            }
        }
    }

    pub(super) fn record_deferred_sort_direction(
        &mut self,
        sorted: &MirOperand,
        policy_param: Symbol,
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<()> {
        let MirOperand::Temp(destination) = *sorted else {
            self.errors.push(MirError::unsupported(
                span,
                "deferred list sort did not lower to a value temporary",
            ));
            return None;
        };
        let policy_map = self
            .types
            .forwarded_builtin_policy_words
            .get(&call_id.0)
            .cloned()
            .unwrap_or_default();
        if let Ok(mut queue) = self.context.tensor_edges.pending_sort_directions.lock() {
            queue.push(super::PendingSortDirection {
                function: self.signature.parent_function_id,
                destination,
                policy_param,
                policy_map,
                span,
            });
            Some(())
        } else {
            self.errors.push(MirError::unsupported(
                span,
                "deferred list sort queue was poisoned during lowering",
            ));
            None
        }
    }

    /// Resolve whether the list `ordina` / `ordinata` call expression `call_id` sorts
    /// descending.
    ///
    /// Specialized clones carry their substituted canonical policy word directly in
    /// `generic_args` even when multiple clones share the template's source span.
    /// Direct calls fall back to the `resolved_generic_calls` witness recorded for
    /// `call_id`, failing closed if a forwarded parameter was not specialized.
    pub(super) fn resolve_list_sort_descending(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
    ) -> Option<bool> {
        self.resolve_list_direction_bool(generic_args, call_id, span, false)
    }

    /// Collapse [`Self::resolve_list_direction`] to a descending flag, refusing a
    /// forwarded parameter that has not been specialized. Argsort passes the
    /// ascending default and topk the descending one.
    fn resolve_list_direction_bool(
        &mut self,
        generic_args: &[TypeId],
        call_id: radix_hir::HirId,
        span: Span,
        descending_default: bool,
    ) -> Option<bool> {
        match self.resolve_list_direction(generic_args, call_id, span, descending_default)? {
            ListSortDirection::Ascending => Some(false),
            ListSortDirection::Descending => Some(true),
            ListSortDirection::Forwarded(param) => {
                let parameter = self.unresolved_catalog_policy_operand(Some(param));
                self.errors.push(MirError::not_yet(
                    span,
                    format!("forwarded list direction policy `{parameter}` is not specialized yet"),
                ));
                None
            }
        }
    }

    /// Spell one unresolved catalog policy operand for a refusal diagnostic.
    ///
    /// A forwarded parameter keeps its name; an unsolved hole stays a hole.
    fn unresolved_catalog_policy_operand(&self, unresolved: Option<Symbol>) -> String {
        match unresolved {
            None => "via _".to_owned(),
            Some(symbol) => self
                .context
                .interner
                .map_or_else(|| "policy".to_owned(), |interner| interner.resolve(symbol).to_owned()),
        }
    }

    fn lookup_method_for_payload(
        &self,
        payload: &Type,
        method_name: &str,
        arg_count: usize,
    ) -> Option<&'static radix_intrinsics::MethodIntrinsic> {
        if let Type::Param(sym) = payload
            && let Some(&kind) = self.signature.numeric_params.get(sym)
        {
            let proxy = match kind {
                radix_syntax::NumericParamKind::Float => Type::Primitive(Primitive::Float),
                radix_syntax::NumericParamKind::Decimal => Type::SizedNumeric(Primitive::Int, NumericWidth::D64),
                radix_syntax::NumericParamKind::Signed | radix_syntax::NumericParamKind::Unsigned => {
                    Type::Primitive(Primitive::Int)
                }
                radix_syntax::NumericParamKind::Bits | radix_syntax::NumericParamKind::Word => {
                    Type::Bits(radix_types::BitsWidth::B64)
                }
                radix_syntax::NumericParamKind::Page => Type::Pages { count: radix_types::IndexId(0) },
            };
            return radix_intrinsics::lookup_method_for_type(&proxy, method_name, arg_count);
        }
        radix_intrinsics::lookup_method_for_type(payload, method_name, arg_count)
    }

    /// Resolve a canonical method symbol using the context interner, or `None` if none was
    /// supplied.
    ///
    /// The symbol must belong to that interner; this does not localize or normalize method
    /// spelling.
    pub(super) fn resolve_method_name(&self, method: Symbol) -> Option<&str> {
        self.context
            .interner
            .map(|interner| interner.resolve(method))
    }

    /// Emit an intrinsic, returning its temp or unit for canonical `vacuum`.
    ///
    /// Arguments must be evaluated with compatible types. Value returns allocate one temp; no
    /// validation or failure edges are added. Sealed frontiers record builder errors even though an
    /// operand is returned.
    pub(super) fn runtime_call_value(
        &mut self,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) -> MirOperand {
        if self.is_vacuum(return_ty) {
            self.runtime_call_to_place(None, intrinsic, args, return_ty, span);
            return MirOperand::Constant(MirConstant::Unit);
        }

        let temp = self.push_temp(return_ty, span);
        self.runtime_call_to_place(Some(MirPlace::temp(temp)), intrinsic, args, return_ty, span);
        MirOperand::Temp(temp)
    }

    /// Append an intrinsic with an explicit destination, allocating no result storage.
    ///
    /// `None` discards results (required for vacuum); `Some(place)` must accept `return_ty` in this
    /// builder's storage/arenas. Sealed frontiers diagnose without appending. No validation, error
    /// continuation, or execution occurs.
    pub(super) fn runtime_call_to_place(
        &mut self,
        destination: Option<MirPlace>,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        return_ty: MirType,
        span: Span,
    ) {
        self.append_stmt(MirStatement {
            kind: MirStatementKind::RuntimeCall { destination, call: MirRuntimeCall { intrinsic, args, return_ty } },
            span,
        });
    }
}

/// Return an existing equal operand's position or append it once to the shape argument vector.
///
/// Returns an error if the position cannot fit in `u32`; failed conversion does not append.
fn append_runtime_shape_argument(arguments: &mut Vec<MirOperand>, operand: MirOperand) -> Result<u32, String> {
    if let Some(position) = arguments.iter().position(|existing| existing == &operand) {
        return u32::try_from(position).map_err(|_| "runtime shape check has too many operands".to_owned());
    }
    let argument =
        u32::try_from(arguments.len()).map_err(|_| "runtime shape check has too many operands".to_owned())?;
    arguments.push(operand);
    Ok(argument)
}

/// Private vector dispatch classification; concrete lane expansion belongs to MIR.
#[derive(Clone, Copy)]
enum VectorMethodKind {
    /// Inner product, yielding an element scalar.
    Dot,
    /// Four byte lanes accumulated into i32.
    Dot4,
    /// Cross product, yielding a vector.
    Cross,
    /// Lane count.
    Longitudo,
    /// Euclidean magnitude.
    Norm,
    /// Unit-length vector.
    Normalizata,
    /// Vector creation operation.
    Crea,
    /// Per-lane arithmetic, with scalar/vector peer classification deferred to the caller.
    Elementwise(MirLaneOp),
}

/// Map canonical vector method spellings to deferred operations; `None` lets dispatch continue.
fn vector_method_kind(method_name: &str) -> Option<VectorMethodKind> {
    match method_name {
        "dot" => Some(VectorMethodKind::Dot),
        "dot4" => Some(VectorMethodKind::Dot4),
        "cross" => Some(VectorMethodKind::Cross),
        "longitudo" => Some(VectorMethodKind::Longitudo),
        "norm" => Some(VectorMethodKind::Norm),
        "normalize" => Some(VectorMethodKind::Normalizata),
        "crea" => Some(VectorMethodKind::Crea),
        "addita" => Some(VectorMethodKind::Elementwise(MirLaneOp::Add)),
        "subtracta" => Some(VectorMethodKind::Elementwise(MirLaneOp::Sub)),
        "multiplicata" => Some(VectorMethodKind::Elementwise(MirLaneOp::Mul)),
        "divisa" => Some(VectorMethodKind::Elementwise(MirLaneOp::Div)),
        _ => None,
    }
}

/// Map elementwise matrix methods to shared lane arithmetic; specialized methods dispatch earlier.
fn matrix_method_kind(method_name: &str) -> Option<MirLaneOp> {
    match method_name {
        "addita" => Some(MirLaneOp::Add),
        "subtracta" => Some(MirLaneOp::Sub),
        "multiplicata" => Some(MirLaneOp::Mul),
        "divisa" => Some(MirLaneOp::Div),
        _ => None,
    }
}

/// Choose the canonical method twin for a supported glyph/operand family.
///
/// `None` means no mapping; callers reject it rather than inventing an intrinsic. Outer products
/// and row-vector/matrix contraction are handled before this mapping.
fn glyph_method_name(op: HirBinOp, lhs_ty: &Type, rhs_ty: &Type) -> Option<&'static str> {
    match (op, lhs_ty, rhs_ty) {
        (HirBinOp::Dot, Type::Vector(..), Type::Vector(..)) => Some("dot"),
        (HirBinOp::Dot, Type::Matrix(..), Type::Matrix(..)) | (HirBinOp::Dot, Type::Tensor(..), Type::Tensor(..)) => {
            Some("matmul")
        }
        (HirBinOp::Dot, Type::Matrix(..), Type::Vector(..)) => Some("applica"),
        (HirBinOp::Cross, Type::Vector(..), Type::Vector(..)) => Some("cross"),
        (HirBinOp::Hadamard, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Hadamard, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Hadamard, Type::Tensor(..), Type::Tensor(..)) => Some("multiplicata"),
        (HirBinOp::HadamardDiv, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::HadamardDiv, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::HadamardDiv, Type::Tensor(..), Type::Tensor(..)) => Some("divisa"),
        (HirBinOp::Add, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Add, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Add, Type::Tensor(..), Type::Tensor(..)) => Some("addita"),
        (HirBinOp::Sub, Type::Vector(..), Type::Vector(..))
        | (HirBinOp::Sub, Type::Matrix(..), Type::Matrix(..))
        | (HirBinOp::Sub, Type::Tensor(..), Type::Tensor(..)) => Some("subtracta"),
        _ => None,
    }
}

/// Identify operations needing bounded-cord widening when used on a text receiver.
///
/// The same operations can accept nontext collections; this predicate alone is not dispatch.
fn is_text_receiver_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::Index
            | MirCollectionOp::Contains
            | MirCollectionOp::Find
            | MirCollectionOp::StartsWith
            | MirCollectionOp::EndsWith
            | MirCollectionOp::Split
            | MirCollectionOp::Uppercase
            | MirCollectionOp::Lowercase
            | MirCollectionOp::Trim
            | MirCollectionOp::Replace
            | MirCollectionOp::TextEscape
    )
}

/// Find a structural shape argument containing `_` whose operand must come from the result type.
///
/// Returns `None` for other ops, missing/non-array arguments, or arrays without inference holes.
fn tensor_shape_hole_argument(op: MirCollectionOp, args: &[HirCallArg]) -> Option<usize> {
    let index = match op {
        MirCollectionOp::TensorReshape | MirCollectionOp::TensorExpand => 0,
        MirCollectionOp::TensorCreate | MirCollectionOp::TensorFromFlat => 1,
        _ => return None,
    };
    let HirExpressionKind::Array(elements) = &args.get(index)?.expr.kind else {
        return None;
    };
    elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
        .then_some(index)
}

/// Append a projection without changing the base or earlier projections; callers prove its
/// validity.
fn projected_operand(place: &MirPlace, projection: MirProjection) -> MirOperand {
    let mut projections = place.projections.clone();
    projections.push(projection);
    MirOperand::Place(MirPlace { base: place.base.clone(), projections })
}

/// Project a zero-based lane from an addressable vector; this does not check its width.
fn vector_lane_operand(place: &MirPlace, lane: u8) -> MirOperand {
    projected_operand(place, MirProjection::VectorLane(lane))
}

/// Project a zero-based row/column from an addressable matrix, preserving prior projections.
///
/// The caller must supply in-bounds coordinates and compatible matrix metadata; no storage is
/// allocated and no bounds check or arithmetic is emitted.
pub(super) fn matrix_cell_operand(place: &MirPlace, row: u8, column: u8) -> MirOperand {
    projected_operand(place, MirProjection::MatrixCell { row, column })
}

#[cfg(test)]
#[path = "octeti_tensor_size_param_test.rs"]
mod octeti_tensor_size_param_test;

#[cfg(test)]
#[path = "witness_call_test.rs"]
mod witness_call_test;

#[cfg(test)]
#[path = "direct_byte_sink_test.rs"]
mod direct_byte_sink_test;
#[cfg(test)]
#[path = "sink_into_test.rs"]
mod sink_into_test;

#[cfg(test)]
#[path = "imported_default_test.rs"]
mod imported_default_test;

#[cfg(test)]
#[path = "unary_mut_param_test.rs"]
mod unary_mut_param_test;

#[cfg(test)]
#[path = "alias_chain_defaults_test.rs"]
mod alias_chain_defaults_test;

#[cfg(test)]
#[path = "omitted_optional_test.rs"]
mod omitted_optional_test;

#[cfg(test)]
#[path = "scriptum_optional_test.rs"]
mod scriptum_optional_test;

#[cfg(test)]
#[path = "ad_opener_test.rs"]
mod ad_opener_test;

#[cfg(test)]
#[path = "lane_coordinate_test.rs"]
mod lane_coordinate_test;

#[cfg(test)]
#[path = "byte_view_conversio_test.rs"]
mod byte_view_conversio_test;

#[cfg(test)]
#[path = "indexed_gather_layout_test.rs"]
mod indexed_gather_layout_test;

#[cfg(test)]
#[path = "byte_slice_view_pipeline_test.rs"]
mod byte_slice_view_pipeline_test;

#[cfg(test)]
#[path = "coalesce_reference_pipeline_test.rs"]
mod coalesce_reference_pipeline_test;

#[cfg(test)]
#[path = "shaped_conversion_test.rs"]
mod shaped_conversion_test;

#[cfg(test)]
#[path = "complex_shaped_conversion_test.rs"]
mod complex_shaped_conversion_test;

#[cfg(test)]
#[path = "extremum_width_test.rs"]
mod extremum_width_test;

#[cfg(test)]
#[path = "runtime/imaginary_postfix_test.rs"]
mod imaginary_postfix_test;

#[cfg(test)]
#[path = "text_bytes_view_test.rs"]
mod text_bytes_view_test;

#[cfg(test)]
#[path = "word_bit_test.rs"]
mod word_bit_test;

/// Map a canonical sort-direction policy key to its descending flag.
pub(super) fn sort_direction_descending(word: &str) -> Option<bool> {
    match radix_lexer::KeywordId::from_canonical_key(word) {
        Some(radix_lexer::KeywordId::Ascendens) => Some(false),
        Some(radix_lexer::KeywordId::Descendens) => Some(true),
        _ => None,
    }
}

/// Map a canonical bisect-bound policy key to its upper-bound flag.
pub(super) fn bisect_bound_upper(word: &str) -> Option<bool> {
    match radix_lexer::KeywordId::from_canonical_key(word) {
        Some(radix_lexer::KeywordId::Inferior) => Some(false),
        Some(radix_lexer::KeywordId::Superior) => Some(true),
        _ => None,
    }
}

/// MIR policy codes shared by direct and specialized device scatter calls.
pub(super) fn scatter_policy_code(word: &str) -> Option<i64> {
    match radix_lexer::KeywordId::from_canonical_key(word) {
        Some(radix_lexer::KeywordId::Summa) => Some(1),
        Some(radix_lexer::KeywordId::Factum) => Some(2),
        Some(radix_lexer::KeywordId::Maxima) => Some(3),
        Some(radix_lexer::KeywordId::Minima) => Some(4),
        _ => None,
    }
}

#[cfg(test)]
#[path = "literal_register_construction_test.rs"]
mod literal_register_construction_test;

#[cfg(test)]
#[path = "matrix_determinant_test.rs"]
mod matrix_determinant_test;

#[cfg(test)]
#[path = "glyph_dot_dense_test.rs"]
mod glyph_dot_dense_test;

#[cfg(test)]
#[path = "unsigned_call_arg_test.rs"]
mod unsigned_call_arg_test;
