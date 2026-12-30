//! Collection and tensor conversion routing for explicit `↥` rows.
//!
//! `convert.rs` dispatches here once a conversion's source and target families
//! are known. This module owns dense/sparse pairing, cross-collection family
//! bridges, list-to-vector/matrix/tensor shapes, and rectangular list literals.
//! Bounded ASCII/text/bytes guards stay in `convert.rs`.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;

impl TypeChecker<'_> {
    /// Validate dense/sparse representation pairs without claiming a result.
    ///
    /// A tensor/sparse pair needs equal elements and locally unifiable shapes;
    /// any other pairing involving sparse storage is refused. `None` covers
    /// both an admitted pair and an unrelated pair, so dispatch must continue.
    /// `Some(error_type)` means a named refusal was appended.
    pub(super) fn check_sparse_tensor_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let source = self.types.get(source_resolved);
        let target = self.types.get(target_resolved);

        let Some((from_elem, from_shape, to_elem, to_shape)) = sparse_tensor_pair(source, target)
        else {
            if matches!(source, Type::Sparse(_, _)) || matches!(target, Type::Sparse(_, _)) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::SparsaCollectionUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return None;
        };

        if !self.types.equals(from_elem, to_elem) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::SparsaTensorElementMismatch,
                span,
            );
            return Some(self.error_type);
        }

        if !self.index_shapes_unify(from_shape, to_shape) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::SparsaTensorShapeMismatch,
                span,
            );
            return Some(self.error_type);
        }

        None
    }

    /// Reject tensor/scalar crossings. The authored same-family firewall is
    /// checked before dispatch, independently of any selected scalar policy.
    pub(super) fn check_tensor_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let issue = match (
            self.types.get(source_resolved),
            self.types.get(target_resolved),
        ) {
            (Type::Tensor(_, _), target) if Self::is_tensor_scalar_extract_target(target) => {
                Some(radix_diagnostics::DiagnosticId::TensorToScalarUnsupported)
            }
            (source, Type::Tensor(_, _)) if Self::is_tensor_scalar_extract_target(source) => {
                Some(radix_diagnostics::DiagnosticId::ScalarToTensorUnsupported)
            }
            _ => None,
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// The exact `tensor ↔ vector` and `tensor ↔ matrix` family crossings.
    /// Accepting the pair needs equal element types and equal static extents;
    /// the extent and element refusals reuse the tensor issues. Pairs outside
    /// these four (non-static extents, another rank, every other family
    /// pairing) are not this bridge and keep their existing refusal.
    pub(in crate::passes::typecheck) fn check_collection_family_bridge_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (source_elem, target_elem, source_extents, target_extents) =
            self.collection_family_bridge_pair(source_resolved, target_resolved)?;
        if source_extents != target_extents {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::TensorShapeMismatch, span);
            return Some(self.error_type);
        }
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::TensorElementMismatch, span);
            return Some(self.error_type);
        }
        // The MIR bridge rows flatten the tensor through a `lista<elem>` carrier; intern it
        // here like the flat list→tensor row does for `lista<numerus>`, so immutable lowering
        // finds the element list type even when no source spelled it.
        self.types.ensure_array(target_elem);
        self.settle_conversion_result(recovery, source_ty, target_resolved, span);
        Some(target_resolved)
    }

    /// The four accepted bridge pairs, as `(source element, target element,
    /// source extents, target extents)`. Only a static rank-1 tensor against a
    /// literal vector width, or a static rank-2 tensor against a literal
    /// matrix shape, names a pair at all.
    fn collection_family_bridge_pair(
        &mut self,
        source_resolved: TypeId,
        target_resolved: TypeId,
    ) -> Option<(TypeId, TypeId, Vec<u64>, Vec<u64>)> {
        let pair = match (
            self.types.get(source_resolved).clone(),
            self.types.get(target_resolved).clone(),
        ) {
            (Type::Tensor(elem, shape), Type::Vector(vector_elem, width)) => {
                let width = u64::from(crate::literal_vector_width(width, self.types)?);
                let extents = self.static_tensor_extents(shape)?;
                let [extent] = extents.as_slice() else {
                    return None;
                };
                (elem, vector_elem, vec![*extent], vec![width])
            }
            (Type::Vector(vector_elem, width), Type::Tensor(elem, shape)) => {
                let width = u64::from(crate::literal_vector_width(width, self.types)?);
                let extents = self.static_tensor_extents(shape)?;
                let [extent] = extents.as_slice() else {
                    return None;
                };
                (vector_elem, elem, vec![width], vec![*extent])
            }
            (Type::Tensor(elem, shape), Type::Matrix(matrix_elem, matrix_shape)) => {
                let (rows, columns) = crate::literal_matrix_shape(matrix_shape, self.types)?;
                let extents = self.static_tensor_extents(shape)?;
                let [rows_extent, columns_extent] = extents.as_slice() else {
                    return None;
                };
                (
                    elem,
                    matrix_elem,
                    vec![*rows_extent, *columns_extent],
                    vec![u64::from(rows), u64::from(columns)],
                )
            }
            (Type::Matrix(matrix_elem, matrix_shape), Type::Tensor(elem, shape)) => {
                let (rows, columns) = crate::literal_matrix_shape(matrix_shape, self.types)?;
                let extents = self.static_tensor_extents(shape)?;
                let [rows_extent, columns_extent] = extents.as_slice() else {
                    return None;
                };
                (
                    matrix_elem,
                    elem,
                    vec![u64::from(rows), u64::from(columns)],
                    vec![*rows_extent, *columns_extent],
                )
            }
            _ => return None,
        };
        Some(pair)
    }

    /// Static extents of a tensor figura. A reduced rank-1 tensor keeps its
    /// surviving dim as a bare `Literal` shape rather than a one-element tuple
    /// (`tensor_index::sectio_axis0_shape` reads both spellings), so both mean
    /// one dim here.
    fn static_tensor_extents(&mut self, shape: crate::IndexId) -> Option<Vec<u64>> {
        let resolved = self.resolve_index(shape);
        let dims = match self.types.get_index(resolved) {
            IndexExpr::Tuple(dims) => dims.clone(),
            IndexExpr::Literal(value) => return Some(vec![*value]),
            _ => return None,
        };
        let mut extents = Vec::with_capacity(dims.len());
        for dim in dims {
            extents.push(self.static_index_extent(dim)?);
        }
        Some(extents)
    }

    /// A dimension's extent when it is a literal; `None` for any other index
    /// expression (a hole, a runtime extent, a computed length).
    fn static_index_extent(&mut self, index: crate::IndexId) -> Option<u64> {
        let resolved = self.resolve_index(index);
        match self.types.get_index(resolved) {
            IndexExpr::Literal(value) => Some(*value),
            _ => None,
        }
    }

    /// Whether the type is a scalar numeric (`numerus`/`fractus`, bare or
    /// sized): extracting one scalar from a whole tensor, or filling a whole
    /// tensor from one scalar, is a named refusal rather than a row.
    fn is_tensor_scalar_extract_target(ty: &Type) -> bool {
        matches!(
            ty,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    }

    /// Whether two shape index expressions unify (equal literals match,
    /// holes bind). The substitutions are local and discarded: this is a
    /// query, not a constraint recorded for later.
    pub(super) fn index_shapes_unify(
        &mut self,
        from_shape: crate::IndexId,
        to_shape: crate::IndexId,
    ) -> bool {
        let mut subs = handroll::FxHashMap::default();
        let mut index_unifier = crate::IndexUnifier::new(self.types, &mut subs);
        index_unifier.unify(from_shape, to_shape).is_ok()
    }

    /// Admit or refuse collection-family crossings after the specialized rows.
    ///
    /// `Some(error_type)` is a diagnosed refusal; `None` means continue, either
    /// because the pair is unrelated or because this guard admitted it. Flat
    /// list-to-tensor admission can add target-hole constraints and intern the
    /// MIR shape carrier; nested literals are rechecked with target-derived
    /// element context before rectangularity analysis. Remaining families use
    /// slot equality, not element conversion. This guard does not check runtime
    /// counts or settle defaults/channels.
    pub(super) fn check_collection_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        match validate_lista_to_tensor_source(source_resolved, target_resolved, self.types) {
            Ok(()) => return self.admit_flat_list_to_tensor(source, target_resolved, span),
            Err(ListaToTensorError::NonListSource) => {}
            Err(ListaToTensorError::NestedList) => {
                return self.check_rectangular_list_literal_conversion(
                    source,
                    target_resolved,
                    span,
                );
            }
            Err(ListaToTensorError::ElementMismatch | ListaToTensorError::CapacityMismatch)
                if flat_literal_adopts_tensor_element(source, target_resolved, self.types) =>
            {
                self.adopt_float_literal_array_element(source, source_resolved, target_resolved);
                return self.admit_flat_list_to_tensor(source, target_resolved, span);
            }
            Err(error) => return self.reject_list_to_tensor_conversion(error, span),
        }
        let source_shape = self.collection_conversion_shape(source_resolved)?;
        let target_shape = self.collection_conversion_shape(target_resolved)?;
        if source_shape.family == target_shape.family {
            return None;
        }

        if self.is_allowed_collection_conversion(&source_shape, &target_shape) {
            return None;
        }

        let issue = Self::collection_conversion_rejection_issue(&source_shape, &target_shape);
        self.invalid_conversion_with_args(
            issue,
            span,
            &[
                ("source_family", source_shape.family.name()),
                ("target_family", target_shape.family.name()),
            ],
        );
        Some(self.error_type)
    }

    /// `lista ↦ vector<T, size N>`: only a list literal can enter a register
    /// vector. A literal source takes the `∷` vector-target element checks;
    /// every other source — element type match or not — is the named
    /// `list_to_vector_literal_required` refusal, and the width must be a
    /// literal before any of it is judged.
    pub(super) fn check_list_to_vector_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Vector(target_elem, width) = self.types.get(target_resolved).clone() else {
            return None;
        };

        if crate::literal_vector_width(width, self.types).is_none() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListToVectorLiteralWidth,
                span,
            );
            return Some(self.error_type);
        }

        if matches!(source.kind, HirExpressionKind::Array(_)) {
            self.check_verte_vector_target(source, target_elem, width, span);
            return Some(target_resolved);
        }

        let source_resolved = self.resolve_inferred_type(source_ty);
        let Type::Array(source_elem) = self.types.get(source_resolved).clone() else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListToVectorLiteralRequired,
                span,
            );
            return Some(self.error_type);
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListToVectorElementMismatch,
                span,
            );
            return Some(self.error_type);
        }
        self.invalid_conversion(
            radix_diagnostics::DiagnosticId::ListToVectorLiteralRequired,
            span,
        );
        Some(self.error_type)
    }

    /// Non-literal `lista<T, magnitudo N> ↦ vector<T, size N>` — a bounded
    /// list with a literal capacity that exactly matches the vector width
    /// materializes into the register; unbounded `lista<T>` stays
    /// literal-only.
    pub(super) fn check_bounded_list_to_vector_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Vector(target_elem, width) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let target_width = crate::literal_vector_width(width, self.types)?;
        let source_resolved = self.resolve_inferred_type(source_ty);
        let Type::BoundedArray {
            element: source_elem,
            capacity,
        } = self.types.get(source_resolved).clone()
        else {
            return None;
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListToVectorElementMismatch,
                span,
            );
            return Some(self.error_type);
        }
        match self.types.get_index(capacity) {
            IndexExpr::Literal(capacity) if u64::from(target_width) == *capacity => {
                Some(target_resolved)
            }
            _ => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ListToVectorLiteralWidth,
                    span,
                );
                Some(self.error_type)
            }
        }
    }

    /// Nested `lista` literal → register `matrix<T, [R, C]>` (CPU subset ≼4×4).
    ///
    /// A nested literal source validates strictly against a literal shape
    /// (row count, per-row column count, element types). A runtime `lista<T>`
    /// source materializes into a literal or dimension-neutral (parametric)
    /// shape on an element-type contract: the runtime extent is the
    /// materialization's own contract, never a static check.
    pub(super) fn check_list_to_matrix_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Matrix(target_elem, shape) = self.types.get(target_resolved).clone() else {
            return None;
        };

        let Some((rows, columns)) = crate::literal_matrix_shape(shape, self.types) else {
            // A dimension-neutral target — a parametric shape has no
            // statically known extent, so only a runtime list source can
            // materialize; a literal source cannot be matched to unknown dims.
            if matches!(source.kind, HirExpressionKind::Array(_)) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::MatrixMaterializeUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return self.check_list_source_materializes_to_matrix(source_ty, target_resolved, span);
        };
        if rows > 4 || columns > 4 {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::MatrixMaterializeUnsupported,
                span,
            );
            return Some(self.error_type);
        }

        let HirExpressionKind::Array(row_elements) = &mut source.kind else {
            // A runtime list source materializes into a literal shape;
            // the element type is the static contract, the extent is runtime.
            return self.check_list_source_materializes_to_matrix(source_ty, target_resolved, span);
        };
        if row_elements.len() != usize::from(rows) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::RectangularListLiteralShape,
                span,
            );
            return Some(self.error_type);
        }

        for row in row_elements.iter_mut() {
            match row {
                HirArrayElement::Spread(expr) => {
                    self.check_expr(expr);
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::RectangularListLiteralSpread,
                        span,
                    );
                    return Some(self.error_type);
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                        span,
                    );
                    return Some(self.error_type);
                }
                HirArrayElement::Expr(row_expr) => {
                    let HirExpressionKind::Array(cells) = &mut row_expr.kind else {
                        self.check_expr(row_expr);
                        self.invalid_conversion(
                            radix_diagnostics::DiagnosticId::ListToTensorNested,
                            span,
                        );
                        return Some(self.error_type);
                    };
                    if cells.len() != usize::from(columns) {
                        self.invalid_conversion(
                            radix_diagnostics::DiagnosticId::RectangularListLiteralRowLength,
                            span,
                        );
                        return Some(self.error_type);
                    }
                    for cell in cells.iter_mut() {
                        match cell {
                            HirArrayElement::Spread(expr) => {
                                self.check_expr(expr);
                                self.invalid_conversion(
                                    radix_diagnostics::DiagnosticId::RectangularListLiteralSpread,
                                    span,
                                );
                                return Some(self.error_type);
                            }
                            HirArrayElement::Infer(_) => {
                                self.invalid_operand_types(
                                    radix_diagnostics::DiagnosticId::TensorShapeHoleRequiresShapeArgument,
                                    span,
                                );
                                return Some(self.error_type);
                            }
                            HirArrayElement::Expr(cell_expr) => {
                                let cell_ty =
                                    self.check_expr_with_expected(cell_expr, Some(target_elem));
                                self.unify_join(
                                    cell_ty,
                                    target_elem,
                                    cell_expr.span,
                                    radix_diagnostics::DiagnosticId::ListToTensorElementMismatch,
                                );
                            }
                        }
                    }
                }
            }
        }
        Some(target_resolved)
    }

    /// Runtime `lista<T>` → `matrix<T, [R, C]>` materialization: the element
    /// type must match; the runtime extent (R×C cells) is the conversion's
    /// own contract. Bounded and unbounded listas both materialize.
    fn check_list_source_materializes_to_matrix(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Matrix(target_elem, _) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (Type::Array(source_elem)
        | Type::BoundedArray {
            element: source_elem,
            ..
        }
        | Type::RangedArray {
            element: source_elem,
            ..
        }) = self.types.get(source_resolved).clone()
        else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::MatrixMaterializeUnsupported,
                span,
            );
            return Some(self.error_type);
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ListToTensorElementMismatch,
                span,
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// A nested list literal into a tensor target: first type the literal
    /// against the nested list type the target implies (so element literals
    /// adopt the tensor element), then run the shared rectangularity
    /// analysis. `None` when the analysis accepts the literal and the caller's
    /// ordinary collection checks continue; a refusal reports the analysis's
    /// named issue.
    fn check_rectangular_list_literal_conversion(
        &mut self,
        source: &mut HirExpression,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(source.kind, HirExpressionKind::Array(_)) {
            self.invalid_conversion(
                rectangular_list_literal_issue(RectangularListaLiteralError::NonNestedLiteral),
                span,
            );
            return Some(self.error_type);
        }

        if let Some(expected) = self.expected_nested_list_literal_type(target_resolved) {
            self.check_expr_with_expected(source, Some(expected));
        }

        match analyze_rectangular_lista_literal(source, target_resolved, self.types) {
            Ok(_) => {
                self.register_list_to_tensor_conversion_prereqs();
                None
            }
            Err(error) => {
                self.invalid_conversion(rectangular_list_literal_issue(error), span);
                Some(self.error_type)
            }
        }
    }

    /// Continue the flat list→tensor row's admission: a single `_` extent in
    /// the target figura infers from the flat source's element count (the same
    /// solver the from_flat row uses), and the MIR shape carrier is interned.
    /// Unsolvable hole forms stay unsolved for the finalize hole check.
    ///
    /// `Ok(())` from the validator and an adopted literal both land here: an
    /// untyped flat literal carries its constants' default element, so its
    /// refusal can be `ElementMismatch` or, for a bounded literal, a shape
    /// `CapacityMismatch` until its cells adopt the target element
    /// (see [`flat_literal_adopts_tensor_element`]). The count against a
    /// concrete target shape stays a runtime check, as for every flat source.
    fn admit_flat_list_to_tensor(
        &mut self,
        source: &mut HirExpression,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target_shape = match self.types.get(target_resolved) {
            Type::Tensor(_, shape) => Some(*shape),
            _ => None,
        };
        if let Some(shape) = target_shape {
            super::super::tensor_index::constrain_conversion_target_hole_from_flat_count(
                self, source, shape, span,
            );
        }
        self.register_list_to_tensor_conversion_prereqs();
        None
    }

    /// When a list literal adopting a float tensor's element width contains any
    /// float literal (including mixed integer/float literals such as
    /// `[1, lit] ↦ tensor<f32, [2]>`), recheck the literal against the tensor's
    /// element width so `float_literal_fold` rounds each float leaf once directly
    /// to the destination width instead of double-rounding through `f64`.
    pub(super) fn adopt_float_literal_array_element(
        &mut self,
        source: &mut HirExpression,
        source_resolved: TypeId,
        target_resolved: TypeId,
    ) {
        let Type::Tensor(target_elem, _) = self
            .types
            .get(self.peel_nominal_aliases(target_resolved))
            .clone()
        else {
            return;
        };
        if !matches!(
            self.types.get(self.peel_nominal_aliases(target_elem)),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        ) {
            return;
        }
        let HirExpressionKind::Array(items) = &source.kind else {
            return;
        };
        let all_adopt = items.iter().all(|item| {
            matches!(
                item,
                HirArrayElement::Expr(expr)
                    if literal_item_adopts_element(expr, target_elem, self.types)
            )
        });
        let has_float_literal = items.iter().any(|item| {
            matches!(
                item,
                HirArrayElement::Expr(expr)
                    if super::ops::numeric_literal_family(expr) == Some(Primitive::Float)
            )
        });
        if !all_adopt || !has_float_literal {
            return;
        }
        let expected_list = match self.types.get(source_resolved).clone() {
            Type::Array(_) => self.types.ensure_array(target_elem),
            Type::BoundedArray { capacity, .. } => self.types.intern(Type::BoundedArray {
                element: target_elem,
                capacity,
            }),
            _ => return,
        };
        self.check_expr_with_expected(source, Some(expected_list));
    }

    /// Padded-snapshot facts for a list literal whose element type differs
    /// from the tensor element only because its constants are untyped: every
    /// item must adopt the tensor element (an integer constant into a numeric
    /// element, a float constant into a float element) or already be of it.
    /// A non-literal source never gets here: it meets the flat route's strict
    /// element rule in `resolve_bounded_lista_padded_shape`.
    pub(super) fn literal_padded_shape(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> Option<(TypeId, i64)> {
        let HirExpressionKind::Array(items) = &source.kind else {
            return None;
        };
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (elem, target_elem, dim) =
            padded_literal_facts(source_resolved, target_resolved, self.types)?;
        let adopts = items.iter().all(|item| match item {
            HirArrayElement::Expr(expr) => self.literal_item_adopts(expr, target_elem),
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
        });
        adopts.then_some((elem, dim))
    }

    /// Whether one literal item can adopt the tensor element type: an integer
    /// constant into any numeric element, a float constant into a float
    /// element, or an expression already typed as exactly the element. The
    /// item rule is shared with the flat-literal adoption row so rank-one
    /// padded and higher-rank flat admission judge cells identically.
    fn literal_item_adopts(&mut self, expr: &HirExpression, target_elem: TypeId) -> bool {
        literal_item_adopts_element(expr, target_elem, self.types)
    }

    /// Intern the `lista<numerus>` shape carrier the MIR flat and padded
    /// list→tensor rows lower through, so the type exists even when no
    /// source spelled it.
    pub(super) fn register_list_to_tensor_conversion_prereqs(&mut self) {
        ensure_lista_numerus_type(self.types);
    }

    /// Report the named issue for a flat list→tensor refusal. `None` (no
    /// diagnostic) when the error means the pair never entered the row.
    fn reject_list_to_tensor_conversion(
        &mut self,
        error: ListaToTensorError,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let issue = list_to_tensor_issue(error)?;
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    /// Build `lista<lista<T>>` from a tensor target's element type for contextual
    /// literal checking. This interns both list types without checking rank;
    /// rectangularity analysis owns the rank-two restriction. `None` means
    /// the supplied target is not directly a tensor.
    fn expected_nested_list_literal_type(&mut self, target_resolved: TypeId) -> Option<TypeId> {
        let Type::Tensor(elem, _) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let inner = self.types.array(elem);
        Some(self.types.array(inner))
    }

    /// The collection family of a type, with its element (or key/value) slot,
    /// for the cross-collection rules; `None` for non-collection types.
    fn collection_conversion_shape(&self, ty: TypeId) -> Option<CollectionConversionShape> {
        match self.types.get(ty) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Array,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Set(elem) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Set,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Map(key, value) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Map,
                elem: None,
                key: Some(*key),
                value: Some(*value),
            }),
            Type::Tensor(elem, _) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Tensor,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Cursor(elem) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Cursor,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Promise(elem) | Type::PromiseFailable(elem, _) => {
                Some(CollectionConversionShape {
                    family: CollectionConversionFamily::Promissum,
                    elem: Some(*elem),
                    key: None,
                    value: None,
                })
            }
            _ => None,
        }
    }

    /// The cross-collection pairs allowed without an explicit row: list
    /// against copia, tensor, or cursor with equal elements, and a tabula
    /// into a list of either its key or its value type. Every other family
    /// pairing is refused.
    fn is_allowed_collection_conversion(
        &self,
        source: &CollectionConversionShape,
        target: &CollectionConversionShape,
    ) -> bool {
        match (source.family, target.family) {
            (
                CollectionConversionFamily::Array,
                CollectionConversionFamily::Set
                | CollectionConversionFamily::Tensor
                | CollectionConversionFamily::Cursor,
            )
            | (
                CollectionConversionFamily::Set
                | CollectionConversionFamily::Tensor
                | CollectionConversionFamily::Cursor,
                CollectionConversionFamily::Array,
            ) => self.collection_elems_match(source.elem, target.elem),
            (CollectionConversionFamily::Map, CollectionConversionFamily::Array) => {
                let (Some(key), Some(value), Some(elem)) = (source.key, source.value, target.elem)
                else {
                    return false;
                };
                self.types.equals(key, elem) || self.types.equals(value, elem)
            }
            _ => false,
        }
    }

    /// `Some`/`Some` equality of two optional element slots; anything else
    /// (including a missing slot) does not match.
    fn collection_elems_match(&self, left: Option<TypeId>, right: Option<TypeId>) -> bool {
        match (left, right) {
            (Some(a), Some(b)) => self.types.equals(a, b) || self.is_lossless_text_widening(a, b),
            _ => false,
        }
    }

    /// Exact-length text widens losslessly to the unbounded text type of the same family.
    pub(in crate::passes::typecheck) fn is_lossless_text_widening(
        &self,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        let (_, from_inner) = self.types.peel_access_marker(from);
        let (_, to_inner) = self.types.peel_access_marker(to);
        matches!(
            (self.types.get(from_inner), self.types.get(to_inner)),
            (
                Type::BoundedString { .. },
                Type::Primitive(Primitive::String)
            ) | (Type::BoundedAscii { .. }, Type::Primitive(Primitive::Ascii))
        )
    }

    /// Exact type agreement (mutual assignability) or lossless exact-length text widening.
    pub(in crate::passes::typecheck) fn is_exact_or_lossless_text(
        &self,
        from: TypeId,
        to: TypeId,
    ) -> bool {
        (self.types.is_assignable(from, to) && self.types.is_assignable(to, from))
            || self.is_lossless_text_widening(from, to)
    }

    /// The named refusal for a disallowed family pairing; list into tabula
    /// has its own teaching issue, every other pairing shares
    /// `cross_collection_unsupported`.
    fn collection_conversion_rejection_issue(
        source: &CollectionConversionShape,
        target: &CollectionConversionShape,
    ) -> radix_diagnostics::DiagnosticId {
        match (source.family, target.family) {
            (CollectionConversionFamily::Array, CollectionConversionFamily::Map) => {
                radix_diagnostics::DiagnosticId::ListToMapUnsupported
            }
            _ => radix_diagnostics::DiagnosticId::CrossCollectionUnsupported,
        }
    }
}
